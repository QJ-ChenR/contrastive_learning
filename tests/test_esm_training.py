"""Real CPU head updates, exact epoch recovery and fixed-cohort evaluation."""

from contextlib import redirect_stdout
import csv
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from dna_training.common import sha256
from dna_training.data import Cohort, load_cohort
from esm_training.config import TrainingConfig, load_config
from esm_training.features import FEATURE_POLICY_BASE, save_features
from esm_training.inputs import POLICY, prepare_inputs
from esm_training import runtime
from test_esm_inputs import protein_fixture
from test_training_data import refresh_artifact


class ESMConfigTests(unittest.TestCase):
    def test_defaults_independent_paths_and_strict_values(self):
        config = TrainingConfig().validate()
        self.assertEqual(config.device, "cpu")
        self.assertEqual(config.pooling, "mean")
        self.assertEqual(config.feature_dir, "data/embeddings/esm_dual_v1")
        self.assertTrue(str(config.path("output_dir")).endswith("runs/esm_mean_head_s42"))
        for kwargs in ({"pooling": "cls"}, {"mode": "lora"}, {"projection_dim": True},
                       {"seed": -1}, {"head_lr": float("nan")}, {"warmup_ratio": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainingConfig(**kwargs).validate()
        with self.assertRaisesRegex(ValueError, "Unknown"):
            load_config(overrides={"checkpoint": "never_load_a_backbone"})


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires Torch for real CPU projection training")
class ESMTrainingTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory(prefix="esm-training-tests-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root, self.split, self.matrix, self.encoder = protein_fixture(self.base)
        with self.matrix.open(newline="") as handle:
            rows = list(csv.reader(handle))
        ids = rows[0][1:]
        by_id = {row[0]: row for row in rows[1:]}
        for heldout, scores in ((ids[4], [.8, .4, .2, .1]), (ids[5], [.1, .7, .3, .2])):
            for candidate, score in zip(ids[:4], scores):
                by_id[heldout][ids.index(candidate) + 1] = str(score)
                by_id[candidate][ids.index(heldout) + 1] = str(score)
        with self.matrix.open("w", newline="") as handle:
            csv.writer(handle).writerows(rows)
        with (self.split / "input_files.tsv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "sha256"], delimiter="\t")
            writer.writeheader()
            writer.writerow({"path": self.matrix.relative_to(self.root).as_posix(), "sha256": sha256(self.matrix)})
        refresh_artifact(self.split, "input_files.tsv")
        self.bundle = prepare_inputs(self.root, self.encoder, self.base / "inputs",
                                     split_dir=self.split, matrix_path=self.matrix)
        self.cohort = load_cohort(self.root, self.split, self.matrix)
        rng = np.random.default_rng(42)
        self.arrays = {}
        for route in ("bos", "mean"):
            values = rng.normal(size=(6, 8)).astype(np.float32)
            self.arrays[route] = values / np.linalg.norm(values, axis=1, keepdims=True)
        self.cache = self.base / "cache"
        self.model = {"encoder": "ESM2", "checkpoint_sha256": "a" * 64, "layer": 33, "embedding_dim": 8}
        self.policy = {**FEATURE_POLICY_BASE, "input_policy": POLICY}
        save_features(self.cache, self.bundle, self.arrays, self.model, self.policy)
        # Concurrent source edits cannot change the identity midway through a test.
        patcher = mock.patch.object(runtime, "source_hashes", return_value=runtime.source_hashes())
        patcher.start()
        self.addCleanup(patcher.stop)

    def config(self, name="head", mode="head", **overrides):
        values = {"project_root": str(self.root), "split_dir": str(self.split.relative_to(self.root)),
                  "matrix_path": str(self.matrix.relative_to(self.root)), "feature_dir": str(self.cache),
                  "output_dir": str(self.base / name), "mode": mode, "projection_dim": 3,
                  "max_epochs": 3, "patience": 5, "min_delta": 0., "eval_k": 3,
                  "triplets_per_update": 3, "head_lr": .01, **overrides}
        return TrainingConfig(**values).validate()

    def quiet(self, function, *args, **kwargs):
        with redirect_stdout(io.StringIO()):
            return function(*args, **kwargs)

    def assert_nested_equal(self, first, second):
        import torch
        if isinstance(first, torch.Tensor):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        elif isinstance(first, dict):
            self.assertEqual(set(first), set(second))
            for key in first:
                self.assert_nested_equal(first[key], second[key])
        elif isinstance(first, (tuple, list)):
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(first, second)

    def test_both_modes_both_poolings_no_dna_or_test_supervision_and_real_updates(self):
        import torch
        original_scores = Cohort.scores
        test_ids = set(self.cohort.ids_by_split["test"])

        def guarded_scores(cohort, queries, gallery):
            self.assertFalse(test_ids & set(queries + gallery))
            return original_scores(cohort, queries, gallery)

        with mock.patch.object(Cohort, "sequence", side_effect=AssertionError("DNA encoder path used")), \
             mock.patch.object(Cohort, "scores", guarded_scores):
            for pooling in ("bos", "mean"):
                for mode in ("frozen", "head"):
                    config = self.config(pooling + "_" + mode, mode, pooling=pooling)
                    self.assertEqual(runtime.audit(config)["epoch_0_triplets"], 4)
                    result = self.quiet(runtime.train, config)
                    output = config.path("output_dir")
                    self.assertFalse(result["test_evaluated"])
                    self.assertEqual(result["completed_epochs"], 0 if mode == "frozen" else 3)
                    initial = runtime.load_state(output / "initial.pt")
                    final = runtime.load_state(output / "last.pt")
                    if mode == "head":
                        self.assertFalse(torch.equal(initial["model"]["head.weight"], final["model"]["head.weight"]))
                        self.assertGreater(final["history"][-1]["train_loss"], 0)
                    else:
                        self.assertEqual(final["model"], {})
                    with np.load(output / "validation/embeddings.npz") as saved:
                        self.assertEqual(saved["query_ids"].tolist(), self.cohort.ids_by_split["validation"])
                        self.assertEqual(saved["gallery_ids"].tolist(), self.cohort.ids_by_split["train"])
                        self.assertEqual(saved["gallery_embeddings"].shape, (4, 8 if mode == "frozen" else 3))
                        np.testing.assert_allclose(np.linalg.norm(saved["query_embeddings"], axis=1), 1, atol=1e-6)
                    self.assertTrue((output / "initial_validation/metrics.json").is_file())
        result = runtime.evaluate_run(self.base / "mean_head", "test")
        self.assertEqual(result["query_count"], 1)
        self.assertEqual(result["gallery_count"], 4)
        with self.assertRaises(FileExistsError):
            runtime.evaluate_run(self.base / "mean_head", "test")

    def test_resume_exact_at_epoch_boundary_and_missing_best_recovered(self):
        full = self.config("full")
        resumed = self.config("resumed")
        self.quiet(runtime.train, full)
        partial = self.quiet(runtime.train, resumed, stop_after_epochs=1)
        self.assertEqual(partial["status"], "interrupted_at_epoch_boundary")
        (resumed.path("output_dir") / "best.pt").unlink()
        self.quiet(runtime.train, resumed, resume=True)
        a = runtime.load_state(full.path("output_dir") / "last.pt")
        b = runtime.load_state(resumed.path("output_dir") / "last.pt")
        self.assert_nested_equal(a, b)
        with np.load(full.path("output_dir") / "validation/embeddings.npz") as x, \
             np.load(resumed.path("output_dir") / "validation/embeddings.npz") as y:
            for key in x.files:
                np.testing.assert_array_equal(x[key], y[key])
        with self.assertRaisesRegex(ValueError, "Resume identity"):
            self.quiet(runtime.train, self.config("resumed", head_lr=.02), resume=True)

    def test_cache_code_and_checkpoint_changes_rejected(self):
        config = self.config()
        self.quiet(runtime.train, config)
        with mock.patch.object(runtime, "source_hashes", return_value={"changed.py": "b" * 64}):
            with self.assertRaisesRegex(ValueError, "Evaluation identity"):
                runtime.evaluate_run(config.path("output_dir"))
        metadata_path = self.cache / "metadata.json"
        original = metadata_path.read_text()
        metadata = json.loads(original)
        metadata["new_note"] = "cache changed"
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "Evaluation identity"):
            runtime.evaluate_run(config.path("output_dir"))
        metadata_path.write_text(original)
        state = runtime.load_state(config.path("output_dir") / "best.pt")
        state["model"]["head.weight"][0, 0] += 1
        runtime._save_state(config.path("output_dir") / "best.pt", state)
        with self.assertRaisesRegex(ValueError, "checkpoint/run/summary"):
            runtime.evaluate_run(config.path("output_dir"))

    def test_export_matches_selected_forward_and_rejects_replaced_internal_vectors(self):
        config = self.config()
        self.quiet(runtime.train, config)
        result = runtime.export_head(config.path("output_dir"), self.cache, self.base / "export")
        self.assertEqual(result["schema"], "esm_head_export_v1")
        self.assertEqual(result["pooling"], "mean")
        with np.load(self.base / "export/embeddings.npz") as saved, \
             np.load(config.path("output_dir") / "validation/embeddings.npz") as reference:
            by_id = dict(zip(saved["ids"], saved["embeddings"]))
            np.testing.assert_allclose(np.asarray([by_id[key] for key in reference["query_ids"]]),
                                       reference["query_embeddings"], rtol=0, atol=1e-6)
        with self.assertRaises(FileExistsError):
            runtime.export_head(config.path("output_dir"), self.cache, self.base / "export")
        modified = {key: values.copy() for key, values in self.arrays.items()}
        modified["mean"][[0, 1]] = modified["mean"][[1, 0]]
        save_features(self.base / "changed_cache", self.bundle, modified, self.model, self.policy)
        with self.assertRaisesRegex(ValueError, "changed existing frozen"):
            runtime.export_head(config.path("output_dir"), self.base / "changed_cache", self.base / "bad_export")
        wrong_model = {**self.model, "checkpoint_sha256": "b" * 64}
        save_features(self.base / "wrong_model", self.bundle, self.arrays, wrong_model, self.policy)
        with self.assertRaisesRegex(ValueError, "model, pooling"):
            runtime.export_head(config.path("output_dir"), self.base / "wrong_model", self.base / "bad_export")

    def test_external_export_requires_same_cohort_and_checks_new_overlap_audit(self):
        config = self.config()
        self.quiet(runtime.train, config)
        original_load = runtime.load_features
        calls = []

        def guarded_load(cache_dir, pooling, cohort=None):
            calls.append(cohort)
            result = original_load(cache_dir, pooling, cohort)
            if len(calls) == 2:
                result.metadata = {**result.metadata, "training_ready": False}
            return result

        with mock.patch.object(runtime, "load_features", side_effect=guarded_load):
            with self.assertRaisesRegex(ValueError, "External cache input overlap"):
                runtime.export_head(config.path("output_dir"), self.cache, self.base / "bad_export")
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(isinstance(cohort, Cohort) for cohort in calls))
        self.assertFalse((self.base / "bad_export").exists())

    def test_external_export_accepts_added_empty_columns_but_rejects_nonempty_changes(self):
        config = self.config()
        self.quiet(runtime.train, config)
        expanded_cache = self.base / "expanded_cache"
        save_features(expanded_cache, self.bundle, self.arrays, self.model, self.policy)
        manifest_path = expanded_cache / "manifest.tsv"
        with manifest_path.open(newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fields = reader.fieldnames + ["external_only_annotation"]
            rows = list(reader)
        for row in rows:
            row["external_only_annotation"] = ""

        def update_manifest():
            with manifest_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            metadata_path = expanded_cache / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["artifacts_sha256"]["manifest.tsv"] = sha256(manifest_path)
            metadata["input_package_fingerprint"]["artifacts_sha256"]["manifest.tsv"] = sha256(manifest_path)
            metadata_path.write_text(json.dumps(metadata))

        update_manifest()
        result = runtime.export_head(config.path("output_dir"), expanded_cache, self.base / "expanded_export")
        self.assertEqual(result["sample_count"], len(rows))
        rows[0]["external_only_annotation"] = "changed original metadata"
        update_manifest()
        with self.assertRaisesRegex(ValueError, "existing ID with different input"):
            runtime.export_head(config.path("output_dir"), expanded_cache, self.base / "bad_export")
        self.assertFalse((self.base / "bad_export").exists())

    def test_relocated_project_and_cache_evaluate_without_source_gbk_or_backbone(self):
        config = self.config()
        self.quiet(runtime.train, config)
        relocated = self.base / "relocated"
        shutil.move(self.root, relocated)
        new_cache = self.base / "relocated_cache"
        shutil.move(self.cache, new_cache)
        shutil.rmtree(self.encoder)
        shutil.rmtree(relocated / "data/raw/benchmark/benchmark_bgc")
        result = runtime.evaluate_run(config.path("output_dir"), "test", {
            "project_root": str(relocated), "feature_dir": str(new_cache), "device": "cpu"})
        self.assertEqual(result["query_count"], 1)

    def test_unready_inputs_block_training_but_allow_frozen_diagnostic(self):
        original_load = runtime.load_features

        def unready(*args):
            result = original_load(*args)
            result.metadata = {**result.metadata, "training_ready": False}
            return result

        with mock.patch.object(runtime, "load_features", side_effect=unready):
            with self.assertRaisesRegex(ValueError, "training_ready"):
                self.quiet(runtime.train, self.config("blocked"))
            self.assertFalse((self.base / "blocked").exists())
            result = self.quiet(runtime.train, self.config("diagnostic", "frozen"))
            self.assertEqual(result["completed_epochs"], 0)

    def test_evaluation_and_export_share_training_lock(self):
        config = self.config()
        self.quiet(runtime.train, config)
        with runtime._run_lock(config.path("output_dir")):
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                runtime.evaluate_run(config.path("output_dir"), "test")
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                runtime.export_head(config.path("output_dir"), self.cache, self.base / "export")
        self.assertFalse((config.path("output_dir") / "evaluation_test").exists())
        self.assertFalse((self.base / "export").exists())


if __name__ == "__main__":
    unittest.main()

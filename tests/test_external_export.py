"""Real CPU LoRA reload/export tests; external cohort size alone is reduced."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from dna_training import external_export, external_inputs, runtime
from dna_training.common import sha256, write_json, write_tsv
import test_training_runtime as runtime_fixture


HAS_MODEL_DEPS = all(importlib.util.find_spec(name) is not None for name in (
    "torch", "transformers", "peft", "tokenizers", "safetensors",
))


@unittest.skipUnless(HAS_MODEL_DEPS, "requires training dependencies")
class ExternalExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from dna_training.model import load_encoder

        runtime_fixture.TrainingRuntimeTests.setUpClass()
        cls.fixture = runtime_fixture.TrainingRuntimeTests(methodName="runTest")
        cls.fixture.setUp()
        cls.counts = {dataset: 1 for dataset in external_inputs.DATASETS.values()}
        cls.config = cls.fixture.config(
            "lora", "export_fixture", projection_dim=256, eval_k=10,
            gradient_replay=False, max_epochs=1,
        )

        def warm_start(settings):
            model = load_encoder(settings)
            # Ensure even a selected epoch-0 checkpoint exercises a real LoRA
            # contribution. Training and all saved snapshots remain real.
            with torch.no_grad():
                for name, value in model.backbone.named_parameters():
                    if ".lora_B." in name:
                        value.copy_(torch.linspace(-0.15, 0.15, value.numel()).reshape(value.shape))
            return model

        with mock.patch("dna_training.model.load_encoder", side_effect=warm_start), redirect_stdout(io.StringIO()):
            runtime.train(cls.config)
        cls.source_run = cls.config.path("output_dir")
        cls.source_inputs = cls.fixture.root / "external_inputs"
        cls.source_inputs.mkdir()
        (cls.source_inputs / "dna").mkdir()
        sequences = ["ACGTNACGTACGT", "GGGGCCCCAAAATTTT", "AAAACCCCN" * 2, "TGTGTGCA" * 3]
        rows = []
        for index, (dataset, sequence) in enumerate(zip(cls.counts, sequences)):
            key = f"external_{index}"
            sequence_path = f"dna/{key}.txt"
            (cls.source_inputs / sequence_path).write_text(sequence + "\n")
            rows.append({
                "sample_id": key, "dataset": dataset, "gcf_raw": f"family_{index}",
                "dna_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                "dna_length_bp": str(len(sequence)), "gbk_sha256": str(index) * 64,
                "sequence_path": sequence_path, "record_id": key, "node_id": "EVAL_" + key,
                "homology_group_id": f"HG_external_{index}", "homology_group_status": "external_only",
            })
        write_tsv(cls.source_inputs / "manifest.tsv", rows)
        write_json(cls.source_inputs / "metadata.json", {
            "schema": external_inputs.SCHEMA, "status": "complete", "sample_count": 4,
            "dataset_counts": cls.counts, "sequence_policy": external_inputs.POLICY,
            "homology_isolation": {"verified": True, "new_homology_search": False,
                                   "external_sample_count": 4, "external_group_count": 4},
            "training_cohort_fingerprint": cls.fixture.cohort.fingerprint,
            "artifact_sha256": {p.relative_to(cls.source_inputs).as_posix(): sha256(p)
                                for p in cls.source_inputs.rglob("*") if p.is_file()},
        })

    @classmethod
    def tearDownClass(cls):
        cls.fixture.tearDown()
        runtime_fixture.TrainingRuntimeTests.tearDownClass()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="lora-external-export-")
        self.root = Path(self.temp.name)
        self.run = self.root / "run"
        self.inputs = self.root / "inputs"
        self.output = self.root / "output"
        shutil.copytree(self.source_run, self.run)
        shutil.copytree(self.source_inputs, self.inputs)
        self.addCleanup(self.temp.cleanup)
        for module in (external_export, external_inputs):
            patcher = mock.patch.object(module, "DATASET_COUNTS", self.counts)
            patcher.start()
            self.addCleanup(patcher.stop)

    def export(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return external_export.export_lora(self.run, self.inputs, self.output,
                                                project_root=self.fixture.root, **kwargs)

    def run_hashes(self):
        return {p.relative_to(self.run).as_posix(): sha256(p) for p in self.run.rglob("*") if p.is_file()}

    def test_real_lora_and_own_head_are_exported_without_training_or_frozen_cache(self):
        import torch
        from dna_training.model import load_encoder

        self.assertFalse((self.run / "base_features.npz").exists())
        # Export needs the selected model, not optimizer/resume state.
        (self.run / "last.pt").unlink()
        original_hashes = self.run_hashes()
        with mock.patch("dna_training.engine.make_optimizer", side_effect=AssertionError("must not train")), \
                mock.patch.object(runtime, "evaluate_run", side_effect=AssertionError("must not repair training artifacts")):
            result = self.export()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(self.run_hashes(), original_hashes)
        state = runtime.load_state(self.run / "best.pt")
        model = load_encoder(self.config.model_settings())
        model.load_trainable_state(state["model"])
        model.eval()
        adapter_effects = []
        rows, _ = external_inputs.load_inputs(self.inputs)
        with torch.no_grad():
            for row in rows:
                tokens, _ = model.tokenize(external_inputs.read_sequence(self.inputs, row))
                expected = model.project(model.base_tokens(tokens)).cpu().numpy()
                with model.backbone.disable_adapter():
                    frozen_with_same_head = model.project(model.base_tokens(tokens)).cpu().numpy()
                adapter_effects.append(float(np.max(np.abs(expected - frozen_with_same_head))))
                with np.load(self.output / "projected" / row["dataset"] / "embeddings.npz") as saved:
                    self.assertEqual(saved["ids"].tolist(), [row["sample_id"]])
                    self.assertEqual(saved["embeddings"].dtype, np.float32)
                    self.assertEqual(saved["embeddings"].shape, (1, 256))
                    np.testing.assert_allclose(saved["embeddings"][0], expected, atol=1e-7, rtol=0)
        self.assertGreater(max(adapter_effects), 1e-4, "fixture must detect accidentally disabled/omitted LoRA")
        preflight = json.loads((self.output / "preflight.json").read_text())
        self.assertEqual(preflight["status"], "passed")
        self.assertEqual(preflight["max_abs_error"], 0.0)

    def test_returned_export_verifies_without_torch_training_run_or_input_package(self):
        self.export()
        moved = self.root / "returned_to_another_machine"
        shutil.move(self.output, moved)
        shutil.rmtree(self.run)
        shutil.rmtree(self.inputs)
        code = (
            "import sys,json; sys.modules['torch']=None; "
            "from dna_training import external_export; "
            "external_export.DATASET_COUNTS=json.loads(sys.argv[2]); "
            "print(json.dumps(external_export.verify_export(sys.argv[1])))"
        )
        process = subprocess.run([sys.executable, "-B", "-c", code, str(moved), json.dumps(self.counts)],
                                 cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(process.stdout)["status"], "passed")

    def test_existing_destination_rejected_without_writing(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("existing output")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(list(self.output.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_text(), "existing output")

    def test_head_mode_rejected_before_model_loading(self):
        config_path = self.run / "config.json"
        config = json.loads(config_path.read_text())
        config["mode"] = "head"
        write_json(config_path, config)
        with mock.patch("dna_training.model.load_encoder") as loader:
            with self.assertRaisesRegex(ValueError, "LoRA best.pt"):
                self.export()
            loader.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_wrong_snapshot_rejected_before_model_loading(self):
        import torch

        state = runtime.load_state(self.run / "best.pt")
        state["best_validation"]["model_sha256"] = "0" * 64
        torch.save(state, self.run / "best.pt")
        with mock.patch("dna_training.model.load_encoder") as loader:
            with self.assertRaisesRegex(ValueError, "snapshot identity mismatch"):
                self.export()
            loader.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_preflight_numeric_mismatch_stops_before_external_encoding(self):
        from dna_training.model import load_encoder

        def broken_forward(settings):
            model = load_encoder(settings)
            original = model.encode_tokens
            model.encode_tokens = lambda tokens: -original(tokens)
            return model

        with mock.patch("dna_training.model.load_encoder", side_effect=broken_forward), \
                mock.patch.object(external_export, "read_sequence") as external_sequence:
            with self.assertRaisesRegex(ValueError, "Validation-vector reproduction failed"):
                self.export()
            external_sequence.assert_not_called()
        self.assertTrue((self.output / "failure.json").is_file())
        self.assertFalse((self.output / "metadata.json").exists())
        self.assertFalse((self.output / "projected").exists())

    def test_disabled_adapters_rejected_even_when_weight_hashes_match(self):
        from dna_training.model import load_encoder

        state = runtime.load_state(self.run / "best.pt")
        model = load_encoder(self.config.model_settings())
        model.load_trainable_state(state["model"])
        self.assertGreater(external_export._check_loaded_adapters(model, state["model"]), 0)
        with model.backbone.disable_adapter():
            with self.assertRaisesRegex(ValueError, "disabled, merged or not active"):
                external_export._check_loaded_adapters(model, state["model"])

    def test_partial_external_failure_is_not_a_complete_export(self):
        original = runtime.encode_ids

        def fail_third_dataset(model, tokens, ids, *args, **kwargs):
            if ids == ["external_2"]:
                raise RuntimeError("simulated external inference failure")
            return original(model, tokens, ids, *args, **kwargs)

        with mock.patch.object(runtime, "encode_ids", side_effect=fail_third_dataset):
            with self.assertRaisesRegex(RuntimeError, "simulated external inference failure"):
                self.export()
        self.assertTrue((self.output / "failure.json").exists())
        self.assertFalse((self.output / "metadata.json").exists())
        self.assertEqual(len(list((self.output / "projected").glob("*/embeddings.npz"))), 2)

    def test_modified_artifact_and_nonunit_vectors_are_rejected(self):
        self.export()
        path = self.output / "projected" / next(iter(self.counts)) / "embeddings.npz"
        with np.load(path) as data:
            ids, vectors = data["ids"].copy(), data["embeddings"].copy()
        np.savez(path, ids=ids, embeddings=vectors * 2)
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            external_export.verify_export(self.output)
        meta = json.loads((self.output / "metadata.json").read_text())
        meta["artifact_sha256"][path.relative_to(self.output).as_posix()] = sha256(path)
        write_json(self.output / "metadata.json", meta)
        with self.assertRaisesRegex(ValueError, "not unit vectors"):
            external_export.verify_export(self.output)

    def test_head_reference_requires_matching_ids_labels_sources_and_artifact_hashes(self):
        self.export()
        head = self.root / "historical_head"
        rows, _ = external_inputs.load_inputs(self.inputs)
        for row in rows:
            samples = head / row["dataset"] / "head" / "raw" / "samples.tsv"
            samples.parent.mkdir(parents=True)
            write_tsv(samples, [{"sample_id": row["sample_id"], "gcf_raw": row["gcf_raw"],
                                 "source_sha256": row["gbk_sha256"]}])
            projected = head / "projected" / row["dataset"] / "embeddings.npz"
            projected.parent.mkdir(parents=True)
            np.savez(projected, ids=np.asarray([row["sample_id"]]))
        metadata = {"schema": "head_begh_clustering_v1", "status": "complete",
                    "artifact_sha256": {p.relative_to(head).as_posix(): sha256(p)
                                        for p in head.rglob("*") if p.is_file()}}
        write_json(head / "metadata.json", metadata)
        result = external_export.verify_export(self.output, head_reference=head)
        self.assertTrue(result["head_ids_and_labels_checked"])
        first = rows[0]
        path = head / first["dataset"] / "head" / "raw" / "samples.tsv"
        original = {"sample_id": first["sample_id"], "gcf_raw": first["gcf_raw"],
                    "source_sha256": first["gbk_sha256"]}
        for field, value in (("gcf_raw", "wrong_family"), ("source_sha256", "f" * 64)):
            with self.subTest(field=field):
                write_tsv(path, [{**original, field: value}])
                with self.assertRaisesRegex(ValueError, "Historical head reference artifact changed"):
                    external_export.verify_export(self.output, head_reference=head)
                metadata["artifact_sha256"][path.relative_to(head).as_posix()] = sha256(path)
                write_json(head / "metadata.json", metadata)
                with self.assertRaisesRegex(ValueError, "LoRA/head sample IDs, GCF labels or source DNA files differ"):
                    external_export.verify_export(self.output, head_reference=head)
                write_tsv(path, [original])
                metadata["artifact_sha256"][path.relative_to(head).as_posix()] = sha256(path)
                write_json(head / "metadata.json", metadata)


if __name__ == "__main__":
    unittest.main()

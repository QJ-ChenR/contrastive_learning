"""Paired GCF analysis keeps all conditions, samples and native noise labels."""

from contextlib import redirect_stdout
from hashlib import sha256 as text_sha256
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from dna_training.common import sha256
from dna_training.external_inputs import DATASET_COUNTS
from esm_training import clustering
from esm_training.config import TrainingConfig
from esm_training.features import FEATURE_POLICY_BASE, save_features
from esm_training.inputs import POLICY, _digest, _write_rows, load_inputs
from esm_training.runtime import train, export_head
from test_esm_inputs import make_bundle


BENCHMARK = Path(__file__).resolve().parents[2] / "BGC_retrieve"
HAS_STACK = all(importlib.util.find_spec(name) for name in ("torch", "scipy", "sklearn"))


@unittest.skipUnless(HAS_STACK and (BENCHMARK / "scripts/cluster_fusion.py").is_file(),
                     "requires the existing benchmark checkout and clustering stack")
class ESMClusteringTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="esm-clustering-test-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        # A small cohort for each of the real dataset names exercises the full
        # 32-condition pipeline; the real 421-row coverage is checked separately.
        counts = mock.patch.dict(DATASET_COUNTS, {name: 6 for name in DATASET_COUNTS}, clear=True)
        counts.start()
        self.addCleanup(counts.stop)
        bundle, cohort = make_bundle(self.base)
        rows = [dict(row) for row in bundle.rows]
        tokens = dict(bundle.tokens)
        alphabet = "ACDEFGHIKLMNPQRSTVWY"
        for dataset_index, dataset in enumerate(DATASET_COUNTS):
            for index in range(6):
                key = f"external_{dataset_index}_{index}"
                sequence = "MM" + alphabet[dataset_index] + alphabet[index]
                token = dict(tokens[cohort.ids[0]][0], sequence=sequence, length=len(sequence),
                             sequence_sha256=text_sha256(sequence.encode()).hexdigest())
                tokens[key] = [token]
                row = dict(rows[0], row=str(len(rows)), sample_id=key, split="external_evaluation",
                           dataset=dataset, gcf_raw=f"family_{index // 2}", record_id=key,
                           token_sequences_sha256=_digest([sequence]), token_multiset_sha256=_digest([sequence]))
                rows.append(row)
        # Build a synthetic package with no claim to real biological sequences.
        package = self.base / "extended_inputs"
        package.mkdir()
        _write_rows(package / "manifest.tsv", rows)
        (package / "tokens.jsonl").write_text("".join(json.dumps({"sample_id": row["sample_id"],
            "tokens": tokens[row["sample_id"]]}) + "\n" for row in rows))
        from esm_training.inputs import exact_input_overlap
        metadata = dict(bundle.metadata, sample_count=len(rows), exact_input_overlap=exact_input_overlap(rows))
        metadata["training_ready"] = metadata["exact_input_overlap"]["training_ready"]
        metadata["ids_by_split"] = {split: [r["sample_id"] for r in rows if r["split"] == split]
                                    for split in ("train", "validation", "test", "external_evaluation")}
        metadata["artifacts_sha256"] = {name: sha256(package / name) for name in ("manifest.tsv", "tokens.jsonl")}
        (package / "metadata.json").write_text(json.dumps(metadata))
        bundle = load_inputs(package)
        rng = np.random.default_rng(17)
        values = rng.normal(size=(len(rows), 8)).astype(np.float32)
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        self.cache = self.base / "cache"
        self.features = save_features(self.cache, bundle, {"bos": values, "mean": values.copy()},
            {"encoder": "ESM2", "checkpoint_sha256": "a" * 64, "layer": 33, "embedding_dim": 8},
            {**FEATURE_POLICY_BASE, "input_policy": POLICY})
        config = TrainingConfig(project_root=str(cohort.project_root), split_dir="data/processed/split",
            matrix_path="data/raw/benchmark/tanimoto_results/NPAtlas_bm_v1.tsv", feature_dir=str(self.cache),
            output_dir=str(self.base / "run"), projection_dim=4, max_epochs=1)
        self.export = self.base / "projected"
        with redirect_stdout(io.StringIO()):
            train(config)
            export_head(self.base / "run", self.cache, self.export)

    def test_all_matched_conditions_noise_members_and_independent_scores(self):
        output = self.base / "comparison"
        result = clustering.compare_begh(self.cache, self.export, BENCHMARK, output)
        self.assertEqual(result["conditions"], 32)
        self.assertEqual(result["sample_count"], 24)
        import csv
        from sklearn.metrics import adjusted_rand_score, v_measure_score
        with (output / "comparison.tsv").open() as stream:
            comparisons = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual(len(comparisons), 16)
        _, head_vectors = clustering.load_head_export(self.export, self.features)
        for path in output.glob("Dataset_*/*/*/samples.tsv"):
            with path.open() as stream:
                samples = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual([int(row["row"]) for row in samples], list(range(6)))
            positions = [self.features.ids.index(row["sample_id"]) for row in samples]
            self.assertEqual([int(row["source_feature_row"]) for row in samples], positions)
            self.assertEqual([int(row["cache_row"]) for row in samples], positions)
            mode = path.parent.parent.name
            original = (self.features.vectors if mode == "frozen" else head_vectors)[positions].astype(np.float64)
            original /= np.linalg.norm(original, axis=1, keepdims=True)
            if path.parent.name == "centered_only":
                original -= original.mean(axis=0)
                original /= np.linalg.norm(original, axis=1, keepdims=True)
            np.testing.assert_allclose(np.load(path.parent / "unit_vectors.npy"), original, atol=1e-12, rtol=0)
        for path in output.glob("Dataset_*/*/*/hdbscan/clusters.tsv"):
            with path.open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            metrics = json.loads((path.parent / "metrics.json").read_text())
            self.assertEqual(len(rows), 6)
            truth = [row["gcf_raw"] for row in rows]
            predicted = [int(row["evaluation_cluster_id"]) for row in rows]
            self.assertAlmostEqual(metrics["v_measure"], v_measure_score(truth, predicted))
            self.assertAlmostEqual(metrics["ari"], adjusted_rand_score(truth, predicted))
            noise = [row for row in rows if row["cluster_id"] == "-1"]
            self.assertEqual(len({row["evaluation_cluster_id"] for row in noise}), len(noise))
        for name, digest in result["artifacts_sha256"].items():
            self.assertEqual(sha256(output / name), digest)
        with self.assertRaises(FileExistsError):
            clustering.compare_begh(self.cache, self.export, BENCHMARK, output)

    def test_projection_tampering_and_wrong_pooling_fail_before_clustering(self):
        metadata_path = self.export / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["pooling"] = "bos"
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "does not match"):
            clustering.compare_begh(self.cache, self.export, BENCHMARK, self.base / "wrong_pool")
        metadata["pooling"] = "mean"
        metadata_path.write_text(json.dumps(metadata))
        with (self.export / "embeddings.npz").open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            clustering.compare_begh(self.cache, self.export, BENCHMARK, self.base / "tamper")


if __name__ == "__main__":
    unittest.main()

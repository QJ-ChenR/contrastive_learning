"""Frozen feature caches bind both pooling routes to a fixed protein cohort."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from dna_training.data import file_sha256
from esm_training.features import FEATURE_POLICY_BASE, load_features, save_features
from esm_training.inputs import POLICY
from test_esm_inputs import make_bundle


class ESMFeatureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="esm-feature-tests-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.inputs, self.cohort = make_bundle(self.base)
        self.output = self.base / "features"
        generator = np.random.default_rng(42)
        self.vectors = {}
        for route in ("bos", "mean"):
            values = generator.normal(size=(6, 8)).astype(np.float32)
            self.vectors[route] = values / np.linalg.norm(values, axis=1, keepdims=True)
        self.model = {"encoder": "ESM2", "checkpoint_sha256": "a" * 64, "layer": 33, "embedding_dim": 8}
        self.policy = {**FEATURE_POLICY_BASE, "input_policy": POLICY}

    def save(self):
        return save_features(self.output, self.inputs, self.vectors, self.model, self.policy,
                             extra_metadata={"test_provenance": "synthetic vectors"})

    def refresh(self, name):
        path = self.output / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["artifacts_sha256"][name] = file_sha256(self.output / name)
        path.write_text(json.dumps(metadata))

    def test_roundtrip_id_alignment_both_routes_and_portable_fingerprint(self):
        saved = self.save()
        self.assertEqual(saved.metadata["input_fingerprint"], self.cohort.fingerprint)
        for route in ("bos", "mean"):
            loaded = load_features(self.output, route, self.cohort)
            np.testing.assert_array_equal(loaded.vectors, self.vectors[route])
            np.testing.assert_array_equal(loaded.for_ids([loaded.ids[3], loaded.ids[0]]), self.vectors[route][[3, 0]])
        checked = load_features(self.output, "mean", self.inputs)
        moved = self.base / "server_features"
        shutil.move(self.output, moved)
        self.assertEqual(load_features(moved, "mean").fingerprint, checked.fingerprint)
        self.assertNotEqual(load_features(moved, "bos").fingerprint, checked.fingerprint)

    def test_overwrite_partial_output_and_extra_identity_override_rejected(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.save()
        self.output.rmdir()
        with self.assertRaisesRegex(ValueError, "overwrites required"):
            save_features(self.output, self.inputs, self.vectors, self.model, self.policy,
                          extra_metadata={"training_ready": True})
        self.assertFalse(self.output.exists())

    def test_wrong_pooling_policy_not_silently_accepted(self):
        self.policy = {**self.policy, "token_normalization": "L2"}
        with self.assertRaisesRegex(ValueError, "policy differs"):
            self.save()
        self.assertFalse(self.output.exists())

    def test_nan_zero_wrong_shape_and_dtype_rejected(self):
        original = self.vectors["mean"]
        for invalid in (np.zeros_like(original), np.full_like(original, np.nan),
                        original[:-1], original.astype(np.float64)):
            self.vectors["mean"] = invalid
            with self.assertRaises(ValueError):
                self.save()
            self.assertFalse(self.output.exists())

    def test_nonselected_route_hash_and_unit_norm_also_checked(self):
        self.save()
        values = self.vectors["bos"].copy()
        values[0] = 0
        np.save(self.output / "bos.npy", values)
        with self.assertRaisesRegex(ValueError, "artifact hash"):
            load_features(self.output, "mean")
        self.refresh("bos.npy")
        with self.assertRaisesRegex(ValueError, "unit L2"):
            load_features(self.output, "mean")

    def test_missing_route_and_cohort_mismatch_rejected(self):
        self.vectors.pop("bos")
        with self.assertRaisesRegex(ValueError, "Both BOS"):
            self.save()
        self.vectors["bos"] = self.vectors["mean"].copy()
        self.save()
        self.cohort.fingerprint = {**self.cohort.fingerprint, "matrix_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "different chemical cohort"):
            load_features(self.output, "mean", self.cohort)

    def test_input_package_changed_after_loading_is_rejected(self):
        path = self.inputs.root / "tokens.jsonl"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "artifact hash"):
            self.save()
        self.assertFalse(self.output.exists())

    def test_unknown_or_duplicate_feature_requests_rejected(self):
        bundle = self.save()
        with self.assertRaisesRegex(ValueError, "Unknown"):
            bundle.for_ids(["missing"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            bundle.for_ids([bundle.ids[0], bundle.ids[0]])


if __name__ == "__main__":
    unittest.main()

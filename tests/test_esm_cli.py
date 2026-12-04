"""Exercise the public entry point and configuration rather than private callers."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from esm_training.cli import main
from esm_training.features import FEATURE_POLICY_BASE, save_features
from esm_training.inputs import POLICY
from test_esm_inputs import make_bundle


ROOT = Path(__file__).resolve().parents[1]


class ESMCLITests(unittest.TestCase):
    def test_help_from_another_directory_has_no_backbone_dependency(self):
        result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/train_esm_head.py"), "--help"],
                                cwd="/tmp", capture_output=True, text=True, check=True)
        self.assertIn("export-features", result.stdout)
        self.assertIn("cluster-begh", result.stdout)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires Torch for CLI training")
    def test_public_training_resume_test_and_export_with_relocated_cache(self):
        with tempfile.TemporaryDirectory(prefix="esm-cli-") as temporary:
            base = Path(temporary)
            inputs, cohort = make_bundle(base)
            rng = np.random.default_rng(42)
            values = rng.normal(size=(6, 8)).astype(np.float32)
            values /= np.linalg.norm(values, axis=1, keepdims=True)
            cache = base / "cache"
            save_features(cache, inputs, {"bos": values, "mean": values.copy()},
                          {"encoder": "ESM2", "checkpoint_sha256": "a" * 64, "layer": 33, "embedding_dim": 8},
                          {**FEATURE_POLICY_BASE, "input_policy": POLICY})
            config = json.loads((ROOT / "configs/esm_head_margin_mse.json").read_text())
            config.update(project_root=str(cohort.project_root), split_dir="data/processed/split",
                          matrix_path="data/raw/benchmark/tanimoto_results/NPAtlas_bm_v1.tsv",
                          feature_dir=str(cache), output_dir=str(base / "run"),
                          projection_dim=4, max_epochs=2, patience=4)
            config_path = base / "config.json"
            config_path.write_text(json.dumps(config))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["check-inputs", "--inputs", str(inputs.root)]), 0)
                self.assertEqual(main(["check-features", "--features", str(cache)]), 0)
                self.assertEqual(main(["audit", "--config", str(config_path)]), 0)
                self.assertEqual(main(["train", "--config", str(config_path), "--stop-after-epochs", "1"]), 0)
                self.assertEqual(main(["train", "--output-dir", str(base / "run"), "--resume"]), 0)
                self.assertEqual(main(["evaluate", "--run-dir", str(base / "run"), "--split", "test"]), 0)
                relocated = base / "moved_cache"
                cache.rename(relocated)
                self.assertEqual(main(["export-head", "--run-dir", str(base / "run"),
                                       "--feature-dir", str(relocated), "--features", str(relocated),
                                       "--output", str(base / "projected")]), 0)
            self.assertTrue((base / "projected/metadata.json").is_file())
            summary = json.loads((base / "run/summary.json").read_text())
            self.assertEqual(summary["completed_epochs"], 2)


if __name__ == "__main__":
    unittest.main()

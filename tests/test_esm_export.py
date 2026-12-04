"""Frozen protein export semantics without downloading the 650M checkpoint."""

from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from dna_training.common import sha256
from esm_training import export


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ESM = importlib.util.find_spec("esm") is not None
if HAS_TORCH:
    import torch

    class Alphabet:
        padding_idx = 0

        def get_batch_converter(self):
            def convert(batch):
                strings = [sequence for _, sequence in batch]
                values = torch.zeros(len(batch), max(map(len, strings)) + 2, dtype=torch.long)
                for row, sequence in enumerate(strings):
                    values[row, 0] = 100
                    values[row, 1:len(sequence) + 1] = torch.tensor(
                        ["ACDEFGHIKLMNPQRSTVWYBXZUO".index(aa) + 1 for aa in sequence]
                    )
                    values[row, len(sequence) + 1] = 200
                return [label for label, _ in batch], strings, values
            return convert


    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.calls = 0
            self.execution = []

        def forward(self, tokens, repr_layers, return_contacts):
            self.calls += 1
            self.execution.append((self.training, torch.is_grad_enabled()))
            vectors = torch.full((*tokens.shape, 3), 9999.0, device=tokens.device)
            for row, values in enumerate(tokens):
                residues = values[(values > 0) & (values < 100)].float()
                vectors[row, 0] = torch.stack((residues.sum(), residues.new_tensor(len(residues)),
                                              residues.new_tensor(5)))
                vectors[row, 1:len(residues) + 1] = torch.stack(
                    (residues, residues.square(), torch.ones_like(residues)), dim=-1
                )
            return {"representations": {repr_layers[0]: vectors * self.scale}}


    class ToyWrapper:
        def __init__(self, *, max_residues=3, batch_size=2, model=None, alphabet=None):
            self.model = model if model is not None else ToyModel()
            self.alphabet = alphabet if alphabet is not None else Alphabet()
            self.batch_converter = self.alphabet.get_batch_converter()
            self.device = torch.device("cpu")
            self.max_residues = max_residues
            self.batch_size = batch_size
            self.layer = 33
            self.embedding_dim = 3
            self.pooling = "bos"
            self.checkpoint_path = "synthetic-checkpoint"
            self.checkpoint_sha256 = "a" * 64

        def _windows(self, sequence):
            if not sequence or set(sequence) - set("ACDEFGHIKLMNPQRSTVWYBXZUO"):
                raise ValueError("Invalid protein")
            return [(start, min(start + self.max_residues, len(sequence)))
                    for start in range(0, len(sequence), self.max_residues)]

        def encode(self, tokens):
            # Independent per-window reference; no batching or dual-pool helper.
            output = []
            self.model.eval()
            with torch.no_grad():
                for token in tokens:
                    sequence = token["sequence"]
                    weighted = []
                    for start, end in self._windows(sequence):
                        window = sequence[start:end]
                        _, _, ids = self.batch_converter([("reference", window)])
                        states = self.model(ids, repr_layers=[self.layer], return_contacts=False)[
                            "representations"][self.layer][0]
                        vector = states[0] if self.pooling == "bos" else states[1:len(window) + 1].mean(0)
                        weighted.append(vector * (len(window) / len(sequence)))
                    output.append(torch.stack(weighted).sum(0))
            return torch.stack(output)


@unittest.skipUnless(HAS_TORCH, "requires CPU torch")
class DualPoolingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_one_forward_per_batch_for_both_pools_with_complete_weighted_windows(self):
        wrapper = ToyWrapper()
        result = export.encode_dual(wrapper, [{"sequence": "ACDEFGH"}, {"sequence": "I"}])
        self.assertEqual(wrapper.model.calls, 2)  # 4 windows / 2, not 4 forwards.
        torch.testing.assert_close(result["mean"], torch.tensor([[4., 20., 1.], [8., 64., 1.]]))
        torch.testing.assert_close(result["bos"], torch.tensor([[10., 19 / 7, 5.], [8., 1., 5.]]))
        self.assertTrue(all(not training and not grad for training, grad in wrapper.model.execution))
        self.assertFalse(wrapper.model.scale.requires_grad)
        self.assertTrue(all(not vector.requires_grad for vector in result.values()))

    def test_bgc_mean_weights_original_tokens_equally(self):
        wrapper = ToyWrapper()
        result = export.encode_dual(wrapper, [{"sequence": "ACDEFGH"}, {"sequence": "I"}])
        expected = np.array([6., 42., 1.], dtype=np.float32)
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(export.pool_bgc(result["mean"]), expected, rtol=0, atol=1e-7)

    def test_padding_bos_eos_are_excluded_from_residue_mean(self):
        result = export.encode_dual(ToyWrapper(max_residues=1021),
                                    [{"sequence": "ACDE"}, {"sequence": "A"}])
        torch.testing.assert_close(result["mean"], torch.tensor([[2.5, 7.5, 1.], [1., 1., 1.]]))

    def test_invalid_inputs_and_zero_bgc_vector_fail(self):
        for tokens in ([], [{"sequence": ""}], [{"sequence": "AA*"}]):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                export.encode_dual(ToyWrapper(), tokens)
        with self.assertRaises(FloatingPointError):
            export.pool_bgc(torch.tensor([[1., 1.], [-1., -1.]]))

    def test_bad_tokenization_and_nonfinite_model_fail(self):
        wrapper = ToyWrapper()
        convert = wrapper.batch_converter
        def truncated(batch):
            labels, strings, values = convert(batch)
            return labels, strings, values[:, :-1]
        wrapper.batch_converter = truncated
        with self.assertRaisesRegex(ValueError, "lengths"):
            export.encode_dual(wrapper, [{"sequence": "AC"}])
        wrapper = ToyWrapper()
        with torch.no_grad():
            wrapper.model.scale.fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            export.encode_dual(wrapper, [{"sequence": "AC"}])

    @unittest.skipUnless(HAS_ESM, "requires fair-esm for tiny real-model parity")
    def test_real_tiny_esm2_matches_independent_single_window_reference(self):
        import esm

        torch.manual_seed(17)
        alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
        model = esm.model.esm2.ESM2(num_layers=2, embed_dim=16, attention_heads=2,
                                    alphabet=alphabet, token_dropout=True)
        wrapper = ToyWrapper(max_residues=4, model=model, alphabet=alphabet)
        wrapper.layer, wrapper.embedding_dim = 2, 16
        tokens = [{"sequence": "ACDEFGHIK"}, {"sequence": "ML"}]
        result = export.encode_dual(wrapper, tokens)
        for pooling in ("bos", "mean"):
            wrapper.pooling = pooling
            torch.testing.assert_close(result[pooling], wrapper.encode(tokens), rtol=1e-5, atol=1e-6)
            self.assertAlmostEqual(float(np.linalg.norm(export.pool_bgc(result[pooling]))), 1.0, places=6)


@unittest.skipUnless(HAS_TORCH, "requires CPU torch")
class ExportBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="esm-export-test-")
        self.root = Path(self.temp.name)
        self.input_dir = self.root / "inputs"
        self.input_dir.mkdir()
        (self.input_dir / "metadata.json").write_text("{}\n")
        self.sources = {name: "c" * 64 for name in export.SOURCE_FILES}
        self.bundle = SimpleNamespace(
            root=self.input_dir,
            rows=[{"sample_id": "train1", "split": "train"},
                  {"sample_id": "train2", "split": "train"},
                  {"sample_id": "test1", "split": "test"}],
            tokens={"train1": [{"sequence": "AC"}],
                    "train2": [{"sequence": "ACDEFGH"}, {"sequence": "I"}],
                    "test1": [{"sequence": "WWWWWWWWWWWWWWWWWWWWWW"}]},
            metadata={"encoder_source_sha256": self.sources, "policy": {}},
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_export_preserves_all_rows_and_saves_both_arrays(self):
        captured = {}
        def save(output, bundle, vectors, model, policy, extra_metadata=None):
            captured.update(output=output, bundle=bundle, vectors=vectors, model=model,
                            policy=policy, extra_metadata=extra_metadata)
            return SimpleNamespace(metadata={"status": "complete"})
        with mock.patch("esm_training.inputs.load_inputs", return_value=self.bundle), \
             mock.patch("esm_training.features.save_features", side_effect=save), \
             mock.patch.object(export, "_load_encoder", return_value=ToyWrapper()), \
             mock.patch.object(export, "_source_hashes", return_value=self.sources), \
             redirect_stdout(io.StringIO()):
            result = export.export_features(self.input_dir, self.root / "encoder", "checkpoint",
                                            self.root / "features", device="cpu")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(set(captured["vectors"]), {"bos", "mean"})
        for array in captured["vectors"].values():
            self.assertEqual(array.shape, (3, 3))
            self.assertEqual(array.dtype, np.float32)
            np.testing.assert_allclose(np.linalg.norm(array, axis=1), 1, atol=1e-6)
        self.assertEqual([row["sample_id"] for row in captured["extra_metadata"]["export"]["sample_statistics"]],
                         ["train1", "train2", "test1"])

    def test_probe_avoids_test_selection_and_roundtrips_vectors(self):
        with mock.patch("esm_training.inputs.load_inputs", return_value=self.bundle), \
             mock.patch.object(export, "_load_encoder", return_value=ToyWrapper()), \
             mock.patch.object(export, "_source_hashes", return_value=self.sources):
            result = export.probe_features(self.input_dir, self.root / "encoder", "checkpoint",
                                           self.root / "probe", device="cpu")
        self.assertEqual(result["status"], "passed")
        self.assertEqual({row["sample_id"] for row in result["samples"]}, {"train1", "train2"})
        self.assertEqual(result["cache_roundtrip_max_abs_error"], 0)
        self.assertEqual(result, json.loads((self.root / "probe/metadata.json").read_text()))

    def test_output_collision_and_source_identity_fail_before_loading_model(self):
        with self.assertRaises(FileExistsError):
            export.export_features(self.input_dir, "unused", "unused", self.input_dir)
        with self.assertRaisesRegex(ValueError, "immutable input"):
            export.export_features(self.input_dir, "unused", "unused", self.input_dir / "features")
        with mock.patch.object(export, "_source_hashes", return_value={}):
            with self.assertRaisesRegex(ValueError, "source differs"):
                export._load_encoder(self.bundle, self.root, "unused", device="cpu", batch_size=2,
                                     trusted=False, expected_checkpoint_sha256="a" * 64)

    def test_checkpoint_hash_is_checked_before_deserialization(self):
        checkpoint = self.root / "model.pt"
        checkpoint.write_bytes(b"not a model")
        with mock.patch.object(export, "_source_hashes", return_value=self.sources):
            with self.assertRaisesRegex(ValueError, "checkpoint SHA256"):
                export._load_encoder(self.bundle, self.root, checkpoint, device="cpu", batch_size=2,
                                     trusted=True, expected_checkpoint_sha256="a" * 64)

    def test_loader_enforces_fixed_model_shape_and_frozen_float32(self):
        checkpoint = self.root / "model.pt"
        checkpoint.write_bytes(b"mock checkpoint identity")
        digest = sha256(checkpoint)
        wrapper = ToyWrapper()
        wrapper.embedding_dim = 1280
        wrapper.checkpoint_sha256 = digest
        wrapper.model.double().train()
        loader = mock.Mock(return_value=wrapper)
        module = SimpleNamespace(FrozenESM2=SimpleNamespace(from_checkpoint=loader))
        spec = SimpleNamespace(loader=SimpleNamespace(exec_module=mock.Mock()))
        with mock.patch.object(export, "_source_hashes", return_value=self.sources), \
             mock.patch.object(export.importlib.util, "spec_from_file_location", return_value=spec), \
             mock.patch.object(export.importlib.util, "module_from_spec", return_value=module):
            loaded = export._load_encoder(self.bundle, self.root, checkpoint, device="cpu", batch_size=2,
                                         trusted=False, expected_checkpoint_sha256=digest)
            self.assertFalse(loaded.model.training)
            self.assertFalse(loaded.model.scale.requires_grad)
            self.assertEqual(loaded.model.scale.dtype, torch.float32)
            self.assertEqual(loader.call_args.kwargs["max_residues"], 1021)
            self.assertFalse(loader.call_args.kwargs["trusted"])
            wrapper.layer = 2
            with self.assertRaisesRegex(ValueError, "t33"):
                export._load_encoder(self.bundle, self.root, checkpoint, device="cpu", batch_size=2,
                                     trusted=False, expected_checkpoint_sha256=digest)

    def test_source_change_after_inference_prevents_cache_publication(self):
        with mock.patch("esm_training.inputs.load_inputs", return_value=self.bundle), \
             mock.patch("esm_training.features.save_features") as save, \
             mock.patch.object(export, "_load_encoder", return_value=ToyWrapper()), \
             mock.patch.object(export, "_source_hashes", return_value={}), \
             redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "source changed"):
                export.export_features(self.input_dir, self.root, "checkpoint", self.root / "features",
                                       device="cpu")
        save.assert_not_called()


if __name__ == "__main__":
    unittest.main()

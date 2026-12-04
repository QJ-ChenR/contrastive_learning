"""CPU input/provenance/failure tests, without claiming server model inference."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from Bio.Seq import Seq

from dna_training import manual_audit_export as export
from dna_training.common import sha256, write_json, write_tsv
from dna_training.config import TrainingConfig
from dna_training.metrics import retrieval_metrics


class ManualQueryExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="manual-query-export-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.inputs, self.output = self.root / "inputs", self.root / "output"
        (self.inputs / "query_dna").mkdir(parents=True)
        test_ids = [f"test_{index:03d}" for index in range(25)]
        self.ids = np.random.default_rng(42).choice(sorted(test_ids), 20, replace=False).tolist()
        self.sequences = {key: "ACGT" + "A" * (index + 1) for index, key in enumerate(self.ids)}
        rows = []
        for key in self.ids:
            sequence = self.sequences[key]
            canonical = min(sequence, str(Seq(sequence).reverse_complement()))
            rows.append({"sample_id": key, "dna_length_bp": len(sequence),
                         "dna_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                         "dna_rc_canonical_sha256": hashlib.sha256(canonical.encode()).hexdigest()})
            (self.inputs / "query_dna" / f"{key}.txt").write_text(sequence + "\n")
        self.rows = rows
        write_tsv(self.inputs / "queries.tsv", rows)
        write_json(self.inputs / "catalog.json", {"fixture": True})
        self.gallery_ids = ["train_a", "train_b", "validation_a"] + [
            f"external_{index:04d}" for index in range(1440)
        ]
        self.gallery = np.zeros((1443, 256), dtype=np.float32)
        self.gallery[:, 0] = 1
        for mode in ("head", "lora"):
            np.savez(self.inputs / f"gallery_{mode}.npz", ids=np.asarray(self.gallery_ids),
                     embeddings=self.gallery)
        self.cohort = SimpleNamespace(
            fingerprint={"fixture": "cohort"},
            ids_by_split={"train": self.gallery_ids[:2], "validation": self.gallery_ids[2:3], "test": test_ids},
            records={row["sample_id"]: {**row, "split_status": "test"} for row in rows},
            sequence=lambda key: self.sequences[key],
        )
        self.runs, checkpoints = {}, {}
        for mode in ("head", "lora"):
            run = self.root / mode
            (run / "validation").mkdir(parents=True)
            (run / "best.pt").write_bytes(f"fixture-{mode}-best".encode())
            config = TrainingConfig(project_root=str(self.root), device="cpu", dtype="float32",
                                    attention_backend="eager", mode=mode, checkpoint="original-backbone")
            write_json(run / "config.json", config.to_dict())
            np.savez(run / "validation/embeddings.npz",
                     gallery_ids=np.asarray(self.gallery_ids[:2]), gallery_embeddings=self.gallery[:2],
                     query_ids=np.asarray(self.gallery_ids[2:3]), query_embeddings=self.gallery[2:3])
            self.runs[mode] = run
            checkpoints[mode] = {"sha256": sha256(run / "best.pt"), "epoch": 18}
        self.protocol = {"schema": "manual_retrieval_inputs_v1", "status": "complete",
                         "query_count": 20, "gallery_count": 1443, "query_split": "test", "seed": 42,
                         "query_ids": self.ids, "cohort_fingerprint": self.cohort.fingerprint,
                         "source_checkpoints": checkpoints}
        self.refresh()

    def refresh(self):
        self.protocol["artifact_sha256"] = {
            path.relative_to(self.inputs).as_posix(): sha256(path)
            for path in self.inputs.rglob("*") if path.is_file() and path.name != "protocol.json"
        }
        write_json(self.inputs / "protocol.json", self.protocol)

    def selected(self, run):
        return ({"epoch": 18, "optimizer_step": 2052,
                 "signature": {"input": self.cohort.fingerprint, "code": {}}},
                {"best_validation": {}}, {"selection": "fixture validation selection"},
                {"best.pt": sha256(run / "best.pt")})

    def encoded(self, mode, config, state, reference, cohort, run, rows, sequences, output):
        self.assertEqual([row["sample_id"] for row in rows], self.ids)
        self.assertEqual(sequences, self.sequences)
        values = np.zeros((20, 256), dtype=np.float32)
        values[:, 0 if mode == "head" else 1] = 1
        np.savez(output / f"{mode}.npz", ids=np.asarray(self.ids), embeddings=values)
        return {"model_state_sha256": "a" * 64, "preflight": {"status": "passed", "max_abs_error": 0}}

    def run_export(self, encode=None):
        with ExitStack() as stack:
            stack.enter_context(mock.patch("dna_training.data.load_cohort", return_value=self.cohort))
            stack.enter_context(mock.patch.object(export, "_selected_head", side_effect=self.selected))
            stack.enter_context(mock.patch.object(export, "_selected_run", side_effect=self.selected))
            stack.enter_context(mock.patch.object(export, "_head_reference", return_value=({}, {"status": "passed"})))
            stack.enter_context(mock.patch.object(export, "_checked_snapshot", return_value={}))
            encoder = stack.enter_context(mock.patch.object(export, "_encode_queries", side_effect=encode or self.encoded))
            result = export.export_queries(self.inputs, self.output, self.runs["head"], self.runs["lora"], self.root)
            self.assertEqual([call.args[0] for call in encoder.call_args_list], ["head", "lora"])
            return result

    def test_hash_inventory_is_checked_before_cohort_or_model_loading(self):
        (self.inputs / "query_dna" / f"{self.ids[0]}.txt").write_text("ACGT\n")
        with mock.patch("dna_training.data.load_cohort") as loader, mock.patch.object(export, "_selected_head") as selector:
            with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                export.export_queries(self.inputs, self.output, self.runs["head"], self.runs["lora"], self.root)
            loader.assert_not_called()
            selector.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_unlisted_input_file_is_rejected(self):
        (self.inputs / "unlisted.txt").write_text("untracked bytes")
        with self.assertRaisesRegex(ValueError, "artifact inventory"):
            export._verified_inputs(self.inputs)

    def test_dna_canonical_hash_is_checked_even_after_inventory_refresh(self):
        self.rows[0]["dna_rc_canonical_sha256"] = "0" * 64
        write_tsv(self.inputs / "queries.tsv", self.rows)
        self.refresh()
        with self.assertRaisesRegex(ValueError, "sequence metadata differs"):
            export._verified_inputs(self.inputs)

    def test_wrong_test_membership_and_sampling_are_rejected(self):
        self.cohort.ids_by_split["test"].remove(self.ids[0])
        with self.assertRaisesRegex(ValueError, "original internal test"):
            self.run_export()
        self.cohort.ids_by_split["test"].append(self.ids[0])
        self.protocol["query_ids"] = list(reversed(self.ids))
        write_tsv(self.inputs / "queries.tsv", reversed(self.rows))
        self.refresh()
        with self.assertRaisesRegex(ValueError, "sampling protocol"):
            self.run_export()

    def test_portable_dna_must_equal_original_genbank_sequence(self):
        self.cohort.sequence = lambda key: "AAAA"
        with self.assertRaisesRegex(ValueError, "original test BGC"):
            self.run_export()

    def test_checkpoint_and_internal_gallery_are_bound_to_selection(self):
        (self.runs["head"] / "best.pt").write_bytes(b"another checkpoint")
        with self.assertRaisesRegex(ValueError, "differs from the prepared gallery checkpoint"):
            self.run_export()
        (self.runs["head"] / "best.pt").write_bytes(b"fixture-head-best")
        values = self.gallery.copy()
        values[0] = 0
        values[0, 1] = 1
        np.savez(self.inputs / "gallery_head.npz", ids=np.asarray(self.gallery_ids), embeddings=values)
        self.refresh()
        with self.assertRaisesRegex(ValueError, "selected train/validation vectors"):
            self.run_export()

    def test_existing_destination_is_untouched(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("existing output")
        with mock.patch.object(export, "_verified_inputs") as reader:
            with self.assertRaises(FileExistsError):
                self.run_export()
            reader.assert_not_called()
        self.assertEqual(sentinel.read_text(), "existing output")
        self.assertEqual(list(self.output.iterdir()), [sentinel])

    def test_complete_metadata_and_only_two_query_vector_artifacts(self):
        before = {path: sha256(path) for run in self.runs.values() for path in run.rglob("*") if path.is_file()}
        result = self.run_export()
        self.assertEqual(result["schema"], "manual_retrieval_queries_v1")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["query_ids"], self.ids)
        self.assertEqual(result["query_split"], "test")
        self.assertIs(result["test_metrics_computed"], False)
        self.assertIs(result["gallery_reencoded"], False)
        self.assertEqual(result["inputs_protocol_sha256"], sha256(self.inputs / "protocol.json"))
        self.assertEqual(set(result["artifact_sha256"]), {"head.npz", "lora.npz"})
        self.assertEqual({path.name for path in self.output.iterdir()}, {"head.npz", "lora.npz", "metadata.json"})
        self.assertEqual(before, {path: sha256(path) for path in before})
        for mode in ("head", "lora"):
            self.assertEqual(result["models"][mode]["epoch"], 18)
            self.assertEqual(result["models"][mode]["checkpoint_sha256"], self.protocol["source_checkpoints"][mode]["sha256"])

    def test_second_model_failure_never_marks_partial_output_complete(self):
        def partial(*args):
            if args[0] == "lora":
                raise RuntimeError("simulated LoRA preflight failure")
            return self.encoded(*args)

        with self.assertRaisesRegex(RuntimeError, "simulated LoRA"):
            self.run_export(partial)
        self.assertTrue((self.output / "head.npz").exists())
        self.assertFalse((self.output / "metadata.json").exists())
        self.assertEqual(json.loads((self.output / "failure.json").read_text())["status"], "failed")

    def test_concurrent_source_change_does_not_get_complete_marker(self):
        def mutate(*args):
            result = self.encoded(*args)
            if args[0] == "lora":
                (self.runs["head"] / "best.pt").write_bytes(b"changed during export")
            return result

        with self.assertRaisesRegex(ValueError, "run changed during inference"):
            self.run_export(mutate)
        self.assertFalse((self.output / "metadata.json").exists())
        self.assertTrue((self.output / "failure.json").exists())


class LegacyHeadReferenceTests(unittest.TestCase):
    def test_cache_identity_projection_and_selected_metric_are_required_without_snapshot(self):
        with tempfile.TemporaryDirectory(prefix="legacy-head-reference-") as temporary:
            run = Path(temporary)
            (run / "validation").mkdir()
            base = np.eye(3, dtype=np.float32)
            projected = np.zeros((3, 256), dtype=np.float32)
            projected[:, :3] = base
            gallery_ids, query_ids = ["train_a", "train_b"], ["validation_a"]
            np.savez(run / "base_features.npz", ids=np.asarray(gallery_ids + query_ids), embeddings=base)
            np.savez(run / "validation/embeddings.npz", gallery_ids=np.asarray(gallery_ids),
                     query_ids=np.asarray(query_ids), gallery_embeddings=projected[:2], query_embeddings=projected[2:])
            scores = np.asarray([[0.9, 0.1]])
            cohort = SimpleNamespace(ids_by_split={"train": gallery_ids, "validation": query_ids}, scores=lambda q, g: scores)
            signature = {"settings": {"eval_k": 2}}
            cache = {"kind": "normalized_frozen_base", "sha256": sha256(run / "base_features.npz"),
                     "signature": hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()}
            write_json(run / "base_features.json", cache)
            weight = mock.Mock()
            state = {"signature": signature, "model": {"identity": {"hidden_size": 3}, "head": {"weight": weight}},
                     "best_score": retrieval_metrics(query_ids, gallery_ids, projected[2:], projected[:2], scores, k=2)["aggregate"]["ndcg_at_k"]}
            # The existing row-wise Torch projector is tested separately; this
            # test exercises the legacy cache/validation binding without Torch.
            with mock.patch("scripts.evaluate_head_begh.project_cpu", return_value=projected.copy()):
                reference, check = export._head_reference(state, cohort, run)
                self.assertEqual(list(reference), query_ids)
                self.assertEqual(check["max_abs_error"], 0)
                state["best_score"] -= 0.2
                with self.assertRaisesRegex(ValueError, "selected score"):
                    export._head_reference(state, cohort, run)
                cache["signature"] = "0" * 64
                write_json(run / "base_features.json", cache)
                with self.assertRaisesRegex(ValueError, "cache identity/hash"):
                    export._head_reference(state, cohort, run)


if __name__ == "__main__":
    unittest.main()

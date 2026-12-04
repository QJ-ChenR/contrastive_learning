"""Hand-calculated checks for the test-query manual review protocol."""

import csv
from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from scripts.manual_retrieval_audit import (
    artifact_hashes, build, rank_neighbors, sample_queries, verify_inputs,
)
from scripts.manual_audit_sources import write_review_packet


def catalog_for(ids):
    return {key: {"dna_rc_canonical_sha256": "dna:" + key,
                  "homology_group_id": "group:" + key} for key in ids}


class ManualRetrievalSamplingTests(unittest.TestCase):
    def test_fixed_sample_is_without_replacement_and_input_order_independent(self):
        eligible = [f"BGC{i:07d}" for i in range(113)]
        sampled = sample_queries(eligible, count=20, seed=42)
        self.assertEqual(len(sampled), 20)
        self.assertEqual(len(set(sampled)), 20)
        self.assertLessEqual(set(sampled), set(eligible))
        self.assertEqual(sampled, sample_queries(eligible[::-1], count=20, seed=42))
        self.assertEqual(sampled, sample_queries(eligible, count=20, seed=42))
        self.assertNotEqual(sampled, sample_queries(eligible, count=20, seed=43))

    def test_sample_larger_than_test_pool_fails(self):
        with self.assertRaises(ValueError):
            sample_queries(["q1", "q2"], count=3, seed=42)


class ManualRetrievalRankingTests(unittest.TestCase):
    def test_self_and_canonical_dna_aliases_are_excluded(self):
        gallery = ["q", "reverse_complement_alias", "a", "b", "c"]
        catalog = catalog_for(gallery)
        catalog["reverse_complement_alias"]["dna_rc_canonical_sha256"] = "dna:q"
        matches, exclusions = rank_neighbors(
            ["q"], np.array([[1., 0.]]), gallery,
            np.array([[1., 0.], [1., 0.], [.8, .6], [0., 1.], [-1., 0.]]),
            catalog, "head", k=3,
        )
        self.assertEqual([row["match_id"] for row in matches], ["a", "b", "c"])
        self.assertEqual({row["match_id"] for row in exclusions},
                         {"q", "reverse_complement_alias"})
        self.assertTrue(all(row["query_id"] == "q" and row["reason"]
                            for row in exclusions))
        np.testing.assert_allclose([row["cosine_similarity"] for row in matches],
                                   [.8, 0., -1.], atol=1e-14)

    def test_candidate_duplicates_are_retained_and_flagged(self):
        gallery = ["b_copy", "a_original", "c"]
        catalog = catalog_for(["q", *gallery])
        catalog["b_copy"]["dna_rc_canonical_sha256"] = "dna:a_original"
        matches, exclusions = rank_neighbors(
            ["q"], np.array([[1., 0.]]), gallery,
            np.array([[1., 0.], [1., 0.], [0., 1.]]), catalog, "lora", k=3,
        )
        self.assertEqual([row["match_id"] for row in matches], gallery[1::-1] + ["c"])
        self.assertEqual([row["candidate_duplicate_group_size"] for row in matches], [2, 2, 1])
        self.assertEqual(exclusions, [])

    def test_equal_cosines_use_id_tie_break_independent_of_gallery_order(self):
        gallery = ["z", "a", "m"]
        vectors = np.array([[1., 1.], [1., 1.], [1., 1.]])
        catalog = catalog_for(["q", *gallery])
        first, _ = rank_neighbors(["q"], np.array([[1., 0.]]), gallery, vectors,
                                  catalog, "head", k=3)
        order = [2, 0, 1]
        second, _ = rank_neighbors(["q"], np.array([[1., 0.]]),
                                   [gallery[i] for i in order], vectors[order],
                                   catalog, "head", k=3)
        self.assertEqual(first, second)
        self.assertEqual([row["match_id"] for row in first], ["a", "m", "z"])

    def test_cosine_normalization_negative_order_and_query_order(self):
        gallery = ["most_negative", "least_negative", "middle"]
        catalog = catalog_for(["q2", "q1", *gallery])
        matches, _ = rank_neighbors(
            ["q2", "q1"], np.array([[2., 0.], [0., 3.]]), gallery,
            np.array([[-50., 0.], [-3., 4.], [-8., 6.]]), catalog, "head", k=3,
        )
        self.assertEqual([row["match_id"] for row in matches[:3]],
                         ["least_negative", "middle", "most_negative"])
        np.testing.assert_allclose([row["cosine_similarity"] for row in matches[:3]],
                                   [-.6, -.8, -1.], atol=1e-14)
        self.assertEqual([row["query_rank"] for row in matches], [1, 1, 1, 2, 2, 2])
        self.assertEqual([row["rank"] for row in matches], [1, 2, 3, 1, 2, 3])
        self.assertEqual([row["query_id"] for row in matches], ["q2"] * 3 + ["q1"] * 3)

    def test_models_use_their_own_vectors(self):
        gallery = ["a", "b", "c"]
        catalog = catalog_for(["q", *gallery])
        vectors = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        head, _ = rank_neighbors(["q"], np.array([[1., 0.]]), gallery, vectors,
                                 catalog, "head", k=3)
        lora, _ = rank_neighbors(["q"], np.array([[0., 1.]]), gallery, vectors,
                                 catalog, "lora", k=3)
        self.assertEqual(head[0]["match_id"], "a")
        self.assertEqual(lora[0]["match_id"], "b")
        self.assertEqual({row["model"] for row in head}, {"head"})
        self.assertEqual({row["model"] for row in lora}, {"lora"})

    def test_ranking_does_not_mutate_saved_vectors(self):
        gallery = ["a", "b", "c"]
        catalog = catalog_for(["q", *gallery])
        queries = np.array([[3., 4.]])
        vectors = np.array([[3., 4.], [0., 2.], [-3., 0.]])
        original_queries, original_vectors = queries.copy(), vectors.copy()
        rank_neighbors(["q"], queries, gallery, vectors, catalog, "head", k=3)
        np.testing.assert_array_equal(queries, original_queries)
        np.testing.assert_array_equal(vectors, original_vectors)

    def test_unknown_homology_is_not_treated_as_known_different(self):
        catalog = catalog_for(["q", "same", "different", "unknown"])
        catalog["same"]["homology_group_id"] = catalog["q"]["homology_group_id"]
        catalog["unknown"]["homology_group_id"] = ""
        matches, _ = rank_neighbors(
            ["q"], np.array([[1., 0.]]), ["same", "different", "unknown"],
            np.array([[1., 0.], [.8, .6], [0., 1.]]), catalog, "head", k=3,
        )
        values = {row["match_id"]: row["same_homology_group"] for row in matches}
        self.assertTrue(values["same"])
        self.assertFalse(values["different"])
        self.assertIn(values["unknown"], ("", None))


class ManualReviewPacketTests(unittest.TestCase):
    def test_packet_preserves_source_bytes_links_and_blank_verdicts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            catalog = {}
            for key in ["query", "a", "b", "c"]:
                path = sources / f"{key}.gbk"
                raw = f"LOCUS       {key}\n//\n".encode("ascii")
                path.write_bytes(raw)
                catalog[key] = {
                    "sample_id": key, "source_collection": "fixture source",
                    "split": "test" if key == "query" else "train", "dataset": "fixture",
                    "original_bgc_id": "original_" + key, "record_id": "record_" + key,
                    "organism": "fixture species", "dna_length_bp": 100, "cds_count": 1,
                    "dna_sha256": "dna:" + key, "dna_rc_canonical_sha256": "dna:" + key,
                    "gbk_path": str(path), "raw_gbk_path": str(path),
                    "gbk_sha256": sha256(raw).hexdigest(), "gcf_raw": "", "annotation_status": "",
                    "homology_group_id": "group:" + key,
                    "predicted_bgc_types_json": "[]", "products_json": "[]",
                    "product_linkage_basis": "", "product_source_path": "",
                }
            matches = [
                {"query_rank": 1, "query_id": "query", "model": model, "rank": rank,
                 "match_id": key, "cosine_similarity": 1. - rank / 10,
                 "same_homology_group": False, "candidate_duplicate_group_size": 1}
                for model in ("head", "lora") for rank, key in enumerate(["a", "b", "c"], 1)
            ]
            output = root / "report"
            write_review_packet(output, ["query"], matches, catalog, {"seed": 42, "gallery_count": 3})
            for key in catalog:
                self.assertEqual((output / "gbk" / f"{key}.gbk").read_bytes(),
                                 Path(catalog[key]["gbk_path"]).read_bytes())
            with (output / "review.tsv").open(newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(row["query_original_bgc_id"] == "original_query" for row in rows))
            self.assertTrue(all(row["match_source_collection"] == "fixture source" for row in rows))
            manual_fields = [name for name in rows[0] if name.startswith("manual_")]
            self.assertTrue(manual_fields)
            self.assertTrue(all(row[name] == "" for row in rows for name in manual_fields))
            for path in [output / "README.md", *sorted((output / "cases").glob("*.md"))]:
                for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                    self.assertTrue((path.parent / link).exists(), (path, link))
            original_review = (output / "review.tsv").read_bytes()
            with self.assertRaises((ValueError, FileExistsError)):
                write_review_packet(output, ["query"], matches, catalog, {"seed": 42})
            self.assertEqual((output / "review.tsv").read_bytes(), original_review)


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def input_fixture(root, complete_catalog=False):
    """Minimal portable packet, with a real 20/1443 shape but no source paths."""
    from Bio.Seq import Seq

    root.mkdir()
    (root / "query_dna").mkdir()
    (root / "query_gbk").mkdir()
    query_ids = [f"q{i:02d}" for i in range(20)]
    gallery_ids = [f"g{i:04d}" for i in range(1443)]
    catalog, queries, gallery = {}, [], []
    for key in query_ids:
        dna = "ACGTTGCA"
        gbk = f"LOCUS       {key}\n//\n".encode("ascii")
        (root / "query_dna" / f"{key}.txt").write_text(dna)
        (root / "query_gbk" / f"{key}.gbk").write_bytes(gbk)
        row = {"sample_id": key, "split": "test", "dna_length_bp": len(dna),
               "dna_sha256": sha256(dna.encode()).hexdigest(),
               "dna_rc_canonical_sha256": sha256(min(dna, str(Seq(dna).reverse_complement())).encode()).hexdigest(),
               "gbk_sha256": sha256(gbk).hexdigest()}
        catalog[key] = row
        queries.append(row)
    for key in gallery_ids:
        row = {"sample_id": key, "split": "train", "dna_length_bp": 1,
               "dna_sha256": "sha:" + key, "dna_rc_canonical_sha256": "canonical:" + key,
               "gbk_sha256": "gbk:" + key}
        catalog[key] = row
        gallery.append(row)
    if complete_catalog:
        gallery_sources = root.parent / "gallery_sources"
        gallery_sources.mkdir()
        for key in gallery_ids[:3]:
            path = gallery_sources / f"{key}.gbk"
            path.write_bytes(f"LOCUS       {key}\n//\n".encode("ascii"))
            catalog[key]["gbk_sha256"] = sha256(path.read_bytes()).hexdigest()
        for key, row in catalog.items():
            path = ((root / "query_gbk") if key in query_ids else gallery_sources) / f"{key}.gbk"
            row.update({
                "source_collection": "fixture source", "dataset": "fixture",
                "original_bgc_id": "original_" + key, "record_id": "record_" + key,
                "organism": "fixture species", "cds_count": 1,
                "gbk_path": str(path), "raw_gbk_path": str(path),
                "gcf_raw": "", "annotation_status": "", "homology_group_id": "group:" + key,
                "predicted_bgc_types_json": "[]", "products_json": "[]",
                "product_linkage_basis": "", "product_source_path": "",
            })
    write_rows(root / "queries.tsv", queries)
    write_rows(root / "gallery.tsv", gallery)
    write_json(root / "catalog.json", catalog)
    vectors = np.zeros((1443, 256), dtype=np.float32)
    vectors[:, 0] = 1.
    for mode in ("head", "lora"):
        np.savez(root / f"gallery_{mode}.npz", ids=np.asarray(gallery_ids), embeddings=vectors)
    protocol = {
        "schema": "manual_retrieval_inputs_v1", "status": "complete", "query_split": "test",
        "query_count": 20, "gallery_count": 1443, "query_ids": query_ids,
        "source_checkpoints": {
            "head": {"sha256": "head-checkpoint", "epoch": 18},
            "lora": {"sha256": "lora-checkpoint", "epoch": 18, "model_state_sha256": "lora-state"},
        }, "artifact_sha256": artifact_hashes(root),
    }
    write_json(root / "protocol.json", protocol)
    return protocol


def query_export_fixture(root, inputs, protocol):
    root.mkdir()
    vectors = np.zeros((20, 256), dtype=np.float32)
    vectors[:, 0] = 1.
    for mode in ("head", "lora"):
        np.savez(root / f"{mode}.npz", ids=np.asarray(protocol["query_ids"]), embeddings=vectors)
    metadata = {
        "schema": "manual_retrieval_queries_v1", "status": "complete",
        "inputs_protocol_sha256": sha256((inputs / "protocol.json").read_bytes()).hexdigest(),
        "query_ids": protocol["query_ids"], "query_split": "test", "test_metrics_computed": False,
        "models": {
            mode: {"checkpoint_sha256": mode + "-checkpoint", "epoch": 18,
                   "model_state_sha256": mode + "-state", "preflight": {
                       "status": "passed", "samples": [{"bgc_id": "validation_fixture", "max_abs_error": 0.}],
                       "max_abs_error": 0., "atol": 1e-4,
                   }} for mode in ("head", "lora")
        }, "artifact_sha256": artifact_hashes(root),
    }
    write_json(root / "metadata.json", metadata)
    return metadata


class ManualRetrievalIdentityTests(unittest.TestCase):
    def test_build_writes_all_120_verified_rows_and_20_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, export, output = root / "inputs", root / "query_vectors", root / "report"
            protocol = input_fixture(inputs, complete_catalog=True)
            query_export_fixture(export, inputs, protocol)
            build(Namespace(inputs=inputs, query_export=export, output=output))
            with (output / "matches.tsv").open(newline="") as handle:
                matches = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(len(matches), 120)
            expected = [(query, mode, str(rank), hit)
                        for query in protocol["query_ids"] for mode in ("head", "lora")
                        for rank, hit in enumerate(["g0000", "g0001", "g0002"], 1)]
            self.assertEqual([(row["query_id"], row["model"], row["rank"], row["match_id"])
                              for row in matches], expected)
            self.assertTrue(all(float(row["cosine_similarity"]) == 1. for row in matches))
            self.assertEqual(len(list((output / "cases").glob("*.md"))), 20)
            self.assertEqual(len(list((output / "gbk").glob("*.gbk"))), 23)
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["match_rows"], 120)
            for name, digest in metadata["artifact_sha256"].items():
                self.assertEqual(sha256((output / name).read_bytes()).hexdigest(), digest)

    def test_portable_inputs_check_bytes_and_vector_id_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "inputs"
            protocol = input_fixture(root)
            self.assertEqual(verify_inputs(root), protocol)
            dna_path = root / "query_dna" / "q00.txt"
            dna_path.write_text("ACGTTGCT")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_inputs(root)
            dna_path.write_text("ACGTTGCA")
            path = root / "gallery_head.npz"
            with np.load(path, allow_pickle=False) as data:
                ids, vectors = data["ids"], data["embeddings"]
            np.savez(path, ids=ids[::-1], embeddings=vectors)
            protocol["artifact_sha256"]["gallery_head.npz"] = sha256(path.read_bytes()).hexdigest()
            write_json(root / "protocol.json", protocol)
            with self.assertRaisesRegex(ValueError, "ID order mismatch"):
                verify_inputs(root)

    def test_build_rejects_wrong_checkpoint_before_writing_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, export, output = root / "inputs", root / "query_vectors", root / "report"
            protocol = input_fixture(inputs)
            metadata = query_export_fixture(export, inputs, protocol)
            metadata["models"]["head"]["checkpoint_sha256"] = "different-checkpoint"
            write_json(export / "metadata.json", metadata)
            with self.assertRaisesRegex(ValueError, "checkpoint.*mismatch"):
                build(Namespace(inputs=inputs, query_export=export, output=output))
            self.assertFalse(output.exists())

    def test_build_rejects_failed_preflight_before_writing_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, export, output = root / "inputs", root / "query_vectors", root / "report"
            protocol = input_fixture(inputs)
            metadata = query_export_fixture(export, inputs, protocol)
            metadata["models"]["head"]["preflight"]["max_abs_error"] = .001
            write_json(export / "metadata.json", metadata)
            with self.assertRaisesRegex(ValueError, "preflight mismatch"):
                build(Namespace(inputs=inputs, query_export=export, output=output))
            self.assertFalse(output.exists())

    def test_build_rejects_wrong_lora_state_even_with_matching_checkpoint_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, export, output = root / "inputs", root / "query_vectors", root / "report"
            protocol = input_fixture(inputs)
            metadata = query_export_fixture(export, inputs, protocol)
            metadata["models"]["lora"]["model_state_sha256"] = "different-state"
            write_json(export / "metadata.json", metadata)
            with self.assertRaisesRegex(ValueError, "model-state mismatch"):
                build(Namespace(inputs=inputs, query_export=export, output=output))
            self.assertFalse(output.exists())

    def test_build_rejects_changed_query_vectors_before_writing_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, export, output = root / "inputs", root / "query_vectors", root / "report"
            protocol = input_fixture(inputs)
            query_export_fixture(export, inputs, protocol)
            path = export / "head.npz"
            with np.load(path, allow_pickle=False) as data:
                ids, vectors = data["ids"], data["embeddings"]
            vectors[:, 0] = -1.
            np.savez(path, ids=ids, embeddings=vectors)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                build(Namespace(inputs=inputs, query_export=export, output=output))
            self.assertFalse(output.exists())

    def test_build_rejects_nonunit_vectors_even_with_updated_file_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, export, output = root / "inputs", root / "query_vectors", root / "report"
            protocol = input_fixture(inputs)
            metadata = query_export_fixture(export, inputs, protocol)
            path = export / "head.npz"
            with np.load(path, allow_pickle=False) as data:
                ids, vectors = data["ids"], data["embeddings"]
            vectors *= 2.
            np.savez(path, ids=ids, embeddings=vectors)
            metadata["artifact_sha256"]["head.npz"] = sha256(path.read_bytes()).hexdigest()
            write_json(export / "metadata.json", metadata)
            with self.assertRaisesRegex(ValueError, "not unit vectors"):
                build(Namespace(inputs=inputs, query_export=export, output=output))
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

"""Portable external-input identity, coverage and failure-boundary checks."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from dna_training import external_inputs as external
from dna_training.data import file_sha256, load_cohort
from test_training_data import cohort_fixture, refresh_artifact


def read_tsv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class ExternalInputsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="lora-external-inputs-")
        self.base = Path(self.temp.name)
        self.root, self.benchmark = self.base / "project", self.base / "benchmark"
        self.split, self.matrix = cohort_fixture(self.root)
        self.counts = dict(zip(external.DATASETS.values(), (2, 1, 1, 1)))
        self.patches = [patch.object(external, "DATASET_COUNTS", self.counts),
                        patch.object(external, "SPLIT_DIR", self.split.relative_to(self.root).as_posix()),
                        patch.object(external, "MATRIX_PATH", self.matrix.relative_to(self.root).as_posix())]
        for item in self.patches:
            item.start()
        self.addCleanup(self.temp.cleanup)
        for item in self.patches:
            self.addCleanup(item.stop)
        self.search = self.root / external.SEARCH_DIR
        self.search.mkdir(parents=True)
        nodes, self.original_rows, self.sequences = [], {}, {}
        self.prepared_roots = {}
        for prepared_name, codes in (("pilot_be_v1", ("B", "E")),
                                     ("pilot_gh_reconstructed_v1", ("G", "H"))):
            prepared = self.benchmark / "data/processed" / prepared_name
            prepared.mkdir(parents=True)
            rows = []
            for code in codes:
                dataset = external.DATASETS[code]
                for index in range(self.counts[dataset]):
                    key = f"bgc_{code}_{index}"
                    sequence = "ACGTNRYWSKMBDHV" + "A" * (index + ord(code) - 60)
                    record = SeqRecord(Seq(sequence), id=f"record_{code}_{index}", description="fixture")
                    record.annotations["molecule_type"] = "DNA"
                    gbk = prepared / dataset / "inputs" / (key + ".gbk")
                    gbk.parent.mkdir(parents=True, exist_ok=True)
                    SeqIO.write(record, gbk, "genbank")
                    row = {"dataset": dataset, "sample_id": key, "original_bgc_id": "original_" + key,
                           "archive_relpath": dataset + "/" + key + ".gbk",
                           "source_sha256": file_sha256(gbk), "gcf_raw": f"family {code} \u00a0",
                           "tsv_row_ids_json": json.dumps([code + ":row:" + str(index)]),
                           "annotation_status": "needs_review" if code == "H" else "complete",
                           "annotation_complete": "False" if code == "H" else "True",
                           "unresolved_asdomain_count": "2" if code == "H" else "0", "review_policy": "retain"}
                    rows.append(row)
                    self.original_rows[key] = row
                    self.prepared_roots[key] = prepared
                    self.sequences[key] = sequence
                    nodes.append({"node_id": "EVAL_" + key, "role": "external_evaluation", "bgc_id": "",
                                  "sample_id": key, "dataset": dataset, "gbk_path": str(gbk),
                                  "gbk_sha256": file_sha256(gbk), "dna_length_bp": str(len(sequence)),
                                  "dna_sha256": sha256(sequence.encode()).hexdigest()})
            # Deliberately reverse input rows; package ordering must be canonical.
            write_tsv(prepared / "cohort.tsv", list(reversed(rows)))
            write_json(prepared / "metadata.json", {
                "status": "complete", "artifact_sha256": {"cohort.tsv": file_sha256(prepared / "cohort.tsv")},
                "annotation_status": "needs_review" if "H" in codes else "complete",
                "annotation_complete": "H" not in codes, "review_policy": "retain"})
        write_tsv(self.search / "sequence_manifest.tsv", nodes)
        write_json(self.search / "provenance.json", {"schema": "dna_homology_search_v1", "artifacts_sha256": {
            "sequence_manifest.tsv": file_sha256(self.search / "sequence_manifest.tsv")}})
        groups = read_tsv(self.split / "homology_groups.tsv")
        for row in groups:
            members = json.loads(row["candidate_ids_json"])
            external_nodes = [nodes[0]["node_id"]] if int(row["external_count"]) else []
            row.update(members_json=json.dumps(members + external_nodes),
                       external_ids_json=json.dumps(external_nodes), candidate_count=str(len(members)))
        for index, row in enumerate(nodes[1:], 1):
            groups.append({"group_id": f"HG_external_{index}", "split": "external_only", "external_count": "1",
                           "quarantine_ids_json": "[]", "exclusion_reasons_json": "[]", "candidate_ids_json": "[]",
                           "members_json": json.dumps([row["node_id"]]),
                           "external_ids_json": json.dumps([row["node_id"]]), "candidate_count": "0"})
        write_tsv(self.split / "homology_groups.tsv", groups)
        refresh_artifact(self.split, "homology_groups.tsv")
        provenance = json.loads((self.split / "provenance.json").read_text())
        provenance["search"] = external.SEARCH_DIR
        write_json(self.split / "provenance.json", provenance)
        source_rows = read_tsv(self.split / "input_files.tsv")
        for name in ("provenance.json", "sequence_manifest.tsv"):
            source_rows.append({"path": (self.search / name).relative_to(self.root).as_posix(),
                                "sha256": file_sha256(self.search / name)})
        write_tsv(self.split / "input_files.tsv", source_rows)
        refresh_artifact(self.split, "input_files.tsv")
        self.output = self.base / "package"

    def prepare(self):
        return external.prepare_inputs(self.root, self.benchmark, self.output)

    def edit_prepared(self, key, edit):
        directory = self.prepared_roots[key]
        rows = read_tsv(directory / "cohort.tsv")
        edit(rows)
        write_tsv(directory / "cohort.tsv", rows)
        metadata = json.loads((directory / "metadata.json").read_text())
        metadata["artifact_sha256"]["cohort.tsv"] = file_sha256(directory / "cohort.tsv")
        write_json(directory / "metadata.json", metadata)

    def edit_manifest(self, edit):
        rows = read_tsv(self.output / "manifest.tsv")
        edit(rows)
        write_tsv(self.output / "manifest.tsv", rows)
        self.refresh_package_hash("manifest.tsv")

    def refresh_package_hash(self, relative):
        metadata = json.loads((self.output / "metadata.json").read_text())
        metadata["artifact_sha256"][relative] = file_sha256(self.output / relative)
        write_json(self.output / "metadata.json", metadata)

    def refresh_search_chain(self):
        metadata = json.loads((self.search / "provenance.json").read_text())
        metadata["artifacts_sha256"]["sequence_manifest.tsv"] = file_sha256(self.search / "sequence_manifest.tsv")
        write_json(self.search / "provenance.json", metadata)
        rows = read_tsv(self.split / "input_files.tsv")
        for row in rows:
            if row["path"].startswith(external.SEARCH_DIR + "/"):
                row["sha256"] = file_sha256(self.root / row["path"])
        write_tsv(self.split / "input_files.tsv", rows)
        refresh_artifact(self.split, "input_files.tsv")

    def test_roundtrip_full_original_dna_labels_annotation_and_fingerprint(self):
        metadata = self.prepare()
        rows, loaded = external.load_inputs(self.output)
        self.assertEqual(metadata, loaded)
        self.assertEqual(loaded["training_cohort_fingerprint"],
                         load_cohort(self.root, self.split, self.matrix).fingerprint)
        self.assertEqual([r["sample_id"] for r in rows], list(self.sequences))
        self.assertEqual(loaded["dataset_counts"], self.counts)
        self.assertEqual(len(rows), 5)
        for row in rows:
            key = row["sample_id"]
            self.assertEqual(external.read_sequence(self.output, row), self.sequences[key])
            for field, value in self.original_rows[key].items():
                self.assertEqual(row[field], value)
        self.assertEqual({r["homology_group_status"] for r in rows}, {"excluded", "external_only"})
        self.assertFalse(loaded["annotation_context"]["pilot_gh_reconstructed_v1"]["annotation_complete"])
        self.assertTrue(all(file_sha256(path) == digest for path, digest in loaded["source_sha256"].items()))
        self.assertEqual({p.suffix for p in (self.output / "dna").iterdir()}, {".txt"})

    def test_moved_package_does_not_read_original_absolute_paths(self):
        self.prepare()
        moved = self.base / "server" / "inputs"
        moved.parent.mkdir()
        shutil.move(self.output, moved)
        shutil.rmtree(self.root)
        shutil.rmtree(self.benchmark)
        rows, _ = external.load_inputs(moved)
        self.assertEqual({r["sample_id"]: external.read_sequence(moved, r) for r in rows}, self.sequences)

    def test_existing_directory_is_never_overwritten(self):
        self.output.mkdir()
        marker = self.output / "keep.txt"
        marker.write_text("untouched")
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(marker.read_text(), "untouched")

    def test_changed_genbank_fails_before_output(self):
        key = "bgc_B_0"
        path = self.prepared_roots[key] / external.DATASETS["B"] / "inputs" / (key + ".gbk")
        with path.open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "GenBank hash mismatch"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_dna_identity_is_checked_after_source_file_checks(self):
        rows = read_tsv(self.search / "sequence_manifest.tsv")
        rows[0]["dna_sha256"] = "0" * 64
        write_tsv(self.search / "sequence_manifest.tsv", rows)
        self.refresh_search_chain()
        with self.assertRaisesRegex(ValueError, "Full DNA identity mismatch"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_multiple_genbank_records_are_rejected_after_hash_checks(self):
        key = "bgc_B_0"
        path = self.prepared_roots[key] / external.DATASETS["B"] / "inputs" / (key + ".gbk")
        path.write_bytes(path.read_bytes() * 2)
        new_hash = file_sha256(path)
        self.edit_prepared(key, lambda rows: next(r for r in rows if r["sample_id"] == key)
                           .__setitem__("source_sha256", new_hash))
        rows = read_tsv(self.search / "sequence_manifest.tsv")
        next(r for r in rows if r["sample_id"] == key)["gbk_sha256"] = new_hash
        write_tsv(self.search / "sequence_manifest.tsv", rows)
        self.refresh_search_chain()
        with self.assertRaisesRegex(ValueError, "Expected one GenBank record"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_duplicate_and_missing_cohort_entries_are_not_dropped(self):
        self.edit_prepared("bgc_B_0", lambda rows: rows.append(dict(rows[0])))
        with self.assertRaisesRegex(ValueError, "Duplicate prepared"):
            self.prepare()
        self.assertFalse(self.output.exists())
        self.edit_prepared("bgc_B_0", lambda rows: rows.__delitem__(slice(-2, None)))
        with self.assertRaisesRegex(ValueError, "coverage changed"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_external_only_group_cannot_be_assigned_to_train(self):
        rows = read_tsv(self.split / "homology_groups.tsv")
        next(r for r in rows if r["split"] == "external_only")["split"] = "train"
        write_tsv(self.split / "homology_groups.tsv", rows)
        refresh_artifact(self.split, "homology_groups.tsv")
        with self.assertRaisesRegex(ValueError, "External homology group entered"):
            self.prepare()

    def test_search_manifest_and_split_provenance_chain_are_checked(self):
        rows = read_tsv(self.split / "input_files.tsv")
        next(r for r in rows if r["path"].endswith("sequence_manifest.tsv"))["sha256"] = "0" * 64
        write_tsv(self.split / "input_files.tsv", rows)
        refresh_artifact(self.split, "input_files.tsv")
        with self.assertRaisesRegex(ValueError, "Search-to-split provenance"):
            self.prepare()

    def test_label_change_without_new_cohort_hash_fails(self):
        directory = self.prepared_roots["bgc_B_0"]
        rows = read_tsv(directory / "cohort.tsv")
        rows[0]["gcf_raw"] = "a different family"
        write_tsv(directory / "cohort.tsv", rows)
        with self.assertRaisesRegex(ValueError, "cohort/label hash mismatch"):
            self.prepare()

    def test_source_change_after_writing_leaves_no_complete_metadata(self):
        target = next(iter(self.prepared_roots))
        gbk = self.prepared_roots[target] / self.original_rows[target]["dataset"] / "inputs" / (target + ".gbk")

        def fake_digest(path):
            return "0" * 64 if Path(path) == gbk else file_sha256(path)

        with patch.object(external, "file_sha256", side_effect=fake_digest):
            with self.assertRaisesRegex(ValueError, "Source changed during preparation"):
                self.prepare()
        self.assertTrue((self.output / "manifest.tsv").exists())
        self.assertFalse((self.output / "metadata.json").exists())

    def test_sequence_file_tampering_is_rejected(self):
        self.prepare()
        path = self.output / "dna/bgc_B_0.txt"
        path.write_text("AAAA\n")
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            external.load_inputs(self.output)
        self.refresh_package_hash("dna/bgc_B_0.txt")
        with self.assertRaisesRegex(ValueError, "DNA length mismatch"):
            external.load_inputs(self.output)

    def test_duplicate_manifest_ids_even_with_updated_file_hash_fail(self):
        self.prepare()
        self.edit_manifest(lambda rows: rows.__setitem__(1, dict(rows[0])))
        with self.assertRaisesRegex(ValueError, "Duplicate sample IDs"):
            external.load_inputs(self.output)

    def test_missing_manifest_sample_even_with_updated_file_hash_fails(self):
        self.prepare()
        self.edit_manifest(lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "coverage changed"):
            external.load_inputs(self.output)

    def test_manifest_sequence_path_cannot_escape(self):
        self.prepare()
        self.edit_manifest(lambda rows: rows[0].__setitem__("sequence_path", "../outside.txt"))
        with self.assertRaisesRegex(ValueError, "sequence_path"):
            external.load_inputs(self.output)

    def test_artifact_hash_paths_cannot_be_absolute_or_parent_relative(self):
        self.prepare()
        metadata = json.loads((self.output / "metadata.json").read_text())
        for path in ("../outside.txt", "/tmp/outside.txt"):
            with self.subTest(path=path):
                changed = dict(metadata)
                changed["artifact_sha256"] = {**metadata["artifact_sha256"], path: "0" * 64}
                write_json(self.output / "metadata.json", changed)
                with self.assertRaisesRegex(ValueError, "path must be relative"):
                    external.load_inputs(self.output)

    def test_symlink_cannot_escape_even_with_identical_contents(self):
        self.prepare()
        path = self.output / "dna/bgc_B_0.txt"
        outside = self.base / "outside.txt"
        outside.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "escapes package"):
            external.load_inputs(self.output)

    def test_read_sequence_checks_dna_after_initial_package_load(self):
        self.prepare()
        rows, _ = external.load_inputs(self.output)
        row = rows[0]
        sequence = self.sequences[row["sample_id"]]
        (self.output / row["sequence_path"]).write_text("T" + sequence[1:] + "\n")
        with self.assertRaisesRegex(ValueError, "DNA hash mismatch"):
            external.read_sequence(self.output, row)

    def test_incomplete_status_and_missing_fingerprint_are_rejected(self):
        self.prepare()
        original = json.loads((self.output / "metadata.json").read_text())
        for changed, expected in (({**original, "status": "running"}, "Incomplete"),
                                  ({**original, "training_cohort_fingerprint": {}}, "fingerprint")):
            with self.subTest(expected=expected):
                write_json(self.output / "metadata.json", changed)
                with self.assertRaisesRegex(ValueError, expected):
                    external.load_inputs(self.output)


if __name__ == "__main__":
    unittest.main()

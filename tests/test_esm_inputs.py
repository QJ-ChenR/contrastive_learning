"""Portable protein inputs preserve cohort identity and reveal exact leakage."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from Bio import SeqIO
from Bio.SeqFeature import SeqFeature, SimpleLocation

from dna_training.data import file_sha256, load_cohort
from esm_training import inputs
from test_training_data import cohort_fixture, refresh_artifact, _write_tsv


PARSER = '''from hashlib import sha256
from Bio import SeqIO
PARSER_VERSION = "gbk_ordered_domains_v1"
def parse_bgc(path):
    record = SeqIO.read(path, "genbank")
    tokens = []
    for i, feature in enumerate(f for f in record.features if f.type == "CDS"):
        sequence = feature.qualifiers.get("translation", [""])[0]
        if not sequence:
            raise ValueError("Missing translation")
        tokens.append({"token_id": str(i), "parent_id": str(i), "source": "protein",
                       "sequence": sequence, "length": len(sequence),
                       "sequence_sha256": sha256(sequence.encode()).hexdigest()})
    return {"record_id": record.id, "source_sha256": sha256(path.read_bytes()).hexdigest(), "tokens": tokens}
'''


def protein_fixture(base):
    root = Path(base) / "project"
    split, matrix = cohort_fixture(root)
    with (split / "bgc_split_manifest.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    for index, row in enumerate(rows):
        path = root / row["gbk_path"]
        record = SeqIO.read(path, "genbank")
        record.features = [SeqFeature(SimpleLocation(0, len(record.seq)), type="CDS",
                           qualifiers={"translation": ["M" + "ACDEFGH"[index] * 2]})]
        SeqIO.write(record, path, "genbank")
        row["gbk_sha256"] = file_sha256(path)
    _write_tsv(split / "bgc_split_manifest.tsv", rows)
    refresh_artifact(split, "bgc_split_manifest.tsv")
    encoder = Path(base) / "encoder"
    (encoder / "data_preparation").mkdir(parents=True)
    (encoder / inputs.ENCODER_FILES[0]).write_text(PARSER)
    (encoder / inputs.ENCODER_FILES[1]).write_text("# frozen ESM fixture\n")
    return root, split, matrix, encoder


def make_bundle(base):
    root, split, matrix, encoder = protein_fixture(base)
    bundle = inputs.prepare_inputs(root, encoder, Path(base) / "inputs", split_dir=split, matrix_path=matrix)
    return bundle, load_cohort(root, split, matrix)


class ESMInputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="esm-input-tests-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root, self.split, self.matrix, self.encoder = protein_fixture(self.base)
        self.output = self.base / "inputs"

    def prepare(self):
        return inputs.prepare_inputs(self.root, self.encoder, self.output,
                                     split_dir=self.split, matrix_path=self.matrix)

    def update_gbk(self, key, edit):
        with (self.split / "bgc_split_manifest.tsv").open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        row = next(row for row in rows if row["bgc_id"] == key)
        path = self.root / row["gbk_path"]
        record = SeqIO.read(path, "genbank")
        edit(record)
        SeqIO.write(record, path, "genbank")
        row["gbk_sha256"] = file_sha256(path)
        _write_tsv(self.split / "bgc_split_manifest.tsv", rows)
        refresh_artifact(self.split, "bgc_split_manifest.tsv")

    def refresh_package(self, name):
        path = self.output / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["artifacts_sha256"][name] = file_sha256(self.output / name)
        path.write_text(json.dumps(metadata))

    def test_roundtrip_full_cohort_parser_identity_and_portability(self):
        bundle = self.prepare()
        cohort = load_cohort(self.root, self.split, self.matrix)
        self.assertEqual(bundle.ids, cohort.ids)
        self.assertEqual(bundle.fingerprint, cohort.fingerprint)
        self.assertTrue(bundle.metadata["training_ready"])
        self.assertEqual(bundle.tokens[cohort.ids[0]][0]["sequence"], "MAA")
        self.assertEqual(bundle.metadata["encoder_source_sha256"],
                         {name: file_sha256(self.encoder / name) for name in inputs.ENCODER_FILES})
        moved = self.base / "server_inputs"
        shutil.move(self.output, moved)
        shutil.rmtree(self.root)
        shutil.rmtree(self.encoder)
        restored = inputs.load_inputs(moved)
        self.assertEqual(restored.tokens, bundle.tokens)
        self.assertEqual(restored.metadata, bundle.metadata)

    def test_existing_destination_rejected(self):
        self.prepare()
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_changed_gbk_rejected_before_output(self):
        cohort = load_cohort(self.root, self.split, self.matrix)
        path = self.root / cohort.records[cohort.ids[0]]["gbk_path"]
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "GenBank file hash changed"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_missing_translation_is_not_skipped(self):
        self.update_gbk("BGC0000002", lambda record: record.features[0].qualifiers.clear())
        with self.assertRaisesRegex(ValueError, "Missing translation"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_exact_input_cross_split_blocks_training_but_preserves_all_rows(self):
        self.update_gbk("BGC0000005", lambda record: record.features[0].qualifiers.update(translation=["MAA"]))
        bundle = self.prepare()
        self.assertEqual(len(bundle.rows), 6)
        self.assertFalse(bundle.metadata["training_ready"])
        audit = bundle.metadata["exact_input_overlap"]
        self.assertEqual(audit["blocking_group_count"], 1)
        self.assertEqual(audit["duplicate_groups"][0]["sample_ids"], ["BGC0000001", "BGC0000005"])

    def test_multiset_audit_keeps_multiplicity_and_ignores_order(self):
        rows = [dict(sample_id="a", split="train", token_multiset_sha256=inputs._digest(sorted(["MA", "MC"]))),
                dict(sample_id="b", split="validation", token_multiset_sha256=inputs._digest(sorted(["MC", "MA"]))),
                dict(sample_id="c", split="test", token_multiset_sha256=inputs._digest(sorted(["MA", "MA", "MC"])))]
        audit = inputs.exact_input_overlap(rows)
        self.assertEqual(audit["blocking_group_count"], 1)
        self.assertEqual(audit["duplicate_groups"][0]["sample_ids"], ["a", "b"])

    def test_external_overlap_blocks_and_external_duplicates_alone_do_not(self):
        rows = [dict(sample_id="a", split="train", token_multiset_sha256="same"),
                dict(sample_id="b", split="external_evaluation", token_multiset_sha256="same"),
                dict(sample_id="c", split="external_evaluation", token_multiset_sha256="same")]
        self.assertFalse(inputs.exact_input_overlap(rows)["training_ready"])
        self.assertTrue(inputs.exact_input_overlap(rows[1:])["training_ready"])

    def test_package_hash_and_token_identity_are_both_checked(self):
        self.prepare()
        path = self.output / "tokens.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records[0]["tokens"][0]["sequence"] = "MWW"
        path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
        with self.assertRaisesRegex(ValueError, "artifact hash"):
            inputs.load_inputs(self.output)
        self.refresh_package("tokens.jsonl")
        with self.assertRaisesRegex(ValueError, "Token sequence identity"):
            inputs.load_inputs(self.output)

    def test_manifest_order_and_recomputed_audit_cannot_silently_change(self):
        self.prepare()
        path = self.output / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["training_ready"] = False
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "leakage audit"):
            inputs.load_inputs(self.output)

    def test_external_bridge_rejects_different_chemical_cohort(self):
        cohort = load_cohort(self.root, self.split, self.matrix)
        with patch.object(inputs.external_inputs, "prepare_inputs"), patch.object(
                inputs.external_inputs, "load_inputs", return_value=([], {"training_cohort_fingerprint": {}})):
            with self.assertRaisesRegex(ValueError, "different internal chemical cohort"):
                inputs._external_sources(self.root, self.base / "benchmark", cohort)


if __name__ == "__main__":
    unittest.main()

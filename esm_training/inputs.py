"""Portable, identity-checked protein inputs for the existing chemical cohort.

Preparation reuses the established domain/CDS parser. Loading a package needs
only its local files; the original GBKs and neighboring checkouts are provenance.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path
import platform
import tempfile

from dna_training.common import write_json
from dna_training.data import SPLITS, file_sha256, load_cohort
from dna_training import external_inputs


SCHEMA = "esm_inputs_v1"
SPLIT_DIR = "data/processed/dna_homology_split_v1"
MATRIX_PATH = "data/raw/BGC-clustering-benchmark/tanimoto_results/NPAtlas_bm_v1.tsv"
ENCODER_FILES = ("data_preparation/feature_inputs.py", "data_preparation/frozen_esm.py")
POLICY = {
    "parser": "gbk_ordered_domains_v1",
    "units": "aSDomain_or_full_CDS_translation",
    "unannotated_gaps": "excluded_for_CDS_with_domains",
    "CDS_selection": "all_annotated_CDS",
    "token_order": "CDS_annotated_genomic_start_then_domain_protein_start",
    "translation": "annotated_translation_authoritative",
    "token_weighting": "equal_original_token",
    "protein_homology_isolation": "not_performed",
}
_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYBXZUO")
_FIELDS = ("row", "sample_id", "split", "dataset", "gcf_raw", "gbk_path", "gbk_sha256",
           "record_id", "dna_sha256", "dna_length_bp", "homology_group_id",
           "token_count", "token_sequences_sha256", "token_multiset_sha256")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and not set(value) - set("0123456789abcdef")


def _resolve(root, path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _artifact_file(root, name):
    path = (root / name).resolve()
    _require(path.is_relative_to(root), f"Artifact escapes ESM package: {name}")
    return path


def _read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = reader.fieldnames or []
        _require(len(fields) == len(set(fields)) and set(_FIELDS) <= set(fields),
                 "Missing or duplicate ESM manifest fields")
        rows = list(reader)
    _require(rows and all(None not in row and None not in row.values() for row in rows),
             "Empty or malformed ESM manifest")
    return rows


def _write_rows(path, rows):
    fields = list(_FIELDS) + sorted(set().union(*(row.keys() for row in rows)) - set(_FIELDS))
    with Path(path).open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _validate_rows(rows):
    ids = [row["sample_id"] for row in rows]
    _require(all(key and key == key.strip() for key in ids) and len(ids) == len(set(ids)),
             "Empty or duplicate ESM sample IDs")
    _require([row["row"] for row in rows] == [str(i) for i in range(len(rows))],
             "ESM manifest row order changed")
    for row in rows:
        _require(row["split"] in {*SPLITS, "external_evaluation"}, "Unknown ESM split")
        for field in ("gbk_sha256", "dna_sha256", "token_sequences_sha256", "token_multiset_sha256"):
            _require(_valid_hash(row[field]), f"Invalid {field} for {row['sample_id']}")
        _require(int(row["token_count"]) > 0 and int(row["dna_length_bp"]) > 0,
                 "Empty protein or DNA input")
        _require(row["record_id"] and row["homology_group_id"], "Missing source or homology identity")
        if row["split"] == "external_evaluation":
            _require(row["dataset"] in external_inputs.DATASET_COUNTS and row["gcf_raw"].strip(),
                     "External sample lacks dataset/GCF identity")
    external = Counter(row["dataset"] for row in rows if row["split"] == "external_evaluation")
    _require(not external or dict(external) == external_inputs.DATASET_COUNTS,
             "External inputs must contain the complete B/E/G/H cohort")
    return ids


def _check_tokens(row, tokens):
    key = row["sample_id"]
    _require(isinstance(tokens, list) and len(tokens) == int(row["token_count"]),
             f"Protein token count changed for {key}")
    token_ids = []
    sequences = []
    for token in tokens:
        _require(isinstance(token, dict), f"Invalid token for {key}")
        sequence = token.get("sequence", "")
        _require(isinstance(sequence, str) and sequence and not set(sequence) - _AMINO_ACIDS,
                 f"Invalid amino-acid sequence for {key}")
        _require(token.get("source") in {"protein", "domain"}, f"Invalid token source for {key}")
        _require(token.get("length") == len(sequence)
                 and token.get("sequence_sha256") == sha256(sequence.encode("ascii")).hexdigest(),
                 f"Token sequence identity changed for {key}")
        _require(isinstance(token.get("token_id"), str) and token["token_id"], "Missing token ID")
        token_ids.append(token["token_id"])
        sequences.append(sequence)
    _require(len(token_ids) == len(set(token_ids)), f"Duplicate token ID for {key}")
    _require(row["token_sequences_sha256"] == _digest(sequences), f"Ordered token identity changed for {key}")
    _require(row["token_multiset_sha256"] == _digest(sorted(sequences)),
             f"Token multiset identity changed for {key}")


def exact_input_overlap(rows):
    """Audit complete sequence multisets, retaining multiplicity and all samples."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["token_multiset_sha256"]].append(row)
    duplicates = []
    for digest, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        internal = {row["split"] for row in members if row["split"] in SPLITS}
        external = any(row["split"] == "external_evaluation" for row in members)
        blocked = len(internal) > 1 or bool(internal and external)
        duplicates.append({"token_multiset_sha256": digest,
                           "sample_ids": [row["sample_id"] for row in members],
                           "splits": [row["split"] for row in members],
                           "blocks_training": blocked})
    blocking = sum(group["blocks_training"] for group in duplicates)
    return {"scope": "complete_original_token_sequence_multiset_with_multiplicity",
            "protein_homology_search": False, "duplicate_groups": duplicates,
            "blocking_group_count": blocking, "training_ready": blocking == 0}


@dataclass
class InputBundle:
    root: Path
    rows: list[dict[str, str]]
    tokens: dict[str, list[dict]]
    metadata: dict

    @property
    def ids(self):
        return [row["sample_id"] for row in self.rows]

    @property
    def fingerprint(self):
        return self.metadata["input_fingerprint"]

    @property
    def package_fingerprint(self):
        return {"schema": SCHEMA, "metadata_sha256": file_sha256(self.root / "metadata.json"),
                "artifacts_sha256": self.metadata["artifacts_sha256"]}


def _parser(encoder_project):
    path = encoder_project / ENCODER_FILES[0]
    spec = importlib.util.spec_from_file_location("_esm_input_parser", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _require(module.PARSER_VERSION == POLICY["parser"], "Unsupported domain/CDS parser version")
    return module.parse_bgc


def _external_sources(root, benchmark, cohort):
    # Reuse the established prepared-GBK -> DNA isolation provenance checks.
    # This temporary package is deleted after extracting its verified metadata.
    with tempfile.TemporaryDirectory(prefix="esm-external-identity-") as temporary:
        package = Path(temporary) / "inputs"
        external_inputs.prepare_inputs(root, benchmark, package)
        rows, metadata = external_inputs.load_inputs(package)
    _require(metadata["training_cohort_fingerprint"] == cohort.fingerprint,
             "External inputs belong to a different internal chemical cohort")
    result = []
    for original in rows:
        row = dict(original)
        row.pop("sequence_path", None)
        prepared = "pilot_be_v1" if row["dataset"] in (
            external_inputs.DATASETS["B"], external_inputs.DATASETS["E"]) else "pilot_gh_reconstructed_v1"
        row.update(split="external_evaluation", gbk_path=str(
            benchmark / "data/processed" / prepared / row["dataset"] / "inputs" / (row["sample_id"] + ".gbk")))
        result.append(row)
    return result, metadata


def prepare_inputs(project_root, encoder_project, output, benchmark_root=None,
                   split_dir=SPLIT_DIR, matrix_path=MATRIX_PATH):
    """Prepare full internal coverage and, optionally, all 421 external records."""
    root = Path(project_root).expanduser().resolve()
    encoder = Path(encoder_project).expanduser().resolve()
    destination = Path(output).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new ESM input directory: {destination}")
    for protected in (root / "data/raw", _resolve(root, split_dir), encoder):
        _require(not destination.is_relative_to(protected), "ESM output overlaps source inputs")
    source_hashes = {str(encoder / name): file_sha256(encoder / name) for name in ENCODER_FILES}
    code_root = Path(__file__).resolve().parents[1]
    preparation_code = {name: file_sha256(code_root / name) for name in (
        "esm_training/inputs.py", "dna_training/data.py", "dna_training/external_inputs.py",
        "dna_training/common.py", "scripts/manifest_matrix.py")}
    parser = _parser(encoder)
    cohort = load_cohort(root, split_dir, matrix_path)
    rows, tokens = [], {}
    for split in SPLITS:
        for key in cohort.ids_by_split[split]:
            original = cohort.records[key]
            cohort.sequence(key)  # checks GBK bytes, record identity and full DNA
            row = dict(original)
            row.update(sample_id=key, split=split, dataset="NPAtlas_bm_v1", gcf_raw="",
                       gbk_path=str(_resolve(root, original["gbk_path"])))
            rows.append(row)
    external_metadata = None
    if benchmark_root is not None:
        benchmark = Path(benchmark_root).expanduser().resolve()
        _require(not destination.is_relative_to(benchmark), "ESM output overlaps benchmark inputs")
        additions, external_metadata = _external_sources(root, benchmark, cohort)
        rows.extend(additions)
        source_hashes.update(external_metadata["source_sha256"])
    for index, row in enumerate(rows):
        key, path = row["sample_id"], Path(row["gbk_path"])
        _require(key not in tokens, f"Duplicate internal/external sample ID: {key}")
        parsed = parser(path)
        _require(parsed["source_sha256"] == row["gbk_sha256"] == file_sha256(path),
                 f"GBK changed during protein parsing: {key}")
        _require(parsed["record_id"] == row["record_id"], f"Protein/DNA record identity differs: {key}")
        source_hashes[str(path)] = row["gbk_sha256"]
        tokens[key] = parsed["tokens"]
        sequences = [token["sequence"] for token in tokens[key]]
        row.update(row=str(index), token_count=str(len(sequences)),
                   token_sequences_sha256=_digest(sequences), token_multiset_sha256=_digest(sorted(sequences)))
        _check_tokens(row, tokens[key])
    # Preserve optional external annotation columns on every row.
    fields = set().union(*(row.keys() for row in rows))
    rows = [{field: str(row.get(field, "")) for field in fields} for row in rows]
    _validate_rows(rows)
    overlap = exact_input_overlap(rows)
    _require(load_cohort(root, split_dir, matrix_path).fingerprint == cohort.fingerprint,
             "Internal cohort changed during ESM preparation")
    for path, digest in source_hashes.items():
        _require(file_sha256(path) == digest, f"Source changed during ESM preparation: {path}")
    destination.mkdir(parents=True, exist_ok=False)
    _write_rows(destination / "manifest.tsv", rows)
    with (destination / "tokens.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({"sample_id": row["sample_id"], "tokens": tokens[row["sample_id"]]},
                                    ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    metadata = {"schema": SCHEMA, "status": "complete", "sample_count": len(rows),
                "input_fingerprint": cohort.fingerprint,
                "ids_by_split": {split: [r["sample_id"] for r in rows if r["split"] == split]
                                 for split in (*SPLITS, "external_evaluation")},
                "policy": POLICY, "training_ready": overlap["training_ready"],
                "exact_input_overlap": overlap,
                "encoder_source_sha256": {name: source_hashes[str(encoder / name)] for name in ENCODER_FILES},
                "preparation_code_sha256": preparation_code,
                "versions": {"python": platform.python_version(), "numpy": version("numpy"),
                             "biopython": version("biopython")},
                "annotation_context": external_metadata["annotation_context"] if external_metadata else {},
                "external_identity": external_metadata["homology_isolation"] if external_metadata else None,
                "source_sha256": source_hashes,
                "artifacts_sha256": {name: file_sha256(destination / name) for name in ("manifest.tsv", "tokens.jsonl")}}
    write_json(destination / "metadata.json", metadata)
    return load_inputs(destination)


def load_inputs(input_dir):
    """Verify all package-local artifacts and recompute exact-input leakage."""
    root = Path(input_dir).expanduser().resolve()
    metadata = json.loads(_artifact_file(root, "metadata.json").read_text(encoding="utf-8"))
    _require(metadata.get("schema") == SCHEMA and metadata.get("status") == "complete",
             "Incomplete or unsupported ESM input package")
    _require(metadata.get("policy") == POLICY, "ESM input policy differs")
    fingerprints = metadata.get("input_fingerprint", {})
    _require(fingerprints.get("schema") == "dna_training_cohort_v1", "Missing chemical-cohort fingerprint")
    hashes = metadata.get("artifacts_sha256", {})
    _require(set(hashes) == {"manifest.tsv", "tokens.jsonl"}, "Missing or unexpected ESM input artifacts")
    for name, digest in hashes.items():
        _require(_valid_hash(digest) and file_sha256(_artifact_file(root, name)) == digest,
                 f"ESM input artifact hash mismatch: {name}")
    rows = _read_rows(root / "manifest.tsv")
    ids = _validate_rows(rows)
    payloads = [json.loads(line) for line in (root / "tokens.jsonl").read_text(encoding="utf-8").splitlines()]
    _require([item["sample_id"] for item in payloads] == ids, "Token/manifest sample order mismatch")
    tokens = {item["sample_id"]: item["tokens"] for item in payloads}
    for row in rows:
        _check_tokens(row, tokens[row["sample_id"]])
    overlap = exact_input_overlap(rows)
    _require(metadata.get("exact_input_overlap") == overlap
             and metadata.get("training_ready") is overlap["training_ready"], "ESM leakage audit differs from inputs")
    _require(metadata.get("sample_count") == len(rows), "ESM input count mismatch")
    splits = {split: [r["sample_id"] for r in rows if r["split"] == split]
              for split in (*SPLITS, "external_evaluation")}
    _require(metadata.get("ids_by_split") == splits, "ESM split identity/order mismatch")
    _require({split: len(splits[split]) for split in SPLITS} == fingerprints["split_counts"],
             "ESM internal split coverage differs from chemical cohort")
    encoder = metadata.get("encoder_source_sha256", {})
    _require(set(encoder) == set(ENCODER_FILES) and all(_valid_hash(value) for value in encoder.values()),
             "Missing encoder source identity")
    return InputBundle(root, rows, tokens, metadata)

"""Prepare and verify portable, full-DNA inputs for the isolated B/E/G/H cohort.

This module imports no Torch and performs no model inference. Only preparation
reads the benchmark checkout; loading a completed package needs its own files.
"""

from __future__ import annotations

from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path, PurePosixPath
import re

from .data import file_sha256, load_cohort


DATASETS = {"B": "Dataset_B_Divergent", "E": "Dataset_E_MIBiG_BS1",
            "G": "Dataset_G_Planomonospora", "H": "Dataset_H_Reclassification"}
DATASET_COUNTS = dict(zip(DATASETS.values(), (39, 281, 11, 90)))
SEARCH_DIR = "data/processed/dna_homology_search_v1"
SPLIT_DIR = "data/processed/dna_homology_split_v1"
MATRIX_PATH = "data/raw/BGC-clustering-benchmark/tanimoto_results/NPAtlas_bm_v1.tsv"
SCHEMA = "dna_lora_external_inputs_v1"
POLICY = {"sequence_mode": "full", "orientation": "as_stored_in_GenBank",
          "length_filter": None, "truncation": False, "ambiguous_bases": "retained"}
REQUIRED_FIELDS = ("sample_id", "dataset", "gcf_raw", "dna_sha256", "dna_length_bp",
                   "gbk_sha256", "sequence_path", "record_id", "node_id",
                   "homology_group_id", "homology_group_status")
_DNA = frozenset("ACGTRYSWKMBDHVN")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _tsv(text, required=()):
    reader = csv.DictReader(StringIO(text), delimiter="\t")
    fields = reader.fieldnames or []
    _require(len(fields) == len(set(fields)) and set(required) <= set(fields),
             "Missing or duplicate manifest columns")
    rows = list(reader)
    _require(rows and all(None not in row and all(v is not None for v in row.values()) for row in rows),
             "Empty or malformed TSV")
    return rows


def _json_list(value, description):
    values = json.loads(value)
    _require(isinstance(values, list) and all(isinstance(v, str) and v for v in values)
             and len(values) == len(set(values)), f"Invalid {description}")
    return values


def _check_rows(rows):
    ids = [r.get("sample_id", "") for r in rows]
    _require(all(_ID.fullmatch(key) for key in ids), "Invalid sample ID")
    _require(len(ids) == len(set(ids)), "Duplicate sample IDs")
    counts = dict(Counter(r.get("dataset") for r in rows))
    _require(counts == DATASET_COUNTS, f"External cohort coverage changed: {counts}")
    _require(all(r.get("gcf_raw", "").strip() for r in rows), "Missing GCF label")
    _require(rows == sorted(rows, key=_row_order),
             "Manifest order must be dataset then sample ID")
    return counts


def _row_order(row):
    return (list(DATASETS.values()).index(row["dataset"]), row["sample_id"])


def _relative_file(root, name):
    _require(isinstance(name, str) and name and "\\" not in name, "Invalid artifact path")
    relative = PurePosixPath(name)
    _require(not relative.is_absolute() and ".." not in relative.parts and str(relative) == name,
             f"Artifact path must be relative without traversal: {name}")
    path = (root / name).resolve()
    _require(path.is_relative_to(root), f"Artifact escapes package: {name}")
    return path


def read_sequence(input_dir, row):
    """Read one packaged DNA, rechecking identity even after load_inputs()."""
    root = Path(input_dir).resolve()
    key = row.get("sample_id", "")
    _require(_ID.fullmatch(key) is not None, "Invalid sample ID")
    _require(row.get("sequence_path") == f"dna/{key}.txt", "Unexpected sequence_path")
    path = _relative_file(root, row["sequence_path"])
    sequence = path.read_bytes().decode("ascii")
    if sequence.endswith("\n"):
        sequence = sequence[:-1]
    _require(sequence and not set(sequence) - _DNA, f"Invalid DNA text for {key}")
    _require(str(len(sequence)) == str(row["dna_length_bp"]), f"DNA length mismatch for {key}")
    _require(sha256(sequence.encode("ascii")).hexdigest() == row["dna_sha256"],
             f"DNA hash mismatch for {key}")
    return sequence


def prepare_inputs(project_root, benchmark_root, output):
    """Build a new portable package from the fixed, already-isolated cohort.

    Source snapshots, labels and all full DNA are verified before output begins.
    metadata.json is written last, after checking that sources remained unchanged.
    """
    from Bio import SeqIO

    root, benchmark, destination = [Path(p).expanduser().resolve()
                                    for p in (project_root, benchmark_root, output)]
    if destination.exists():
        raise FileExistsError(f"Choose a new input package directory: {destination}")
    for protected in (benchmark, root / "data/raw", root / SEARCH_DIR, root / SPLIT_DIR):
        _require(not destination.is_relative_to(protected), f"Output overlaps source inputs: {protected}")
    sources = {}

    def read_source(path):
        path = Path(path).resolve()
        raw = path.read_bytes()
        current = sha256(raw).hexdigest()
        _require(str(path) not in sources or sources[str(path)] == current,
                 f"Source changed during preparation: {path}")
        sources[str(path)] = current
        return raw

    def json_source(path):
        return json.loads(read_source(path).decode("utf-8"))

    def tsv_source(path, required=()):
        return _tsv(read_source(path).decode("utf-8"), required)

    cohort = load_cohort(root, SPLIT_DIR, MATRIX_PATH)
    fingerprint = cohort.fingerprint
    split = root / SPLIT_DIR
    split_provenance = json_source(split / "provenance.json")
    _require(sources[str((split / "provenance.json").resolve())] == fingerprint["split_provenance_sha256"],
             "Split provenance changed after verification")
    for name, expected in fingerprint["split_artifacts_sha256"].items():
        _require(sha256(read_source(split / name)).hexdigest() == expected, f"Split artifact changed: {name}")
    _require(sha256(read_source(root / MATRIX_PATH)).hexdigest() == fingerprint["matrix_sha256"],
             "Training chemical matrix changed")

    search = root / SEARCH_DIR
    search_provenance = json_source(search / "provenance.json")
    _require(search_provenance.get("schema") == "dna_homology_search_v1", "Unexpected homology search schema")
    nodes = tsv_source(search / "sequence_manifest.tsv",
                       ("node_id", "role", "sample_id", "dataset", "gbk_sha256", "dna_sha256", "dna_length_bp"))
    _require(len({r["node_id"] for r in nodes}) == len(nodes), "Duplicate homology node IDs")
    _require(sources[str((search / "sequence_manifest.tsv").resolve())]
             == search_provenance["artifacts_sha256"]["sequence_manifest.tsv"], "Isolation manifest hash mismatch")
    inputs = tsv_source(split / "input_files.tsv", ("path", "sha256"))
    declared_search = Path(split_provenance["search"])
    _require((declared_search if declared_search.is_absolute() else root / declared_search).resolve() == search.resolve(),
             "Split belongs to a different homology search")
    for name in ("provenance.json", "sequence_manifest.tsv"):
        expected_path = (search / name).resolve()
        entries = [r for r in inputs if (Path(r["path"]) if Path(r["path"]).is_absolute()
                    else root / r["path"]).resolve() == expected_path]
        _require(len(entries) == 1 and entries[0]["sha256"] == sources[str(expected_path)],
                 f"Search-to-split provenance mismatch: {name}")
    external = [r for r in nodes if r["role"] == "external_evaluation"]
    _require(dict(Counter(r["dataset"] for r in external)) == DATASET_COUNTS,
             "Isolation snapshot does not contain the complete B/E/G/H cohort")
    by_id = {r["sample_id"]: r for r in external}
    _require(len(by_id) == len(external), "Duplicate external sample IDs in isolation snapshot")
    _require(all(_ID.fullmatch(k) and r["node_id"] == "EVAL_" + k for k, r in by_id.items()),
             "External node/sample identity mismatch")
    groups = tsv_source(split / "homology_groups.tsv",
                        ("group_id", "split", "external_count", "external_ids_json", "members_json"))
    external_groups = {}
    for group in groups:
        ids = _json_list(group["external_ids_json"], "external group IDs")
        _require(int(group["external_count"]) == len(ids), "External group count mismatch")
        if not ids:
            continue
        _require(group["split"] in {"excluded", "external_only"}, "External homology group entered an internal split")
        members = _json_list(group["members_json"], "homology group members")
        _require(set(ids) <= set(members), "External node absent from its group members")
        for node in ids:
            _require(node not in external_groups, "External node appears in multiple homology groups")
            external_groups[node] = group
    _require(set(external_groups) == {r["node_id"] for r in external}, "External homology-group coverage mismatch")

    rows, sequences, annotations = [], {}, {}
    for prepared_name, codes in (("pilot_be_v1", ("B", "E")),
                                  ("pilot_gh_reconstructed_v1", ("G", "H"))):
        prepared = benchmark / "data/processed" / prepared_name
        prepared_metadata = json_source(prepared / "metadata.json")
        _require(prepared_metadata.get("status") == "complete", "Prepared benchmark cohort is incomplete")
        prepared_rows = tsv_source(prepared / "cohort.tsv", ("sample_id", "dataset", "gcf_raw", "source_sha256"))
        _require(sources[str((prepared / "cohort.tsv").resolve())]
                 == prepared_metadata["artifact_sha256"]["cohort.tsv"], "Prepared cohort/label hash mismatch")
        annotations[prepared_name] = {k: v for k, v in prepared_metadata.items()
                                     if k.startswith(("annotation_", "unresolved_")) or k == "review_policy"}
        for original in prepared_rows:
            key, dataset = original["sample_id"], original["dataset"]
            _require(dataset in {DATASETS[c] for c in codes}, "Dataset appears in the wrong prepared cohort")
            _require(key in by_id and by_id[key]["dataset"] == dataset, "Prepared sample differs from isolation snapshot")
            _require(key not in sequences, "Duplicate prepared sample ID")
            isolated = by_id[key]
            path = prepared / dataset / "inputs" / f"{key}.gbk"
            raw = read_source(path)
            _require(sha256(raw).hexdigest() == original["source_sha256"] == isolated["gbk_sha256"],
                     f"Prepared GenBank hash mismatch for {key}")
            records = list(SeqIO.parse(StringIO(raw.decode("utf-8")), "genbank"))
            _require(len(records) == 1, f"Expected one GenBank record for {key}")
            sequence = str(records[0].seq).upper()
            _require(sequence and not set(sequence) - _DNA, f"Invalid DNA for {key}")
            _require(len(sequence) == int(isolated["dna_length_bp"])
                     and sha256(sequence.encode("ascii")).hexdigest() == isolated["dna_sha256"],
                     f"Full DNA identity mismatch for {key}")
            group = external_groups[isolated["node_id"]]
            additions = {"dna_sha256": isolated["dna_sha256"], "dna_length_bp": str(len(sequence)),
                         "gbk_sha256": isolated["gbk_sha256"], "sequence_path": f"dna/{key}.txt",
                         "record_id": records[0].id, "node_id": isolated["node_id"],
                         "homology_group_id": group["group_id"], "homology_group_status": group["split"]}
            _require(all(name not in original or original[name] == value for name, value in additions.items()),
                     f"Conflicting prepared metadata fields for {key}")
            rows.append({**original, **additions})
            sequences[key] = sequence
    rows.sort(key=_row_order)
    counts = _check_rows(rows)
    _require(set(sequences) == set(by_id), "Missing or extra evaluation samples; no inputs may be dropped")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "dna").mkdir()
    hashes = {}
    for row in rows:
        relative = row["sequence_path"]
        with (destination / relative).open("xb") as handle:
            handle.write((sequences[row["sample_id"]] + "\n").encode("ascii"))
        hashes[relative] = file_sha256(destination / relative)
    fields = list(REQUIRED_FIELDS) + sorted(set().union(*(row.keys() for row in rows)) - set(REQUIRED_FIELDS))
    with (destination / "manifest.tsv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    hashes["manifest.tsv"] = file_sha256(destination / "manifest.tsv")
    for path, expected in sources.items():
        _require(file_sha256(path) == expected, f"Source changed during preparation: {path}")
    metadata = {"schema": SCHEMA, "status": "complete", "sample_count": len(rows),
                "dataset_counts": counts, "sequence_policy": POLICY,
                "training_cohort_fingerprint": fingerprint,
                "homology_isolation": {"verified": True, "external_sample_count": len(external),
                    "external_group_count": len({g["group_id"] for g in external_groups.values()}),
                    "scope": "existing fixed DNA homology split; external-connected groups excluded from train/validation/test",
                    "new_homology_search": False, "pretraining_exposure": "unknown"},
                "annotation_context": annotations, "source_sha256": sources,
                "source_hashes_unchanged": True, "artifact_sha256": hashes}
    with (destination / "metadata.json").open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return metadata


def load_inputs(input_dir):
    """Validate package-local files only and return manifest rows and metadata."""
    root = Path(input_dir).expanduser().resolve()
    metadata = json.loads(_relative_file(root, "metadata.json").read_text(encoding="utf-8"))
    _require(metadata.get("schema") == SCHEMA and metadata.get("status") == "complete", "Incomplete or unsupported input package")
    _require(metadata.get("sequence_policy") == POLICY, "Package sequence policy differs")
    isolation = metadata.get("homology_isolation", {})
    _require(isolation.get("verified") is True and isolation.get("new_homology_search") is False,
             "Package lacks existing homology-isolation provenance")
    _require(isinstance(metadata.get("training_cohort_fingerprint"), dict)
             and metadata["training_cohort_fingerprint"].get("schema") == "dna_training_cohort_v1",
             "Package lacks the training-cohort fingerprint")
    hashes = metadata.get("artifact_sha256", {})
    _require(isinstance(hashes, dict) and "manifest.tsv" in hashes, "Missing package artifact hashes")
    for name, expected in hashes.items():
        _require(isinstance(expected, str) and _SHA.fullmatch(expected), "Invalid artifact hash")
        _require(file_sha256(_relative_file(root, name)) == expected, f"Package artifact hash mismatch: {name}")
    rows = _tsv((root / "manifest.tsv").read_text(encoding="utf-8"), REQUIRED_FIELDS)
    counts = _check_rows(rows)
    _require(metadata.get("sample_count") == len(rows) and metadata.get("dataset_counts") == counts,
             "Package metadata counts differ from the manifest")
    _require(isolation.get("external_sample_count") == len(rows), "Isolation sample count differs")
    expected_artifacts = {"manifest.tsv"}
    for row in rows:
        for name in ("gbk_sha256", "dna_sha256"):
            _require(_SHA.fullmatch(row[name]) is not None, f"Invalid {name}")
        _require(row["node_id"] == "EVAL_" + row["sample_id"] and row["homology_group_id"]
                 and row["homology_group_status"] in {"excluded", "external_only"},
                 "Manifest lacks valid external homology-group identity")
        read_sequence(root, row)
        expected_artifacts.add(row["sequence_path"])
    _require(isolation.get("external_group_count") == len({r["homology_group_id"] for r in rows}),
             "Isolation group count differs")
    _require(set(hashes) == expected_artifacts, "Missing or unexpected package artifact entries")
    return rows, metadata

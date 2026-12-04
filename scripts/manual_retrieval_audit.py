#!/usr/bin/env python3
"""Fixed internal-test sampling, server inference, and source-linked top-3 review."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dna_training.common import sha256
from dna_training.external_export import _unit_vectors, verify_export
from dna_training.external_inputs import DATASETS

DEFAULT_ROOT = ROOT / "data/audit/test20_head_lora_s42_v1"
NEW_SOURCES = ("scripts/manual_retrieval_audit.py", "scripts/manual_audit_sources.py",
               "dna_training/manual_audit_export.py")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def write_tsv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_tsv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def sample_queries(test_ids, count=20, seed=42):
    ids = sorted(test_ids)
    if len(set(ids)) != len(ids) or not 1 <= count <= len(ids):
        raise ValueError("Invalid query sample size or duplicate test IDs")
    return np.random.default_rng(seed).choice(ids, count, replace=False).tolist()


def checked_file(root, name):
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe artifact path: {name}")
    return path


def check_artifacts(root, checksums):
    for name, checksum in checksums.items():
        if sha256(checked_file(root, name)) != checksum:
            raise ValueError(f"Artifact hash mismatch: {name}")


def artifact_hashes(root):
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}


def load_vectors(path, expected_ids=None):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"ids", "embeddings"}:
            raise ValueError(f"Unexpected embedding fields: {path}")
        ids, vectors = data["ids"].tolist(), data["embeddings"].copy()
    if len(set(ids)) != len(ids) or any(not isinstance(key, str) or not key for key in ids):
        raise ValueError("Duplicate or invalid vector IDs")
    if expected_ids is not None and ids != expected_ids:
        raise ValueError(f"Vector ID order mismatch: {path}")
    _unit_vectors(vectors, len(ids), 256)
    return ids, vectors


def verify_inputs(inputs):
    inputs = Path(inputs).resolve()
    protocol = read_json(inputs / "protocol.json")
    if (protocol.get("schema") != "manual_retrieval_inputs_v1"
            or protocol.get("status") != "complete" or protocol["query_split"] != "test"
            or protocol["query_count"] != 20 or protocol["gallery_count"] != 1443):
        raise ValueError("Expected the fixed internal-test20 / gallery1443 input package")
    expected = {p.relative_to(inputs).as_posix() for p in inputs.rglob("*") if p.is_file()}
    if expected != set(protocol["artifact_sha256"]) | {"protocol.json"}:
        raise ValueError("Incomplete or unexpected input artifact inventory")
    check_artifacts(inputs, protocol["artifact_sha256"])
    queries, gallery = read_tsv(inputs / "queries.tsv"), read_tsv(inputs / "gallery.tsv")
    if ([r["sample_id"] for r in queries] != protocol["query_ids"]
            or len(queries) != 20 or len(set(protocol["query_ids"])) != 20
            or any(r["split"] != "test" for r in queries)):
        raise ValueError("Query identity/split mismatch")
    gallery_ids = [r["sample_id"] for r in gallery]
    if len(gallery_ids) != 1443 or set(gallery_ids) & set(protocol["query_ids"]):
        raise ValueError("Gallery size or test isolation mismatch")
    catalog = read_json(inputs / "catalog.json")
    from Bio.Seq import Seq
    for row in queries:
        key = row["sample_id"]
        dna = (inputs / "query_dna" / f"{key}.txt").read_text(encoding="ascii").strip()
        canonical = min(dna, str(Seq(dna).reverse_complement()))
        if (len(dna) != int(row["dna_length_bp"])
                or hashlib.sha256(dna.encode("ascii")).hexdigest() != row["dna_sha256"]
                or hashlib.sha256(canonical.encode("ascii")).hexdigest() != row["dna_rc_canonical_sha256"]
                or sha256(inputs / "query_gbk" / f"{key}.gbk") != row["gbk_sha256"]):
            raise ValueError(f"Query DNA/GenBank mismatch: {key}")
    for row in queries + gallery:
        if any(str(catalog[row["sample_id"]][field]) != row[field]
               for field in ("split", "dna_sha256", "dna_rc_canonical_sha256", "gbk_sha256")):
            raise ValueError("Catalog and tabular provenance differ")
    for mode in ("head", "lora"):
        load_vectors(inputs / f"gallery_{mode}.npz", gallery_ids)
    return protocol


def collect_gallery(root, cohort, head_export, lora_export):
    """Check saved best-checkpoint links, then combine train/validation/external IDs."""
    verify_export(lora_export, inputs=root / "runs/dna_begh_inputs_v1", head_reference=head_export)
    source_hashes, checkpoints, all_vectors = {}, {}, {}
    runs = {"head": root / "runs/dna_head_s42", "lora": root / "runs/dna_lora_fast_s42"}
    for mode, export in (("head", head_export), ("lora", lora_export)):
        run = runs[mode]
        name = "head_checkpoint.json" if mode == "head" else "checkpoint.json"
        provenance = read_json(export / name)
        source_hashes[str(export / name)] = sha256(export / name)
        checkpoint_hash = sha256(run / "best.pt")
        if checkpoint_hash != provenance["checkpoint_sha256"]:
            raise ValueError(f"Changed {mode} best.pt")
        record = read_json(run / "run.json")
        if record["signature"]["input"] != cohort.fingerprint:
            raise ValueError("Run/split fingerprint mismatch")
        if mode == "head":
            run_hashes = {str((run / file).resolve()): checksum for file, checksum in
                          (("best.pt", checkpoint_hash),)}
            for path, checksum in provenance["input_sha256"].items():
                # This historical export was prepared locally. Its training-run
                # hashes also bind the saved train/validation gallery vectors.
                if Path(path).is_relative_to(Path(provenance["run_dir"])):
                    relative = Path(path).relative_to(provenance["run_dir"])
                    run_hashes[str(run / relative)] = checksum
        else:
            run_hashes = {str(run / file): value for file, value in provenance["run_artifact_sha256"].items()}
        if str(run / "validation/embeddings.npz") not in run_hashes:
            raise ValueError("External export does not bind internal validation vectors")
        for path, expected in run_hashes.items():
            if sha256(path) != expected:
                raise ValueError(f"Training artifact changed: {path}")
        source_hashes.update(run_hashes)
        checkpoints[mode] = {"sha256": checkpoint_hash, "epoch": provenance["epoch"],
                             "run_dir": str(run), "external_export": str(export)}
        if "model_state_sha256" in provenance:
            checkpoints[mode]["model_state_sha256"] = provenance["model_state_sha256"]
        with np.load(run / "validation/embeddings.npz", allow_pickle=False) as data:
            ids = data["gallery_ids"].tolist() + data["query_ids"].tolist()
            if ids != cohort.ids_by_split["train"] + cohort.ids_by_split["validation"]:
                raise ValueError("Internal gallery IDs differ from train/validation split")
            vectors = np.concatenate((data["gallery_embeddings"], data["query_embeddings"]))
            _unit_vectors(vectors, len(ids), 256)
        external_meta = read_json(export / "metadata.json")
        source_hashes[str(export / "metadata.json")] = sha256(export / "metadata.json")
        parts = [vectors]
        for dataset in DATASETS.values():
            relative = f"projected/{dataset}/embeddings.npz"
            path = export / relative
            if sha256(path) != external_meta["artifact_sha256"][relative]:
                raise ValueError(f"External embedding changed: {path}")
            extra_ids, extra_vectors = load_vectors(path)
            ids.extend(extra_ids)
            parts.append(extra_vectors)
            source_hashes[str(path)] = sha256(path)
        if len(ids) != 1443 or len(set(ids)) != 1443 or set(ids) & set(cohort.ids_by_split["test"]):
            raise ValueError("Expected 1443 unique non-test gallery IDs")
        order = np.argsort(ids, kind="stable")
        all_vectors[mode] = ([ids[i] for i in order], np.concatenate(parts)[order])
    if all_vectors["head"][0] != all_vectors["lora"][0]:
        raise ValueError("Models do not share the same gallery")
    return all_vectors, checkpoints, source_hashes


def prepare(args):
    from dna_training.data import load_cohort
    from scripts.manual_audit_sources import build_catalog

    root, output = args.project_root.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new input directory: {output}")
    config = read_json(root / "runs/dna_head_s42/config.json")
    cohort = load_cohort(root, config["split_dir"], config["matrix_path"])
    if len(cohort.ids_by_split["test"]) != 113:
        raise ValueError("Expected the existing 113-BGC internal test split")
    queries = sample_queries(cohort.ids_by_split["test"], seed=args.seed)
    vectors, checkpoints, sources = collect_gallery(root, cohort, args.head_export.resolve(), args.lora_export.resolve())
    catalog, catalog_sources = build_catalog(root, args.benchmark_root.resolve())
    sources.update(catalog_sources)
    gallery_ids = vectors["head"][0]
    selected_catalog = {key: catalog[key] for key in sorted(set(queries + gallery_ids))}
    duplicate_groups = defaultdict(list)
    for key in gallery_ids:
        duplicate_groups[catalog[key]["dna_rc_canonical_sha256"]].append(key)
    for key in gallery_ids:
        selected_catalog[key]["candidate_duplicate_group_size"] = len(
            duplicate_groups[catalog[key]["dna_rc_canonical_sha256"]])
    output.mkdir(parents=True)
    (output / "query_dna").mkdir()
    (output / "query_gbk").mkdir()
    for key in queries:
        (output / "query_dna" / f"{key}.txt").write_text(cohort.sequence(key) + "\n", encoding="ascii")
        shutil.copyfile(catalog[key]["gbk_path"], output / "query_gbk" / f"{key}.gbk")
    write_json(output / "catalog.json", selected_catalog)
    write_tsv(output / "queries.tsv", [{"query_rank": i + 1, **catalog[key]} for i, key in enumerate(queries)])
    write_tsv(output / "gallery.tsv", [selected_catalog[key] for key in gallery_ids])
    duplicates = [{"canonical_dna_sha256": group, "group_size": len(ids), "sample_id": key,
                   "dataset": catalog[key]["dataset"], "original_bgc_id": catalog[key]["original_bgc_id"]}
                  for group, ids in sorted(duplicate_groups.items()) if len(ids) > 1 for key in ids]
    write_tsv(output / "dna_duplicates.tsv", duplicates,
              ["canonical_dna_sha256", "group_size", "sample_id", "dataset", "original_bgc_id"])
    for mode, (ids, values) in vectors.items():
        np.savez(output / f"gallery_{mode}.npz", ids=np.asarray(ids), embeddings=values)
    write_json(output / "source_sha256.json", sources)
    protocol = {
        "schema": "manual_retrieval_inputs_v1", "status": "complete", "query_split": "test",
        "query_pool_count": 113, "query_count": 20, "query_ids": queries, "seed": args.seed,
        "sampling": "numpy.default_rng(seed).choice(sorted(test_ids), 20, replace=False); retain draw order",
        "gallery_count": len(gallery_ids), "gallery_split_counts": dict(Counter(catalog[k]["split"] for k in gallery_ids)),
        "gallery_dataset_counts": dict(Counter(catalog[k]["dataset"] for k in gallery_ids)),
        "cohort_fingerprint": cohort.fingerprint, "source_checkpoints": checkpoints,
        "distance": "cosine in original final 256-D projected space; float64 renormalization; no centering",
        "tie_break": "sample_id ascending", "top_k": 3,
        "self_exclusion": "same sample_id or same DNA canonical SHA256 including reverse complement",
        "candidate_duplicates": "retain all source records; flag canonical DNA duplicate group size",
        "candidate_duplicate_groups": sum(len(v) > 1 for v in duplicate_groups.values()),
        "gallery_unique_canonical_dna": len(duplicate_groups),
        "test_metrics_computed": False, "retrieval_status": "awaiting_server_query_vectors",
        "numpy_version": np.__version__, "code_sha256": {name: sha256(root / name) for name in NEW_SOURCES},
        "artifact_sha256": artifact_hashes(output),
    }
    write_json(output / "protocol.json", protocol)
    verify_inputs(output)
    if output.is_relative_to(root):
        bundle = output.parent / "server_bundle.zip"
        with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in NEW_SOURCES:
                archive.write(root / name, name)
            for path in sorted(output.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root).as_posix())
        print(f"Server transfer bundle: {bundle}")
    print(f"Prepared {len(queries)} internal test queries and {len(gallery_ids)} gallery BGCs: {output}")


def rank_neighbors(query_ids, query_vectors, gallery_ids, gallery_vectors, catalog, model, k=3):
    """Cosine ranks with deterministic ties; genomic aliases are not self matches."""
    if (len(set(query_ids)) != len(query_ids) or len(set(gallery_ids)) != len(gallery_ids)
            or k < 1 or len(query_vectors) != len(query_ids) or len(gallery_vectors) != len(gallery_ids)):
        raise ValueError("Invalid retrieval dimensions or duplicate IDs")
    query = np.array(query_vectors, dtype=np.float64, copy=True)
    gallery = np.array(gallery_vectors, dtype=np.float64, copy=True)
    if (query.ndim != 2 or gallery.ndim != 2 or query.shape[1] != gallery.shape[1]
            or not np.isfinite(query).all() or not np.isfinite(gallery).all()
            or np.any(np.linalg.norm(query, axis=1) == 0) or np.any(np.linalg.norm(gallery, axis=1) == 0)):
        raise ValueError("Invalid retrieval vectors")
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    scores = query @ gallery.T
    canonical = [catalog[key]["dna_rc_canonical_sha256"] for key in gallery_ids]
    if any(not value for value in canonical + [catalog[key]["dna_rc_canonical_sha256"] for key in query_ids]):
        raise ValueError("Missing canonical DNA identity")
    group_sizes = Counter(canonical)
    matches, exclusions = [], []
    for qi, key in enumerate(query_ids):
        eligible = []
        for gi, match_id in enumerate(gallery_ids):
            reason = ("same_sample_id" if key == match_id else "same_canonical_dna"
                      if catalog[key]["dna_rc_canonical_sha256"] == canonical[gi] else "")
            if reason:
                exclusions.append({"query_id": key, "match_id": match_id, "reason": reason})
            else:
                eligible.append(gi)
        eligible.sort(key=lambda i: (-float(scores[qi, i]), gallery_ids[i]))
        if len(eligible) < k:
            raise ValueError(f"Fewer than {k} eligible matches for {key}")
        for rank, gi in enumerate(eligible[:k], 1):
            candidate = gallery_ids[gi]
            qgroup, cgroup = catalog[key].get("homology_group_id"), catalog[candidate].get("homology_group_id")
            matches.append({"query_rank": qi + 1, "query_id": key, "model": model, "rank": rank,
                            "match_id": candidate, "cosine_similarity": float(np.clip(scores[qi, gi], -1, 1)),
                            "same_homology_group": qgroup == cgroup if qgroup and cgroup else "",
                            "candidate_duplicate_group_size": group_sizes[canonical[gi]]})
    return matches, exclusions


def build(args):
    from scripts.manual_audit_sources import write_review_packet

    inputs, query_export, output = args.inputs.resolve(), args.query_export.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new review directory: {output}")
    protocol = verify_inputs(inputs)
    metadata = read_json(query_export / "metadata.json")
    if (metadata.get("schema") != "manual_retrieval_queries_v1" or metadata.get("status") != "complete"
            or metadata["inputs_protocol_sha256"] != sha256(inputs / "protocol.json")
            or metadata["query_ids"] != protocol["query_ids"] or metadata["query_split"] != "test"
            or metadata["test_metrics_computed"] is not False):
        raise ValueError("Query export does not belong to this fixed audit")
    if not {"head.npz", "lora.npz"} <= set(metadata["artifact_sha256"]):
        raise ValueError("Query export lacks both model artifacts")
    check_artifacts(query_export, metadata["artifact_sha256"])
    catalog = read_json(inputs / "catalog.json")
    matches, all_exclusions = [], []
    for mode in ("head", "lora"):
        model = metadata["models"][mode]
        preflight = model["preflight"]
        if (model["checkpoint_sha256"] != protocol["source_checkpoints"][mode]["sha256"]
                or model["epoch"] != protocol["source_checkpoints"][mode]["epoch"]
                or preflight["status"] != "passed" or not preflight["samples"]
                or not np.isfinite(preflight["max_abs_error"]) or not 0 < preflight["atol"] <= 1e-4
                or preflight["max_abs_error"] > preflight["atol"]):
            raise ValueError("Query/gallery checkpoint or forward preflight mismatch")
        if mode == "lora" and model["model_state_sha256"] != protocol["source_checkpoints"][mode]["model_state_sha256"]:
            raise ValueError("LoRA query/gallery model-state mismatch")
        query_ids, query_vectors = load_vectors(query_export / f"{mode}.npz", protocol["query_ids"])
        gallery_ids, gallery_vectors = load_vectors(inputs / f"gallery_{mode}.npz")
        ranked, exclusions = rank_neighbors(query_ids, query_vectors, gallery_ids, gallery_vectors, catalog, mode)
        matches.extend(ranked)
        all_exclusions.extend({"model": mode, **row} for row in exclusions)
    matches.sort(key=lambda row: (row["query_rank"], row["model"], row["rank"]))
    if len(matches) != 120:
        raise ValueError("Expected exactly 20 queries x 2 models x 3 neighbors")
    output.mkdir(parents=True)
    write_tsv(output / "matches.tsv", matches)
    write_tsv(output / "excluded_self_aliases.tsv", all_exclusions, ["model", "query_id", "match_id", "reason"])
    write_review_packet(output, protocol["query_ids"], matches, catalog, protocol)
    write_json(output / "metadata.json", {
        "schema": "manual_retrieval_review_v1", "status": "complete", "query_count": 20,
        "match_rows": 120, "gallery_count_per_model": 1443,
        "inputs_protocol_sha256": sha256(inputs / "protocol.json"),
        "query_export_metadata_sha256": sha256(query_export / "metadata.json"),
        "query_export_artifact_sha256": metadata["artifact_sha256"],
        "source_checkpoints": protocol["source_checkpoints"],
        "excluded_self_aliases": len(all_exclusions), "manual_judgments": "unfilled",
        "code_sha256": {name: sha256(ROOT / name) for name in NEW_SOURCES},
        "artifact_sha256": artifact_hashes(output),
    })
    print(f"Wrote 20 source-linked cases and 120 matches: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Freeze 20 internal test IDs and existing 1443-vector gallery")
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--benchmark-root", type=Path, default=ROOT.parent / "BGC_retrieve")
    p.add_argument("--head-export", type=Path, default=ROOT / "runs/dna_head_begh_s42_v1")
    p.add_argument("--lora-export", type=Path, default=ROOT / "runs/dna_lora_begh_s42_v1")
    p.add_argument("--output", type=Path, default=DEFAULT_ROOT / "inputs")
    p.add_argument("--seed", type=int, choices=[42], default=42)
    p.set_defaults(func=prepare)
    p = sub.add_parser("export-queries", help="Server: encode only the 20 fixed queries using both best checkpoints")
    p.add_argument("--inputs", type=Path, default=DEFAULT_ROOT / "inputs")
    p.add_argument("--output", type=Path, default=DEFAULT_ROOT / "query_vectors")
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--head-run", type=Path, default=ROOT / "runs/dna_head_s42")
    p.add_argument("--lora-run", type=Path, default=ROOT / "runs/dna_lora_fast_s42")
    p.add_argument("--backbone", type=Path)
    p.add_argument("--device")
    p.set_defaults(func=export_queries)
    p = sub.add_parser("build", help="Local: rank and generate the manual review packet")
    p.add_argument("--inputs", type=Path, default=DEFAULT_ROOT / "inputs")
    p.add_argument("--query-export", type=Path, default=DEFAULT_ROOT / "query_vectors")
    p.add_argument("--output", type=Path, default=DEFAULT_ROOT / "report")
    p.set_defaults(func=build)
    p = sub.add_parser("verify-inputs", help="Verify the portable package without model weights")
    p.add_argument("--inputs", type=Path, default=DEFAULT_ROOT / "inputs")
    p.set_defaults(func=lambda args: print(json.dumps({"status": "passed", "query_ids": verify_inputs(args.inputs)["query_ids"]})))
    args = parser.parse_args()
    args.func(args)


def export_queries(args):
    from dna_training.manual_audit_export import export_queries as export
    export(args.inputs, args.output, args.head_run, args.lora_run, args.project_root,
           backbone=args.backbone, device=args.device)


if __name__ == "__main__":
    main()

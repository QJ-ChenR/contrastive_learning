"""Matched frozen/head GCF diagnostics using the existing benchmark protocol.

No training or model selection happens here. A compatible, verified frozen
cache and an explicitly exported best head are the only vector inputs.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np

from dna_training.common import sha256, write_json, write_tsv
from dna_training.external_inputs import DATASET_COUNTS
from .features import load_features


METRICS = ("v_measure", "ari", "homogeneity", "completeness", "ami", "noise_count",
           "noise_fraction", "native_n_clusters", "evaluation_n_clusters", "assigned_fraction")


def load_head_export(directory, features):
    root = Path(directory).expanduser().resolve()
    metadata = json.loads((root / "metadata.json").read_text())
    if metadata.get("schema") != "esm_head_export_v1" or metadata.get("status") != "complete":
        raise ValueError("Expected a complete ESM head export")
    if metadata.get("mode") != "head" or metadata.get("feature_fingerprint") != features.fingerprint:
        raise ValueError("Head export does not match the frozen feature cache and pooling")
    hashes = metadata.get("artifacts_sha256", {})
    if set(hashes) != {"embeddings.npz", "manifest.tsv"}:
        raise ValueError("Incomplete head export artifacts")
    for name, digest in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256(path) != digest:
            raise ValueError(f"Head export artifact hash mismatch: {name}")
    if hashes["manifest.tsv"] != features.metadata["artifacts_sha256"]["manifest.tsv"]:
        raise ValueError("Projected and frozen sample manifests differ")
    with np.load(root / "embeddings.npz", allow_pickle=False) as data:
        ids = data["ids"].tolist()
        values = data["embeddings"].copy()
    if (ids != features.ids or metadata.get("sample_count") != len(ids)
            or values.shape != (len(ids), metadata.get("dimension"))
            or values.dtype != np.dtype("float32") or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values.astype(np.float64), axis=1), 1, atol=1e-5, rtol=0)):
        raise ValueError("Projected vectors do not match IDs, dimension or unit-vector protocol")
    return metadata, values


def _benchmark_modules(benchmark):
    scripts = benchmark / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        modules = [importlib.import_module(name) for name in (
            "clustering_common", "cluster_fusion", "fusion_features")]
        if any(Path(module.__file__).resolve().parent != scripts for module in modules):
            raise ValueError("A different benchmark checkout is already imported")
        return modules
    finally:
        sys.path.remove(str(scripts))


def compare_begh(feature_dir, head_export, benchmark_root, output):
    """Score all 32 matched conditions for one pooling and training seed."""
    output = Path(output).expanduser().resolve()
    benchmark = Path(benchmark_root).expanduser().resolve()
    head_root = Path(head_export).expanduser().resolve()
    feature_root = Path(feature_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new clustering output: {output}")
    if any(output.is_relative_to(path) for path in (head_root, feature_root, benchmark)):
        raise ValueError("Clustering output overlaps an input directory")
    head_meta = json.loads((head_root / "metadata.json").read_text())
    features = load_features(feature_root, head_meta.get("pooling"))
    head_meta, projected = load_head_export(head_root, features)
    external = [row for row in features.rows if row["split"] == "external_evaluation"]
    if dict(Counter(row["dataset"] for row in external)) != DATASET_COUNTS:
        raise ValueError("Expected all 421 B/E/G/H samples; no cohort intersection is allowed")
    sources = {str(root / name): sha256(root / name)
               for root, meta in ((feature_root, features.metadata), (head_root, head_meta))
               for name in ("metadata.json", *meta["artifacts_sha256"])}
    common, fusion, preprocessing = _benchmark_modules(benchmark)
    code = {str(Path(__file__).resolve()): sha256(__file__)}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename and Path(filename).resolve().parent == benchmark / "scripts":
            code[str(Path(filename).resolve())] = sha256(filename)
    protocol = {
        "schema": "esm_head_begh_clustering_v1", "pooling": head_meta["pooling"],
        "modes": ["frozen", "head"], "conditions": ["raw", "centered_only"],
        "methods": ["average", "hdbscan"],
        "average_cut": "closest true GCF count, then lower threshold; label-informed diagnostic",
        "hdbscan": {"min_cluster_size": 2, "min_samples": 2, "cluster_selection_method": "eom",
                    "metric": "precomputed", "algorithm": "brute", "n_jobs": 1,
                    "alpha": 1.0, "cluster_selection_epsilon": 0.0, "allow_single_cluster": False},
        "noise": "retain native -1; score each noise point as a separate singleton",
        "centering": "per full evaluation dataset and final representation; mean subtraction then L2; transductive",
        "selection": "checkpoint selected by internal validation chemical nDCG; no external selection",
        "scope": "previously inspected external diagnostic; not an untouched blind test",
    }
    started = time.monotonic()
    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)
    metrics, singleton_baselines = [], []
    index = {key: i for i, key in enumerate(features.ids)}
    for dataset in DATASET_COUNTS:
        rows = sorted((dict(row) for row in external if row["dataset"] == dataset),
                      key=lambda row: row["sample_id"])
        for row in rows:
            row["original_bgc_id"] = row.get("original_bgc_id") or row["record_id"]
            row["source_sha256"] = row["gbk_sha256"]
        ids, labels = [r["sample_id"] for r in rows], [r["gcf_raw"] for r in rows]
        positions = [index[key] for key in ids]
        for local_index, (row, cache_index) in enumerate(zip(rows, positions)):
            row["row"] = str(local_index)
            row["cache_row"] = str(cache_index)
        for mode, all_vectors in (("frozen", features.vectors), ("head", projected)):
            unit, distances = common.cosine_distances(all_vectors[positions])
            raw = {"dataset": dataset, "route": "esm2", "ids": ids, "rows": rows, "labels": labels,
                   "vectors": unit, "distances": distances, "source_row_indices": list(range(len(ids))),
                   "condition": "raw", "provenance": {"dimension": unit.shape[1], "mode": mode,
                   "pooling": head_meta["pooling"], "cache_rows": positions,
                   "feature_fingerprint": features.fingerprint,
                   "checkpoint_sha256": head_meta["checkpoint_sha256"] if mode == "head" else None,
                   "annotation_context": features.metadata["annotation_context"]}}
            if mode == "frozen":
                singleton_baselines.append({"dataset": dataset,
                    **common.score_partition(labels, np.arange(len(ids)), distances)})
            for condition in ("raw", "centered_only"):
                bundle = deepcopy(raw) if condition == "raw" else preprocessing.center_bundle(raw)
                # The reused centering routine operates on a complete local
                # dataset matrix. Restore full-cache row provenance for output.
                bundle["source_row_indices"] = positions
                if condition == "centered_only":
                    bundle["provenance"]["centering"]["source_cache_row_indices"] = positions
                bundle["route"] = mode
                bundle["condition"] = condition
                measured, _ = fusion.measure(output / dataset / mode / condition, bundle, output, kind="baseline")
                metrics.extend(dict(row, mode=mode, pooling=head_meta["pooling"]) for row in measured)
    comparison = []
    for head in (row for row in metrics if row["mode"] == "head"):
        frozen = next(row for row in metrics if row["mode"] == "frozen" and all(
            row[key] == head[key] for key in ("dataset", "condition", "method")))
        row = {key: head[key] for key in ("dataset", "condition", "method", "pooling", "sample_count", "true_gcf_count")}
        for metric in METRICS:
            row.update({"frozen_" + metric: frozen[metric], "head_" + metric: head[metric],
                        "delta_head_minus_frozen_" + metric: head[metric] - frozen[metric]})
        comparison.append(row)
    if len(metrics) != 32 or len(comparison) != 16:
        raise ValueError("Incomplete ESM frozen/head comparison matrix")
    common.write_tsv(output / "metrics.tsv", metrics)
    write_tsv(output / "comparison.tsv", comparison)
    write_tsv(output / "singleton_baselines.tsv", singleton_baselines)
    for path, digest in {**sources, **code}.items():
        if sha256(path) != digest:
            raise ValueError(f"Input or clustering code changed during comparison: {path}")
    metadata = {"schema": protocol["schema"], "status": "complete", "conditions": len(metrics),
                "sample_count": len(external), "pooling": head_meta["pooling"],
                "head_epoch": head_meta["best_epoch"], "checkpoint_sha256": head_meta["checkpoint_sha256"],
                "feature_fingerprint": features.fingerprint, "source_sha256": sources, "code_sha256": code,
                "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn")},
                "clustering_seconds": time.monotonic() - started,
                "artifacts_sha256": {path.relative_to(output).as_posix(): sha256(path)
                                      for path in sorted(output.rglob("*")) if path.is_file()}}
    write_json(output / "metadata.json", metadata)
    return metadata

#!/usr/bin/env python3
"""Compare frozen, head and returned LoRA DNA with the fixed B/E/G/H protocol.

Recompute all 48 conditions, requiring the 32 old frozen/head results to agree.
Only a new output directory is written; source runs and benchmark are read-only.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dna_training.common import sha256, write_json, write_tsv
from dna_training.external_export import verify_export
from dna_training.external_inputs import DATASETS, DATASET_COUNTS, load_inputs
from scripts.evaluate_head_begh import feature_root, read_json, read_tsv

MODES = ("frozen", "head", "lora")
CONDITIONS = ("raw", "centered_only")
METHODS = ("average", "hdbscan")
SCORES = ("v_measure", "ari", "homogeneity", "completeness", "ami", "noise_count", "noise_fraction",
          "native_n_clusters", "evaluation_n_clusters", "assigned_fraction")
VERSIONS = ("numpy", "scipy", "scikit-learn", "biopython")


def checked_sources(head, lora, inputs):
    """Check the saved hash chains before loading any vectors."""
    meta = read_json(head / "metadata.json")
    if meta.get("schema") != "head_begh_clustering_v1" or meta.get("status") != "complete":
        raise ValueError("Expected a complete historical head comparison")
    sources = dict(meta["source_sha256"])
    # Keep the original scientific implementation and numerical stack fixed.
    for path, digest in meta["code_sha256"].items():
        if sha256(path) != digest:
            raise ValueError(f"Historical analysis code changed: {path}")
    for package in VERSIONS:
        if importlib.metadata.version(package) != meta["versions"][package]:
            raise ValueError(f"Use the historical {package} version {meta['versions'][package]}")
    for root in (head, lora, inputs):
        manifest = read_json(root / "metadata.json")
        sources[str(root / "metadata.json")] = sha256(root / "metadata.json")
        for name, digest in manifest["artifact_sha256"].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Artifact path escapes input: {name}")
            sources[str(path)] = digest
    prepared = read_json(inputs / "metadata.json")
    sources.update(prepared["source_sha256"])
    for path, digest in sources.items():
        if sha256(path) != digest:
            raise ValueError(f"Source artifact changed: {path}")
    return meta, sources


def compare_reference(original, new, metrics, bundle):
    """Require both geometry and membership, not merely similar scores."""
    errors = {}
    for name in ("unit_vectors.npy", "cosine_distances.npy"):
        before = np.load(original / name, allow_pickle=False)
        after = np.load(new / name, allow_pickle=False)
        np.testing.assert_allclose(before, after, atol=1e-12, rtol=0)
        errors[name] = float(np.max(np.abs(before - after)))
    old_samples = read_tsv(original / "samples.tsv")
    if [(r["sample_id"], r["gcf_raw"]) for r in old_samples] != list(zip(bundle["ids"], bundle["labels"])):
        raise ValueError("Historical evaluation cohort differs")
    checks = []
    for row in metrics:
        method = row["method"]
        old_members = read_tsv(original / method / "clusters.tsv")
        new_members = read_tsv(new / method / "clusters.tsv")
        keys = ("sample_id", "cluster_id") if method == "average" else (
            "sample_id", "cluster_id", "evaluation_cluster_id", "is_noise")
        if [tuple(r[k] for k in keys) for r in old_members] != [tuple(r[k] for k in keys) for r in new_members]:
            raise ValueError("Historical cluster memberships did not reproduce")
        old = read_json(original / method / "metrics.json")
        checked = SCORES + (("threshold", "family_count_error") if method == "average" else ())
        metric_error = max(abs(float(old[k]) - float(row[k])) for k in checked)
        if metric_error > 1e-12:
            raise ValueError("Historical clustering metrics did not reproduce")
        checks.append({"dataset": row["dataset"], "mode": row["mode"], "condition": row["condition"],
                       "method": method, "identical_partition": True, "geometry_max_abs_error": max(errors.values()),
                       "metric_max_abs_error": metric_error})
    return checks


def comparison_rows(metrics):
    keyed = {(r["dataset"], r["mode"], r["condition"], r["method"]): r for r in metrics}
    expected = {(d, m, c, t) for d in DATASETS.values() for m in MODES for c in CONDITIONS for t in METHODS}
    if len(metrics) != 48 or set(keyed) != expected:
        raise ValueError("Incomplete three-way comparison matrix")
    result = []
    for dataset in DATASETS.values():
        for condition in CONDITIONS:
            for method in METHODS:
                modes = {m: keyed[dataset, m, condition, method] for m in MODES}
                base = modes["frozen"]
                row = {k: base[k] for k in ("dataset", "condition", "method", "sample_count", "true_gcf_count")}
                for metric in SCORES:
                    for mode in MODES:
                        row[f"{mode}_{metric}"] = modes[mode][metric]
                    for first, second in (("head", "frozen"), ("lora", "frozen"), ("lora", "head")):
                        row[f"delta_{first}_minus_{second}_{metric}"] = modes[first][metric] - modes[second][metric]
                result.append(row)
    return result


def analyze(args):
    output, head, lora, inputs, benchmark = (
        Path(p).expanduser().resolve() for p in
        (args.output, args.head_reference, args.lora_export, args.inputs, args.benchmark_root))
    if output.exists():
        raise FileExistsError(f"Choose a new comparison directory: {output}")
    if any(output.is_relative_to(p) for p in (head, lora, inputs, benchmark)):
        raise ValueError("Comparison output must be separate from source inputs")
    verified = verify_export(lora, inputs=inputs, head_reference=head)
    prepared, input_meta = load_inputs(inputs)
    old_meta, sources = checked_sources(head, lora, inputs)
    lora_checkpoint = read_json(lora / "checkpoint.json")
    lora_meta = read_json(lora / "metadata.json")
    head_checkpoint = read_json(head / "head_checkpoint.json")
    old_protocol = read_json(head / "protocol.json")
    protocol = {**old_protocol, "schema": "dna_threeway_begh_clustering_v1", "modes": list(MODES),
                "lora_epoch": lora_checkpoint["epoch"], "lora_selection": lora_checkpoint["selection"],
                "primary_contrast": "lora_minus_head", "secondary_contrasts": ["lora_minus_frozen", "head_minus_frozen"],
                "conditions_count": 48, "paired_conditions": 16,
                "reference_policy": "recompute all 32 frozen/head conditions and verify exact memberships and metrics",
                "statistical_unit": "four datasets; 16 correlated settings are not independent replicates"}
    sys.path.insert(0, str(benchmark / "scripts"))
    import clustering_common as common
    from cluster_fusion import measure
    from fusion_features import center_bundle

    bundles = []
    for codes, cohort in ((["B", "E"], "pilot_be_v1"), (["G", "H"], "pilot_gh_reconstructed_v1")):
        bundles.extend(common.load_inputs(argparse.Namespace(
            datasets=codes, routes=["dna_full"], features_root=feature_root(benchmark, codes[0]),
            cohort=benchmark / "data/processed" / cohort / "cohort.tsv", output=output)))
    expected_ids = {row["sample_id"] for row in prepared}
    if len(expected_ids) != 421 or {key for b in bundles for key in b["ids"]} != expected_ids:
        raise ValueError("Native features and prepared LoRA inputs differ")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        write_json(output / "protocol.json", protocol)
        write_json(output / "input_checks.json", {**verified, "server_preflight": read_json(lora / "preflight.json"),
                   "head_checkpoint_sha256": head_checkpoint["checkpoint_sha256"],
                   "lora_checkpoint_sha256": lora_checkpoint["checkpoint_sha256"],
                   "lora_training_code_differences": lora_checkpoint["training_code_differences"],
                   "source_hashes_checked": len(sources)})
        metrics, reference_checks, singleton_rows = [], [], []
        for original in bundles:
            dataset = original["dataset"]
            cohort_rows = [r for r in prepared if r["dataset"] == dataset]
            if ([(r["sample_id"], r["gcf_raw"], r["gbk_sha256"]) for r in cohort_rows]
                    != [(r["sample_id"], r["gcf_raw"], r["source_sha256"]) for r in original["rows"]]):
                raise ValueError("Original native and LoRA cohort labels or DNA source differ")
            singleton_rows.append({"dataset": dataset, **common.score_partition(
                original["labels"], np.arange(len(original["ids"])), original["distances"])})
            for mode in MODES:
                raw = deepcopy(original)
                if mode != "frozen":
                    directory = head if mode == "head" else lora
                    path = directory / "projected" / dataset / "embeddings.npz"
                    with np.load(path, allow_pickle=False) as data:
                        if data["ids"].tolist() != original["ids"]:
                            raise ValueError("Projected vectors do not align with native sample IDs")
                        raw["vectors"], raw["distances"] = common.cosine_distances(data["embeddings"])
                    raw["provenance"].update(dimension=256, representation=mode,
                        native_feature_provenance=deepcopy(original["provenance"]),
                        feature_directory=str(path.parent), projected_sha256=sha256(path),
                        artifact_sha256={"embeddings.npz": sha256(path)},
                        checkpoint_sha256=(head_checkpoint if mode == "head" else lora_checkpoint)["checkpoint_sha256"],
                        checkpoint_epoch=(head_checkpoint if mode == "head" else lora_checkpoint)["epoch"])
                for condition in CONDITIONS:
                    bundle = deepcopy(raw) if condition == "raw" else center_bundle(raw)
                    bundle["condition"], bundle["route"] = condition, mode
                    bundle["provenance"].update(route=mode, condition=condition)
                    directory = output / dataset / mode / condition
                    measured, _ = measure(directory, bundle, output, kind="baseline")
                    for row in measured:
                        row["mode"] = mode
                    metrics.extend(measured)
                    if mode != "lora":
                        reference_checks.extend(compare_reference(head / dataset / mode / condition,
                                                                   directory, measured, bundle))
                    print(f"{dataset}/{mode}/{condition}: " + ", ".join(
                        f"{r['method']} V={r['v_measure']:.6f} ARI={r['ari']:.6f}" for r in measured), flush=True)
        if len(reference_checks) != 32:
            raise ValueError("Not all historical conditions were verified")
        comparison = comparison_rows(metrics)
        common.write_tsv(output / "metrics.tsv", metrics)
        write_tsv(output / "comparison.tsv", comparison)
        common.write_tsv(output / "singleton_baselines.tsv", singleton_rows)
        write_json(output / "reference_checks.json", reference_checks)
        for path, expected in sources.items():
            if sha256(path) != expected:
                raise ValueError(f"A source changed during analysis: {path}")
        code = {str(Path(__file__).resolve()): sha256(__file__)}
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if path and (Path(path).resolve().is_relative_to(benchmark / "scripts")
                         or Path(path).resolve().is_relative_to(ROOT / "dna_training")
                         or Path(path).resolve() == ROOT / "scripts/evaluate_head_begh.py"):
                code[str(Path(path).resolve())] = sha256(path)
        metadata = {"schema": protocol["schema"], "status": "complete", "conditions": len(metrics),
            "paired_conditions": len(comparison), "sample_count": 421, "dataset_counts": DATASET_COUNTS,
            "head_epoch": head_checkpoint["epoch"], "lora_epoch": lora_checkpoint["epoch"],
            "head_checkpoint_sha256": head_checkpoint["checkpoint_sha256"],
            "lora_checkpoint_sha256": lora_checkpoint["checkpoint_sha256"],
            "head_reference": str(head), "lora_export": str(lora), "input_package": str(inputs),
            "benchmark_root": str(benchmark), "source_sha256": sources, "code_sha256": code,
            "versions": {k: importlib.metadata.version(k) for k in VERSIONS},
            "historical_conditions_reproduced": len(reference_checks), "source_hashes_unchanged": True,
            "clustering_seconds": time.monotonic() - started,
            "annotation_context": input_meta.get("annotation_context", {}),
            "artifact_sha256": {p.relative_to(output).as_posix(): sha256(p)
                                for p in sorted(output.rglob("*")) if p.is_file()}}
        write_json(output / "metadata.json", metadata)
        return {k: metadata[k] for k in ("status", "sample_count", "conditions", "paired_conditions",
                                         "historical_conditions_reproduced")}
    except Exception as error:
        write_json(output / "failure.json", {"status": "failed", "error": str(error)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora-export", type=Path, default=ROOT / "runs/dna_lora_begh_s42_v1")
    parser.add_argument("--inputs", type=Path, default=ROOT / "runs/dna_begh_inputs_v1")
    parser.add_argument("--head-reference", type=Path, default=ROOT / "runs/dna_head_begh_s42_v1")
    parser.add_argument("--benchmark-root", type=Path, default=ROOT.parent / "BGC_retrieve")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/dna_threeway_begh_s42_v1")
    args = parser.parse_args(argv)
    print(json.dumps(analyze(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

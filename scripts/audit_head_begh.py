#!/usr/bin/env python3
"""Independently audit exported B/E/G/H head clustering, without model inference.

Only NumPy, SciPy and scikit-learn are used for numerical verification. No
evaluation-pipeline or benchmark-project functions are imported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import HDBSCAN
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             homogeneity_completeness_v_measure)


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"Dataset_B_Divergent": 39, "Dataset_E_MIBiG_BS1": 281,
            "Dataset_G_Planomonospora": 11, "Dataset_H_Reclassification": 90}
METHODS = ("average", "hdbscan")
CONDITIONS = ("raw", "centered_only")
SCORES = ("homogeneity", "completeness", "v_measure", "ari", "ami")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_tsv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def close(actual, expected, description, tolerance=1e-12):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape, f"Shape mismatch: {description}")
    require(np.isfinite(a).all() and np.isfinite(b).all(), f"Nonfinite: {description}")
    error = float(np.max(np.abs(a - b))) if a.size else 0.0
    require(error <= tolerance, f"{description}: max error {error} > {tolerance}")
    return error


def normalized(values):
    values = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    require(np.isfinite(values).all() and np.all(norms > 0), "Invalid vector matrix")
    return values / norms


def distances(unit):
    result = np.clip(1.0 - np.clip(unit @ unit.T, -1.0, 1.0), 0.0, 2.0)
    result = (result + result.T) / 2
    np.fill_diagonal(result, 0.0)
    return result


def canonical(labels, noise=False):
    mapping = {}
    return np.asarray([-1 if noise and int(x) == -1 else mapping.setdefault(int(x), len(mapping))
                       for x in labels], dtype=np.int64)


def scores(truth, labels):
    h, c, v = homogeneity_completeness_v_measure(truth, labels)
    return dict(homogeneity=h, completeness=c, v_measure=v,
                ari=adjusted_rand_score(truth, labels),
                ami=adjusted_mutual_info_score(truth, labels))


def check_scores(metric, truth, labels, prefix=""):
    measured = scores(truth, labels)
    errors = [close(float(metric[prefix + key]), value, f"metric {prefix}{key}")
              for key, value in measured.items()]
    return max(errors)


def members(path, ids, truth):
    rows = read_tsv(path)
    require(len(rows) == len(ids), f"Membership coverage: {path}")
    require([int(r["row"]) for r in rows] == list(range(len(ids))), f"Membership row order: {path}")
    require([r["sample_id"] for r in rows] == ids, f"Membership IDs: {path}")
    require([r["gcf_raw"] for r in rows] == truth, f"Membership labels: {path}")
    return rows, np.asarray([int(r["cluster_id"]) for r in rows])


def audit(output):
    meta = read_json(output / "metadata.json")
    require(meta["status"] == "complete" and meta["conditions"] == 32, "Incomplete run")
    checkpoint = read_json(output / "head_checkpoint.json")
    require(checkpoint["epoch"] == meta["head_epoch"] == 18, "Unexpected selected checkpoint")
    require(checkpoint["checkpoint_sha256"] == meta["head_checkpoint_sha256"], "Checkpoint hash mismatch")
    require(digest(output / "head_weight.npy") == checkpoint["head_weight_sha256"], "Head weight hash mismatch")
    source_hashes = dict(meta["source_sha256"])
    for path, expected in checkpoint["input_sha256"].items():
        require(source_hashes.get(path) == expected, f"Projection source provenance missing: {path}")
    for category, entries in (("source", source_hashes), ("code", meta["code_sha256"])):
        for path, expected in entries.items():
            require(digest(path) == expected, f"Changed {category}: {path}")
    for relative, expected in meta["artifact_sha256"].items():
        require(digest(output / relative) == expected, f"Changed output artifact: {relative}")

    benchmark = Path(meta["benchmark_root"])
    cohort = []
    for group in ("pilot_be_v1", "pilot_gh_reconstructed_v1"):
        cohort += read_tsv(benchmark / "data/processed" / group / "cohort.tsv")
    cohort = {name: sorted([r for r in cohort if r["dataset"] == name], key=lambda r: r["sample_id"])
              for name in DATASETS}
    expected_keys = {(d, m, c, method) for d in DATASETS for m in ("frozen", "head")
                     for c in CONDITIONS for method in METHODS}
    table = read_tsv(output / "metrics.tsv")
    metrics_index = {(r["dataset"], r["mode"], r["condition"], r["method"]): r for r in table}
    require(len(table) == len(metrics_index) == 32 and set(metrics_index) == expected_keys,
            "Missing or duplicate condition")
    references = read_json(output / "reference_checks.json")
    reference_index = {(r["dataset"], r["condition"], r["method"]): r for r in references}
    require(len(references) == len(reference_index) == 16, "Reference coverage mismatch")
    require(set(reference_index) == {(d, c, m) for d in DATASETS for c in CONDITIONS for m in METHODS},
            "Reference condition mismatch")
    weight = np.load(output / "head_weight.npy", allow_pickle=False)
    require(weight.shape == (256, 768) and np.isfinite(weight).all(), "Invalid head weight")
    all_ids, results, projection_errors = set(), [], {}
    max_vector_error = max_distance_error = max_score_error = 0.0
    source_records_checked = cut_rows_checked = membership_rows_checked = 0
    loaded_metrics = {}

    for dataset, count in DATASETS.items():
        rows = cohort[dataset]
        ids, truth = [r["sample_id"] for r in rows], [r["gcf_raw"] for r in rows]
        require(len(ids) == len(set(ids)) == count and not all_ids.intersection(ids), "Cohort ID/count mismatch")
        require(all(label.strip() for label in truth), "Empty GCF label")
        all_ids.update(ids)
        entry = next(e for e in checkpoint["exported"] if e["dataset"] == dataset)
        source = Path(entry["feature_directory"])
        require(source == benchmark / "data/processed" /
                ("features_be_v1" if dataset in list(DATASETS)[:2] else "features_gh_reconstructed_v1") /
                dataset / "dna_full", "Unexpected native feature source")
        for name, expected in entry["artifact_sha256"].items():
            require(digest(source / name) == expected, "Native source artifact changed")
        native_map = {r["bgc_id"]: int(r["row"]) for r in read_tsv(source / "bgc_ids.tsv")}
        require(set(native_map) == set(ids), "Native feature IDs differ")
        native = np.load(source / "embeddings.npy", allow_pickle=False)[[native_map[key] for key in ids]]
        require(native.shape == (count, 768), "Native feature dimensions differ")
        native_meta = read_json(source / "metadata.json")
        for row in rows:
            record = native_meta["records"][row["sample_id"]]
            prepared = benchmark / "data/processed" / (
                "pilot_be_v1" if dataset in list(DATASETS)[:2] else "pilot_gh_reconstructed_v1")
            path = prepared / dataset / "inputs" / (row["sample_id"] + ".gbk")
            require(digest(path) == record["source_sha256"], "Prepared DNA source mismatch")
            require(record["sequence_mode"] == "full" and record["window_count"] == 1
                    and record["forward_pass_count"] == 1, "Incomplete DNA encoding")
            source_records_checked += 1
        projected_path = output / "projected" / dataset / "embeddings.npz"
        require(digest(projected_path) == entry["projected_sha256"], "Projected artifact changed")
        projected = np.load(projected_path, allow_pickle=False)
        require(projected["ids"].tolist() == ids, "Projected ID order mismatch")
        # FP64 reconstruction is independent of the export's FP32 Torch matvecs.
        rebuilt = normalized(native.astype(np.float64) @ weight.astype(np.float64).T)
        projection_errors[dataset] = close(projected["embeddings"], rebuilt,
                                           f"Independent head projection: {dataset}", 2e-6)
        raw_vectors = {"frozen": normalized(native), "head": normalized(projected["embeddings"])}
        for mode, raw in raw_vectors.items():
            for condition in CONDITIONS:
                directory = output / dataset / mode / condition
                actual_rows = read_tsv(directory / "samples.tsv")
                require([r["sample_id"] for r in actual_rows] == ids and
                        [r["gcf_raw"] for r in actual_rows] == truth, "Representation cohort mismatch")
                require([int(r["source_feature_row"]) for r in actual_rows] ==
                        [native_map[key] for key in ids], "Source-row mapping mismatch")
                expected = raw
                if condition == "centered_only":
                    mean = raw.mean(axis=0)
                    close(np.load(directory / "centering_mean.npy", allow_pickle=False), mean,
                          f"Mean must be fitted after final {mode} representation")
                    expected = normalized(raw - mean)
                else:
                    require(not (directory / "centering_mean.npy").exists(), "Unexpected raw centering")
                saved_vectors = np.load(directory / "unit_vectors.npy", allow_pickle=False)
                max_vector_error = max(max_vector_error, close(saved_vectors, expected, "Final vectors"))
                d = np.load(directory / "cosine_distances.npy", allow_pickle=False)
                max_distance_error = max(max_distance_error, close(d, distances(expected), "Cosine geometry"))
                for method in METHODS:
                    md = directory / method
                    metric = read_json(md / "metrics.json")
                    loaded_metrics[dataset, mode, condition, method] = metric
                    require(metric["sample_count"] == count and metric["true_gcf_count"] == len(set(truth)),
                            "Metric cohort counts differ")
                    member_rows, native_labels = members(md / "clusters.tsv", ids, truth)
                    membership_rows_checked += count
                    if method == "average":
                        tree = linkage(squareform(d, checks=False), method="average", optimal_ordering=False)
                        close(np.load(md / "linkage.npy", allow_pickle=False), tree, "Average linkage")
                        grid = np.unique(np.r_[0.0, tree[:, 2]])
                        cuts = read_tsv(md / "cuts.tsv")
                        require(len(cuts) == len(grid), "Average cut-grid coverage mismatch")
                        choices = []
                        for i, (cut, threshold) in enumerate(zip(cuts, grid)):
                            labels = canonical(fcluster(tree, t=float(threshold), criterion="distance"))
                            k = len(set(labels.tolist()))
                            require(cut["run_id"] == f"cut_{i:04d}" and int(cut["n_clusters"]) == k
                                    and int(cut["true_gcf_count"]) == len(set(truth)), "Average cut row mismatch")
                            close(float(cut["threshold"]), threshold, "Average cut threshold")
                            choices.append((abs(k - len(set(truth))), float(threshold), i, labels))
                        chosen = min(choices, key=lambda value: value[:2])
                        require([i for i, r in enumerate(cuts) if r["selected"].lower() == "true"] == [chosen[2]],
                                "Average selected cut is not nearest true K with lower-threshold tie break")
                        require(metric["run_id"] == f"cut_{chosen[2]:04d}", "Average run ID mismatch")
                        close(metric["threshold"], chosen[1], "Selected threshold")
                        require(np.array_equal(native_labels, chosen[3]), "Average memberships differ")
                        evaluation = native_labels
                        cut_rows_checked += len(cuts)
                    else:
                        require((metric["min_cluster_size"], metric["min_samples"],
                                 metric["cluster_selection_method"]) == (2, 2, "eom"), "HDBSCAN settings differ")
                        fitted = HDBSCAN(min_cluster_size=2, min_samples=2, metric="precomputed",
                            algorithm="brute", copy=True, n_jobs=1, alpha=1.0,
                            cluster_selection_epsilon=0.0, allow_single_cluster=False,
                            cluster_selection_method="eom").fit(d)
                        require(np.array_equal(native_labels, canonical(fitted.labels_, noise=True)),
                                "Independent HDBSCAN memberships differ")
                        close([float(r["membership_strength"]) for r in member_rows],
                              fitted.probabilities_, "HDBSCAN strengths")
                        noise = native_labels == -1
                        require([int(r["is_noise"]) for r in member_rows] == noise.astype(int).tolist(),
                                "Noise flags differ")
                        evaluation = native_labels.copy()
                        k = len(set(native_labels[~noise].tolist()))
                        evaluation[noise] = np.arange(k, k + int(noise.sum()))
                        require(np.array_equal(evaluation, [int(r["evaluation_cluster_id"]) for r in member_rows]),
                                "Noise was not replaced with distinct evaluation singletons")
                        require(metric["noise_count"] == int(noise.sum()) and metric["native_n_clusters"] == k
                                and metric["evaluation_n_clusters"] == len(set(evaluation.tolist())),
                                "HDBSCAN counts differ")
                        close(metric["noise_fraction"], float(noise.mean()), "Noise fraction")
                        max_score_error = max(max_score_error, check_scores(metric, truth, evaluation, "full_"))
                        if np.any(~noise):
                            max_score_error = max(max_score_error, check_scores(metric,
                                np.asarray(truth)[~noise], native_labels[~noise], "assigned_"))
                        else:
                            require(all(metric["assigned_" + key] is None for key in SCORES),
                                    "All-noise assigned-only scores should be undefined")
                    max_score_error = max(max_score_error, check_scores(metric, truth, evaluation))
                    top = metrics_index[dataset, mode, condition, method]
                    for key in (*SCORES, "noise_fraction", "native_n_clusters", "evaluation_n_clusters"):
                        close(float(top[key]), metric[key], f"Top-level metrics: {key}")
                    if mode == "frozen":
                        ref = reference_index[dataset, condition, method]
                        expected_ref = benchmark / "data/processed" / (
                            "fusion_clustering_v1" if condition == "raw" else "fusion_centered_clustering_v1") / dataset / "dna_full"
                        require(Path(ref["reference_directory"]) == expected_ref, "Wrong frozen baseline source")
                        close(np.load(expected_ref / "cosine_distances.npy", allow_pickle=False), d,
                              "Historical frozen geometry")
                        _, old_labels = members(expected_ref / method / "clusters.tsv", ids, truth)
                        require(np.array_equal(old_labels, native_labels), "Historical frozen memberships differ")
                        old_metric = read_json(expected_ref / method / "metrics.json")
                        for key in (*SCORES, "noise_fraction"):
                            close(metric[key], old_metric[key], f"Historical frozen metric: {key}")
                    results.append({"dataset": dataset, "mode": mode, "condition": condition,
                                    "method": method, "sample_count": count, "status": "passed"})

    require(len(all_ids) == 421 and len(results) == 32, "Final coverage mismatch")
    external = {r["sample_id"] for r in read_tsv(ROOT / "data/processed/dna_homology_search_v1/sequence_manifest.tsv")
                if r["role"] == "external_evaluation"}
    require(all_ids == external, "External isolation cohort differs")
    groups = read_tsv(ROOT / "data/processed/dna_homology_split_v1/homology_groups.tsv")
    require(not any(int(r["external_count"]) and r["split"] in ("train", "validation", "test")
                    for r in groups), "External homology component entered internal split")
    comparisons = read_tsv(output / "comparison.tsv")
    require(len(comparisons) == 16 and len({(r["dataset"], r["condition"], r["method"])
                                         for r in comparisons}) == 16, "Comparison coverage differs")
    for row in comparisons:
        for key in ("v_measure", "ari", "homogeneity", "completeness", "noise_fraction",
                    "native_n_clusters", "evaluation_n_clusters", "assigned_fraction"):
            values = [loaded_metrics[row["dataset"], mode, row["condition"], row["method"]][key]
                      for mode in ("frozen", "head")]
            for prefix, value in zip(("frozen_", "head_", "delta_"), (*values, values[1] - values[0])):
                close(float(row[prefix + key]), value, "Comparison value/delta")
    for path, expected in source_hashes.items():
        require(digest(path) == expected, f"Source changed during audit: {path}")
    return {"schema": "head_begh_independent_audit_v1", "status": "passed", "sample_count": 421,
            "conditions_verified": len(results), "frozen_reference_conditions_verified": len(references),
            "source_hashes_verified": len(source_hashes), "source_hashes_unchanged": True,
            "code_hashes_verified": len(meta["code_sha256"]),
            "output_hashes_verified": len(meta["artifact_sha256"]),
            "source_records_verified": source_records_checked, "membership_rows_verified": membership_rows_checked,
            "average_cut_rows_verified": cut_rows_checked, "projection_max_abs_errors": projection_errors,
            "projection_tolerance": 2e-6, "final_vector_max_abs_error": max_vector_error,
            "cosine_distance_max_abs_error": max_distance_error, "metric_max_abs_error": max_score_error,
            "independent_clustering_refits": {"average": 16, "hdbscan": 16},
            "centering_scope_verified": "each final dataset/mode representation after projection and row L2",
            "noise_policy_verified": "native -1 retained; distinct singleton per noise observation for full metrics",
            "average_cut_verified": "all distinct heights plus zero; nearest true K; ties use lower threshold",
            "versions": {k: importlib.metadata.version(k) for k in ("numpy", "scipy", "scikit-learn")},
            "audit_script_sha256": digest(__file__), "run_metadata_sha256": digest(output / "metadata.json"),
            "checks": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/dna_head_begh_s42_v1")
    args = parser.parse_args()
    result = audit(args.output.resolve())
    with (args.output / "audit.json").open("x") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

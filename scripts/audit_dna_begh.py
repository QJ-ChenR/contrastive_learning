#!/usr/bin/env python3
"""Independently audit the fixed frozen/head/LoRA B/E/G/H comparison.

No analysis-pipeline functions, model inference, or clustering parameter search
are used. Only audit.json is written, after every check has passed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import HDBSCAN
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             homogeneity_completeness_v_measure)


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"Dataset_B_Divergent": 39, "Dataset_E_MIBiG_BS1": 281,
            "Dataset_G_Planomonospora": 11, "Dataset_H_Reclassification": 90}
MODES = ("frozen", "head", "lora")
CONDITIONS = ("raw", "centered_only")
METHODS = ("average", "hdbscan")
SCORES = ("homogeneity", "completeness", "v_measure", "ari", "ami")
COMPARISONS = (*SCORES, "noise_count", "noise_fraction", "native_n_clusters",
               "evaluation_n_clusters", "assigned_fraction")
HDBSCAN_SETTINGS = dict(min_cluster_size=2, min_samples=2, metric="precomputed",
                       algorithm="brute", n_jobs=1, alpha=1.0,
                       cluster_selection_epsilon=0.0, allow_single_cluster=False,
                       cluster_selection_method="eom")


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
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_tsv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def close(actual, expected, message, tolerance=1e-12):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape, f"Shape mismatch: {message}")
    require(np.isfinite(a).all() and np.isfinite(b).all(), f"Nonfinite: {message}")
    error = float(np.max(np.abs(a - b))) if a.size else 0.0
    require(error <= tolerance, f"{message}: {error} > {tolerance}")
    return error


def normalized(values):
    values = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    require(np.isfinite(values).all() and np.all(norms > 0), "Invalid source vectors")
    return values / norms


def distances(unit):
    result = np.clip(1 - np.clip(unit @ unit.T, -1, 1), 0, 2)
    result = (result + result.T) / 2
    np.fill_diagonal(result, 0)
    return result


def canonical(labels, noise=False):
    mapping = {}
    return np.asarray([-1 if noise and int(x) == -1 else mapping.setdefault(int(x), len(mapping))
                       for x in labels], dtype=np.int64)


def score(truth, predicted):
    h, c, v = homogeneity_completeness_v_measure(truth, predicted)
    return dict(homogeneity=h, completeness=c, v_measure=v,
                ari=adjusted_rand_score(truth, predicted),
                ami=adjusted_mutual_info_score(truth, predicted))


def score_error(saved, truth, predicted, prefix=""):
    return max(close(float(saved[prefix + key]), value, f"Score {prefix}{key}")
               for key, value in score(truth, predicted).items())


def members(path, ids, truth):
    rows = read_tsv(path)
    require([int(r["row"]) for r in rows] == list(range(len(ids))), f"Member rows: {path}")
    require([r["sample_id"] for r in rows] == ids, f"Member IDs: {path}")
    require([r["gcf_raw"] for r in rows] == truth, f"Member labels: {path}")
    return rows, np.asarray([int(r["cluster_id"]) for r in rows])


def check_hashes(root, metadata):
    for relative, expected in metadata["artifact_sha256"].items():
        path = (root / relative).resolve()
        require(not Path(relative).is_absolute() and path.is_relative_to(root.resolve()),
                f"Escaping artifact path: {relative}")
        require(digest(path) == expected, f"Changed artifact: {path}")


def audit(run):
    meta = read_json(run / "metadata.json")
    metadata_hash = digest(run / "metadata.json")
    require(meta["schema"] == "dna_threeway_begh_clustering_v1" and meta["status"] == "complete"
            and meta["conditions"] == 48 and meta["sample_count"] == 421
            and meta["paired_conditions"] == 16 and meta["dataset_counts"] == DATASETS
            and not (run / "failure.json").exists(), "Incomplete or incompatible comparison")
    for group in ("source_sha256", "code_sha256"):
        for path, expected in meta[group].items():
            require(digest(path) == expected, f"Changed {group}: {path}")
    check_hashes(run, meta)
    protocol = read_json(run / "protocol.json")
    require(protocol["modes"] == list(MODES) and protocol["conditions"] == list(CONDITIONS)
            and protocol["clustering"] == list(METHODS)
            and protocol["hdbscan"] == HDBSCAN_SETTINGS and protocol["no_new_training"] is True,
            "Protocol settings differ")
    benchmark, head, lora, inputs = (Path(meta[key]) for key in
                                     ("benchmark_root", "head_reference", "lora_export", "input_package"))
    head_meta, lora_meta, input_meta = (read_json(p / "metadata.json") for p in (head, lora, inputs))
    for path, saved in ((head, head_meta), (lora, lora_meta), (inputs, input_meta)):
        require(saved["status"] == "complete", f"Incomplete source: {path}")
        check_hashes(path, saved)
    hcp, lcp = read_json(head / "head_checkpoint.json"), read_json(lora / "checkpoint.json")
    require(hcp["epoch"] == lcp["epoch"] == meta["head_epoch"] == meta["lora_epoch"] == 18,
            "Wrong selected epoch")
    require(hcp["checkpoint_sha256"] == meta["head_checkpoint_sha256"]
            and lcp["checkpoint_sha256"] == meta["lora_checkpoint_sha256"], "Checkpoint identity differs")
    require(lcp["training_signature"]["input"] == input_meta["training_cohort_fingerprint"],
            "LoRA training/input fingerprint mismatch")
    for mode, cp in (("head", hcp), ("lora_fast", lcp)):
        require(digest(ROOT / "runs" / f"dna_{mode}_s42" / "best.pt") == cp["checkpoint_sha256"],
                f"Local selected checkpoint differs: {mode}")
    for name, checksum in lcp["run_artifact_sha256"].items():
        require(digest(ROOT / "runs/dna_lora_fast_s42" / name) == checksum,
                f"LoRA training artifact differs: {name}")
    require(lcp["loaded_lora_modules"] == len(lcp["model"]["lora_target_modules"]) == 44,
            "Unexpected LoRA target coverage")
    preflight = read_json(lora / "preflight.json")
    require(preflight["status"] == "passed" and len(preflight["samples"]) == 4,
            "Missing validation reload evidence")
    close(preflight["max_abs_error"], max(r["max_abs_error"] for r in preflight["samples"]),
          "Preflight maximum")
    require(0 < preflight["atol"] <= 1e-4 and all(
        np.isfinite(r["max_abs_error"]) and 0 <= r["max_abs_error"] <= preflight["atol"]
        for r in preflight["samples"]), "Failed preflight")
    prepared = read_tsv(inputs / "manifest.tsv")
    require(prepared == read_tsv(lora / "samples.tsv"), "LoRA input manifest differs")
    require(len(prepared) == len({r["sample_id"] for r in prepared}) == 421
            and Counter(r["dataset"] for r in prepared) == DATASETS, "Input IDs/counts differ")
    isolated = {r["sample_id"] for r in read_tsv(ROOT / "data/processed/dna_homology_search_v1/sequence_manifest.tsv")
                if r["role"] == "external_evaluation"}
    require(isolated == {r["sample_id"] for r in prepared}, "Homology-isolated cohort differs")
    groups = read_tsv(ROOT / "data/processed/dna_homology_split_v1/homology_groups.tsv")
    require(not any(int(r["external_count"]) and r["split"] in ("train", "validation", "test")
                    for r in groups), "External homology group entered internal split")
    table = read_tsv(run / "metrics.tsv")
    indexed = {(r["dataset"], r["mode"], r["condition"], r["method"]): r for r in table}
    expected_keys = {(d, m, c, t) for d in DATASETS for m in MODES for c in CONDITIONS for t in METHODS}
    require(len(table) == len(indexed) == 48 and set(indexed) == expected_keys, "Condition coverage differs")
    references = read_json(run / "reference_checks.json")
    ref_index = {(r["dataset"], r["mode"], r["condition"], r["method"]): r for r in references}
    require(len(references) == len(ref_index) == 32 and set(ref_index) == {
        key for key in expected_keys if key[1] != "lora"}, "Historical reference coverage differs")
    singletons = read_tsv(run / "singleton_baselines.tsv")
    singleton_index = {r["dataset"]: r for r in singletons}
    require(len(singletons) == 4 and set(singleton_index) == set(DATASETS), "Singleton reference coverage differs")
    weight = np.load(head / "head_weight.npy", allow_pickle=False)
    require(weight.shape == (256, 768) and np.isfinite(weight).all(), "Head weight shape/values differ")
    require(digest(head / "head_weight.npy") == hcp["head_weight_sha256"], "Head weight hash differs")
    max_vector_error = max_distance_error = max_score_error = max_reference_error = 0.0
    membership_count = cut_count = 0
    projection_errors, loaded_metrics, results = {}, {}, []
    for dataset, count in DATASETS.items():
        rows = [r for r in prepared if r["dataset"] == dataset]
        ids, truth = [r["sample_id"] for r in rows], [r["gcf_raw"] for r in rows]
        require(ids == sorted(ids) and all(t.strip() for t in truth), "Unsorted IDs or empty GCF labels")
        feature_dir = benchmark / "data/processed" / (
            "features_be_v1" if dataset in list(DATASETS)[:2] else "features_gh_reconstructed_v1") / dataset / "dna_full"
        mapping = read_tsv(feature_dir / "bgc_ids.tsv")
        require(len(mapping) == count and {r["bgc_id"] for r in mapping} == set(ids), "Native feature coverage differs")
        native_map = {r["bgc_id"]: int(r["row"]) for r in mapping}
        require(set(native_map.values()) == set(range(count)), "Native feature row mapping differs")
        native = np.load(feature_dir / "embeddings.npy", allow_pickle=False)[[native_map[key] for key in ids]]
        require(native.dtype == np.float32 and native.shape == (count, 768), "Native feature shape/dtype differs")
        native_meta = read_json(feature_dir / "metadata.json")
        for row in rows:
            source = native_meta["records"][row["sample_id"]]
            require(source["source_sha256"] == row["gbk_sha256"] and source["sequence_mode"] == "full"
                    and source["window_count"] == source["forward_pass_count"] == 1, "Native DNA source/mode differs")
        raw_vectors = {"frozen": normalized(native)}
        for mode, source_root in (("head", head), ("lora", lora)):
            with np.load(source_root / "projected" / dataset / "embeddings.npz", allow_pickle=False) as data:
                require(set(data.files) == {"ids", "embeddings"} and data["ids"].tolist() == ids,
                        f"Projected ID order differs: {mode}/{dataset}")
                values = data["embeddings"]
                require(values.dtype == np.float32 and values.shape == (count, 256), "Projected dtype/shape differs")
                close(np.linalg.norm(values.astype(float), axis=1), np.ones(count), "Projected norms", 1e-5)
                if mode == "head":
                    projection_errors[dataset] = close(values, normalized(native.astype(float) @ weight.astype(float).T),
                                                        "Independent head projection", 2e-6)
                raw_vectors[mode] = normalized(values)
        baseline = singleton_index[dataset]
        max_score_error = max(max_score_error, score_error(baseline, truth, np.arange(count)))
        require(all(int(baseline[k]) == count for k in ("sample_count", "n_clusters", "n_singleton_clusters"))
                and float(baseline["singleton_sample_fraction"]) == 1 and float(baseline["coverage"]) == 1
                and int(baseline["true_gcf_count"]) == len(set(truth)), "Singleton reference counts differ")
        for mode, raw in raw_vectors.items():
            for condition in CONDITIONS:
                directory = run / dataset / mode / condition
                sample_rows = read_tsv(directory / "samples.tsv")
                require([(r["sample_id"], r["gcf_raw"], r["source_sha256"]) for r in sample_rows]
                        == [(r["sample_id"], r["gcf_raw"], r["gbk_sha256"]) for r in rows], "Representation identity differs")
                require([int(r["source_feature_row"]) for r in sample_rows] == [native_map[key] for key in ids],
                        "Representation source row differs")
                expected = raw
                if condition == "centered_only":
                    mean = raw.mean(axis=0)
                    max_vector_error = max(max_vector_error, close(np.load(directory / "centering_mean.npy"), mean,
                                                                  "Mean fitted after final representation"))
                    expected = normalized(raw - mean)
                else:
                    require(not (directory / "centering_mean.npy").exists(), "Unexpected raw centering")
                unit = np.load(directory / "unit_vectors.npy", allow_pickle=False)
                max_vector_error = max(max_vector_error, close(unit, expected, "Final vectors"))
                d = np.load(directory / "cosine_distances.npy", allow_pickle=False)
                max_distance_error = max(max_distance_error, close(d, distances(expected), "Cosine distances"))
                for method in METHODS:
                    key = (dataset, mode, condition, method)
                    md = directory / method
                    metric = read_json(md / "metrics.json")
                    loaded_metrics[key] = metric
                    require(metric["sample_count"] == count and metric["true_gcf_count"] == len(set(truth))
                            and metric["route"] == mode and metric["condition"] == condition
                            and metric["dimension"] == (768 if mode == "frozen" else 256), "Metric identity differs")
                    member_rows, labels = members(md / "clusters.tsv", ids, truth)
                    require(all(r["run_id"] == metric["run_id"] for r in member_rows), "Membership run ID differs")
                    membership_count += count
                    if method == "average":
                        tree = linkage(squareform(d, checks=False), method="average", optimal_ordering=False)
                        close(np.load(md / "linkage.npy", allow_pickle=False), tree, "Average linkage")
                        cuts, grid = read_tsv(md / "cuts.tsv"), np.unique(np.r_[0.0, tree[:, 2]])
                        require(len(cuts) == len(grid), "Average threshold grid differs")
                        choices = []
                        for i, (cut, threshold) in enumerate(zip(cuts, grid)):
                            fitted = canonical(fcluster(tree, t=float(threshold), criterion="distance"))
                            k = len(set(fitted))
                            require(cut["run_id"] == f"cut_{i:04d}" and int(cut["n_clusters"]) == k
                                    and int(cut["true_gcf_count"]) == len(set(truth)), "Average cut row differs")
                            close(float(cut["threshold"]), threshold, "Average cut threshold")
                            choices.append((abs(k - len(set(truth))), float(threshold), i, fitted))
                        chosen = min(choices, key=lambda x: x[:2])
                        require([i for i, cut in enumerate(cuts) if cut["selected"].lower() == "true"] == [chosen[2]]
                                and metric["run_id"] == f"cut_{chosen[2]:04d}", "Average cut selection differs")
                        close(metric["threshold"], chosen[1], "Selected threshold")
                        require(np.array_equal(labels, chosen[3]), "Independent average membership differs")
                        sizes = Counter(labels.tolist())
                        require(metric["native_n_clusters"] == metric["evaluation_n_clusters"] == len(sizes)
                                and metric["family_count_error"] == chosen[0]
                                and metric["n_singleton_clusters"] == sum(n == 1 for n in sizes.values()),
                                "Average cluster counts differ")
                        close(metric["singleton_sample_fraction"], sum(n == 1 for n in sizes.values()) / count,
                              "Average singleton fraction")
                        require(metric["noise_count"] == 0 and metric["noise_fraction"] == 0
                                and metric["assigned_fraction"] == 1, "Average coverage differs")
                        evaluation = labels
                        cut_count += len(cuts)
                    else:
                        require((metric["min_cluster_size"], metric["min_samples"], metric["cluster_selection_method"])
                                == (2, 2, "eom"), "HDBSCAN settings differ")
                        fitted = HDBSCAN(**HDBSCAN_SETTINGS, copy=True).fit(d)
                        require(np.array_equal(labels, canonical(fitted.labels_, noise=True)), "Independent HDBSCAN membership differs")
                        close([float(r["membership_strength"]) for r in member_rows], fitted.probabilities_, "HDBSCAN strengths")
                        noise = labels == -1
                        k = len(set(labels[~noise]))
                        evaluation = labels.copy()
                        evaluation[noise] = np.arange(k, k + int(noise.sum()))
                        require([int(r["is_noise"]) for r in member_rows] == noise.astype(int).tolist()
                                and np.array_equal(evaluation, [int(r["evaluation_cluster_id"]) for r in member_rows]),
                                "Noise must remain -1 natively and become distinct evaluation singletons")
                        require(metric["noise_count"] == int(noise.sum()) and metric["native_n_clusters"] == k
                                and metric["evaluation_n_clusters"] == len(set(evaluation))
                                and metric["assigned_count"] == int((~noise).sum()), "HDBSCAN counts differ")
                        close(metric["noise_fraction"], float(noise.mean()), "Noise fraction")
                        close(metric["assigned_fraction"], float((~noise).mean()), "Assigned fraction")
                        max_score_error = max(max_score_error, score_error(metric, truth, evaluation, "full_"))
                        if np.any(~noise):
                            max_score_error = max(max_score_error, score_error(metric, np.asarray(truth)[~noise], labels[~noise], "assigned_"))
                            require(metric["assigned_true_gcf_count"] == len(set(np.asarray(truth)[~noise])), "Assigned GCF count differs")
                        else:
                            require(all(metric["assigned_" + name] is None for name in SCORES), "All-noise scores must be undefined")
                    max_score_error = max(max_score_error, score_error(metric, truth, evaluation))
                    for name in COMPARISONS:
                        close(float(indexed[key][name]), metric[name], f"Top-level metric: {name}")
                    if mode != "lora":
                        old_dir = head / dataset / mode / condition
                        old_error = max(close(np.load(old_dir / name), np.load(directory / name), "Historical geometry")
                                        for name in ("unit_vectors.npy", "cosine_distances.npy"))
                        old_members, old_labels = members(old_dir / method / "clusters.tsv", ids, truth)
                        require(np.array_equal(old_labels, labels), "Historical partition differs")
                        if method == "hdbscan":
                            require([r["evaluation_cluster_id"] for r in old_members] == [r["evaluation_cluster_id"] for r in member_rows],
                                    "Historical noise-singleton partition differs")
                        old_metric = read_json(old_dir / method / "metrics.json")
                        old_metric_error = max(close(metric[name], old_metric[name], "Historical metric") for name in COMPARISONS)
                        ref = ref_index[key]
                        require(ref["identical_partition"] is True, "Historical partition status differs")
                        close(ref["geometry_max_abs_error"], old_error, "Historical geometry report")
                        close(ref["metric_max_abs_error"], old_metric_error, "Historical metric report")
                        max_reference_error = max(max_reference_error, old_error, old_metric_error)
                    results.append(dict(dataset=dataset, mode=mode, condition=condition, method=method, status="passed"))
    comparisons = read_tsv(run / "comparison.tsv")
    require(len(comparisons) == len({(r["dataset"], r["condition"], r["method"]) for r in comparisons}) == 16,
            "Wide comparison coverage differs")
    comparison_values = 0
    for row in comparisons:
        values = {mode: loaded_metrics[row["dataset"], mode, row["condition"], row["method"]] for mode in MODES}
        require(int(row["sample_count"]) == values["frozen"]["sample_count"]
                and int(row["true_gcf_count"]) == values["frozen"]["true_gcf_count"], "Comparison cohort differs")
        for name in COMPARISONS:
            for mode in MODES:
                close(float(row[f"{mode}_{name}"]), values[mode][name], "Comparison metric")
            for first, second in (("head", "frozen"), ("lora", "frozen"), ("lora", "head")):
                close(float(row[f"delta_{first}_minus_{second}_{name}"]), values[first][name] - values[second][name], "Comparison delta")
            comparison_values += 6
    for path, expected in meta["source_sha256"].items():
        require(digest(path) == expected, f"Source changed during audit: {path}")
    require(digest(run / "metadata.json") == metadata_hash, "Comparison metadata changed during audit")
    return dict(schema="dna_threeway_begh_independent_audit_v1", status="passed", sample_count=421,
                conditions_verified=len(results), historical_conditions_verified=32,
                source_hashes_verified=len(meta["source_sha256"]), source_hashes_unchanged=True,
                code_hashes_verified=len(meta["code_sha256"]), output_hashes_verified=len(meta["artifact_sha256"]),
                independent_clustering_refits={"average": 24, "hdbscan": 24},
                membership_rows_verified=membership_count, average_cut_rows_verified=cut_count,
                comparison_rows_verified=len(comparisons), comparison_values_verified=comparison_values,
                singleton_baselines_verified=4, head_projection_max_abs_errors=projection_errors,
                head_projection_tolerance=2e-6, final_vector_max_abs_error=max_vector_error,
                cosine_distance_max_abs_error=max_distance_error, metric_max_abs_error=max_score_error,
                historical_max_abs_error=max_reference_error,
                centering_scope="mean of each final unit representation by dataset; L2 residuals; transductive",
                noise_policy="retain native -1; distinct evaluation singleton per noise point",
                average_cut="all distinct heights plus zero; nearest true GCF count, lower threshold breaks ties",
                limits=["No local backbone inference; server reload evidence and selected checkpoint hashes checked",
                        "Average true-K selection is label-informed; four datasets and correlated settings do not establish significance",
                        "GCF labels are auxiliary biological diagnostics; original needs_review annotation status retained"],
                versions={name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn")},
                audit_script_sha256=digest(__file__), run_metadata_sha256=metadata_hash, checks=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/dna_threeway_begh_s42_v1")
    args = parser.parse_args(argv)
    run = args.run_dir.expanduser().resolve()
    result = audit(run)
    with tempfile.NamedTemporaryFile("w", dir=run, prefix=".audit-", suffix=".json", delete=False,
                                     encoding="utf-8") as handle:
        temporary = Path(handle.name)
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    try:
        temporary.replace(run / "audit.json")
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({key: value for key, value in result.items() if key != "checks"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

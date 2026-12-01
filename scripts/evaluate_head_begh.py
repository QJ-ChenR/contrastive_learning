#!/usr/bin/env python3
"""Evaluate the fixed chemical-validation head on the existing B/E/G/H cohort.

Two stages keep the existing Torch and clustering environments separate. The
benchmark repository is read-only; all derived artifacts go to a new run folder.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"B": "Dataset_B_Divergent", "E": "Dataset_E_MIBiG_BS1",
            "G": "Dataset_G_Planomonospora", "H": "Dataset_H_Reclassification"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    with Path(path).open("x") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def read_tsv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def feature_root(benchmark, code):
    return benchmark / "data/processed" / ("features_be_v1" if code in "BE"
                                           else "features_gh_reconstructed_v1")


def check_encoder(extractor, model):
    for key in ("checkpoint_files", "config_sha256", "tokenizer_files", "special_token_ids",
                "sequence_mode", "max_tokens", "dtype", "attention_backend"):
        if extractor[key] != model[key]:
            raise ValueError(f"Encoder identity mismatch: {key}")
    if (extractor["embedding_dim"] != model["hidden_size"]
            or extractor["pooling"] != "token_mean"
            or extractor["normalization"] != "L2_after_full_sequence_content_mean"
            or extractor["window_policy"] != "full_sequence_single_forward"
            or extractor["unknown_token_policy"] != "retain_in_pooling_and_report_tokens_and_bases"
            or extractor["reverse_complement_policy"] != "input_orientation_only"
            or extractor["automatic_window_fallback"] or extractor["config_length_enforced"]
            or model["pooling"] != "content_token_mean_including_UNK_excluding_CLS_SEP_PAD"
            or model["projection"] != "linear_without_bias"):
        raise ValueError("Incompatible frozen extraction/projection semantics")


def project_cpu(base, weight):
    import torch
    # Match the row-at-a-time head inference path, with FP32 CPU arithmetic.
    with torch.no_grad():
        projected = torch.stack([torch.nn.functional.linear(torch.from_numpy(x.copy()), weight)
                                 for x in base])
        norms = torch.linalg.vector_norm(projected, dim=-1, keepdim=True)
        if not torch.isfinite(projected).all() or torch.any(norms <= 0):
            raise ValueError("Nonfinite or zero projected vector; no samples removed")
        return (projected / norms).numpy()


def export_head(args):
    import torch
    torch.set_num_threads(1)
    output, run = args.output.resolve(), args.run_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    inputs = {str(run / name): digest(run / name) for name in
              ("best.pt", "run.json", "summary.json", "config.json", "history.json",
               "base_features.npz", "validation/embeddings.npz")}
    model_run = read_json(run / "run.json")
    summary = read_json(run / "summary.json")
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if (summary["mode"] != "head" or summary["status"] != "completed"
            or state["epoch"] != summary["best_epoch"]
            or state["signature"] != model_run["signature"]
            or state["model"]["identity"]["mode"] != "head"
            or state["model"]["adapters"] or set(state["model"]["head"]) != {"weight"}):
        raise ValueError("Head checkpoint identity or selection mismatch")
    weight = state["model"]["head"]["weight"].float().contiguous()
    if weight.shape != (256, 768) or not torch.isfinite(weight).all():
        raise ValueError("Expected a finite 256 x 768 head")
    cached = np.load(run / "base_features.npz", allow_pickle=False)
    validation = np.load(run / "validation/embeddings.npz", allow_pickle=False)
    ids = validation["gallery_ids"].tolist() + validation["query_ids"].tolist()
    if cached["ids"].tolist() != ids:
        raise ValueError("Training cache/validation identity mismatch")
    rebuilt = project_cpu(cached["embeddings"], weight)
    saved = np.concatenate((validation["gallery_embeddings"], validation["query_embeddings"]))
    error = float(np.max(np.abs(rebuilt - saved)))
    if error > 1e-5:
        raise ValueError(f"CPU head fails validation-vector reconstruction: {error}")
    output.mkdir(parents=True)
    np.save(output / "head_weight.npy", weight.numpy(), allow_pickle=False)
    exported = []
    started = time.monotonic()
    for code, dataset in DATASETS.items():
        parent = feature_root(args.benchmark_root, code)
        directory = parent / dataset / "dna_full"
        meta = read_json(directory / "metadata.json")
        check_encoder(meta["extractor"], model_run["model"])
        hashes = {name: digest(directory / name) for name in
                  ("embeddings.npy", "bgc_ids.tsv", "metadata.json", "failures.tsv")}
        extraction = read_json(parent / "run.json")
        if hashes != extraction["steps"][dataset + "/dna_full"]["validation"]["artifact_sha256"]:
            raise ValueError("Native feature artifact checksum mismatch")
        inputs.update({str(directory / k): v for k, v in hashes.items()})
        inputs[str(parent / "run.json")] = digest(parent / "run.json")
        native = np.load(directory / "embeddings.npy", allow_pickle=False)
        mapping = sorted(read_tsv(directory / "bgc_ids.tsv"), key=lambda r: r["bgc_id"])
        ordered = native[[int(r["row"]) for r in mapping]]
        if ordered.dtype != np.float32 or ordered.shape != (len(mapping), 768):
            raise ValueError("Unexpected native feature dtype/shape")
        projected = project_cpu(ordered, weight)
        target = output / "projected" / dataset
        target.mkdir(parents=True)
        np.savez(target / "embeddings.npz", ids=np.asarray([r["bgc_id"] for r in mapping]),
                 embeddings=projected)
        exported.append({"dataset": dataset, "count": len(mapping), "feature_directory": str(directory),
                         "artifact_sha256": hashes,
                         "projected_sha256": digest(target / "embeddings.npz")})
    write_json(output / "head_checkpoint.json", {
        "schema": "head_begh_projection_v1", "run_dir": str(run), "epoch": state["epoch"],
        "selection": model_run["selection"], "model": model_run["model"],
        "checkpoint_sha256": inputs[str(run / "best.pt")],
        "head_weight_sha256": digest(output / "head_weight.npy"),
        "projection": "FP32 CPU row-wise linear without bias, followed by L2; raw native inputs",
        "validation_reconstruction_max_abs_error": error, "exported": exported,
        "input_sha256": inputs, "projection_seconds": time.monotonic() - started,
        "versions": {"python": sys.version, "numpy": np.__version__, "torch": str(torch.__version__)},
        "source_sha256": digest(__file__),
        "numerical_limit": "Old backbone exports and current training use mathematically equivalent "
                           "pooling/normalization with different CPU/GPU reduction order; not bitwise equivalence.",
    })
    print(f"Exported epoch {state['epoch']} head on 421 native vectors; validation error={error:.3g}", flush=True)


def cluster(args):
    output, benchmark = args.output.resolve(), args.benchmark_root.resolve()
    if set(p.name for p in output.iterdir()) != {"head_weight.npy", "head_checkpoint.json", "projected"}:
        raise FileExistsError("Clustering requires a fresh export-head directory, without prior results")
    sys.path.insert(0, str(benchmark / "scripts"))
    import clustering_common as common
    from cluster_fusion import measure
    from fusion_features import center_bundle

    checkpoint = read_json(output / "head_checkpoint.json")
    inputs = dict(checkpoint["input_sha256"])
    if checkpoint["source_sha256"] != digest(__file__):
        raise ValueError("Evaluation script changed between export and clustering")
    for p, h in inputs.items():
        if digest(p) != h:
            raise ValueError(f"Input changed after head export: {p}")
    protocol = {
        "schema": "head_begh_clustering_v1", "datasets": DATASETS,
        "modes": ["frozen", "head"], "conditions": ["raw", "centered_only"],
        "head_epoch": checkpoint["epoch"], "head_selection": checkpoint["selection"],
        "clustering": ["average", "hdbscan"],
        "average_cut": "all merge heights plus zero; closest true GCF count, then smaller threshold; label-informed diagnostic",
        "hdbscan": {"min_cluster_size": 2, "min_samples": 2, "cluster_selection_method": "eom",
                    "metric": "precomputed", "algorithm": "brute", "n_jobs": 1,
                    "alpha": 1.0, "cluster_selection_epsilon": 0.0, "allow_single_cluster": False},
        "noise": "retain native -1; each noise point becomes its own evaluation singleton",
        "centering": "mean of final unit vectors per whole dataset/mode; L2 residuals; transductive",
        "scope": "fixed external GCF benchmark diagnostic; no epoch or parameter selection on B/E/G/H",
        "pretraining_exposure": "unknown", "no_new_training": True,
    }
    write_json(output / "protocol.json", protocol)
    started = time.monotonic()
    bundles = []
    for codes, cohort in ((["B", "E"], "pilot_be_v1"), (["G", "H"], "pilot_gh_reconstructed_v1")):
        cohort_path = benchmark / "data/processed" / cohort / "cohort.tsv"
        inputs[str(cohort_path)] = digest(cohort_path)
        inputs[str(cohort_path.parent / "metadata.json")] = digest(cohort_path.parent / "metadata.json")
        bundles += common.load_inputs(argparse.Namespace(datasets=codes, routes=["dna_full"],
                    features_root=feature_root(benchmark, codes[0]), cohort=cohort_path, output=output))
    # Verify the exact 421 held-out inputs and their exclusion from the head split.
    isolation = ROOT / "data/processed/dna_homology_search_v1/sequence_manifest.tsv"
    groups_path = ROOT / "data/processed/dna_homology_split_v1/homology_groups.tsv"
    for p in (isolation, groups_path):
        inputs[str(p)] = digest(p)
    external = {r["sample_id"]: r for r in read_tsv(isolation) if r["role"] == "external_evaluation"}
    actual_ids = {key for b in bundles for key in b["ids"]}
    if actual_ids != set(external) or len(actual_ids) != 421:
        raise ValueError("Evaluation cohort differs from the isolation snapshot")
    for row in external.values():
        p = Path(row["gbk_path"])
        if not p.is_absolute():
            p = ROOT / p
        if digest(p) != row["gbk_sha256"]:
            raise ValueError(f"Evaluation DNA source changed: {p}")
        inputs[str(p.resolve())] = row["gbk_sha256"]
    if any(int(r["external_count"]) and r["split"] in ("train", "validation", "test")
           for r in read_tsv(groups_path)):
        raise ValueError("An external connected component entered the internal split")

    all_metrics, checks, singletons = [], [], []
    for original in bundles:
        dataset = original["dataset"]
        projected_path = output / "projected" / dataset / "embeddings.npz"
        entry = next(r for r in checkpoint["exported"] if r["dataset"] == dataset)
        if digest(projected_path) != entry["projected_sha256"]:
            raise ValueError("Projected artifact hash mismatch")
        projected = np.load(projected_path, allow_pickle=False)
        if projected["ids"].tolist() != original["ids"]:
            raise ValueError("Projected IDs differ from cohort")
        singletons.append({"dataset": dataset, **common.score_partition(original["labels"],
                            np.arange(len(original["ids"])), original["distances"])})
        for mode in ("frozen", "head"):
            raw = deepcopy(original)
            if mode == "head":
                raw["vectors"], raw["distances"] = common.cosine_distances(projected["embeddings"])
                raw["provenance"].update(dimension=256, representation="trained_head",
                                         head_checkpoint_sha256=checkpoint["checkpoint_sha256"],
                                         head_epoch=checkpoint["epoch"],
                                         projected_sha256=entry["projected_sha256"])
            for condition in ("raw", "centered_only"):
                bundle = deepcopy(raw) if condition == "raw" else center_bundle(raw)
                bundle["condition"] = condition
                bundle["route"] = mode
                bundle["provenance"].update(route=mode, condition=condition)
                directory = output / dataset / mode / condition
                rows, _ = measure(directory, bundle, output, kind="baseline")
                for row in rows:
                    row["mode"] = mode
                all_metrics.extend(rows)
                if mode == "frozen":
                    reference = benchmark / "data/processed" / ("fusion_clustering_v1" if condition == "raw"
                                                               else "fusion_centered_clustering_v1")
                    meta = read_json(reference / "metadata.json")
                    inputs[str(reference / "metadata.json")] = digest(reference / "metadata.json")
                    relative = Path(dataset) / "dna_full"
                    old_dir = reference / relative
                    for p in old_dir.rglob("*"):
                        if p.is_file():
                            old_hash = digest(p)
                            if old_hash != meta["artifact_sha256"][p.relative_to(reference).as_posix()]:
                                raise ValueError("Historical baseline hash changed")
                            inputs[str(p)] = old_hash
                    old_samples = read_tsv(old_dir / "samples.tsv")
                    if ([r["sample_id"] for r in old_samples] != bundle["ids"]
                            or [r["gcf_raw"] for r in old_samples] != bundle["labels"]):
                        raise ValueError("Historical baseline cohort differs")
                    old_distances = np.load(old_dir / "cosine_distances.npy", allow_pickle=False)
                    np.testing.assert_allclose(bundle["distances"], old_distances, atol=1e-12, rtol=0)
                    for row in rows:
                        method = row["method"]
                        old = read_json(old_dir / method / "metrics.json")
                        for k in ("v_measure", "ari", "homogeneity", "completeness", "noise_fraction"):
                            if not np.isclose(row[k], old[k], atol=1e-12, rtol=0):
                                raise ValueError(f"Frozen reference metric mismatch: {dataset}/{condition}/{method}/{k}")
                        old_members = read_tsv(old_dir / method / "clusters.tsv")
                        new_members = read_tsv(directory / method / "clusters.tsv")
                        if [(r["sample_id"], r["cluster_id"]) for r in old_members] != [
                                (r["sample_id"], r["cluster_id"]) for r in new_members]:
                            raise ValueError("Frozen reference partition differs")
                        checks.append({"dataset": dataset, "condition": condition, "method": method,
                                       "reference_directory": str(old_dir), "identical_partition": True,
                                       "distance_max_abs_error": float(np.max(np.abs(bundle["distances"] - old_distances)))})
                print(f"Completed {dataset}/{mode}/{condition}: "
                      + ", ".join(f"{r['method']} V={r['v_measure']:.4f}, ARI={r['ari']:.4f}" for r in rows), flush=True)
    comparison = []
    for head in [r for r in all_metrics if r["mode"] == "head"]:
        frozen = next(r for r in all_metrics if r["mode"] == "frozen" and all(
            r[k] == head[k] for k in ("dataset", "condition", "method")))
        row = {k: head[k] for k in ("dataset", "condition", "method", "sample_count", "true_gcf_count")}
        for k in ("v_measure", "ari", "homogeneity", "completeness", "noise_fraction",
                  "native_n_clusters", "evaluation_n_clusters", "assigned_fraction"):
            row.update({"frozen_" + k: frozen[k], "head_" + k: head[k], "delta_" + k: head[k] - frozen[k]})
        comparison.append(row)
    if len(all_metrics) != 32 or len(comparison) != 16 or len(checks) != 16:
        raise ValueError("Incomplete comparison matrix")
    common.write_tsv(output / "metrics.tsv", all_metrics)
    common.write_tsv(output / "comparison.tsv", comparison)
    common.write_tsv(output / "singleton_baselines.tsv", singletons)
    write_json(output / "reference_checks.json", checks)
    for path, expected in inputs.items():
        if digest(path) != expected:
            raise ValueError(f"Source changed during analysis: {path}")
    code = {str(Path(__file__).resolve()): digest(__file__)}
    for module in list(sys.modules.values()):
        p = getattr(module, "__file__", None)
        if p and Path(p).resolve().is_relative_to(benchmark / "scripts"):
            code[str(Path(p).resolve())] = digest(p)
    write_json(output / "metadata.json", {
        "schema": protocol["schema"], "status": "complete", "conditions": len(all_metrics),
        "sample_count": 421, "head_epoch": checkpoint["epoch"], "head_checkpoint_sha256": checkpoint["checkpoint_sha256"],
        "benchmark_root": str(benchmark), "source_sha256": inputs, "code_sha256": code,
        "versions": {k: importlib.metadata.version(k) for k in ("numpy", "scipy", "scikit-learn", "biopython")},
        "clustering_seconds": time.monotonic() - started,
        "artifact_sha256": {p.relative_to(output).as_posix(): digest(p)
                            for p in sorted(output.rglob("*")) if p.is_file()},
        "frozen_reference_conditions_verified": len(checks), "source_hashes_unchanged": True,
        "annotation_context": [b["provenance"].get("annotation_context", {}) for b in bundles],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export-head", "cluster"))
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/dna_head_s42")
    parser.add_argument("--benchmark-root", type=Path, default=ROOT.parent / "BGC_retrieve")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/dna_head_begh_s42_v1")
    args = parser.parse_args()
    args.benchmark_root = args.benchmark_root.resolve()
    (export_head if args.stage == "export-head" else cluster)(args)


if __name__ == "__main__":
    main()

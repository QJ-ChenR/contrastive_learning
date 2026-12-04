#!/usr/bin/env python3
"""Plot the saved frozen/head/LoRA B/E/G/H comparison; never refit clustering."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Dataset_B_Divergent", "Dataset_E_MIBiG_BS1",
            "Dataset_G_Planomonospora", "Dataset_H_Reclassification")
COHORT_COUNTS = dict(zip(DATASETS, ((39, 23), (281, 90), (11, 3), (90, 10))))
CONDITIONS = ("raw", "centered_only")
METHODS = ("average", "hdbscan")
MODES = ("frozen", "head", "lora")
COLORS = {"frozen": "#33658a", "head": "#dc7a2e", "lora": "#2a8b64"}
MARKERS = {"frozen": "o", "head": "D", "lora": "^"}
PAIRS = (("head", "frozen"), ("lora", "frozen"), ("lora", "head"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_comparison(run):
    """Require the complete recorded comparison, with consistent displayed deltas."""
    run = Path(run)
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema") != "dna_threeway_begh_clustering_v1" or metadata.get("status") != "complete":
        raise ValueError("Expected a complete three-way B/E/G/H comparison")
    source = run / "comparison.tsv"
    if digest(source) != metadata["artifact_sha256"]["comparison.tsv"]:
        raise ValueError("Comparison table differs from the recorded run")
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    keyed = {(row["dataset"], row["condition"], row["method"]): row for row in rows}
    expected = {(dataset, condition, method)
                for dataset in DATASETS for condition in CONDITIONS for method in METHODS}
    if len(rows) != len(expected) or set(keyed) != expected:
        raise ValueError("Expected all 16 unique frozen/head/LoRA comparisons")
    for row in rows:
        count, gcf_count = COHORT_COUNTS[row["dataset"]]
        if (int(row["sample_count"]), int(row["true_gcf_count"])) != (count, gcf_count):
            raise ValueError("Comparison cohort or GCF count differs from the fixed benchmark")
        for metric in ("v_measure", "ari", "noise_fraction"):
            values = {mode: float(row[f"{mode}_{metric}"]) for mode in MODES}
            lower = -1 if metric == "ari" else 0
            if any(not math.isfinite(value) or not lower <= value <= 1 for value in values.values()):
                raise ValueError(f"Invalid comparison values: {metric}")
            for after, before in PAIRS:
                delta = float(row[f"delta_{after}_minus_{before}_{metric}"])
                if not math.isfinite(delta) or not math.isclose(values[after] - values[before], delta,
                                                               abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f"Inconsistent {after} minus {before} delta: {metric}")
        for mode in MODES:
            noise = float(row[f"{mode}_noise_count"])
            if (not math.isfinite(noise) or not noise.is_integer() or not 0 <= noise <= count
                    or not math.isclose(noise / count, float(row[f"{mode}_noise_fraction"]),
                                        abs_tol=1e-12, rel_tol=0)):
                raise ValueError(f"Inconsistent noise count/fraction: {mode}")
    for key in ("head_epoch", "lora_epoch"):
        if isinstance(metadata.get(key), bool) or not isinstance(metadata.get(key), int) or metadata[key] < 0:
            raise ValueError(f"Missing or invalid checkpoint provenance: {key}")
    return keyed, metadata


def plot(run):
    run = Path(run).expanduser().resolve()
    rows, metadata = read_comparison(run)
    source_hash = digest(run / "comparison.tsv")
    metadata_hash = digest(run / "metadata.json")
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="threeway-begh-mpl-"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "axes.labelsize": 10,
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False})
    fig = plt.figure(figsize=(14.5, 13.8), facecolor="white")
    grid = fig.add_gridspec(3, 2, height_ratios=(1, 1, 0.72), hspace=0.46, wspace=0.22)
    positions = np.asarray([0, 1, 3, 4, 6, 7, 9, 10], dtype=float)
    labels = [f"{dataset.split('_')[1]}  {'raw' if condition == 'raw' else 'centered'}"
              for dataset in DATASETS for condition in CONDITIONS]
    ari_values = [float(row[f"{mode}_ari"]) for row in rows.values() for mode in MODES]
    ari_low, ari_high = min(0, min(ari_values)), max(0, max(ari_values))
    ari_pad = max(0.03, (ari_high - ari_low) * 0.075)
    ari_limits = (max(-1.03, ari_low - ari_pad), min(1.03, ari_high + ari_pad))
    for row_index, metric in enumerate(("v_measure", "ari")):
        for col_index, method in enumerate(METHODS):
            axis = fig.add_subplot(grid[row_index, col_index])
            subset = [rows[dataset, condition, method] for dataset in DATASETS for condition in CONDITIONS]
            values = {mode: np.asarray([float(row[f"{mode}_{metric}"]) for row in subset]) for mode in MODES}
            for index in (1, 3):
                axis.axhspan(positions[index * 2] - 0.5, positions[index * 2 + 1] + 0.5,
                             color="#f6f8fa", zorder=0)
            for index, position in enumerate(positions):
                triple = [values[mode][index] for mode in MODES]
                axis.plot([min(triple), max(triple)], [position, position], color="#c3cbd2", lw=1.6, zorder=1)
            for mode, offset in zip(MODES, (-0.14, 0, 0.14)):
                axis.scatter(values[mode], positions + offset, color=COLORS[mode], marker=MARKERS[mode],
                             s=43 if mode != "lora" else 53, linewidths=0.5, edgecolors="white",
                             zorder=3, clip_on=False)
            axis.set_yticks(positions, labels)
            axis.set_ylim(positions[-1] + 0.65, positions[0] - 0.65)
            axis.grid(axis="x", color="#e6e9ec", lw=0.8)
            axis.set_axisbelow(True)
            axis.set_xlim((0, 1) if metric == "v_measure" else ari_limits)
            axis.set_xlabel("V-measure" if metric == "v_measure" else "Adjusted Rand index")
            method_label = "Average linkage (matched true GCF count)" if method == "average" else "HDBSCAN (fixed 2 / 2 / EOM)"
            axis.set_title(method_label, loc="left", fontweight="bold", pad=12)
            if metric == "ari":
                axis.axvline(0, color="#697681", lw=0.8, ls="--")

    axis = fig.add_subplot(grid[2, :])
    subset = [rows[dataset, condition, "hdbscan"] for dataset in DATASETS for condition in CONDITIONS]
    noise = {mode: np.asarray([float(row[f"{mode}_noise_fraction"]) * 100 for row in subset]) for mode in MODES}
    maximum_noise = max(float(values.max()) for values in noise.values())
    noise_limit = max(10, math.ceil((maximum_noise + max(4, maximum_noise * 0.14)) / 5) * 5)
    for mode, offset in zip(MODES, (-0.25, 0, 0.25)):
        axis.bar(positions + offset, noise[mode], width=0.235, color=COLORS[mode], zorder=2)
        for position, height, row in zip(positions + offset, noise[mode], subset):
            axis.text(position, height + noise_limit * 0.012, str(int(float(row[f"{mode}_noise_count"]))),
                      ha="center", va="bottom", fontsize=8, color=COLORS[mode])
    axis.set_xticks(positions, [label.replace("  ", "\n") for label in labels])
    axis.set_ylim(0, noise_limit)
    axis.set_ylabel("Noise (% of all samples)")
    axis.set_title("HDBSCAN noise: each rejected sample remains an evaluation singleton (bar labels: counts)",
                   loc="left", fontweight="bold", pad=12)
    axis.grid(axis="y", color="#e6e9ec", lw=0.8)
    axis.set_axisbelow(True)

    fig.suptitle("Product-supervised DNA representations on the B/E/G/H GCF benchmark",
                 x=0.08, y=0.986, ha="left", fontsize=17, fontweight="bold")
    fig.text(0.08, 0.952,
             f"Chemical-validation selection: head epoch {metadata['head_epoch']}; LoRA epoch {metadata['lora_epoch']}. "
             "All 421 BGCs retained.\n"
             "B: 39/23, E: 281/90, G: 11/3, H: 90/10 (BGCs/GCFs). Small vertical offsets separate coincident scores.",
             ha="left", va="top", fontsize=10, color="#475569")
    names = {"frozen": "Frozen DNA (768 d)", "head": "Trained head (256 d)", "lora": "LoRA + head (256 d)"}
    fig.legend(handles=[Line2D([], [], marker=MARKERS[mode], ls="", color=COLORS[mode], label=names[mode])
                        for mode in MODES], loc="upper right", bbox_to_anchor=(0.96, 0.918),
               ncol=3, frameon=False)
    fig.text(0.08, 0.025,
             "Average cuts use known GCF counts (label-assisted). Centering uses each full evaluation cohort (transductive).\n"
             "Full-cohort HDBSCAN scores retain every noise point as its own singleton. No B/E/G/H epoch or parameter selection.\n"
             "These 16 settings reuse four datasets; they are correlated conditions, not 16 independent trials.",
             ha="left", fontsize=9, color="#475569")
    fig.subplots_adjust(left=0.10, right=0.96, top=0.87, bottom=0.115)
    output = run / "figures"
    output.mkdir(exist_ok=True)
    for extension in ("png", "svg"):
        path = output / f"comparison.{extension}"
        fig.savefig(path, dpi=180, facecolor="white")
        print(path)
    plt.close(fig)
    if digest(run / "comparison.tsv") != source_hash or digest(run / "metadata.json") != metadata_hash:
        raise ValueError("Comparison inputs changed during plotting")
    figure_metadata = {
        "schema": "dna_threeway_begh_figures_v1", "status": "complete", "clustering_refit": False,
        "source_comparison_sha256": source_hash, "source_metadata_sha256": metadata_hash,
        "script_sha256": digest(__file__), "script": "scripts/plot_dna_begh.py",
        "head_epoch": metadata["head_epoch"], "lora_epoch": metadata["lora_epoch"],
        "sample_count": 421, "comparison_settings": 16,
        "axis_limits": {"v_measure": [0, 1], "ari": list(ari_limits), "noise_percent": [0, noise_limit]},
        "versions": {"numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "artifact_sha256": {name: digest(output / name) for name in ("comparison.png", "comparison.svg")},
    }
    (output / "metadata.json").write_text(json.dumps(figure_metadata, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    return figure_metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/dna_threeway_begh_s42_v1")
    args = parser.parse_args(argv)
    plot(args.run_dir)


if __name__ == "__main__":
    main()

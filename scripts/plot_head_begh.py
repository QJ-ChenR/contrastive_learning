#!/usr/bin/env python3
"""Plot the saved paired B/E/G/H comparison without fitting any model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Dataset_B_Divergent", "Dataset_E_MIBiG_BS1",
            "Dataset_G_Planomonospora", "Dataset_H_Reclassification")
CONDITIONS = ("raw", "centered_only")
METHODS = ("average", "hdbscan")
COLORS = {"frozen": "#33658a", "head": "#dc7a2e"}


def read_comparison(run):
    metadata = json.loads((run / "metadata.json").read_text())
    source = run / "comparison.tsv"
    expected = metadata["artifact_sha256"]["comparison.tsv"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("Comparison table differs from the recorded run")
    with source.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    keyed = {(r["dataset"], r["condition"], r["method"]): r for r in rows}
    expected_keys = {(d, c, m) for d in DATASETS for c in CONDITIONS for m in METHODS}
    if len(rows) != 16 or set(keyed) != expected_keys:
        raise ValueError("Expected all 16 unique frozen/head paired comparisons")
    for row in rows:
        for metric in ("v_measure", "ari", "noise_fraction"):
            values = [float(row[f"{prefix}_{metric}"]) for prefix in ("frozen", "head", "delta")]
            if not np.isfinite(values).all() or not np.isclose(values[1] - values[0], values[2], atol=1e-12, rtol=0):
                raise ValueError(f"Invalid paired values: {metric}")
    return keyed, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/dna_head_begh_s42_v1")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    rows, metadata = read_comparison(run)
    # Keep font caches outside user configuration directories.
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="head-begh-mpl-"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "axes.labelsize": 10,
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False})
    fig = plt.figure(figsize=(14, 12), facecolor="white")
    grid = fig.add_gridspec(3, 2, height_ratios=(1, 1, 0.65), hspace=0.42, wspace=0.20)
    positions = np.asarray([0, 1, 3, 4, 6, 7, 9, 10], dtype=float)
    labels = [f"{dataset.split('_')[1]}  {'raw' if condition == 'raw' else 'centered'}"
              for dataset in DATASETS for condition in CONDITIONS]
    for row_index, metric in enumerate(("v_measure", "ari")):
        for col_index, method in enumerate(METHODS):
            axis = fig.add_subplot(grid[row_index, col_index])
            subset = [rows[d, c, method] for d in DATASETS for c in CONDITIONS]
            frozen = np.asarray([float(r[f"frozen_{metric}"]) for r in subset])
            head = np.asarray([float(r[f"head_{metric}"]) for r in subset])
            for pos, before, after in zip(positions, frozen, head):
                axis.plot([before, after], [pos, pos], color="#b5bdc5", lw=2, zorder=1)
            axis.scatter(frozen, positions, color=COLORS["frozen"], s=38, zorder=2)
            axis.scatter(head, positions, color=COLORS["head"], marker="D", s=34, zorder=3)
            axis.set_yticks(positions, labels)
            axis.invert_yaxis()
            axis.grid(axis="x", color="#e6e9ec", lw=0.8)
            axis.set_axisbelow(True)
            axis.set_xlim((0, 1) if metric == "v_measure" else (-0.10, 0.50))
            axis.set_xlabel("V-measure" if metric == "v_measure" else "Adjusted Rand index")
            method_label = "Average linkage (matched true GCF count)" if method == "average" else "HDBSCAN (fixed 2 / 2 / EOM)"
            axis.set_title(method_label, loc="left", fontweight="bold", pad=12)
            if metric == "ari":
                axis.axvline(0, color="#697681", lw=0.8, ls="--")

    axis = fig.add_subplot(grid[2, :])
    subset = [rows[d, c, "hdbscan"] for d in DATASETS for c in CONDITIONS]
    frozen = np.asarray([float(r["frozen_noise_fraction"]) * 100 for r in subset])
    head = np.asarray([float(r["head_noise_fraction"]) * 100 for r in subset])
    axis.bar(positions - 0.19, frozen, width=0.36, color=COLORS["frozen"])
    axis.bar(positions + 0.19, head, width=0.36, color=COLORS["head"])
    axis.set_xticks(positions, [x.replace("  ", "\n") for x in labels])
    axis.set_ylim(0, 45)
    axis.set_ylabel("Noise (% of all samples)")
    axis.set_title("HDBSCAN noise: retained in full-cohort scores as separate evaluation singletons",
                   loc="left", fontweight="bold", pad=12)
    axis.grid(axis="y", color="#e6e9ec", lw=0.8)
    axis.set_axisbelow(True)
    for x, a, b, row in zip(positions, frozen, head, subset):
        n = int(row["sample_count"])
        axis.text(x - 0.19, a + 0.6, f"{round(a * n / 100)}/{n}", ha="center", fontsize=8)
        axis.text(x + 0.19, b + 0.6, f"{round(b * n / 100)}/{n}", ha="center", fontsize=8)

    fig.suptitle("Chemical-supervised DNA head on the B/E/G/H GCF benchmark",
                 x=0.08, y=0.986, ha="left", fontsize=18, fontweight="bold")
    fig.text(0.08, 0.955, f"Head selected at epoch {metadata['head_epoch']} by chemical validation; "
             "all 421 samples retained.  B: 39/23, E: 281/90, G: 11/3, H: 90/10 (BGCs/GCFs).",
             ha="left", fontsize=10, color="#475569")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=COLORS["frozen"], label="Frozen DNA (768 d)"),
                        Line2D([], [], marker="D", ls="", color=COLORS["head"], label="Trained head (256 d)")],
               loc="upper right", bbox_to_anchor=(0.955, 0.943), ncol=2, frameon=False)
    fig.text(0.08, 0.025, "Average cuts use known GCF counts. Centering uses each full evaluation cohort (transductive).\n"
             "Fixed benchmark diagnostic; no B/E/G/H epoch or parameter selection. These 16 pairs are correlated conditions, not independent trials.",
             ha="left", fontsize=9, color="#475569")
    fig.subplots_adjust(left=0.10, right=0.96, top=0.89, bottom=0.11)
    output = run / "figures"
    output.mkdir(exist_ok=True)
    for extension in ("png", "svg"):
        path = output / f"comparison.{extension}"
        fig.savefig(path, dpi=180, facecolor="white")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()

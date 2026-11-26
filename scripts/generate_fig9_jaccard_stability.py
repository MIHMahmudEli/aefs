"""
Generate Figure 9: Inter-Source Feature Stability Across All 80 CPDP Targets.
  (a) AEEEM per-target mean pairwise Jaccard similarity against pool mean (0.770).
  (b) Cross-suite distribution of mean pairwise Jaccard similarity across all 80 targets
      (ReLink, AEEEM, TeraPromise, NASA MDP).

Data source:
  results/hf_verified/selected_features_hf.csv (canonical HF verified artifacts, seed=42)

Outputs:
  - outputs/figures/jaccard_stability.pdf & .png
  - outputs/figures/jaccard_stability.pdf & .png
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "results" / "hf_verified" / "selected_features_hf.csv"

OUT_DIRS = [ROOT / "outputs" / "figures"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

WONG = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "sky": "#56B4E9",
    "box_fill": "#C2DBEC",
    "line": "#444444",
}


def generate_figure() -> None:
    print(f"Loading selected features data from: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)

    # Filter canonical P1_main AEFS LOPO runs (seed=42, 80 targets)
    p1 = df[(df["_task_id"].str.startswith("P1_main")) & (df["method"] == "AEFS") & (df["seed"] == 42)].copy()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.65),
        gridspec_kw={"wspace": 0.28, "left": 0.09, "right": 0.98, "top": 0.89, "bottom": 0.14}
    )

    # =========================================================================
    # Panel (a): AEEEM Inter-Source Stability by Target (Lollipop Plot)
    # =========================================================================
    aeeem = p1[p1["pool"] == "aeeem"].sort_values("jaccard", ascending=True)
    targets = [t.capitalize() if t != "pde" and t != "jdt" else t.upper() for t in aeeem["target"]]
    j_vals = aeeem["jaccard"].values
    pool_mean_aeeem = float(np.mean(j_vals))

    y_pos = np.arange(len(targets))

    # Horizontal lollipop stems
    for y_i, val in zip(y_pos, j_vals):
        ax1.plot([0.50, val], [y_i, y_i], color=WONG["blue"], lw=2.4, solid_capstyle="round", zorder=3)

    # Lollipop markers
    ax1.scatter(j_vals, y_pos, s=55, color=WONG["blue"], edgecolors="#003366", lw=1.2, zorder=4)

    # Data value labels next to markers
    for y_i, val in zip(y_pos, j_vals):
        ax1.text(val + 0.012, y_i, f"{val:.3f}", va="center", ha="left",
                 fontsize=8.0, fontweight="bold", color="#111111", zorder=5)

    # Vertical pool mean line
    ax1.axvline(pool_mean_aeeem, color=WONG["orange"], ls="--", lw=1.3, zorder=2)
    ax1.text(pool_mean_aeeem + 0.008, len(targets) - 0.55, f"Pool Mean ({pool_mean_aeeem:.3f})",
             va="bottom", ha="left", fontsize=7.8, fontweight="bold", color=WONG["orange"])

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(targets, fontweight="bold", fontsize=8.2)
    ax1.set_xlim(0.48, 0.96)
    ax1.set_ylim(-0.6, len(targets) - 0.3)
    ax1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax1.set_xlabel(r"Mean Pairwise Jaccard Similarity ($J_{\mathrm{mean}}$)", fontsize=8.2, labelpad=4)
    ax1.set_title("(a) AEEEM Inter-Source Stability by Target", loc="left", fontsize=8.8, fontweight="bold", pad=5)
    ax1.grid(axis="x", ls=":", color="#E0E0E0", lw=0.7, zorder=0)

    # =========================================================================
    # Panel (b): Cross-Suite Stability Distribution (Boxplot + Strip Plot)
    # =========================================================================
    # Order: ReLink, AEEEM, TeraPromise, NASA MDP (descending by mean)
    suite_order = [
        ("relink", "ReLink\n(N = 3)"),
        ("aeeem", "AEEEM\n(N = 5)"),
        ("tera", "TeraPromise\n(N = 68)"),
        ("nasa", "NASA MDP\n(N = 4)"),
    ]

    suite_data = [p1[p1["pool"] == p]["jaccard"].dropna().values for p, _ in suite_order]
    suite_means = [float(np.mean(d)) for d in suite_data]
    suite_labels = [label for _, label in suite_order]

    x_indices = np.arange(len(suite_order))

    # Boxplot
    bp = ax2.boxplot(
        suite_data,
        positions=x_indices,
        widths=0.48,
        patch_artist=True,
        showmeans=False,
        showfliers=False,
        medianprops=dict(color="#222222", lw=1.6),
        boxprops=dict(facecolor=WONG["box_fill"], edgecolor="#555555", lw=1.1, alpha=0.7),
        whiskerprops=dict(color="#555555", lw=1.1),
        capprops=dict(color="#555555", lw=1.1),
        zorder=2
    )

    # Overlay jittered data points
    rng = np.random.default_rng(42)
    for i, data in enumerate(suite_data):
        if len(data) > 10:
            jitter = rng.uniform(-0.11, 0.11, size=len(data))
        elif len(data) > 3:
            jitter = rng.uniform(-0.06, 0.06, size=len(data))
        else:
            jitter = np.zeros(len(data))

        ax2.scatter(
            x_indices[i] + jitter, data,
            color=WONG["blue"], s=26, alpha=0.75, edgecolors="white", linewidths=0.5, zorder=3
        )

    # Annotate mean value at the top of each column
    for i, mean_val in enumerate(suite_means):
        ax2.text(
            x_indices[i], 1.035, rf"$\mu = {mean_val:.3f}$",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#004C7F"
        )

    ax2.set_xticks(x_indices)
    ax2.set_xticklabels(suite_labels, fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0.48, 1.075)
    ax2.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_ylabel(r"Pairwise Jaccard Similarity ($J_{\mathrm{mean}}$)", fontsize=8.2, labelpad=4)
    ax2.set_title(r"(b) Cross-Suite Stability Distribution ($N = 80$)", loc="left", fontsize=8.8, fontweight="bold", pad=5)
    ax2.grid(axis="y", ls=":", color="#E0E0E0", lw=0.7, zorder=0)

    # Save outputs
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = out_dir / "jaccard_stability.pdf"
        png_path = out_dir / "jaccard_stability.png"

        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
        print(f"Saved: {pdf_path}")
        print(f"Saved: {png_path}")

    plt.close(fig)


if __name__ == "__main__":
    generate_figure()

"""
Generate Figure 6: Feature Space Compression & Parsimony vs. MCC Trade-Off.
  (a) Dumbbell plot: Feature space compression from full metrics (d) to AEFS cores (|F*|).
  (b) Scatter plot: Parsimony vs. LightGBM MCC showing AEFS clustering within the 5-8 metric auditable core.

Data source:
  results/hf_verified/all_metrics_hf.csv

Outputs:
  - outputs/figures/pareto_compression.pdf & .png
  - outputs/figures/pareto_compression.pdf & .png
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "results" / "hf_verified" / "all_metrics_hf.csv"

OUT_DIRS = [ROOT / "outputs" / "figures"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

POOLS = ["aeeem", "tera", "nasa", "relink"]
POOL_NAME = {"aeeem": "AEEEM", "tera": "TeraPromise", "nasa": "NASA MDP", "relink": "ReLink"}
POOL_D = {"aeeem": 61, "tera": 20, "nasa": 37, "relink": 26}
POOL_MARKER = {"aeeem": "o", "tera": "s", "nasa": "v", "relink": "^"}

WONG = {
    "blue": "#0072B2",
    "green": "#009E73",
    "orange": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#555555",
}

METHOD_COLOR = {
    "AEFS": WONG["blue"],
    "BorutaSHAP": WONG["orange"],
    "AllFeatures": WONG["grey"],
    "FilterMI": WONG["green"],
    "WrapperRFE": WONG["purple"],
    "MI_DS": WONG["sky"],
}
METHOD_LABEL = {
    "AEFS": "AEFS (Ours)",
    "BorutaSHAP": "BorutaSHAP",
    "AllFeatures": "AllFeatures",
    "FilterMI": "FilterMI",
    "WrapperRFE": "WrapperRFE",
    "MI_DS": "MI-DS",
}


def generate_figure() -> None:
    print(f"Loading metrics from: {METRICS_PATH}")
    df = pd.read_csv(METRICS_PATH)
    sub = df[(df["seed"] == 42) & (df["model"] == "lightgbm")]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.3),
        gridspec_kw={"wspace": 0.26, "left": 0.11, "right": 0.98, "top": 0.88, "bottom": 0.15}
    )

    # --- Panel (a): Dumbbell Compression ---
    y_pos = np.arange(len(POOLS))[::-1]
    pool_order = ["aeeem", "tera", "nasa", "relink"]

    for i, pool in zip(y_pos, pool_order):
        full = POOL_D[pool]
        aefs_sub = sub[(sub["method"] == "AEFS") & (sub["pool"] == pool)]
        aefs = aefs_sub["n_features"].mean()
        pct_red = (1 - aefs / full) * 100.0

        # Connecting bar
        ax1.plot([aefs, full], [i, i], color="#BBBBBB", lw=2.4, zorder=2)
        # Full marker
        ax1.scatter(full, i, color="#555555", s=80, marker="D", zorder=3, edgecolors="black", linewidths=0.7)
        # AEFS marker
        ax1.scatter(aefs, i, color=WONG["blue"], s=90, marker="o", zorder=4, edgecolors="black", linewidths=0.9)

        # Annotation above bar
        txt = f"-{pct_red:.1f}% ({full} \u2192 {aefs:.1f})"
        mid_x = (aefs + full) / 2.0
        ax1.text(mid_x, i + 0.19, txt, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#004C74")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([POOL_NAME[p] for p in pool_order], fontsize=9.0, fontweight="bold")
    ax1.set_xlabel("Number of Features ($|\\mathcal{F}^*|$)", fontsize=8.5)
    ax1.set_title("(a) Feature Space Compression Across Suites", fontsize=9.2, fontweight="bold", pad=8)
    ax1.set_xlim(0, 68)
    ax1.set_ylim(-0.55, 3.65)
    ax1.grid(True, linestyle=":", alpha=0.5, color="#CCCCCC", axis="x")

    leg_a = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#555555", markeredgecolor="black", markersize=6.5, label="Full Set / BorutaSHAP (0% red.)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=WONG["blue"], markeredgecolor="black", markersize=7.0, label="AEFS Selected Core"),
    ]
    ax1.legend(handles=leg_a, loc="lower right", fontsize=7.2, framealpha=0.92, edgecolor="#CCCCCC")

    # --- Panel (b): Parsimony vs. Predictive Fidelity ---
    # Auditable core zone
    ax2.axvspan(4.5, 8.5, color=WONG["sky"], alpha=0.15, zorder=1)
    ax2.text(6.5, 0.358, "Auditable\n5\u20138 Core", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#004C74", zorder=5)

    for m in ["AllFeatures", "BorutaSHAP", "FilterMI", "WrapperRFE", "MI_DS", "AEFS"]:
        for p in pool_order:
            p_sub = sub[(sub["method"] == m) & (sub["pool"] == p)]
            if len(p_sub) == 0:
                continue
            nf = p_sub["n_features"].mean()
            mcc = p_sub["test_mcc"].mean()

            is_aefs = (m == "AEFS")
            sz = 80 if is_aefs else 52
            lw = 1.3 if is_aefs else 0.6
            ec = "black" if is_aefs else "#333333"
            zo = 6 if is_aefs else 4

            ax2.scatter(nf, mcc, color=METHOD_COLOR[m], marker=POOL_MARKER[p], s=sz,
                        edgecolors=ec, linewidths=lw, zorder=zo, alpha=0.95 if is_aefs else 0.85)

    # BorutaSHAP callout arrow
    ax2.annotate("BorutaSHAP\n(61 feat., 0.313)", xy=(61, 0.313), xytext=(48, 0.350),
                 fontsize=7.2, fontweight="bold", color=WONG["orange"], ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=WONG["orange"], lw=0.8, shrinkA=2, shrinkB=4),
                 zorder=7)

    ax2.set_xlabel("Mean Selected Features ($|\\mathcal{F}^*|$)", fontsize=8.5)
    ax2.set_ylabel("Mean LightGBM MCC", fontsize=8.5)
    ax2.set_title("(b) Parsimony vs. Predictive Fidelity Trade-Off", fontsize=9.2, fontweight="bold", pad=8)
    ax2.set_xlim(0, 68)
    ax2.set_ylim(-0.02, 0.38)
    ax2.grid(True, linestyle=":", alpha=0.5, color="#CCCCCC")

    # Combined structured legend
    blank = Line2D([0], [0], color="none", label="")
    header_m = Line2D([0], [0], color="none", label="Method (Color):")
    header_s = Line2D([0], [0], color="none", label="Suite (Marker):")

    h_col0 = [
        header_m,
        Line2D([0], [0], marker="o", color="w", markerfacecolor=METHOD_COLOR["AEFS"], markeredgecolor="black", linewidth=1.2, markersize=5.5, label="AEFS (Ours)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=METHOD_COLOR["BorutaSHAP"], markeredgecolor="#333333", markersize=5.0, label="BorutaSHAP"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=METHOD_COLOR["AllFeatures"], markeredgecolor="#333333", markersize=5.0, label="AllFeatures"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=METHOD_COLOR["FilterMI"], markeredgecolor="#333333", markersize=5.0, label="FilterMI"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=METHOD_COLOR["WrapperRFE"], markeredgecolor="#333333", markersize=5.0, label="WrapperRFE"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=METHOD_COLOR["MI_DS"], markeredgecolor="#333333", markersize=5.0, label="MI-DS"),
    ]
    h_col1 = [
        header_s,
        Line2D([0], [0], marker=POOL_MARKER["aeeem"], color="w", markerfacecolor="#888888", markeredgecolor="black", markersize=5.0, label="AEEEM"),
        Line2D([0], [0], marker=POOL_MARKER["tera"], color="w", markerfacecolor="#888888", markeredgecolor="black", markersize=5.0, label="TeraPromise"),
        Line2D([0], [0], marker=POOL_MARKER["nasa"], color="w", markerfacecolor="#888888", markeredgecolor="black", markersize=5.0, label="NASA MDP"),
        Line2D([0], [0], marker=POOL_MARKER["relink"], color="w", markerfacecolor="#888888", markeredgecolor="black", markersize=5.0, label="ReLink"),
        blank,
        blank,
    ]

    handles = h_col0 + h_col1
    leg = ax2.legend(handles=handles, loc="lower right", fontsize=6.3, ncol=2,
                     framealpha=0.94, edgecolor="#CCCCCC", columnspacing=0.8,
                     handletextpad=0.25, borderpad=0.35, labelspacing=0.25)

    for text in leg.get_texts():
        if text.get_text() in ["Method (Color):", "Suite (Marker):"]:
            text.set_fontweight("bold")
            text.set_color("#111111")

    # Save to both destinations
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        pdf_path = d / "pareto_compression.pdf"
        png_path = d / "pareto_compression.png"
        fig.savefig(pdf_path, bbox_inches="tight")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"  [saved] {pdf_path}")
        print(f"  [saved] {png_path}")

    plt.close(fig)
    print("Done generating Figure 6.")


if __name__ == "__main__":
    generate_figure()

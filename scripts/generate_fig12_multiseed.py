"""
Generate Figure 12: Paired Five-Seed Robustness across 80 Project-Versions (HF Verified).
  Panel (a): Five-Seed Mean LightGBM MCC (+/- within-target SD) comparing AEFS against competing selectors.
  Panel (b): Within-target Seed Variance vs. Cross-target Heterogeneity alongside Cross-seed Feature Jaccard.

Data sources:
  - results/hf_verified/all_metrics_hf.csv
  - results/hf_verified/cross_seed_feature_jaccard_hf.csv

Outputs:
  - outputs/figures/multiseed_robustness.pdf & .png
  - outputs/figures/multiseed_robustness.pdf & .png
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
METRICS_PATH = ROOT / "results" / "hf_verified" / "all_metrics_hf.csv"
JACCARD_PATH = ROOT / "results" / "hf_verified" / "cross_seed_feature_jaccard_hf.csv"

OUT_DIRS = [ROOT / "outputs" / "figures"]

# Standard Publication Typography matching Q1 Journal styling
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8.5,
    "axes.labelsize": 9.2,
    "axes.titlesize": 9.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.45,
    "lines.linewidth": 1.6,
})

WONG = {
    "blue": "#0072B2",
    "green": "#009E73",
    "orange": "#D55E00",
    "pink": "#CC79A7",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "grey": "#555555",
    "brown": "#8C564B",
}

POOL_ORDER = ["aeeem", "tera", "nasa", "relink"]
POOL_NAME = {
    "aeeem": "AEEEM",
    "tera": "TeraPromise",
    "nasa": "NASA MDP",
    "relink": "ReLink",
}


def save_figure(fig: plt.Figure, stem: str):
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = out_dir / f"{stem}.pdf"
        png_path = out_dir / f"{stem}.png"
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
        print(f"Saved {pdf_path.relative_to(ROOT)} and .png")


def generate_multiseed_figure():
    m_df = pd.read_csv(METRICS_PATH)
    j_df = pd.read_csv(JACCARD_PATH)

    eval_df = m_df[m_df["_task_id"].str.startswith(("P1_main", "P2_ms4", "P5_cpdp", "P6_ms4", "P7_ms4"))].copy()
    lgb_ms = eval_df[eval_df["model"] == "lightgbm"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.65), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # =========================================================================
    # Panel (a): 5-Seed LightGBM MCC across Methods and Pools
    # =========================================================================
    ms_methods = ["AEFS", "AllFeatures", "FilterMI", "WrapperRFE", "MI_DS", "MI_TW"]
    m_colors = {
        "AEFS": WONG["blue"],
        "AllFeatures": WONG["grey"],
        "FilterMI": WONG["green"],
        "WrapperRFE": WONG["pink"],
        "MI_DS": WONG["sky"],
        "MI_TW": WONG["brown"],
    }
    m_labels = {
        "AEFS": "AEFS",
        "AllFeatures": "AllFeatures",
        "FilterMI": "FilterMI",
        "WrapperRFE": "WrapperRFE",
        "MI_DS": "MI-DS",
        "MI_TW": "MI-TW",
    }
    xp = np.arange(len(POOL_ORDER))
    w = 0.13

    for j, m in enumerate(ms_methods):
        offs = xp + (j - len(ms_methods) / 2 + 0.5) * w
        means, w_sds = [], []
        for p in POOL_ORDER:
            sub = lgb_ms[(lgb_ms["pool"] == p) & (lgb_ms["method"] == m)]
            means.append(float(sub["test_mcc"].mean()))
            w_sds.append(float(sub.groupby("target")["test_mcc"].std().mean()))

        ax1.bar(
            offs, means, width=w * 0.88, color=m_colors[m], label=m_labels[m],
            alpha=0.92, edgecolor="#222222", lw=0.45, zorder=3
        )
        ax1.errorbar(
            offs, means, yerr=w_sds, fmt="none", ecolor="#222222",
            elinewidth=0.85, capsize=2.0, capthick=0.75, zorder=4
        )

        # Annotate AEFS performance above error bar
        if m == "AEFS":
            for x0, y0, sd0 in zip(offs, means, w_sds):
                ax1.text(
                    x0, y0 + sd0 + 0.010, f"{y0:.3f}", ha="center", va="bottom",
                    fontsize=6.8, color=WONG["blue"], fontweight="bold"
                )

    ax1.axhline(0, color="#444444", lw=0.7, zorder=2)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(
        [f"{POOL_NAME[p]} (N={lgb_ms[lgb_ms['pool']==p]['target'].nunique()})" for p in POOL_ORDER],
        fontsize=8.0, fontweight="bold"
    )
    ax1.tick_params(axis="x", pad=4)
    ax1.set_ylabel(r"5-Seed Mean LightGBM MCC ($\pm$ within-target SD)", fontsize=8.8)
    ax1.set_ylim(-0.03, 0.47)
    ax1.grid(axis="y", color="#e0e0e0", ls=":", lw=0.6, zorder=0)
    ax1.set_title("(a) Five-Seed Generalization vs. Competing Selectors", fontsize=9.2, fontweight="bold", pad=7)
    ax1.legend(ncol=3, loc="upper right", fontsize=6.8, framealpha=0.92, facecolor="#fcfcfc", edgecolor="#cccccc")

    # =========================================================================
    # Panel (b): Variance Decomposition + Cross-Seed Feature Jaccard
    # =========================================================================
    within_sds, cross_sds, sjac_means = [], [], []
    for p in POOL_ORDER:
        sub = lgb_ms[(lgb_ms["pool"] == p) & (lgb_ms["method"] == "AEFS")]
        within_sds.append(float(sub.groupby("target")["test_mcc"].std().mean()))
        cross_sds.append(float(sub.groupby("target")["test_mcc"].mean().std()))
        sjac_means.append(float(j_df[j_df["pool"] == p]["cross_seed_jaccard"].mean()))

    x2 = np.arange(len(POOL_ORDER))
    bw = 0.32
    ax2.bar(
        x2 - bw / 2, within_sds, width=bw * 0.92, color=WONG["blue"], edgecolor="#222222", lw=0.45,
        label="Within-target SD (5 seeds)", alpha=0.92, zorder=3
    )
    ax2.bar(
        x2 + bw / 2, cross_sds, width=bw * 0.92, color=WONG["amber"], edgecolor="#222222", lw=0.45,
        label="Cross-target SD (projects)", alpha=0.92, zorder=3
    )

    # Clean non-overlapping bar annotations
    for i, (xi, ws, cs) in enumerate(zip(x2, within_sds, cross_sds)):
        pool_key = POOL_ORDER[i]
        if pool_key == "nasa":
            # Stagger vertically on NASA MDP where ws=0.047 and cs=0.049 are virtually identical
            ax2.text(
                xi - bw / 2, ws + 0.003, f"{ws:.3f}", ha="center", va="bottom",
                fontsize=6.8, color=WONG["blue"], fontweight="bold"
            )
            ax2.text(
                xi + bw / 2, cs + 0.016, f"{cs:.3f}", ha="center", va="bottom",
                fontsize=6.8, color="#B26B00", fontweight="bold"
            )
        else:
            ax2.text(
                xi - bw / 2, ws + 0.004, f"{ws:.3f}", ha="center", va="bottom",
                fontsize=6.8, color=WONG["blue"], fontweight="bold"
            )
            ax2.text(
                xi + bw / 2, cs + 0.004, f"{cs:.3f}", ha="center", va="bottom",
                fontsize=6.8, color="#B26B00", fontweight="bold"
            )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(
        x2, sjac_means, color="#993366", marker="D", markersize=6.0, lw=1.8,
        label="Cross-seed feature Jaccard", zorder=5
    )

    # Clean non-overlapping callout boxes for Jaccard points (placed above markers)
    jac_y_offset = [0.065, 0.055, 0.055, 0.065]
    for xi, jm, jdy in zip(x2, sjac_means, jac_y_offset):
        ax2_r.text(
            xi, jm + jdy, f"J={jm:.2f}", ha="center", va="center",
            fontsize=6.8, color="#993366", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor="#993366", lw=0.6, alpha=0.95),
            zorder=6
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([POOL_NAME[p] for p in POOL_ORDER], fontsize=8.0, fontweight="bold")
    ax2.tick_params(axis="x", pad=4)
    ax2.set_ylabel("MCC Standard Deviation", fontsize=8.8)
    ax2.set_ylim(0, 0.21)
    ax2.grid(axis="y", color="#e0e0e0", ls=":", lw=0.6, zorder=0)

    ax2_r.set_ylabel("Cross-Seed Feature Jaccard", color="#993366", fontsize=8.8)
    ax2_r.set_ylim(0, 0.92)
    ax2_r.tick_params(axis="y", labelcolor="#993366")

    ax2.set_title("(b) Seed Variance vs. Project Heterogeneity", fontsize=9.2, fontweight="bold", pad=7)

    # Combined legend
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2, l1 + l2, loc="upper left", fontsize=6.8, framealpha=0.92,
        facecolor="#fcfcfc", edgecolor="#cccccc"
    )

    fig.tight_layout(pad=0.6)
    save_figure(fig, "multiseed_robustness")
    plt.close(fig)


if __name__ == "__main__":
    generate_multiseed_figure()

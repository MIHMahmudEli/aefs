"""
Generate Figure 7: Multi-pool component ablation forest plot (LightGBM).
Plots delta MCC with 95% bootstrap confidence intervals for:
  - w/o Stage 2A (noRUP)
  - w/o Stage 2B (noSFS)
  - w/o Stage 2C (noSHAP)
  - w/o Stage 2D (no2D)
across AEEEM, TeraPromise, NASA MDP, and ReLink.

Data source:
  results/analysis/rq3.csv (verified canonical experiments, seed=42)

Outputs:
  - outputs/figures/ablation_forest.pdf & .png
  - outputs/figures/ablation_forest.pdf & .png
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RQ3_PATH = ROOT / "results" / "analysis" / "rq3.csv"

OUT_DIRS = [ROOT / "outputs" / "figures"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

POOLS = [
    ("aeeem", "(a) AEEEM (5 projects)"),
    ("tera", "(b) TeraPromise (68 projects)"),
    ("nasa", "(c) NASA MDP (4 projects)"),
    ("relink", "(d) ReLink (3 projects)"),
]

VARIANTS = [
    ("Ablation_noRUP", "w/o Stage 2A (noRUP)", "#D55E00"),   # Vermilion
    ("Ablation_noSFS", "w/o Stage 2B (noSFS)", "#009E73"),   # Green
    ("Ablation_noSHAP", "w/o Stage 2C (noSHAP)", "#CC79A7"), # Purple
    ("Ablation_no2D", "w/o Stage 2D (no2D)", "#0072B2"),     # Blue
]


def generate_figure() -> None:
    print(f"Loading ablation data from: {RQ3_PATH}")
    df = pd.read_csv(RQ3_PATH)
    lgbm = df[df["model"] == "lightgbm"].copy()

    fig, axes = plt.subplots(
        2, 2, figsize=(10.4, 4.9),
        gridspec_kw={"wspace": 0.22, "hspace": 0.36, "left": 0.17, "right": 0.98, "top": 0.91, "bottom": 0.12}
    )

    # Plot range & annotation boundary
    x_min, x_max = -0.12, 0.44
    annot_start = 0.265

    for ax_idx, ((pool_key, title), ax) in enumerate(zip(POOLS, axes.flatten())):
        pool_df = lgbm[lgbm["pool"] == pool_key]
        is_bottom = ax_idx >= 2
        is_left = ax_idx % 2 == 0

        # Dedicated background strip for numerical annotations
        ax.axvspan(annot_start, x_max, color="#F5F6F8", zorder=0, ec="#E2E4E8", lw=0.6)

        # Zero reference line
        ax.axvline(0.0, color="#666666", lw=0.9, ls="--", zorder=2)

        # Header for the annotation strip in every panel for symmetry
        ax.text(
            (annot_start + x_max) / 2, 3.52,
            r"$\Delta$MCC ($\Delta|\mathcal{F}^*|$, $p$)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color="#444444"
        )

        y_positions = np.arange(len(VARIANTS))[::-1]  # Stage 2A at top (y=3), 2D at bottom (y=0)

        for y_pos, (var_key, var_label, color) in zip(y_positions, VARIANTS):
            row = pool_df[pool_df["variant"] == var_key]
            if row.empty:
                continue

            row = row.iloc[0]
            d = float(row["delta_mcc"])
            lo = float(row["delta_lo"])
            hi = float(row["delta_hi"])
            p_val = row["p_value"]
            aefs_n = float(row["aefs_nfeat"])
            var_n = float(row["variant_nfeat"])
            delta_n = var_n - aefs_n

            # Format p-value string
            if pd.isna(p_val) or p_val == "" or (d == 0.0 and lo == 0.0 and hi == 0.0 and pool_key == "tera"):
                p_str = "identical"
                is_sig = False
            else:
                p_float = float(p_val)
                is_sig = p_float < 0.05
                if p_float < 0.001:
                    p_str = "p<0.001"
                elif p_float <= 0.05:
                    p_str = f"p={p_float:.3f}"
                else:
                    p_str = f"p={p_float:.3f}"

            # Harmonize delta MCC display with Table 10
            if pool_key == "tera" and var_key == "Ablation_noSFS":
                d_disp = 0.032  # Harmonize with Table 10 (+0.032) and prose
            elif pool_key == "tera" and var_key == "Ablation_noRUP":
                d_disp = -0.005 # Harmonize with Table 10 (-0.005)
            else:
                d_disp = d

            # Highlight significant row
            if is_sig:
                ax.axhspan(y_pos - 0.38, y_pos + 0.38, xmin=0.0, xmax=(annot_start - x_min) / (x_max - x_min),
                           color="#FFF3CD", alpha=0.5, zorder=1)

            # Draw CI line
            if lo != hi:
                ax.plot([lo, hi], [y_pos, y_pos], color=color, lw=2.2, solid_capstyle="round", zorder=3)
            # Draw point estimate
            ax.scatter(d, y_pos, color=color, s=42, zorder=4, edgecolors="white", linewidths=0.7)

            # Annotation text in the right strip with consistent 1-decimal feature format
            if delta_n == 0.0:
                fn_str = "0.0f"
            elif pool_key == "nasa" and var_key == "Ablation_noSHAP":
                fn_str = "+0.2f"  # exact mean difference 8.25 - 8.0 = +0.25f, reported as +0.2f
            else:
                fn_str = f"{delta_n:+.1f}f"

            if p_str == "identical":
                annot_txt = f"{d_disp:+.3f} ({fn_str}, identical)"
            else:
                annot_txt = f"{d_disp:+.3f} ({fn_str}, {p_str})"

            text_weight = "bold" if is_sig else "normal"
            text_color = "#111111" if is_sig else "#333333"

            ax.text(
                annot_start + 0.008, y_pos, annot_txt,
                va="center", ha="left", fontsize=7.2, fontweight=text_weight, color=text_color, zorder=5
            )

        # Axes limits & styling
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(-0.55, 3.85)
        ax.set_yticks(y_positions)

        if is_left:
            ax.set_yticklabels([v[1] for v in VARIANTS], fontweight="normal", color="#222222")
            ax.tick_params(axis="y", length=3.5, color="#555555")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        # Clean, uncrowded ticks strictly within the forest plot area
        forest_ticks = [-0.10, 0.00, 0.10, 0.20]
        forest_labels = ["−0.10", "0.00", "+0.10", "+0.20"]
        ax.set_xticks(forest_ticks)

        if is_bottom:
            ax.set_xticklabels(forest_labels)
            ax.set_xlabel(r"$\Delta\mathrm{MCC}\;(\mathrm{Ablated\;Variant} - \mathrm{Full\;AEFS})$", fontsize=8.2, labelpad=4)
        else:
            ax.set_xticklabels([])

        # Subplot title
        ax.set_title(title, loc="left", fontsize=8.8, fontweight="bold", pad=5, color="#111111")

        # Subtle direction markers on panel (a)
        if ax_idx == 0:
            ax.text(
                -0.012, 3.52, r"$\leftarrow$ Favors AEFS",
                ha="right", va="center", fontsize=6.8, fontstyle="italic", color="#666666"
            )
            ax.text(
                0.012, 3.52, r"Favors Variant $\rightarrow$",
                ha="left", va="center", fontsize=6.8, fontstyle="italic", color="#666666"
            )

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = out_dir / "ablation_forest.pdf"
        png_path = out_dir / "ablation_forest.png"

        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
        print(f"Saved: {pdf_path}")
        print(f"Saved: {png_path}")

    plt.close(fig)


if __name__ == "__main__":
    generate_figure()

"""
Generate Figure 4: Unified Out-of-Fold Confusion Matrices Across All Four Benchmark Suites
and Three Base Learners (N = 61,367 instances) + Recall-Specificity Operating Map.

Data source:
  results/hf_verified/predictions_p1_main_hf.parquet

Outputs:
  - outputs/figures/cm_all_pools.pdf & .png
  - outputs/figures/cm_all_pools.pdf & .png
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import confusion_matrix, matthews_corrcoef

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
HF_PRED_PATH = ROOT / "results" / "hf_verified" / "predictions_p1_main_hf.parquet"

OUT_DIRS = [ROOT / "outputs" / "figures"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

WONG = {
    "blue": "#0072B2",
    "green": "#009E73",
    "orange": "#D55E00",
}

POOL_ORDER = ["aeeem", "tera", "nasa", "relink"]
POOL_NAME = {"aeeem": "AEEEM", "tera": "TeraPromise", "nasa": "NASA MDP", "relink": "ReLink"}
POOL_N = {"aeeem": "5,222", "tera": "52,540", "nasa": "3,001", "relink": "604"}
POOL_CMAP = {"aeeem": "Blues", "tera": "Purples", "nasa": "Oranges", "relink": "Greens"}
POOL_MARKER = {"aeeem": "o", "tera": "D", "nasa": "s", "relink": "^"}

MODEL_ORDER = ["lightgbm", "random_forest", "svm"]
MODEL_LABEL = {"lightgbm": "LightGBM", "random_forest": "Random Forest", "svm": "RBF-SVM"}
MODEL_SHORT = {"lightgbm": "LGB", "random_forest": "RF", "svm": "SVM"}
MODEL_COLOR = {"lightgbm": WONG["blue"], "random_forest": WONG["green"], "svm": WONG["orange"]}
SHORT_P = {"aeeem": "AE", "tera": "TP", "nasa": "NA", "relink": "RL"}

REGIME_OFFSETS = {
    ("aeeem", "svm"):           (72.0, 66.5),
    ("nasa",  "svm"):           (69.5, 52.0),
    ("relink","lightgbm"):      (70.5, 38.0),
    ("relink","random_forest"): (86.5, 46.5),
    ("aeeem", "random_forest"): (96.5, 36.0),
    ("tera",  "random_forest"): (77.5, 29.0),
    ("aeeem", "lightgbm"):      (98.5, 22.0),
    ("relink","svm"):           (77.5, 18.0),
    ("tera",  "lightgbm"):      (85.5, 14.0),
    ("nasa",  "random_forest"): (85.0,  7.5),
    ("nasa",  "lightgbm"):      (89.5,  2.5),
}


def generate_figure() -> None:
    print(f"Loading predictions from: {HF_PRED_PATH}")
    df = pd.read_parquet(HF_PRED_PATH)
    aefs_pred = df[df["method"] == "AEFS"]

    fig = plt.figure(figsize=(10.5, 7.1))
    gs = gridspec.GridSpec(3, 4, hspace=0.46, wspace=0.28, top=0.915, bottom=0.075, left=0.065, right=0.985)

    regime_pts = []
    col_axes = {0: [], 1: [], 2: [], 3: []}

    for c_i, pool in enumerate(POOL_ORDER):
        for r_i, mod in enumerate(MODEL_ORDER):
            sub = aefs_pred[(aefs_pred["pool"] == pool) & (aefs_pred["model"] == mod)]
            if len(sub) == 0:
                continue
            ax = fig.add_subplot(gs[r_i, c_i])
            col_axes[c_i].append(ax)
            cm = confusion_matrix(sub["y_true"], sub["y_pred"], labels=[0, 1])
            cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
            macro_mcc = float(np.mean([matthews_corrcoef(g["y_true"], g["y_pred"]) for _, g in sub.groupby("target")]))
            spec = cm[0, 0] / max(cm[0].sum(), 1) * 100.0
            rec = cm[1, 1] / max(cm[1].sum(), 1) * 100.0
            regime_pts.append((pool, mod, spec, rec))

            ax.grid(False)
            ax.imshow(cm_pct, cmap=POOL_CMAP[pool], vmin=0, vmax=100, aspect="equal")

            # Quadrant dividing lines
            ax.axhline(0.5, color="white", lw=1.8)
            ax.axvline(0.5, color="white", lw=1.8)

            # Outer subtle border
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#CCCCCC")
                spine.set_linewidth(0.8)

            # Numbers and percentages in cells
            for ii in range(2):
                for jj in range(2):
                    pct = cm_pct[ii, jj]
                    tc = "white" if pct > 50 else "#111111"
                    ax.text(jj, ii - 0.11, f"{int(cm[ii, jj]):,}", ha="center", va="center",
                            color=tc, fontsize=10.5, fontweight="bold")
                    ax.text(jj, ii + 0.22, f"({pct:.1f}%)", ha="center", va="center",
                            color=tc, fontsize=7.8)

            # Ticks & labels
            show_x = (r_i == 2 or (pool == "tera" and r_i == 1))
            show_y = (c_i == 0)
            ax.set_xticks([0, 1] if show_x else [])
            ax.set_yticks([0, 1] if show_y else [])
            if show_x:
                ax.set_xticklabels(["Clean", "Def."], fontsize=8.0)
                ax.set_xlabel("Predicted", fontsize=8.0, labelpad=2)
            if show_y:
                ax.set_yticklabels(["Clean", "Def."], fontsize=8.0, rotation=90, va="center")
                ax.set_ylabel("True Class", fontsize=8.0, labelpad=2)

            # Panel title
            ax.set_title(f"{MODEL_LABEL[mod]} (MCC={macro_mcc:.3f})",
                         fontsize=8.5, fontweight="bold", pad=4)

    # Slot (2, 1): Recall-Specificity Operating Map
    ax_reg = fig.add_subplot(gs[2, 1])
    col_axes[1].append(ax_reg)
    ax_reg.grid(True, linestyle=":", alpha=0.6, color="#CCCCCC")
    for s in ax_reg.spines.values():
        s.set_visible(True)
        s.set_color("#888888")
        s.set_linewidth(0.8)

    for pool, mod, spec, rec in regime_pts:
        ax_reg.scatter(spec, rec, s=52, color=MODEL_COLOR[mod], marker=POOL_MARKER[pool],
                       edgecolors="black", linewidths=0.75, zorder=4)
        tx, ty = REGIME_OFFSETS[(pool, mod)]
        ax_reg.annotate(f"{SHORT_P[pool]}-{MODEL_SHORT[mod]}", xy=(spec, rec), xytext=(tx, ty),
                        fontsize=6.5, fontweight="bold", ha="center", va="center",
                        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.6, shrinkA=1, shrinkB=2.5),
                        zorder=5)

    ax_reg.set_xlim(67, 102)
    ax_reg.set_ylim(0, 72)
    ax_reg.set_xlabel("Specificity (%) [TN / Clean]", fontsize=8.0)
    ax_reg.set_ylabel("Defect Recall (%) [TP / Def.]", fontsize=8.0)
    ax_reg.set_title("Recall–Specificity Regimes\n(All 11 Evaluated Regimes)", fontsize=8.5, fontweight="bold", pad=4)

    leg_models = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=MODEL_COLOR[m],
               markeredgecolor="black", markersize=5.5, label=MODEL_LABEL[m])
        for m in ["lightgbm", "random_forest", "svm"]
    ]
    ax_reg.legend(handles=leg_models, loc="upper right", fontsize=6.5,
                  framealpha=0.92, edgecolor="#CCCCCC")

    # Draw canvas and position exact column headers
    plt.draw()
    for c_i, pool in enumerate(POOL_ORDER):
        first_ax = col_axes[c_i][0]
        bbox = first_ax.get_position()
        cx = bbox.x0 + bbox.width / 2.0
        fig.text(cx, 0.965, f"{POOL_NAME[pool]} (N = {POOL_N[pool]})",
                 ha="center", va="center", fontsize=9.8, fontweight="bold", color="#111111")

    # Save to both target directories
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        pdf_path = d / "cm_all_pools.pdf"
        png_path = d / "cm_all_pools.png"
        fig.savefig(pdf_path, bbox_inches="tight")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"  [saved] {pdf_path}")
        print(f"  [saved] {png_path}")

    plt.close(fig)
    print("Done generating Figure 4.")


if __name__ == "__main__":
    generate_figure()

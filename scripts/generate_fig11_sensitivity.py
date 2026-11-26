"""
Generate Figure 11: Hyperparameter Sensitivity of LightGBM MCC and Selected Feature Counts.
  (a) sensitivity_shap: TreeSHAP pruning threshold tau_shap sweep across all 4 suites.
  (b) sensitivity_stability: Stability consensus threshold theta sweep across all 4 suites.

Data source:
  - results/hf_verified/all_sensitivity_hf.csv (canonical HF LOPO evaluations, N=80)

Outputs:
  - outputs/figures/sensitivity_shap.pdf & .png
  - outputs/figures/sensitivity_stability.pdf & .png
  - outputs/figures/sensitivity_shap.pdf & .png
  - outputs/figures/sensitivity_stability.pdf & .png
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
SENSITIVITY_PATH = ROOT / "results" / "hf_verified" / "all_sensitivity_hf.csv"

OUT_DIRS = [ROOT / "outputs" / "figures"]

# Standard Publication Typography
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.45,
    "lines.linewidth": 1.8,
})

POOL_COLOR = {
    "aeeem": "#0072B2",   # Wong Blue
    "relink": "#009E73",  # Wong Bluish Green
    "tera": "#785EF0",    # IBM Purple
    "nasa": "#D55E00",    # Wong Vermillion / Orange
}
POOL_MARKER = {
    "aeeem": "D",
    "relink": "s",
    "tera": "o",
    "nasa": "^",
}
POOL_NAME = {
    "aeeem": "AEEEM",
    "relink": "ReLink",
    "tera": "TeraPromise",
    "nasa": "NASA MDP",
}
POOLS_ORDER = ["aeeem", "relink", "tera", "nasa"]


def save_figure(fig: plt.Figure, stem: str):
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = out_dir / f"{stem}.pdf"
        png_path = out_dir / f"{stem}.png"
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
        print(f"Saved {pdf_path.relative_to(ROOT)} and .png")


def generate_subfigures():
    df = pd.read_csv(SENSITIVITY_PATH)

    configs = [
        {
            "experiment": "shap",
            "stem": "sensitivity_shap",
            "xlabel": r"TreeSHAP Mass Threshold ($\tau_{\mathrm{shap}}$)",
            "default_val": 0.02,
            "default_label": r"Default ($\tau=0.02$)",
            "vals": [0.01, 0.02, 0.03, 0.05],
            "xtick_labels": ["1%", "2%", "3%", "5%"],
        },
        {
            "experiment": "stability",
            "stem": "sensitivity_stability",
            "xlabel": r"Stability Consensus Threshold ($\theta$ source agreement)",
            "default_val": 0.30,
            "default_label": r"Default ($\theta=0.30$)",
            "vals": [0.20, 0.30, 0.40, 0.50],
            "xtick_labels": ["20%", "30%", "40%", "50%"],
        },
    ]

    for cfg in configs:
        exp = cfg["experiment"]
        stem = cfg["stem"]
        sub = df[df["experiment"] == exp].copy()
        sub["setting"] = sub["setting"].astype(float)
        grp = sub.groupby(["pool", "setting"])[["test_mcc", "n_features"]].mean()

        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        xs = np.arange(len(cfg["vals"]))
        dflt_idx = cfg["vals"].index(cfg["default_val"])

        # Default operating threshold vertical marker
        ax.axvline(dflt_idx, color="#777777", ls="--", lw=1.2, zorder=1)
        ax.text(
            dflt_idx + 0.06, 0.345, cfg["default_label"],
            fontsize=8.0, color="#444444", fontweight="bold", va="center"
        )

        for pool in POOLS_ORDER:
            ys = [float(grp.loc[(pool, v), "test_mcc"]) for v in cfg["vals"]]
            fs = [float(grp.loc[(pool, v), "n_features"]) for v in cfg["vals"]]
            col = POOL_COLOR[pool]
            mk = POOL_MARKER[pool]

            ax.plot(
                xs, ys,
                color=col, marker=mk, markersize=7.0, markeredgecolor="white",
                markeredgewidth=0.7, lw=2.0, label=POOL_NAME[pool], zorder=4
            )

            # High-precision point annotation: MCC (feature_count f)
            for xi, yi, fi in zip(xs, ys, fs):
                if pool == "tera":
                    dy = -0.019
                    va = "top"
                elif pool == "relink":
                    dy = 0.014
                    va = "bottom"
                elif pool == "aeeem":
                    dy = 0.014
                    va = "bottom"
                else:  # nasa
                    dy = 0.014
                    va = "bottom"

                ax.text(
                    xi, yi + dy, f"{yi:.3f} ({fi:.1f}f)",
                    ha="center", va=va, fontsize=7.2, color=col,
                    fontweight="bold", zorder=5
                )

        ax.set_xticks(xs)
        ax.set_xticklabels(cfg["xtick_labels"], fontweight="bold", fontsize=8.5)
        ax.set_xlabel(cfg["xlabel"], fontsize=9.2, labelpad=5)
        ax.set_ylabel("Mean LightGBM MCC", fontsize=9.2, labelpad=5)
        ax.set_xlim(-0.4, 3.4)
        ax.set_ylim(-0.035, 0.375)
        ax.grid(axis="y", color="#e0e0e0", ls=":", lw=0.6, zorder=0)

        # Clean compact legend at bottom
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, -0.27),
            ncol=4, fontsize=7.8, frameon=True,
            facecolor="#fcfcfc", edgecolor="#cccccc", framealpha=0.92
        )

        save_figure(fig, stem)
        plt.close(fig)


if __name__ == "__main__":
    generate_subfigures()

"""
Generate Figure 10: Canonical HF Convergence and Computational Cost Profiles.
  (a) convergence_funnel: Stage-wise feature survival funnel across all 80 LOPO folds.
  (b) runtime_profile: Log-scale end-to-end fold runtime vs baselines + stage-wise cost decomposition.

Data sources:
  - results/hf_verified/stage_trace_hf.csv
  - results/hf_verified/all_sensitivity_hf.csv (experiment == 'runtime')

Outputs:
  - outputs/figures/convergence_funnel.pdf & .png
  - outputs/figures/runtime_profile.pdf & .png
  - outputs/figures/convergence_funnel.pdf & .png
  - outputs/figures/runtime_profile.pdf & .png
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
STAGE_TRACE_PATH = ROOT / "results" / "hf_verified" / "stage_trace_hf.csv"
SENSITIVITY_PATH = ROOT / "results" / "hf_verified" / "all_sensitivity_hf.csv"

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
    "green": "#009E73",
    "orange": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "grey": "#888888",
}

POOL_COLOR = {
    "aeeem": WONG["blue"],
    "tera": WONG["green"],
    "nasa": WONG["orange"],
    "relink": WONG["purple"],
}

POOL_MARKER = {
    "aeeem": "o",
    "tera": "D",
    "nasa": "s",
    "relink": "^",
}

POOL_NAME = {
    "aeeem": "AEEEM",
    "tera": "TeraPromise",
    "nasa": "NASA MDP",
    "relink": "ReLink",
}


def generate_subfig_10a(df_st: pd.DataFrame) -> None:
    """Generate Figure 10a: convergence_funnel.pdf & .png."""
    print("Generating Figure 10a: convergence_funnel...")
    p1_st = df_st[df_st["_task_id"].str.startswith("P1_main")]
    stage_cols = ["original_nfeat", "after_rup_nfeat", "after_sfs_nfeat", "after_shap_nfeat", "after_stability_nfeat"]
    stage_labels = ["Original\nInput", "Stage 2A\nRUP", "Stage 2B\nSFS", "Stage 2C\nTreeSHAP", "Stage 2D\nFinal"]
    st_means = p1_st.groupby("pool")[stage_cols].mean()

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x_st = np.arange(len(stage_cols))

    for pool in ["aeeem", "nasa", "relink", "tera"]:
        vals = [float(st_means.loc[pool, c]) for c in stage_cols]
        col, mk = POOL_COLOR[pool], POOL_MARKER[pool]
        ax.plot(x_st, vals, marker=mk, markersize=7.5, color=col, lw=2.3, label=POOL_NAME[pool], zorder=4)

        # Labels for Initial point
        y_off = 2.2 if pool != "tera" else -3.8
        ax.text(0, vals[0] + y_off, f"{vals[0]:.1f}", color=col, fontsize=8.0, fontweight="bold", ha="center")

        # Labels for Stage 2A RUP
        if pool == "tera":
            ax.text(1 + 0.14, vals[1], f"{vals[1]:.1f}", color=col, fontsize=8.0, fontweight="bold", va="center", ha="left")
        elif pool == "nasa":
            ax.text(1, vals[1] + 2.2, f"{vals[1]:.1f}", color=col, fontsize=8.0, fontweight="bold", ha="center")
        elif pool == "aeeem":
            ax.text(1, vals[1] + 2.2, f"{vals[1]:.1f}", color=col, fontsize=8.0, fontweight="bold", ha="center")
        else:  # relink
            ax.text(1, vals[1] - 4.0, f"{vals[1]:.1f}", color=col, fontsize=8.0, fontweight="bold", ha="center")

    # Clean right-hand tail annotations without overlapping
    tail_y = {"nasa": 13.2, "aeeem": 9.4, "relink": 5.6, "tera": 1.8}
    for pool in ["nasa", "aeeem", "relink", "tera"]:
        vals = [float(st_means.loc[pool, c]) for c in stage_cols]
        txt = f"{POOL_NAME[pool]}: {vals[2]:.1f} → {vals[3]:.1f} → {vals[4]:.1f}"
        ax.annotate(txt, xy=(4, vals[4]), xytext=(4.28, tail_y[pool]),
                    fontsize=7.6, fontweight="bold", color=POOL_COLOR[pool], va="center",
                    arrowprops=dict(arrowstyle="-", color=POOL_COLOR[pool], lw=0.8, alpha=0.7))

    ax.set_xticks(x_st)
    ax.set_xticklabels(stage_labels, fontsize=8.2)
    ax.set_ylabel("Mean Surviving Features", fontsize=8.5)
    ax.set_xlim(-0.35, 5.85)
    ax.set_ylim(0, 68)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.94)
    ax.grid(axis="y", ls=":", color="#E0E0E0", lw=0.7, zorder=0)

    fig.tight_layout(pad=0.5)

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = out_dir / "convergence_funnel.pdf"
        png_path = out_dir / "convergence_funnel.png"
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
        print(f"Saved: {pdf_path}")
        print(f"Saved: {png_path}")

    plt.close(fig)


def generate_subfig_10b(df_sens: pd.DataFrame) -> None:
    """Generate Figure 10b: runtime_profile.pdf & .png."""
    print("Generating Figure 10b: runtime_profile...")
    rt_sub = df_sens[df_sens["experiment"] == "runtime"].copy()
    rt_mean = rt_sub.groupby(["pool", "setting"])["runtime_s"].mean().unstack()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.8, 3.65),
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28, "left": 0.12, "right": 0.98, "top": 0.90, "bottom": 0.15}
    )

    # -------------------------------------------------------------------------
    # Panel (a): End-to-End Fold Runtime vs Baselines
    # -------------------------------------------------------------------------
    methods_rt = ["AEFS.total", "FilterMI.pipeline", "WrapperRFE.pipeline", "AllFeatures.pipeline"]
    m_disp = {
        "AEFS.total": "AEFS",
        "FilterMI.pipeline": "FilterMI",
        "WrapperRFE.pipeline": "WrapperRFE",
        "AllFeatures.pipeline": "AllFeatures",
    }
    y_base = np.arange(len(methods_rt))[::-1]
    bar_offsets = {"aeeem": 0.24, "tera": 0.08, "nasa": -0.08, "relink": -0.24}

    for y_pos, mkey in zip(y_base, methods_rt):
        for pool in ["aeeem", "tera", "nasa", "relink"]:
            val = float(rt_mean.loc[pool, mkey])
            yp = y_pos + bar_offsets[pool]
            col = POOL_COLOR[pool]
            ax1.hlines(yp, 0.1, val, color=col, lw=1.6, zorder=2)
            ax1.scatter(val, yp, color=col, s=42, zorder=3)
            ax1.text(val * 1.15, yp, f"{val:.2f}s" if val < 10 else f"{val:.1f}s",
                     va="center", ha="left", fontsize=7.2, color=col, fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlim(0.1, 240)
    ax1.set_yticks(y_base)
    ax1.set_yticklabels([m_disp[m] for m in methods_rt], fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Mean Wall-Clock Time per LOPO Fold (s, log scale)", fontsize=8.2)
    ax1.set_title("End-to-End Fold Runtime vs. Baselines", fontsize=8.8, fontweight="bold", pad=5)
    ax1.legend([Line2D([0], [0], marker="o", color=POOL_COLOR[p], lw=1.5, markersize=5.5, label=POOL_NAME[p])
                for p in ["aeeem", "tera", "nasa", "relink"]],
               ["AEEEM", "TeraPromise", "NASA MDP", "ReLink"],
               loc="lower right", fontsize=7.0, framealpha=0.92)
    ax1.grid(axis="x", ls=":", color="#E0E0E0", lw=0.7, zorder=0)

    # -------------------------------------------------------------------------
    # Panel (b): 100% Stacked Stage-Wise Cost Decomposition
    # -------------------------------------------------------------------------
    stages_rt = ["AEFS.sfs", "AEFS.fit_predict", "AEFS.stability", "AEFS.shap", "AEFS.rup"]
    stage_names_rt = ["Stage 2B (SFS)", "Stage 3 (Fit/Predict)", "Stage 2D (Stability)", "Stage 2C (TreeSHAP)", "Stage 2A (RUP)"]
    stage_cols_rt = [WONG["blue"], WONG["sky"], WONG["green"], WONG["amber"], WONG["grey"]]

    pools_stacked = ["aeeem", "tera", "nasa", "relink"]
    y_st_rt = np.arange(len(pools_stacked))[::-1]
    lefts = np.zeros(len(pools_stacked))

    for sk, sname, scol in zip(stages_rt, stage_names_rt, stage_cols_rt):
        shares = []
        for p in pools_stacked:
            tot = float(rt_mean.loc[p, ["AEFS.sfs", "AEFS.fit_predict", "AEFS.stability", "AEFS.shap", "AEFS.rup"]].sum())
            shares.append(float(rt_mean.loc[p, sk]) / tot * 100.0)
        shares = np.asarray(shares)
        ax2.barh(y_st_rt, shares, left=lefts, color=scol, edgecolor="white", lw=0.7, height=0.52, label=sname, zorder=3)
        if sk == "AEFS.sfs":
            for yp, sh in zip(y_st_rt, shares):
                ax2.text(sh / 2.0, yp, f"Stage 2B (SFS)\n{sh:.1f}%", va="center", ha="center",
                         color="white", fontsize=7.5, fontweight="bold")
        lefts += shares

    ax2.set_yticks(y_st_rt)
    ax2.set_yticklabels([f"{POOL_NAME[p]}\n({rt_mean.loc[p, 'AEFS.total']:.2f} s)" for p in pools_stacked],
                        fontsize=7.8, fontweight="bold")
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Total AEFS Runtime (%)", fontsize=8.2)
    ax2.set_title("Stage-Wise Cost Decomposition", fontsize=8.8, fontweight="bold", pad=5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=3, fontsize=6.8, framealpha=0.92)

    fig.tight_layout(pad=0.5)

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = out_dir / "runtime_profile.pdf"
        png_path = out_dir / "runtime_profile.png"
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
        print(f"Saved: {pdf_path}")
        print(f"Saved: {png_path}")

    plt.close(fig)


def main() -> None:
    print(f"Loading stage trace data from: {STAGE_TRACE_PATH}")
    df_st = pd.read_csv(STAGE_TRACE_PATH)
    generate_subfig_10a(df_st)

    print(f"Loading sensitivity data from: {SENSITIVITY_PATH}")
    df_sens = pd.read_csv(SENSITIVITY_PATH)
    generate_subfig_10b(df_sens)

    print("Done generating Figure 10 subfigures.")


if __name__ == "__main__":
    main()

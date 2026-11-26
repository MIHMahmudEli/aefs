"""
Generate Figure 8: Canonical LightGBM TreeSHAP Explainability Profiles.
Generates two complementary subfigures across all 80 LOPO folds:
  (a) shap_summary_aeeem: AEEEM directional TreeSHAP beeswarm and global attribution mass (N=5,222, 5 folds).
  (b) shap_cross_suite_3p: 1x3 cross-suite core TreeSHAP drivers for TeraPromise (68 folds), NASA MDP (4 folds), and ReLink (3 folds).

Data source:
  results/hf_verified/treeshap_p1_main_hf.parquet (canonical HF verified artifacts, seed=42)

Outputs:
  - outputs/figures/shap_summary_aeeem.pdf & .png
  - outputs/figures/shap_cross_suite_3p.pdf & .png
  - outputs/figures/shap_summary_aeeem.pdf & .png
  - outputs/figures/shap_cross_suite_3p.pdf & .png
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = ROOT / "results" / "hf_verified" / "treeshap_p1_main_hf.parquet"

OUT_DIRS = [ROOT / "outputs" / "figures"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

WONG = {
    "blue": "#0072B2",    # Core consensus (>=75%)
    "sky": "#56B4E9",     # Shared consensus (40-74%)
    "grey": "#888888",    # Target-specific (<40%)
    "dark_grey": "#222222",
}

FEAT_PRETTY_AEEEM = {
    "ck_oo_numberOfPublicMethods": "Public Method Count",
    "ck_oo_fanOut": "Fan-Out Outgoing Coupling",
    "numberOfNonTrivialBugsFoundUntil": "Prior Non-Trivial Bugs",
    "ck_oo_numberOfAttributes": "Class Attributes Count",
    "ck_oo_numberOfMethods": "Total Method Count",
    "WCHU_cbo": "WCHU CBO Coupling",
    "ck_oo_cbo": "Coupling Between Objects (CBO)",
    "ck_oo_fanIn": "Fan-In Incoming Coupling",
    "ck_oo_numberOfPrivateMethods": "Private Method Count",
    "CvsExpEntropy": "CVS Entropy",
}

FEAT_PRETTY_3P = {
    "cbo": "CBO (Coupling)",
    "ce": "Ce (Eff. Coupling)",
    "moa": "MOA (Aggregation)",
    "rfc": "RFC (Resp./Class)",
    "ca": "Ca (Aff. Coupling)",
    "max_cc": "Max McCabe CC",
    "dam": "DAM (Data Acc.)",
    "PARAMETER_COUNT": "Parameter Count",
    "CALL_PAIRS": "Call Pairs",
    "LOC_CODE_AND_COMMENT": "LOC Code+Cmt.",
    "NUM_UNIQUE_OPERATORS": "Unique Operators",
    "CYCLOMATIC_DENSITY": "Cyclom. Density",
    "NUM_UNIQUE_OPERANDS": "Unique Operands",
    "DESIGN_COMPLEXITY": "Design Compl.",
    "AvgLineCode": "Avg Line Code",
    "AvgLineBlank": "Avg Line Blank",
    "AvgLine": "Avg Line Total",
    "AvgLineComment": "Avg Line Cmt.",
    "CountSemicolon": "Semicolon Cnt.",
    "CountStmtExe": "Executable Stmts",
    "SumEssential": "Sum Essential",
}


def generate_subfig_8a(hf_shap: pd.DataFrame) -> None:
    """Generate Figure 8a: AEEEM directional TreeSHAP beeswarm and mean attribution mass."""
    print("Generating Figure 8a: shap_summary_aeeem...")
    ae_shap = hf_shap[hf_shap["pool"] == "aeeem"].copy()

    ae_stats = []
    for feat, grp in ae_shap.groupby("feature"):
        ae_stats.append({
            "feature": feat,
            "folds": int(grp["target"].nunique()),
            "mean_abs": float(grp["shap_value"].abs().mean()),
            "n_rows": len(grp),
        })
    ae_stats_df = pd.DataFrame(ae_stats).sort_values(["folds", "mean_abs"], ascending=[False, False]).head(10)
    feats_ordered = list(ae_stats_df["feature"])[::-1]  # bottom to top

    fig = plt.figure(figsize=(9.2, 3.65))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.65, 1.0], wspace=0.24,
                           left=0.18, right=0.98, top=0.90, bottom=0.15)
    ax_bee = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    cmap_cool = plt.get_cmap("coolwarm")
    rng = np.random.default_rng(42)
    ax_bee.axvline(0, color="#444444", ls="--", lw=0.9, zorder=1)

    y_ticks = np.arange(len(feats_ordered))
    for y_i, feat in enumerate(feats_ordered):
        sub = ae_shap[ae_shap["feature"] == feat]
        vals = sub["feature_value"].to_numpy()
        sh = sub["shap_value"].to_numpy()

        lo, hi = np.percentile(vals, 2), np.percentile(vals, 98)
        norm_v = np.clip((vals - lo) / max(hi - lo, 1e-9), 0, 1)

        jitter = rng.normal(0, 0.12, size=len(sh))
        ax_bee.scatter(sh, y_i + jitter, c=norm_v, cmap=cmap_cool, vmin=0, vmax=1,
                       s=5.0, alpha=0.65, edgecolors="none", rasterized=True, zorder=3)

    ax_bee.set_yticks(y_ticks)
    ax_bee.set_yticklabels([FEAT_PRETTY_AEEEM.get(f, f) for f in feats_ordered], fontsize=7.8)
    ax_bee.set_xlabel(r"TreeSHAP Impact on Defect Log-Odds ($\phi_f(x)$)", fontsize=8.2)
    ax_bee.set_title("Directional Attribution Distribution ($N = 5,222$)", fontsize=8.8, fontweight="bold", pad=5)

    sm = plt.cm.ScalarMappable(cmap=cmap_cool, norm=Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_bee, pad=0.02, aspect=24)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature Value (Normalized)", fontsize=7.2)

    tier_colors = []
    for f in feats_ordered:
        fc = int(ae_stats_df.loc[ae_stats_df["feature"] == f, "folds"].iloc[0])
        if fc >= 4:
            tier_colors.append(WONG["blue"])
        elif fc >= 2:
            tier_colors.append(WONG["sky"])
        else:
            tier_colors.append(WONG["grey"])

    means_ordered = [float(ae_stats_df.loc[ae_stats_df["feature"] == f, "mean_abs"].iloc[0]) for f in feats_ordered]
    folds_ordered = [int(ae_stats_df.loc[ae_stats_df["feature"] == f, "folds"].iloc[0]) for f in feats_ordered]

    ax_bar.barh(y_ticks, means_ordered, color=tier_colors, edgecolor="#222222", linewidth=0.55, height=0.65, zorder=3)
    for y_i, (mv, fc) in enumerate(zip(means_ordered, folds_ordered)):
        ax_bar.text(mv + 0.02, y_i, f"{mv:.3f} ({fc}/5)", va="center", ha="left", fontsize=7.2, color="#111111")
    ax_bar.set_yticks(y_ticks)
    ax_bar.set_yticklabels([])
    ax_bar.set_xlim(0, max(means_ordered) * 1.48)
    ax_bar.set_xlabel(r"Mean Attribution Mass ($|\phi_f|$)", fontsize=8.2)
    ax_bar.set_title(r"Global Attribution Mass ($|\phi_f|$)", fontsize=8.8, fontweight="bold", pad=5)

    leg_t = [
        mpatches.Patch(color=WONG["blue"], label=r"Core Consensus ($\geq$75% folds)"),
        mpatches.Patch(color=WONG["sky"], label="Shared Consensus (40–74%)"),
        mpatches.Patch(color=WONG["grey"], label="Target-Specific (<40%)"),
    ]
    ax_bar.legend(handles=leg_t, loc="upper center", bbox_to_anchor=(0.50, -0.16), ncol=3, fontsize=7.0, framealpha=0.92)

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = out_dir / "shap_summary_aeeem.pdf"
        png_path = out_dir / "shap_summary_aeeem.png"
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
        print(f"Saved: {pdf_path}")
        print(f"Saved: {png_path}")

    plt.close(fig)


def generate_subfig_8b(hf_shap: pd.DataFrame) -> None:
    """Generate Figure 8b: 1x3 cross-suite core TreeSHAP drivers (TeraPromise, NASA MDP, ReLink)."""
    print("Generating Figure 8b: shap_cross_suite_3p...")
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.45))

    cfg_3p = [
        ("tera", "TeraPromise — CK Core (68 folds, 20→5.0)", 68),
        ("nasa", "NASA MDP — McCabe/Halstead (4 folds, 37→8.0)", 4),
        ("relink", "ReLink — Complexity/Size (3 folds, 26→5.7)", 3),
    ]

    for ax, (pool, ptitle, n_tot) in zip(axes, cfg_3p):
        psub = hf_shap[hf_shap["pool"] == pool]
        rows = []
        for feat, g in psub.groupby("feature"):
            fv = g["feature_value"].values
            sv = g["shap_value"].values
            if np.std(fv) > 1e-9 and np.std(sv) > 1e-9:
                r = np.corrcoef(fv, sv)[0, 1]
            else:
                r = 0.0
            rows.append({
                "feature": feat,
                "folds": int(g["target"].nunique()),
                "freq": g["target"].nunique() / n_tot,
                "mean_abs": float(g["shap_value"].abs().mean()),
                "corr": float(r),
            })
        sdf = pd.DataFrame(rows).sort_values(["freq", "mean_abs"], ascending=[False, False]).head(7).iloc[::-1]
        ys = np.arange(len(sdf))
        cols = [WONG["blue"] if fr >= 0.75 else (WONG["sky"] if fr >= 0.40 else WONG["grey"]) for fr in sdf["freq"]]
        ax.barh(ys, sdf["mean_abs"], color=cols, edgecolor="#222222", lw=0.55, height=0.65, zorder=3)
        xmax = max(sdf["mean_abs"])

        for y_i, (_, r_row) in enumerate(sdf.iterrows()):
            sign = "+" if r_row["corr"] >= 0 else ""
            ax.text(r_row["mean_abs"] + xmax * 0.035, y_i,
                    f"{r_row['mean_abs']:.2f} ({int(r_row['folds'])}/{n_tot}, r={sign}{r_row['corr']:.2f})",
                    va="center", ha="left", fontsize=6.8, color="#111111")

        ax.set_yticks(ys)
        ax.set_yticklabels([FEAT_PRETTY_3P.get(f, f) for f in sdf["feature"]], fontsize=7.6)
        ax.set_xlim(0, xmax * 2.05)
        ax.set_xlabel(r"Mean Attribution Mass ($|\phi_f|$)", fontsize=8.2)
        ax.set_title(ptitle, fontsize=8.5, fontweight="bold", pad=5)

    leg_3p = [
        mpatches.Patch(color=WONG["blue"], label=r"Core Consensus ($\geq$75% folds)"),
        mpatches.Patch(color=WONG["sky"], label="Shared Consensus (40–74% folds)"),
        mpatches.Patch(color=WONG["grey"], label="Target-Specific (<40% folds)"),
    ]
    fig.legend(handles=leg_3p, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01), fontsize=7.4, framealpha=0.92)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.23, top=0.90, wspace=0.48)

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = out_dir / "shap_cross_suite_3p.pdf"
        png_path = out_dir / "shap_cross_suite_3p.png"
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
        print(f"Saved: {pdf_path}")
        print(f"Saved: {png_path}")

    plt.close(fig)


def main() -> None:
    print(f"Loading TreeSHAP data from: {PARQUET_PATH}")
    hf_shap = pd.read_parquet(PARQUET_PATH)
    generate_subfig_8a(hf_shap)
    generate_subfig_8b(hf_shap)
    print("Done generating Figure 8 subfigures.")


if __name__ == "__main__":
    main()

"""
Generate Figure 5: Multi-learner ranking discrimination (ROC) and Precision-Recall (PR) lift
across all four benchmark suites (N = 61,367 instances).

Outputs:
  - figures/roc_1x4.pdf & .png (Panel a)
  - figures/pr_1x4.pdf & .png  (Panel b)
Saved to:
  - outputs/figures/
  - outputs/figures/
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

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
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.4,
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

MODEL_COLOR = {
    "lightgbm": WONG["blue"],
    "random_forest": WONG["green"],
    "svm": WONG["orange"],
}

STRIP_PANELS = [
    ("aeeem",  "AEEEM (5 folds, N=5,222)"),
    ("tera",   "TeraPromise (68 folds, N=52,540)"),
    ("nasa",   "NASA MDP (4 folds, N=3,001)"),
    ("relink", "ReLink (3 folds, N=604)"),
]


def save_figure(fig: plt.Figure, stem: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        pdf_path = d / f"{stem}.pdf"
        png_path = d / f"{stem}.png"
        fig.savefig(pdf_path, bbox_inches="tight")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"  [saved] {pdf_path}")
        print(f"  [saved] {png_path}")
    plt.close(fig)


def generate_roc_strip(aefs_pred: pd.DataFrame) -> None:
    print("Generating roc_1x4...")
    fpr_grid = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 2.75), sharex=True, sharey=True)

    for idx_p, (ax, (pool, ptitle)) in enumerate(zip(axes, STRIP_PANELS)):
        ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1.0, label="Rand (0.500)", zorder=1)
        psub = aefs_pred[aefs_pred["pool"] == pool]

        for mod in ["lightgbm", "random_forest", "svm"]:
            msub = psub[psub["model"] == mod]
            if len(msub) == 0:
                continue

            tprs, fold_aucs = [], []
            for _, grp in msub.groupby("target"):
                if grp["y_true"].nunique() < 2:
                    continue
                fpr, tpr, _ = roc_curve(grp["y_true"], grp["y_proba"])
                fold_aucs.append(auc(fpr, tpr))
                itpr = np.interp(fpr_grid, fpr, tpr)
                itpr[0] = 0.0
                tprs.append(itpr)

            arr = np.asarray(tprs)
            mean_t = arr.mean(axis=0)
            mean_t[-1] = 1.0
            std_t = arr.std(axis=0)
            m_auc = float(np.mean(fold_aucs))
            p_auc = float(roc_auc_score(msub["y_true"], msub["y_proba"]))
            short_m = {"lightgbm": "LGBM", "random_forest": "RF", "svm": "SVM"}[mod]
            col = MODEL_COLOR[mod]

            ax.plot(fpr_grid, mean_t, color=col, lw=1.8,
                    label=f"{short_m} ({m_auc:.3f} / {p_auc:.3f})", zorder=3)
            ax.fill_between(fpr_grid, np.maximum(mean_t - std_t, 0), np.minimum(mean_t + std_t, 1),
                            color=col, alpha=0.13, zorder=2)

        ax.set_title(ptitle, fontsize=8.5, fontweight="bold", pad=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("False Positive Rate", fontsize=8.0)
        if idx_p == 0:
            ax.set_ylabel("True Positive Rate", fontsize=8.0)

        leg = ax.legend(loc="lower right", title="Macro / Pool AUC", title_fontsize=6.4,
                        fontsize=6.4, framealpha=0.92, edgecolor="#CCCCCC",
                        handlelength=1.1, handletextpad=0.25, borderpad=0.28, labelspacing=0.22)
        leg.get_title().set_fontweight("bold")
        ax.grid(True, linestyle=":", alpha=0.6, color="#CCCCCC")

    fig.subplots_adjust(left=0.055, right=0.990, bottom=0.17, top=0.88, wspace=0.14)
    save_figure(fig, "roc_1x4")


def generate_pr_strip(aefs_pred: pd.DataFrame) -> None:
    print("Generating pr_1x4...")
    rec_grid = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 2.75), sharex=True, sharey=True)

    for idx_p, (ax, (pool, ptitle)) in enumerate(zip(axes, STRIP_PANELS)):
        psub = aefs_pred[aefs_pred["pool"] == pool]
        base_rate = float(psub["y_true"].mean())
        ax.axhline(base_rate, ls="--", color="#888888", lw=1.0,
                   label=f"Base ({base_rate:.3f})", zorder=1)

        for mod in ["lightgbm", "random_forest", "svm"]:
            msub = psub[psub["model"] == mod]
            if len(msub) == 0:
                continue

            interp_precs, fold_aps = [], []
            for _, grp in msub.groupby("target"):
                if grp["y_true"].nunique() < 2:
                    continue
                prec, rec, _ = precision_recall_curve(grp["y_true"], grp["y_proba"])
                fold_aps.append(average_precision_score(grp["y_true"], grp["y_proba"]))
                interp_precs.append(np.interp(rec_grid, rec[::-1], prec[::-1]))

            arr = np.asarray(interp_precs)
            mean_p = arr.mean(axis=0)
            std_p = arr.std(axis=0)
            m_ap = float(np.mean(fold_aps))
            p_ap = float(average_precision_score(msub["y_true"], msub["y_proba"]))
            short_m = {"lightgbm": "LGBM", "random_forest": "RF", "svm": "SVM"}[mod]
            col = MODEL_COLOR[mod]

            ax.plot(rec_grid, mean_p, color=col, lw=1.8,
                    label=f"{short_m} ({m_ap:.3f} / {p_ap:.3f})", zorder=3)
            ax.fill_between(rec_grid, np.maximum(mean_p - std_p, 0), np.minimum(mean_p + std_p, 1),
                            color=col, alpha=0.13, zorder=2)

        ax.set_title(ptitle, fontsize=8.5, fontweight="bold", pad=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("Defect Recall (TPR)", fontsize=8.0)
        if idx_p == 0:
            ax.set_ylabel("Defect Precision", fontsize=8.0)

        leg = ax.legend(loc="upper right", title="Macro / Pool AP", title_fontsize=6.4,
                        fontsize=6.4, framealpha=0.92, edgecolor="#CCCCCC",
                        handlelength=1.1, handletextpad=0.25, borderpad=0.28, labelspacing=0.22)
        leg.get_title().set_fontweight("bold")
        ax.grid(True, linestyle=":", alpha=0.6, color="#CCCCCC")

    fig.subplots_adjust(left=0.055, right=0.990, bottom=0.17, top=0.88, wspace=0.14)
    save_figure(fig, "pr_1x4")


def main() -> None:
    print(f"Loading predictions from: {HF_PRED_PATH}")
    df = pd.read_parquet(HF_PRED_PATH)
    aefs_pred = df[df["method"] == "AEFS"]

    generate_roc_strip(aefs_pred)
    generate_pr_strip(aefs_pred)
    print("Done generating Figure 5 panels (roc_1x4 and pr_1x4).")


if __name__ == "__main__":
    main()

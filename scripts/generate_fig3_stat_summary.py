"""
AEFS Manuscript: Publication-Grade Regeneration of Figure 3 (Statistical Benchmarking).

Regenerates Figure 3 (stat_summary.pdf and stat_summary.png):
  (a) Friedman-Nemenyi Critical Difference diagrams (CD = 1.293, alpha = 0.05) on TeraPromise (N = 68)
      - (a1) LightGBM: chi^2 = 39.98, p < 0.001
      - (a2) Random Forest: chi^2 = 51.74, p < 0.001
      Orange clique bars link selectors whose mean ranks do not differ significantly.
  (b) Cross-Classifier Cliff's delta effect-size matrix comparing AEFS against all six competitors
      across all 11 canonical pool-learner regimes (blue: AEFS higher; red: baseline higher; bold: |delta| >= 0.33).

All data sourced directly from verified artifacts:
  - results/hf_verified/all_metrics_hf.csv (Tasks P1_main and P5_cpdp, seed 42)
  - results/analysis/rq4.csv (Friedman chi2, p-values, Nemenyi CD, and average ranks)
Outputs saved as vector PDF and 300 DPI PNG to both:
  - outputs/figures/
  - outputs/figures/
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HF_PATH = os.path.join(BASE_DIR, "results", "hf_verified", "all_metrics_hf.csv")
RQ4_PATH = os.path.join(BASE_DIR, "results", "analysis", "rq4.csv")

OUT_DIRS = [os.path.join(BASE_DIR, "outputs", "figures")]

for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)

# ── Global Styling ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         7.8,
    "axes.titlesize":    8.5,
    "axes.titleweight":  "bold",
    "axes.labelsize":    8.0,
    "xtick.labelsize":   7.5,
    "ytick.labelsize":   7.5,
    "legend.fontsize":   7.0,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.75,
    "axes.grid":         False,
    "savefig.dpi":       300,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

WONG_BLUE = "#0072B2"
CLIQUE_ORANGE = "#D55E00"

def save_fig(fig, stem):
    """Save figure to both output directories in vector PDF and 300 DPI PNG."""
    for out_dir in OUT_DIRS:
        pdf_path = os.path.join(out_dir, f"{stem}.pdf")
        png_path = os.path.join(out_dir, f"{stem}.png")
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    print(f"Saved: {stem}.pdf & {stem}.png")
    plt.close(fig)

# ── Load Data ─────────────────────────────────────────────────────────────────
raw_metrics = pd.read_csv(HF_PATH)
p15 = raw_metrics[
    raw_metrics["_task_id"].str.startswith(("P1_main", "P5_cpdp"))
    & (raw_metrics["seed"] == 42)
].copy()
p15["method"] = p15["method"].replace({"MI_DS": "MI-DS", "MI_TW": "MI-TW"})

rq4 = pd.read_csv(RQ4_PATH)

# ── Cliff's Delta Function ────────────────────────────────────────────────────
def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


# ══════════════════════════════════════════════════════════════════════════════
# Critical Difference Axis Drawer
# ══════════════════════════════════════════════════════════════════════════════
def draw_cd_axis(ax, ranks_dict, cd, title):
    for s in ("top", "left", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    items = sorted(ranks_dict.items(), key=lambda kv: kv[1])  # lowest rank (best) first
    k = len(items)

    # Coordinate canvas: 7.8 (left = worse) to 0.4 (right = better)
    ax.set_xlim(7.8, 0.4)
    ax.set_ylim(0.05, 1.48)

    # Main scale axis from rank 6.0 down to rank 2.0
    y_axis = 0.98
    ax.plot([6.0, 2.0], [y_axis, y_axis], color="#222222", lw=1.1)
    for tk in [2, 3, 4, 5, 6]:
        ax.plot([tk, tk], [y_axis, y_axis + 0.035], color="#222222", lw=0.9)
        ax.text(tk, y_axis + 0.055, str(tk), ha="center", va="bottom", fontsize=7.4)

    # CD Caliper Line drawn clearly above tick labels
    bar_y = 1.22
    ax.plot([5.8, 5.8 - cd], [bar_y, bar_y], color="#111111", lw=1.6)
    ax.plot([5.8, 5.8], [bar_y - 0.03, bar_y + 0.03], color="#111111", lw=1.6)
    ax.plot([5.8 - cd, 5.8 - cd], [bar_y - 0.03, bar_y + 0.03], color="#111111", lw=1.6)
    ax.text(5.8 - cd / 2.0, bar_y + 0.05, f"CD = {cd:.3f}", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold")

    # Routing lines: right items (better, rank <= 3.5) and left items (worse, rank > 3.5)
    mid = (k + 1) // 2
    right_items = items[:mid]
    left_items = items[mid:][::-1]

    # Right side items
    ys_right = np.linspace(0.66, 0.16, len(right_items))
    for (name, r), y in zip(right_items, ys_right):
        col = WONG_BLUE if name == "AEFS" else "#222222"
        fw = "bold" if name == "AEFS" else "normal"
        ax.plot([r, r, 1.88], [y_axis, y, y], color=col, lw=1.2 if name == "AEFS" else 0.85)
        ax.text(1.82, y, f"{name} ({r:.2f})", ha="left", va="center",
                fontsize=7.0, color=col, fontweight=fw)

    # Left side items
    ys_left = np.linspace(0.66, 0.16, len(left_items))
    for (name, r), y in zip(left_items, ys_left):
        col = WONG_BLUE if name == "AEFS" else "#222222"
        fw = "bold" if name == "AEFS" else "normal"
        ax.plot([r, r, 6.12], [y_axis, y, y], color=col, lw=1.2 if name == "AEFS" else 0.85)
        ax.text(6.18, y, f"{name} ({r:.2f})", ha="right", va="center",
                fontsize=7.0, color=col, fontweight=fw)

    # Clique bars linking non-significantly different methods (difference <= CD)
    cliques = []
    for i in range(k):
        clique = [j for j in range(i, k) if items[j][1] - items[i][1] <= cd + 1e-9]
        if len(clique) > 1:
            cset = (clique[0], clique[-1])
            if not any(cset[0] >= x0 and cset[1] <= x1 for x0, x1 in cliques):
                cliques.append(cset)

    for idx_c, (i0, i1) in enumerate(cliques):
        cy = 0.89 - idx_c * 0.08
        r_hi, r_lo = items[i0][1], items[i1][1]
        ax.plot([r_hi, r_lo], [cy, cy], color=CLIQUE_ORANGE, lw=2.6, solid_capstyle="round", zorder=5)

    ax.text(4.1, 1.42, title, ha="center", va="bottom", fontsize=8.2, fontweight="bold")


# ══════════════════════════════════════════════════════════════════════════════
# Main Generation Function
# ══════════════════════════════════════════════════════════════════════════════
def generate_stat_summary():
    fig = plt.figure(figsize=(10.6, 4.7))

    # GridSpec: Left (CD diagrams) and Right (Cliff's delta heatmap)
    gs_left = gridspec.GridSpec(2, 1, left=0.015, right=0.455, top=0.94, bottom=0.08, hspace=0.38)
    gs_right = gridspec.GridSpec(1, 1, left=0.610, right=0.925, top=0.90, bottom=0.15)

    # 1. CD Diagrams (LightGBM & Random Forest)
    cd_configs = [
        ("lightgbm", "(a1) TeraPromise Friedman–Nemenyi: LightGBM ($\\chi^2 = 39.98, p < 0.001$)"),
        ("random_forest", "(a2) TeraPromise Friedman–Nemenyi: Random Forest ($\\chi^2 = 51.74, p < 0.001$)"),
    ]

    for idx_m, (mod, mtitle) in enumerate(cd_configs):
        ax_cd = fig.add_subplot(gs_left[idx_m, 0])
        sub_rq = rq4[(rq4["pool"] == "tera") & (rq4["model"] == mod)]
        rdict = {r["method"]: float(r["avg_rank"]) for _, r in sub_rq.iterrows()}
        cd_val = float(sub_rq["nemenyi_cd"].iloc[0])
        draw_cd_axis(ax_cd, rdict, cd_val, mtitle)

    # 2. Cliff's Delta Heatmap
    ax_hm = fig.add_subplot(gs_right[0, 0])

    comp_cols = ["AllFeatures", "BorutaSHAP", "FilterMI", "WrapperRFE", "MI-DS", "MI-TW"]
    regime_order = [
        ("aeeem", "lightgbm"), ("aeeem", "random_forest"), ("aeeem", "svm"),
        ("tera", "lightgbm"), ("tera", "random_forest"),
        ("nasa", "lightgbm"), ("nasa", "random_forest"), ("nasa", "svm"),
        ("relink", "lightgbm"), ("relink", "random_forest"), ("relink", "svm"),
    ]
    pool_names = {"aeeem": "AEEEM", "tera": "TeraPromise", "nasa": "NASA MDP", "relink": "ReLink"}
    model_labels = {"lightgbm": "LightGBM", "random_forest": "Random Forest", "svm": "RBF-SVM"}
    regime_labels = [f"{pool_names[p]} ({model_labels[m]})" for p, m in regime_order]

    mat = np.zeros((len(regime_order), len(comp_cols)))
    for r_i, (p, m) in enumerate(regime_order):
        g = p15[(p15["pool"] == p) & (p15["model"] == m)]
        pv = g.pivot_table(index="target", columns="method", values="test_mcc")
        for c_i, comp in enumerate(comp_cols):
            mat[r_i, c_i] = cliffs_delta(pv["AEFS"].dropna(), pv[comp].dropna())

    # Plot Heatmap
    im = ax_hm.imshow(mat, cmap="RdBu", vmin=-0.75, vmax=0.75, aspect="auto")
    for s in ax_hm.spines.values():
        s.set_visible(False)

    # Text annotations in each cell
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if abs(v) >= 0.40 else "#111111"
            sign = "+" if v > 0.0005 else ""
            txt = f"{sign}{v:.2f}" if abs(v) > 0.0005 else "0.00"
            fw = "bold" if abs(v) >= 0.33 else "normal"
            ax_hm.text(j, i, txt, ha="center", va="center", color=tc, fontsize=6.8, fontweight=fw)

    # Horizontal suite separators
    for sep in (2.5, 4.5, 7.5):
        ax_hm.axhline(sep, color="white", lw=2.0)

    ax_hm.set_xticks(range(len(comp_cols)))
    ax_hm.set_xticklabels(comp_cols, rotation=22, ha="right", fontsize=7.4, fontweight="bold")
    ax_hm.set_yticks(range(len(regime_labels)))
    ax_hm.set_yticklabels(regime_labels, fontsize=7.2, fontweight="bold")

    # Clean title with subtitle on separate lines (ample room, zero clipping)
    ax_hm.set_title("(b) Cross-Classifier Cliff's $\\delta$ (AEFS vs. Baseline)\n"
                    "Blue (+): AEFS higher  |  Red (−): Baseline higher",
                    fontsize=8.0, fontweight="bold", pad=8)

    # Colorbar on the right
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.044, pad=0.035)
    cbar.set_label("Cliff's $\\delta$ Effect Size", fontsize=7.4)
    cbar.ax.tick_params(labelsize=6.8)

    save_fig(fig, "stat_summary")


if __name__ == "__main__":
    print("Generating Figure 3 (stat_summary) from verified experimental data...")
    generate_stat_summary()
    print("Figure 3 regenerated successfully.")

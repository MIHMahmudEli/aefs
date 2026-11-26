"""
AEFS Manuscript: Publication-Grade Regeneration of Figure 2 (RQ1 Performance Structure).

Regenerates the four canonical subfigures of Figure 2:
  (a) aeeem_dotplot: Per-project Cleveland dot plot on AEEEM (LightGBM)
  (b) tera_raincloud: Raincloud density, interquartile spread, and pool means on TeraPromise (N=68, LightGBM)
  (c) nasa_diverging: Zero-centered diverging comparison showing tree stagnation vs. RBF-SVM margin recovery on NASA MDP
  (d) relink_slopegraph: Target-level rank inversions across ReLink repositories (LightGBM)

All data sourced directly from verified canonical artifacts:
  - results/hf_verified/all_metrics_hf.csv (Tasks P1_main and P5_cpdp, seed 42)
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
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "results", "hf_verified", "all_metrics_hf.csv")

OUT_DIRS = [os.path.join(BASE_DIR, "outputs", "figures")]

for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)

# ── Global Styling ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         7.5,
    "axes.titlesize":    8.0,
    "axes.labelsize":    8.0,
    "xtick.labelsize":   7.0,
    "ytick.labelsize":   7.0,
    "legend.fontsize":   6.8,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.color":        "#EAEAEA",
    "grid.linewidth":    0.6,
    "axes.linewidth":    0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "lines.linewidth":   1.2,
})

# Colorblind-safe publication palette
COL = {
    "AEFS":          "#1A5276",   # Strong navy blue
    "Ablation_no2D": "#7F8C8D",   # Slate gray
    "AllFeatures":   "#C0392B",   # Brick red
    "FilterMI":      "#27AE60",   # Emerald green
    "WrapperRFE":    "#E67E22",   # Ochre/orange
    "MI-DS":         "#8E44AD",   # Amethyst purple
    "MI-TW":         "#D35400",   # Rust orange
    "BorutaSHAP":    "#16A085",   # Deep teal
}

MARKERS = {
    "AEFS":          ("D", 48),
    "Ablation_no2D": ("s", 32),
    "AllFeatures":   ("o", 38),
    "FilterMI":      ("^", 36),
    "WrapperRFE":    ("v", 36),
    "MI-DS":         ("p", 40),
    "MI-TW":         ("h", 40),
    "BorutaSHAP":    ("X", 36),
}

def save_fig(fig, stem):
    """Save figure to both output directories in PDF and PNG."""
    for out_dir in OUT_DIRS:
        pdf_path = os.path.join(out_dir, f"{stem}.pdf")
        png_path = os.path.join(out_dir, f"{stem}.png")
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    print(f"Saved: {stem}.pdf & {stem}.png")
    plt.close(fig)

# ── Load Data ─────────────────────────────────────────────────────────────────
raw_df = pd.read_csv(DATA_PATH)
df = raw_df[
    (raw_df["_task_id"].str.startswith("P1_main") | raw_df["_task_id"].str.startswith("P5_cpdp"))
    & (raw_df["seed"] == 42)
].copy()
df["method"] = df["method"].replace({"MI_DS": "MI-DS", "MI_TW": "MI-TW"})


# ══════════════════════════════════════════════════════════════════════════════
# Panel (a): AEEEM Cleveland Dot Plot
# ══════════════════════════════════════════════════════════════════════════════
def generate_aeeem_dotplot():
    sub = df[(df["pool"] == "aeeem") & (df["model"] == "lightgbm")]
    targets = ["equinox", "jdt", "lucene", "mylyn", "pde"]
    disp_names = ["Equinox", "JDT", "Lucene", "Mylyn", "PDE"]
    methods = ["AEFS", "Ablation_no2D", "AllFeatures", "FilterMI", "WrapperRFE", "MI-DS", "MI-TW"]

    fig, ax = plt.subplots(figsize=(4.7, 3.1))
    y_pos = np.arange(len(targets))[::-1]

    for idx, (t, name) in enumerate(zip(targets, disp_names)):
        y = y_pos[idx]
        t_data = sub[sub["target"] == t]
        
        # Horizontal guide track
        m_vals = [t_data[t_data["method"] == m]["test_mcc"].values[0] for m in methods if not t_data[t_data["method"] == m].empty]
        ax.plot([min(m_vals), max(m_vals)], [y, y], color="#D0D0D0", lw=1.2, zorder=1)

        # Plot method points
        for m in methods:
            row = t_data[t_data["method"] == m]
            if not row.empty:
                val = row["test_mcc"].values[0]
                m_shape, m_size = MARKERS[m]
                alpha_val = 0.95 if m == "AEFS" else 0.85
                edge_val = "#0E2F44" if m == "AEFS" else "white"
                lw_val = 1.0 if m == "AEFS" else 0.6
                ax.scatter(val, y, color=COL[m], s=m_size, marker=m_shape,
                           alpha=alpha_val, edgecolors=edge_val, linewidths=lw_val, zorder=4)

        # Direct annotations for key peaks
        aefs_val = t_data[t_data["method"] == "AEFS"]["test_mcc"].values[0]
        if t == "equinox":
            ax.annotate(f"AEFS {aefs_val:.3f}", (aefs_val, y), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=6.3, fontweight="bold", color=COL["AEFS"])
        elif t == "lucene":
            ax.annotate(f"AEFS {aefs_val:.3f}", (aefs_val, y), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=6.3, fontweight="bold", color=COL["AEFS"])

    # Zero reference line
    ax.axvline(0, color="#888888", lw=0.8, ls="--", zorder=2)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(disp_names, fontweight="bold")
    ax.set_xlabel("Matthews Correlation Coefficient (MCC, LightGBM)")
    ax.set_xlim(-0.08, 0.50)

    # Legend at bottom
    legend_handles = [
        Line2D([0], [0], marker=MARKERS[m][0], color="w", markerfacecolor=COL[m],
               markeredgecolor="#0E2F44" if m == "AEFS" else "none",
               markersize=6, label=m, lw=0)
        for m in methods
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.19),
              ncol=4, framealpha=0.92, edgecolor="#DDDDDD", handletextpad=0.2, columnspacing=0.8)

    fig.tight_layout(pad=0.4)
    save_fig(fig, "aeeem_dotplot")


# ══════════════════════════════════════════════════════════════════════════════
# Panel (b): TeraPromise Raincloud Distribution
# ══════════════════════════════════════════════════════════════════════════════
def generate_tera_raincloud():
    sub = df[(df["pool"] == "tera") & (df["model"] == "lightgbm")]
    # Ordered by descending mean MCC
    methods = ["MI-DS", "MI-TW", "FilterMI", "AllFeatures", "WrapperRFE", "AEFS", "Ablation_no2D"]
    means = [sub[sub["method"] == m]["test_mcc"].mean() for m in methods]

    fig, ax = plt.subplots(figsize=(4.9, 3.1))
    y_pos = np.arange(len(methods))[::-1]

    np.random.seed(42)

    for idx, (m, y, mu) in enumerate(zip(methods, y_pos, means)):
        vals = sub[sub["method"] == m]["test_mcc"].dropna().values
        col = COL[m]

        # 1. Half-violin (KDE above the track)
        if len(vals) > 5:
            kde = gaussian_kde(vals, bw_method=0.25)
            x_grid = np.linspace(min(vals) - 0.05, max(vals) + 0.05, 120)
            density = kde(x_grid)
            # scale density to height <= 0.38
            density_scaled = (density / density.max()) * 0.36
            ax.fill_between(x_grid, y, y + density_scaled, color=col, alpha=0.35, lw=0.6, edgecolor=col, zorder=2)

        # 2. Jittered scatter below the track
        jitter = np.random.uniform(-0.16, -0.04, len(vals))
        ax.scatter(vals, y + jitter, color=col, s=8, alpha=0.42, edgecolors="none", zorder=3)

        # 3. Compact boxplot / IQR bar
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([q25, q75], [y - 0.02, y - 0.02], color="#333333", lw=2.2, solid_capstyle="round", zorder=4)
        ax.scatter(med, y - 0.02, color="white", s=14, edgecolors="#333333", linewidths=1.0, zorder=5)

        # 4. Prominent pool mean marker (white diamond with dark outline)
        ax.scatter(mu, y - 0.02, marker="D", color="#FFFFFF", edgecolors=col, linewidths=1.2, s=26, zorder=6)

        # 5. Mean annotation on the right margin
        ax.text(0.72, y, f"{mu:.3f}", va="center", ha="left", fontsize=6.8, fontweight="bold", color=col)

    # Zero reference line
    ax.axvline(0, color="#888888", lw=0.8, ls="--", zorder=1)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods, fontweight="bold")
    ax.set_xlabel("LightGBM MCC Distribution (N = 68 Project-Versions)")
    ax.set_xlim(-0.25, 0.82)

    # Subtitle annotation inside plot
    ax.text(0.98, 0.03, "Diamonds: Pool Mean\nBox: IQR & Median", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.2, color="#555555",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F8F8", edgecolor="#DDDDDD", lw=0.6))

    fig.tight_layout(pad=0.4)
    save_fig(fig, "tera_raincloud")


# ══════════════════════════════════════════════════════════════════════════════
# Panel (c): NASA MDP Diverging Comparison (LightGBM vs. RBF-SVM)
# ══════════════════════════════════════════════════════════════════════════════
def generate_nasa_diverging():
    sub = df[(df["pool"] == "nasa") & (df["model"].isin(["lightgbm", "svm"]))]
    targets = ["cm1", "mw1", "pc4", "pc3"]
    disp_targets = ["CM1", "MW1", "PC4", "PC3"]
    methods = ["AEFS", "AllFeatures", "FilterMI", "WrapperRFE"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.9, 3.1), sharey=True)
    y_pos = np.arange(len(targets))
    bar_h = 0.18

    # LightGBM (left panel)
    lgb_data = sub[sub["model"] == "lightgbm"]
    for i, m in enumerate(methods):
        offsets = y_pos + (i - 1.5) * bar_h
        vals = [lgb_data[(lgb_data["target"] == t) & (lgb_data["method"] == m)]["test_mcc"].values[0] for t in targets]
        ax1.barh(offsets, vals, height=bar_h * 0.9, color=COL[m], alpha=0.88, label=m, edgecolor="white", lw=0.5, zorder=3)

    ax1.axvline(0, color="#888888", lw=0.8, ls="--", zorder=2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(disp_targets, fontweight="bold")
    ax1.set_xlim(-0.08, 0.30)
    ax1.set_xlabel("MCC (LightGBM)")
    ax1.set_title("LightGBM (Tree Stagnation)", fontsize=7.8, fontweight="bold", pad=4)

    # RBF-SVM (right panel)
    svm_data = sub[sub["model"] == "svm"]
    for i, m in enumerate(methods):
        offsets = y_pos + (i - 1.5) * bar_h
        vals = [svm_data[(svm_data["target"] == t) & (svm_data["method"] == m)]["test_mcc"].values[0] for t in targets]
        ax2.barh(offsets, vals, height=bar_h * 0.9, color=COL[m], alpha=0.88, edgecolor="white", lw=0.5, zorder=3)

    ax2.axvline(0, color="#888888", lw=0.8, ls="--", zorder=2)
    ax2.set_xlim(-0.08, 0.30)
    ax2.set_xlabel("MCC (RBF-SVM)")
    ax2.set_title("RBF-SVM (Margin Recovery)", fontsize=7.8, fontweight="bold", pad=4)

    # Highlight AEFS margin recovery callout on PC3 & PC4
    ax2.annotate("AEFS recovers\n+0.261 MCC", xy=(0.261, 3.0), xytext=(0.14, 2.3),
                 arrowprops=dict(arrowstyle="->", color=COL["AEFS"], lw=0.8),
                 fontsize=6.2, fontweight="bold", color=COL["AEFS"])

    # Shared Legend at bottom
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06),
               ncol=4, framealpha=0.92, edgecolor="#DDDDDD", handletextpad=0.3, columnspacing=1.0)

    fig.tight_layout(rect=[0, 0.05, 1, 1], pad=0.4)
    save_fig(fig, "nasa_diverging")


# ══════════════════════════════════════════════════════════════════════════════
# Panel (d): ReLink Cross-System Trajectory (Rank Inversions)
# ══════════════════════════════════════════════════════════════════════════════
def generate_relink_slopegraph():
    sub = df[(df["pool"] == "relink") & (df["model"] == "lightgbm")]
    targets = ["apache", "safe", "zxing"]
    disp_targets = ["Apache", "Safe", "ZXing"]
    x_pos = np.array([0, 1, 2])

    fig, ax = plt.subplots(figsize=(4.7, 3.1))

    methods_cfg = [
        ("AEFS",        "AEFS (5.7 feat.)",  COL["AEFS"],        2.4, "-",  MARKERS["AEFS"][0], 7, 5),
        ("AllFeatures", "AllFeatures (26)",  COL["AllFeatures"], 1.6, "-",  MARKERS["AllFeatures"][0], 5, 4),
        ("FilterMI",    "FilterMI (5.7)",    COL["FilterMI"],    1.5, "-",  MARKERS["FilterMI"][0], 5, 4),
        ("WrapperRFE",  "WrapperRFE (5.7)",  COL["WrapperRFE"],  1.3, "--", MARKERS["WrapperRFE"][0], 5, 3),
        ("MI-DS",       "MI-DS (5.7)",       COL["MI-DS"],       1.5, "-",  MARKERS["MI-DS"][0], 5, 4),
        ("MI-TW",       "MI-TW (5.7)",       COL["MI-TW"],       1.3, ":",  MARKERS["MI-TW"][0], 5, 3),
    ]

    for m, label, col, lw, ls, marker, msize, zord in methods_cfg:
        vals = [sub[(sub["target"] == t) & (sub["method"] == m)]["test_mcc"].values[0] for t in targets]
        ax.plot(x_pos, vals, color=col, lw=lw, ls=ls, marker=marker, markersize=msize,
                label=label, alpha=0.92, zorder=zord)

    # Key rank-inversion callouts
    # Apache: FilterMI (0.456), MI-TW (0.437), AEFS (0.176)
    ax.annotate("FilterMI 0.456", (0, 0.4557), xytext=(5, 4), textcoords="offset points",
                fontsize=6.2, fontweight="bold", color=COL["FilterMI"])
    ax.annotate("AEFS 0.176", (0, 0.1757), xytext=(5, -9), textcoords="offset points",
                fontsize=6.2, fontweight="bold", color=COL["AEFS"])

    # Safe: AllFeatures (0.503), AEFS (0.424), FilterMI (0.229)
    ax.annotate("AllFeatures 0.503", (1, 0.5027), xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=6.2, fontweight="bold", color=COL["AllFeatures"])
    ax.annotate("AEFS 0.424", (1, 0.4237), xytext=(0, -11), textcoords="offset points",
                ha="center", fontsize=6.2, fontweight="bold", color=COL["AEFS"])
    ax.annotate("FilterMI 0.229", (1, 0.2289), xytext=(0, -10), textcoords="offset points",
                ha="center", fontsize=6.2, fontweight="bold", color=COL["FilterMI"])

    # ZXing: FilterMI (0.174), AEFS (0.083)
    ax.annotate("FilterMI 0.174", (2, 0.1743), xytext=(-5, 4), textcoords="offset points",
                ha="right", fontsize=6.2, fontweight="bold", color=COL["FilterMI"])
    ax.annotate("AEFS 0.083", (2, 0.0834), xytext=(-5, -9), textcoords="offset points",
                ha="right", fontsize=6.2, fontweight="bold", color=COL["AEFS"])

    ax.set_xticks(x_pos)
    ax.set_xticklabels(disp_targets, fontweight="bold")
    ax.set_ylabel("Matthews Correlation Coefficient (MCC, LightGBM)")
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylim(0.00, 0.56)

    # Legend at bottom
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=3, framealpha=0.92, edgecolor="#DDDDDD", handletextpad=0.3, columnspacing=0.8)

    fig.tight_layout(pad=0.4)
    save_fig(fig, "relink_slopegraph")


if __name__ == "__main__":
    print("Generating Figure 2 subfigures from verified experimental data...")
    generate_aeeem_dotplot()
    generate_tera_raincloud()
    generate_nasa_diverging()
    generate_relink_slopegraph()
    print("All Figure 2 subfigures generated successfully.")

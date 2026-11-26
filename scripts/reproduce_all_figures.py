"""Reproduce all empirical figures (Figures 2-12) into ``outputs/figures/``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

FIG_SCRIPTS = [
    "generate_fig2_rq1.py",
    "generate_fig3_stat_summary.py",
    "generate_fig4_confusion_matrices.py",
    "generate_fig5_roc_pr.py",
    "generate_fig6_pareto_compression.py",
    "generate_fig7_ablation_forest.py",
    "generate_fig8_treeshap_explainability.py",
    "generate_fig9_jaccard_stability.py",
    "generate_fig10_convergence_runtime.py",
    "generate_fig11_sensitivity.py",
    "generate_fig12_multiseed.py",
]


def main() -> None:
    for name in FIG_SCRIPTS:
        script = HERE / name
        print(f"=== Running {name} ===", flush=True)
        res = subprocess.run([sys.executable, str(script)], check=True)
        if res.returncode != 0:
            raise SystemExit(res.returncode)
    out_dir = HERE.parent / "outputs" / "figures"
    n_pdf = len(list(out_dir.glob("*.pdf"))) if out_dir.exists() else 0
    n_png = len(list(out_dir.glob("*.png"))) if out_dir.exists() else 0
    print(f"\nAll figure scripts completed cleanly: {n_pdf} PDFs and {n_png} PNGs in {out_dir}")


if __name__ == "__main__":
    main()

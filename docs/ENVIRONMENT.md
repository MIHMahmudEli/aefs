# Execution Environment & Reproducibility Notes

## Canonical Experimental Environment

All primary Leave-One-Project-Out (LOPO) evaluations (`P1_main` at `seed=42`), five-seed sweeps (`s in {7, 42, 123, 555, 2024}`), component-wise ablations, parameter sensitivity sweeps, stage-wise runtime decompositions, out-of-fold instance predictions, and exact TreeSHAP attribution matrices archived on Hugging Face (`MohsinElis/AEFS_Checkpoints`, 9,327 files) were executed in one unified Linux environment:

| Component | Canonical Cloud Specification |
| :--- | :--- |
| Operating System | Ubuntu 22.04 LTS (4 vCPUs, 2.30 GHz Intel Xeon, 16 GB RAM) |
| Python | 3.10.12 |
| `scikit-learn` | 1.5.2 |
| `lightgbm` | 4.5.0 |
| `shap` | 0.46.0 (LightGBM `pred_contrib=True` exact TreeSHAP) |

## Cross-Platform Verification & Fallback Behavior

Independent cross-platform checks on an 8-core Windows workstation (Python 3.14.6, LightGBM 4.7.0) reproduced target-level variances within `0.001`.

In `scripts/regen_sensitivity.py` and `scripts/aefs_core.py`, `tree_shap_values()` imports `shap.TreeExplainer` when available and automatically falls back to LightGBM's native C++ tree-path routine (`clf.predict(X, pred_contrib=True)`) if `shap` is not installed (e.g., newer Python versions lacking prebuilt `numba`/`shap` wheels). Both code paths return identical exact TreeSHAP feature contributions.

## Threshold & Model Hyperparameter Defaults

- **Stage 1:** `MinMaxScaler` fit exclusively on composite source partition $\mathcal{S}$; transform-only scaling applied to held-out target $\mathcal{D}_t$.
- **Stage 2A (RUP):** Variance $\sigma^2 \ge 10^{-4}$, point-biserial relevance $|r_{pb}| \ge 0.02$, pairwise Pearson collinearity $|r| < 0.90$, safety floor $|\mathcal{F}_{\text{RUP}}| \ge 5$.
- **Source Balancing:** SMOTE ($k=5$, source partition only) executed *after* Stage 2A strictly inside $\mathcal{F}_{\text{RUP}}$.
- **Stage 2B (SFS):** Greedy forward wrapper using 3-fold stratified CV MCC on LightGBM (`n_estimators=60`, `max_depth=5`, `num_leaves=15`), stopping at $\Delta\text{MCC} < 0.001$ with safety floor $\ge 5$.
- **Stage 2C (TreeSHAP):** Mean $|\phi_f|$ attribution mass floor $\tau_{\text{shap}} = 0.02$ ($2\%$), safety floor $\ge 5$.
- **Stage 2D (Stability Consensus):** Per-project unaugmented source LightGBM models, top-$K$ ($K = \lceil 0.70 \cdot |\mathcal{F}_{\text{SHAP}}| \rceil$) ranking endorsement $\theta \ge 0.30$ ($30\%$), reporting inter-source Jaccard diagnostic $J_{\text{mean}}$.
- **Stage 3 Downstream Models:**
  - `lightgbm`: `n_estimators=300`, `learning_rate=0.05`, `max_depth=-1`, `num_leaves=31`, `min_child_samples=20`
  - `random_forest`: `n_estimators=300`, `max_depth=None` (Gini)
  - `svm`: RBF kernel with Platt scaling (`probability=True`); evaluated on AEEEM, NASA MDP, and ReLink (omitted on TeraPromise due to $O(N^3)$ runtime bounds across 57.3k–79.5k post-SMOTE rows).

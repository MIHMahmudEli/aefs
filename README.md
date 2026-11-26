# AEFS: Adaptive Explainable Feature Selection for Cross-Project Software Defect Prediction

Official research code, harmonized benchmark datasets, verified statistical summaries, and figure-reproduction scripts for **AEFS**, a leakage-free four-stage feature selection cascade evaluated under strict Leave-One-Project-Out (LOPO) cross-validation across 80 software project-versions (61,367 modules).

## Open-Science Repositories

- **Code, Harmonized Datasets & Summary Tables (GitHub, MIT):** [MIHMahmudEli/aefs](https://github.com/MIHMahmudEli/aefs)
- **Canonical Cloud Execution Checkpoints & Artifacts (Hugging Face, MIT, 9,327 files):** [MohsinElis/AEFS_Checkpoints](https://huggingface.co/datasets/MohsinElis/AEFS_Checkpoints)

---

## Framework Overview

AEFS discovers compact, auditable, and transferable metric subsets ($\mathcal{F}^*$) using source repositories ($\mathcal{S}$) exclusively—enforcing strict zero target data leakage on the held-out target project ($\mathcal{D}_t$):

1. **Stage 1 — Harmonization & Leakage-Free Scaling:** Six-step data hygiene (`scripts/aefs_core.py`, `scripts/regen_sensitivity.py`) plus `MinMaxScaler` fit strictly on $\mathcal{S}$ and applied in transform-only mode to $\mathcal{D}_t$.
2. **Stage 2A — Rapid Uninformative Pruning (RUP):** Three statistical filters applied *prior to SMOTE* (`variance >= 1e-4`, point-biserial relevance `|r_pb| >= 0.02`, pairwise Pearson collinearity `|r| < 0.90`, safety floor `>= 5`).
3. **Source-Only Balancing:** SMOTE ($k=5$) applied strictly inside $\mathcal{S}[\mathcal{F}_{\text{RUP}}]$, avoiding synthetic interpolation along noisy/collinear dimensions and leaving $\mathcal{D}_t$ unaugmented.
4. **Stage 2B — Sequential Forward Selection (SFS):** Greedy 3-fold stratified CV wrapper optimizing Matthews Correlation Coefficient (MCC) with a fast LightGBM learner (`60` trees, depth `5`, `15` leaves), stopping at $\Delta\text{MCC} < 0.001$ (safety floor `>= 5`).
5. **Stage 2C — Intrinsic TreeSHAP Pruning:** Prunes attributes contributing $< 2\%$ (`tau_shap = 0.02`) of exact TreeSHAP explanatory mass (`pred_contrib=True`, safety floor `>= 5`).
6. **Stage 2D — Cross-Source Stability Consensus:** Trains per-project models across unaugmented source repositories $s_k \in \mathcal{S}$ and retains features endorsed in $\ge 30\%$ ($\theta = 0.30$) of source top-70% rankings, logging inter-source Jaccard agreement ($J_{\text{mean}}$).
7. **Stage 3 — Out-of-Fold Target Evaluation:** Trains fixed-configuration LightGBM, Random Forest, and Platt-calibrated RBF-SVM on $\mathcal{S}_{\text{SMOTE}}[\mathcal{F}^*]$ and evaluates out-of-fold on unaugmented $\mathcal{D}_t[\mathcal{F}^*]$.

---

## Benchmark Datasets (`data/`)

| Pool | Curated Projects | Excluded in Stage 1 | Metrics ($d$) | Curated Modules ($N$) | Defects ($N_1$) | Pooled Rate |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **AEEEM** | 5 | — | 61 | 5,222 | 845 | 16.2% |
| **TeraPromise** | 68 | 3 (`ckjm`, `forrest-0.6`, `wspomaganiepi`) | 20 | 52,540 | 12,768 | 24.3% |
| **NASA MDP** | 4 | `PC1` (incompatible 21-metric schema) | 37 | 3,001 | 380 | 12.7% |
| **ReLink** | 3 | — | 26 | 604 | 229 | 37.9% |
| **Total** | **80** | **4** | **20–61** | **61,367** | **14,222** | **23.2%** |

---

## Key Verified Empirical Results

- **Dimensionality Compression:** Reduces 20–61 raw metrics by **75.0%–89.2%** down to compact cores of **5–8 metrics** (`6.6` on AEEEM, `5.0` on TeraPromise, `8.0` on NASA MDP, `5.7` on ReLink), eliminating **BorutaSHAP's 100% feature retention (0% cut)** across all four CPDP suites.
- **Predictive Fidelity & Variance Reduction:** Remains within **$|\Delta\text{MCC}| \le 0.077$** at `seed=42` and **$|\Delta\text{MCC}| \le 0.056$** across five seeds (`s in {7, 42, 123, 555, 2024}`; **$\le 0.041$** for LightGBM) relative to unpruned models. On AEEEM, AEFS achieves **0.303 LightGBM MCC**, halves FilterMI/MI-TW seed SD ($\sigma = 0.033$), and improves RBF-SVM by **$+0.055$ MCC** (`seed=42`; $+0.040$ five-seed).
- **Regime Scoping & Skew Diagnostics:** On homogeneous TeraPromise CK schemas, FilterMI, BorutaSHAP, and AllFeatures significantly lead ($p_{\text{Holm}} \le 0.021$), scoping AEFS's contribution to target-independent compression, stability consensus ($J_{\text{mean}} = 0.694\text{--}0.778$), and TreeSHAP traceability. On NASA MDP, class skew suppresses default-threshold tree recall despite **$1.36\text{--}1.51\times$ PR-AUC lift**, while Platt-calibrated RBF-SVM recovers **0.142 MCC** (`53.7%` recall).
- **Training/Inference Speedup:** Accelerates downstream LightGBM fitting and inference (`fit_predict`) by **$1.43\times\text{--}3.89\times$** (`3.89x` AEEEM, `2.40x` NASA MDP, `1.78x` TeraPromise, `1.43x` ReLink), with mean offline selection runtimes of `4.09–64.76 s/fold`.

---

## Repository Structure

```text
aefs/
├── data/                         # Harmonized CSV datasets (aeeem, nasa, relink, tera)
├── docs/
│   └── ENVIRONMENT.md            # Hardware/software specification & exact pipeline settings
├── results/
│   ├── analysis/                 # Statistical summaries (ANL-001..ANL-005 CSVs)
│   ├── experiments/              # Consolidated LOPO tables (main, ablation, cpdp, multiseed, sensitivity)
│   └── hf_verified/              # Canonical cloud aggregates & predictions/TreeSHAP parquets
├── scripts/
│   ├── aefs_core.py              # Canonical AEFS 4-stage pipeline, loaders, baselines, LOPO runner
│   ├── regen_sensitivity.py      # Stage functions (RUP, SMOTE, SFS, TreeSHAP, stability) & sweeps
│   ├── run_experiment.py         # Sharded experiment CLI runner
│   ├── collect_results.py        # Shard aggregator & coverage validator
│   ├── cloud_worker.py           # Canonical single-fold artifact & checkpoint generator
│   ├── analyses.py               # Bootstrap CIs, Wilcoxon-Holm, Cliff's d, Friedman-Nemenyi
│   ├── verify_hf_summary.py      # Cross-verify runtime & 5-seed Holm/Cliff numbers against HF CSVs
│   ├── hf_aggregate_metrics.py   # Fetch & aggregate raw bundles from MohsinElis/AEFS_Checkpoints
│   ├── generate_fig2_*.py ... generate_fig12_*.py   # Individual figure scripts
│   └── reproduce_all_figures.py  # Reproduce all publication plots into outputs/figures/
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/MIHMahmudEli/aefs.git
cd aefs
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> Canonical cloud artifacts were generated under **Ubuntu 22.04 LTS (Python 3.10.12, scikit-learn 1.5.2, LightGBM 4.5.0, SHAP 0.46.0)**; see [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for full details and cross-platform compatibility notes.

---

## Reproducing Results & Figures

### 1. Verify Statistical Tables & HF Aggregates (Offline, Seconds)
```bash
python scripts/analyses.py
python scripts/verify_hf_summary.py
```

### 2. Reproduce All Empirical Figures (`outputs/figures/*.pdf` & `*.png`)
```bash
python scripts/reproduce_all_figures.py
```
Individual figures can also be generated directly, e.g., `python scripts/generate_fig2_rq1.py` or `python scripts/generate_fig8_treeshap_explainability.py`.

### 3. Re-Run LOPO Experiments from Harmonized CSVs
```bash
# Main 6-method grid on ReLink, NASA MDP, AEEEM, or TeraPromise
python scripts/run_experiment.py --experiment main --pools aeeem relink nasa
python scripts/run_experiment.py --experiment main --pools tera

# Component ablation, CPDP transfer filters, multi-seed (5 seeds), and sensitivity sweeps
python scripts/run_experiment.py --experiment ablation --pools aeeem relink nasa
python scripts/run_experiment.py --experiment cpdp --pools aeeem relink nasa tera
python scripts/run_experiment.py --experiment multiseed --pools aeeem relink nasa --seeds 42 7 123 555 2024
python scripts/run_experiment.py --experiment sensitivity --pools nasa relink
```

### 4. Re-Fetch Raw Cloud Artifacts from Hugging Face (Optional)
```bash
python scripts/hf_aggregate_metrics.py
```
Downloads the lightweight analytical files from `MohsinElis/AEFS_Checkpoints` (no heavy model pickles) into `results/hf_verified/hf_snapshot/` and rebuilds the verified aggregates locally.

---

## License

Released under the [MIT License](LICENSE).

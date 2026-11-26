import pandas as pd, numpy as np
from scipy import stats

from pathlib import Path
OUT = str(Path(__file__).resolve().parents[1] / "results" / "hf_verified")
s = pd.read_csv(str(Path(OUT) / "all_sensitivity_hf.csv"))
rt = s[s["experiment"] == "runtime"].groupby(["pool", "setting"])["runtime_s"].agg(["mean", "std"])
print("=== Table 7 Runtime Exact Values (mean +- std across LOPO folds in HF P3_sens) ===")
for m in ["AEFS.total", "AllFeatures.pipeline", "FilterMI.pipeline", "WrapperRFE.pipeline"]:
    row = []
    for p in ["aeeem", "tera", "nasa", "relink"]:
        mu = rt.loc[(p, m), "mean"]
        sd = rt.loc[(p, m), "std"]
        row.append(f"{p}: {mu:.2f}+-{sd:.2f}")
    print(f"{m:22s}: " + " | ".join(row))

print("\n=== AEFS Stage Shares across ALL 4 pools ===")
for p in ["aeeem", "tera", "nasa", "relink"]:
    sub = rt.loc[p]
    cols = ["AEFS.sfs", "AEFS.shap", "AEFS.stability", "AEFS.rup", "AEFS.fit_predict"]
    tot = sub.loc[cols, "mean"].sum()
    parts = {c.split(".")[1]: (sub.loc[c, "mean"], sub.loc[c, "mean"] / tot * 100) for c in cols}
    t_mu = sub.loc["AEFS.total", "mean"]
    t_sd = sub.loc["AEFS.total", "std"]
    print(f"{p:7s} total={t_mu:.2f}+-{t_sd:.2f}s | " + ", ".join(f"{k}={v[0]:.2f}s ({v[1]:.1f}%)" for k, v in parts.items()))

hf = pd.read_csv(str(Path(OUT) / "all_metrics_hf.csv"))
ev = hf[hf["_task_id"].str.startswith(("P1_main", "P2_ms4", "P5_cpdp", "P6_ms4", "P7_ms4")) & (hf["model"] == "lightgbm")]
print("\n=== 5-Seed Holm Wilcoxon & Cliff Delta (Tera N=68, LightGBM) ===")
tera = ev[ev["pool"] == "tera"].groupby(["target", "method"])["test_mcc"].mean().unstack()
pvals = {}
for m in ["AllFeatures", "FilterMI", "WrapperRFE"]:
    _, pv = stats.wilcoxon(tera["AEFS"], tera[m])
    pvals[m] = pv
items = sorted(pvals.items(), key=lambda x: x[1])
m_n = len(items)
run = 0.0
for i, (k, pv) in enumerate(items):
    run = max(run, (m_n - i) * pv)
    a, b = tera["AEFS"].values, tera[k].values
    cd = ((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b))
    print(f"Tera 5-seed AEFS vs {k:12s}: AEFS={a.mean():.4f} Base={b.mean():.4f} p_raw={pv:.6f} p_holm_3={min(1.0, run):.6f} delta={cd:+.3f}")

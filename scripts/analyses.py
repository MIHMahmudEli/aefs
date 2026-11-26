"""Statistics for the manuscript (ANL-001 .. ANL-005 in docs/EXPERIMENTS.md).

Everything here reads the *verified* experiment outputs - never the legacy
tables - so a number in the paper always traces back to
``results/experiments/<job>/all_rows.csv``.

    ANL-001  descriptive.csv   bootstrap 95% CIs for MCC / F1 / AUC / #features
    ANL-002  rq1_rq2.csv       Wilcoxon + Holm + Cliff's delta, Friedman + Nemenyi
    ANL-003  rq3.csv           paired ablation effect sizes (EXP-002 + no2D vs AEFS)
    ANL-004  rq4.csv           critical-difference ranks for TeraPromise
    ANL-005  rq5.csv           defect rate / source-target similarity vs AEFS MCC

Usage:
    python scripts/analyses.py                 # run every analysis
    python scripts/analyses.py --only anl001
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import aefs_core as core  # noqa: E402

EXP = ROOT / "results" / "experiments"
OUT = ROOT / "results" / "analysis"
BOOTSTRAP = 5000
SEED = 42
METHOD_ORDER = ["AEFS", "Ablation_no2D", "Ablation_noRUP", "Ablation_noSFS",
                "Ablation_noSHAP", "AllFeatures", "FilterMI", "WrapperRFE",
                "BorutaSHAP"]
# Nemenyi critical values for alpha = 0.05 (Demšar 2006, Table 5)
NEMENYI_Q = {2: 2.728, 3: 3.314, 4: 3.633, 5: 3.858, 6: 4.030}


def load(job: str) -> pd.DataFrame:
    path = EXP / job / "all_rows.csv"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    return pd.read_csv(path)


def bootstrap_ci(x: np.ndarray, stat=np.mean, b: int = BOOTSTRAP,
                 seed: int = SEED) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(b, len(x)))
    draws = stat(x[idx], axis=1)
    return float(stat(x)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def cliffs_delta(a, b) -> float:
    """P(a > b) - P(a < b); 0 when either sample is empty."""
    a = np.asarray([v for v in a if np.isfinite(v)], dtype=float)
    b = np.asarray([v for v in b if np.isfinite(v)], dtype=float)
    if not len(a) or not len(b):
        return np.nan
    diff = (a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()
    return float(diff / (len(a) * len(b)))


def holm(p: dict) -> dict:
    items = sorted(((k, v) for k, v in p.items() if np.isfinite(v)),
                   key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for rank, (k, v) in enumerate(items):
        running = max(running, (m - rank) * v)
        out[k] = min(1.0, running)
    return out


# --------------------------------------------------------------------------
# ANL-001
# --------------------------------------------------------------------------
def anl001() -> pd.DataFrame:
    df = load("main")
    rows = []
    for (pool, method, model), g in df.groupby(["pool", "method", "model"]):
        rec = dict(pool=pool, method=method, model=model, n=len(g))
        for col, prefix in (("test_mcc", "mcc"), ("test_f1", "f1"),
                            ("test_auc_roc", "auc"), ("n_features", "nfeat")):
            m, lo, hi = bootstrap_ci(g[col].to_numpy())
            rec[f"{prefix}_mean"] = round(m, 4)
            rec[f"{prefix}_lo"] = round(lo, 4)
            rec[f"{prefix}_hi"] = round(hi, 4)
        rows.append(rec)
    out = pd.DataFrame(rows).sort_values(["pool", "method", "model"])
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "descriptive.csv", index=False, lineterminator="\n")
    print(f"[anl001] {len(out)} rows -> analysis/descriptive.csv")
    return out


# --------------------------------------------------------------------------
# ANL-002
# --------------------------------------------------------------------------
def anl002() -> pd.DataFrame:
    df = load("main")
    # the legacy-schema mirrors keep the comparison sets identical to the paper
    baselines = ["Ablation_no2D", "AllFeatures", "FilterMI", "WrapperRFE",
                 "BorutaSHAP"]
    rows = []
    for (pool, model), g in df.groupby(["pool", "model"]):
        wide = g.pivot_table(index="target", columns="method",
                             values="test_mcc", aggfunc="first")
        if "AEFS" not in wide:
            continue
        pvals, made = {}, 0
        for base in baselines:
            if base not in wide:
                continue
            pair = wide[["AEFS", base]].dropna()
            if len(pair) < 3:
                continue
            try:
                stat, p = stats.wilcoxon(pair["AEFS"], pair[base])
            except ValueError:
                p = 1.0
            # scipy returns NaN when every paired difference is zero; such a
            # comparison has no evidence either way, so it is reported but
            # kept out of the Holm family (see stats_q1.py: same rule).
            if np.isfinite(p):
                pvals[base] = p
            d = cliffs_delta(pair["AEFS"], pair[base])
            rows.append(dict(pool=pool, model=model, test="wilcoxon",
                             comparison=f"AEFS vs {base}", n=len(pair),
                             statistic=float(stat), p_value=float(p),
                             effect_size=d, effect_name="cliffs_delta",
                             mean_diff=float(pair["AEFS"].mean() - pair[base].mean())))
            made += 1
        adj = holm(pvals)
        for r in rows[-made:]:
            base = r["comparison"].replace("AEFS vs ", "")
            r["p_holm"] = adj.get(base, np.nan)
        # Friedman over the methods that are present in every target
        methods = [m for m in METHOD_ORDER if m in wide]
        complete = wide[methods].dropna()
        if len(complete) >= 3 and len(methods) >= 3:
            try:
                chi2, p_f = stats.friedmanchisquare(*[complete[m] for m in methods])
            except ValueError:
                chi2, p_f = np.nan, np.nan
            ranks = complete.rank(axis=1, ascending=False).mean()
            n = len(complete)
            k = len(methods)
            cd = NEMENYI_Q.get(k, 0) * np.sqrt(k * (k + 1) / (6 * n)) if k in NEMENYI_Q else np.nan
            for m in methods:
                rows.append(dict(pool=pool, model=model, test="friedman",
                                 comparison=f"all {k} methods", n=n,
                                 statistic=float(chi2), p_value=float(p_f),
                                 effect_size=float(ranks[m]),
                                 effect_name="avg_rank", p_holm=np.nan,
                                 mean_diff=np.nan, nemenyi_cd=float(cd)))
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "rq1_rq2.csv", index=False, lineterminator="\n")
    print(f"[anl002] {len(out)} rows -> analysis/rq1_rq2.csv")
    return out


# --------------------------------------------------------------------------
# ANL-003
# --------------------------------------------------------------------------
def anl003() -> pd.DataFrame:
    main = load("main")
    abl = load("ablation")
    variants = ["Ablation_no2D", "Ablation_noRUP", "Ablation_noSFS",
                "Ablation_noSHAP"]
    df = pd.concat([main[main.method.isin(["AEFS"] + variants)],
                    abl], ignore_index=True)
    rows = []
    for (pool, model, variant), g in df.groupby(["pool", "model", "method"]):
        if variant == "AEFS":
            continue
        base = df[(df.pool == pool) & (df.model == model)
                  & (df.method == "AEFS")].set_index("target")
        cur = g.set_index("target")
        pair = cur.join(base[["test_mcc", "n_features"]],
                        rsuffix="_aefs").dropna(subset=["test_mcc", "test_mcc_aefs"])
        if len(pair) < 3:
            continue
        diff = pair["test_mcc"] - pair["test_mcc_aefs"]
        _, lo, hi = bootstrap_ci(diff.to_numpy())
        try:
            _, p = stats.wilcoxon(pair["test_mcc"], pair["test_mcc_aefs"])
        except ValueError:
            p = 1.0
        rows.append(dict(pool=pool, model=model, variant=variant, n=len(pair),
                         aefs_mcc=round(float(pair["test_mcc_aefs"].mean()), 4),
                         variant_mcc=round(float(pair["test_mcc"].mean()), 4),
                         delta_mcc=round(float(diff.mean()), 4),
                         delta_lo=round(lo, 4), delta_hi=round(hi, 4),
                         cliffs_delta=round(cliffs_delta(pair["test_mcc"],
                                                         pair["test_mcc_aefs"]), 4),
                         p_value=float(p),
                         aefs_nfeat=round(float(pair["n_features_aefs"].mean()), 3),
                         variant_nfeat=round(float(pair["n_features"].mean()), 3)))
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "rq3.csv", index=False, lineterminator="\n")
    print(f"[anl003] {len(out)} rows -> analysis/rq3.csv")
    return out


# --------------------------------------------------------------------------
# ANL-004
# --------------------------------------------------------------------------
def anl004() -> pd.DataFrame:
    df = load("main")
    rows = []
    for pool in sorted(df.pool.unique()):
        for model in sorted(df[df.pool == pool].model.unique()):
            g = df[(df.pool == pool) & (df.model == model)]
            wide = g.pivot_table(index="target", columns="method",
                                 values="test_mcc", aggfunc="first").dropna()
            methods = [m for m in METHOD_ORDER if m in wide]
            if len(methods) < 3 or len(wide) < 3:
                continue
            chi2, p = stats.friedmanchisquare(*[wide[m] for m in methods])
            ranks = wide[methods].rank(axis=1, ascending=False).mean()
            n, k = len(wide), len(methods)
            cd = (NEMENYI_Q.get(k, np.nan)
                  * np.sqrt(k * (k + 1) / (6 * n)) if k in NEMENYI_Q else np.nan)
            for m in methods:
                rows.append(dict(pool=pool, model=model, method=m,
                                 avg_rank=round(float(ranks[m]), 4),
                                 n_targets=n, k_methods=k,
                                 friedman_chi2=round(float(chi2), 4),
                                 friedman_p=float(p),
                                 nemenyi_cd=round(float(cd), 4)))
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "rq4.csv", index=False, lineterminator="\n")
    print(f"[anl004] {len(out)} rows -> analysis/rq4.csv")
    return out


# --------------------------------------------------------------------------
# ANL-005
# --------------------------------------------------------------------------
def _target_characteristics(pool: str, target: str, max_sources: int = 15) -> dict:
    data = core.load_pool(pool)
    if target not in data:
        return {}
    tgt = data[target]
    src = [d for name, d in data.items() if name != target]
    rng = np.random.default_rng(SEED)
    if len(src) > max_sources:
        pick = rng.choice(len(src), size=max_sources, replace=False)
        src = [src[i] for i in sorted(pick)]
    sims = []
    for s in src:
        feats = [c for c in tgt.columns if c != "defective" and c in s.columns]
        sims.append(float(np.mean([
            core._distribution_similarity(s[c], tgt[c]) for c in feats])))
    return dict(defect_rate=float(tgt["defective"].mean()),
                n_rows=int(len(tgt)),
                n_features=int(tgt.shape[1] - 1),
                sim_sources=len(src),
                src_target_similarity=float(np.mean(sims)) if sims else np.nan)


def anl005() -> pd.DataFrame:
    main = load("main")
    aefs = (main[main.method == "AEFS"].groupby(["pool", "target"])
            .agg(mcc=("test_mcc", "mean"), n_features=("n_features", "mean"))
            .reset_index())
    rows = []
    for pool in sorted(aefs.pool.unique()):
        data = core.load_pool(pool)
        for target in sorted(aefs[aefs.pool == pool].target.unique()):
            if target not in data:
                continue
            ch = _target_characteristics(pool, target)
            if not ch:
                continue
            rec = aefs[(aefs.pool == pool) & (aefs.target == target)].iloc[0]
            rows.append(dict(pool=pool, target=target,
                             defect_rate=round(ch["defect_rate"], 4),
                             n_rows=ch["n_rows"], n_features=ch["n_features"],
                             src_target_similarity=round(ch["src_target_similarity"], 4),
                             sim_sources=ch["sim_sources"],
                             aefs_mcc=round(float(rec["mcc"]), 4),
                             aefs_n_features=int(round(rec["n_features"]))))
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "rq5_raw.csv", index=False, lineterminator="\n")
    # correlation summary (pooled and per pool)
    summary = []
    for scope, g in [("ALL", out)] + [(p, out[out.pool == p])
                                      for p in sorted(out.pool.unique())]:
        for x in ["defect_rate", "src_target_similarity"]:
            sub = g[[x, "aefs_mcc"]].dropna()
            if len(sub) < 4:
                continue
            r_s, p_s = stats.spearmanr(sub[x], sub["aefs_mcc"])
            r_p, p_p = stats.pearsonr(sub[x], sub["aefs_mcc"])
            summary.append(dict(scope=scope, predictor=x, n=len(sub),
                                spearman_r=round(float(r_s), 4),
                                spearman_p=float(p_s),
                                pearson_r=round(float(r_p), 4),
                                pearson_p=float(p_p)))
    summ = pd.DataFrame(summary)
    summ.to_csv(OUT / "rq5.csv", index=False, lineterminator="\n")
    print(f"[anl005] {len(out)} targets -> analysis/rq5_raw.csv, "
          f"{len(summ)} correlations -> analysis/rq5.csv")
    return summ



ANALYSES = {"anl001": anl001, "anl002": anl002, "anl003": anl003,
            "anl004": anl004, "anl005": anl005}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=sorted(ANALYSES), default=None)
    args = ap.parse_args()
    for name, fn in ANALYSES.items():
        if args.only and name != args.only:
            continue
        fn()


if __name__ == "__main__":
    main()

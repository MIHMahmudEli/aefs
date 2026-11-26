"""
Download and aggregate lightweight verified analytical artifacts from Hugging Face:
  https://huggingface.co/datasets/MohsinElis/AEFS_Checkpoints

Downloads per-fold analytical CSVs, JSONs, and parquets (excluding heavy raw
binary model pickles) into ``results/hf_verified/hf_snapshot/`` and regenerates
verified aggregate summaries in ``results/hf_verified/``.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

HF_TOKEN = os.environ.get("HF_TOKEN") or None
REPO_ID = "MohsinElis/AEFS_Checkpoints"
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "hf_verified"
RAW_DIR = OUT_DIR / "hf_snapshot"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

print(f"Downloading analytical snapshot from {REPO_ID} ...", flush=True)
snap_path = snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    token=HF_TOKEN,
    local_dir=str(RAW_DIR),
    allow_patterns=[
        "manifest.json",
        "runs/**/metrics.csv",
        "runs/**/sensitivity.csv",
        "runs/**/confusion_matrices.json",
        "runs/**/selected_features.json",
        "runs/**/stage_trace.json",
        "runs/**/metadata.json",
        "runs/**/predictions.parquet",
        "runs/**/treeshap.parquet",
    ],
    max_workers=8,
)
runs_dir = Path(snap_path) / "runs"

metric_files = sorted(runs_dir.rglob("metrics.csv"))
m_frames = []
for f in metric_files:
    rel = f.relative_to(runs_dir).parts
    df = pd.read_csv(f)
    df["_task_id"] = rel[0]
    df["_path_pool"] = rel[1]
    df["_path_target"] = rel[2]
    df["_path_seed"] = int(rel[3].replace("seed_", ""))
    m_frames.append(df)
if m_frames:
    all_metrics = pd.concat(m_frames, ignore_index=True)
    all_metrics.to_csv(OUT_DIR / "all_metrics_hf.csv", index=False)
    print(f"Saved all_metrics_hf.csv: {all_metrics.shape}", flush=True)

sens_files = sorted(runs_dir.rglob("sensitivity.csv"))
s_frames = []
for f in sens_files:
    rel = f.relative_to(runs_dir).parts
    df = pd.read_csv(f)
    df["_task_id"] = rel[0]
    s_frames.append(df)
if s_frames:
    all_sens = pd.concat(s_frames, ignore_index=True)
    all_sens.to_csv(OUT_DIR / "all_sensitivity_hf.csv", index=False)
    print(f"Saved all_sensitivity_hf.csv: {all_sens.shape}", flush=True)

st_files = sorted(runs_dir.rglob("stage_trace.json"))
st_rows = []
for f in st_files:
    rel = f.relative_to(runs_dir).parts
    d = json.loads(f.read_text(encoding="utf-8"))
    st_rows.append({
        "_task_id": rel[0],
        "pool": rel[1],
        "target": rel[2],
        "seed": int(rel[3].replace("seed_", "")),
        "original_nfeat": d.get("original_nfeat"),
        "after_rup_nfeat": d.get("after_rup_nfeat"),
        "after_sfs_nfeat": d.get("after_sfs_nfeat"),
        "after_shap_nfeat": d.get("after_shap_nfeat"),
        "after_stability_nfeat": d.get("after_stability_nfeat"),
        "sfs_s": d.get("sfs_s"),
        "shap_s": d.get("shap_s"),
        "stability_s": d.get("stability_s"),
        "total_select_s": d.get("total_select_s"),
        "final_features": "|".join(d.get("final_features", [])),
    })
if st_rows:
    df_st = pd.DataFrame(st_rows)
    df_st.to_csv(OUT_DIR / "stage_trace_hf.csv", index=False)
    print(f"Saved stage_trace_hf.csv: {df_st.shape}", flush=True)

sf_files = sorted(runs_dir.rglob("selected_features.json"))
sf_rows = []
for f in sf_files:
    rel = f.relative_to(runs_dir).parts
    d = json.loads(f.read_text(encoding="utf-8"))
    for method, info in d.items():
        sf_rows.append({
            "_task_id": rel[0],
            "pool": rel[1],
            "target": rel[2],
            "seed": int(rel[3].replace("seed_", "")),
            "method": method,
            "n_features": info.get("n_features"),
            "jaccard": info.get("jaccard"),
            "features": "|".join(info.get("features", [])),
        })
if sf_rows:
    df_sf = pd.DataFrame(sf_rows)
    df_sf.to_csv(OUT_DIR / "selected_features_hf.csv", index=False)
    aefs_sf = df_sf[(df_sf["method"] == "AEFS") & (df_sf["_task_id"].str.startswith(("P1_main", "P2_ms4")))]
    seed_jac_rows = []
    for (pool, target), grp in aefs_sf.groupby(["pool", "target"]):
        sets = [set(x.split("|")) for x in grp["features"] if x]
        if len(sets) >= 2:
            vals = [len(sets[i] & sets[j]) / len(sets[i] | sets[j])
                    for i in range(len(sets)) for j in range(i + 1, len(sets))]
            seed_jac_rows.append({"pool": pool, "target": target, "cross_seed_jaccard": np.mean(vals), "n_seeds": len(sets)})
    if seed_jac_rows:
        pd.DataFrame(seed_jac_rows).to_csv(OUT_DIR / "cross_seed_feature_jaccard_hf.csv", index=False)

pred_files = [f for f in sorted(runs_dir.rglob("predictions.parquet")) if f.relative_to(runs_dir).parts[0].startswith("P1_main")]
if pred_files:
    pd.concat([pd.read_parquet(f) for f in pred_files], ignore_index=True).to_parquet(OUT_DIR / "predictions_p1_main_hf.parquet", index=False)

shap_files = [f for f in sorted(runs_dir.rglob("treeshap.parquet")) if f.relative_to(runs_dir).parts[0].startswith("P1_main")]
if shap_files:
    pd.concat([pd.read_parquet(f) for f in shap_files], ignore_index=True).to_parquet(OUT_DIR / "treeshap_p1_main_hf.parquet", index=False)

print("HF snapshot aggregation complete.", flush=True)

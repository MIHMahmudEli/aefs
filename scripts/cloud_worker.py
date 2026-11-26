"""Single-task AEFS cloud worker with live incremental Hugging Face streaming.

Executes one deterministic evaluation or sensitivity task using canonical
``aefs_core`` / ``regen_sensitivity`` functions, records full out-of-fold
artifacts (metrics, selected features, instance predictions/probabilities,
confusion matrices, exact LightGBM C++ TreeSHAP values, stage convergence &
timings, serialized model checkpoints, and per-fold figures), and pushes each
completed (pool, target, seed) bundle atomically to Hugging Face during execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import HfApi
from sklearn.metrics import auc, confusion_matrix, roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import aefs_core as core  # noqa: E402
import regen_sensitivity as rs  # noqa: E402


# ---------------------------------------------------------------------------
# Hugging Face credentials & resilient upload
# ---------------------------------------------------------------------------
def resolve_hf_credentials(repo_override: str | None = None) -> tuple[str, str]:
    """Read Hugging Face token and target repository from environment variables."""
    tok = os.environ.get("HF_TOKEN") or os.environ.get("AEFS_HF_TOKEN")
    repo = repo_override or os.environ.get("AEFS_HF_REPO") or "MohsinElis/AEFS_Checkpoints"
    if not tok:
        raise RuntimeError("Missing HF_TOKEN environment variable for upload.")
    return tok, repo

def hf_upload_folder_retry(
    api: HfApi,
    local_dir: Path,
    path_in_repo: str,
    repo_id: str,
    commit_msg: str,
    max_attempts: int = 8,
) -> None:
    """Atomically commit a disjoint folder to HF with jittered exponential backoff."""
    for attempt in range(1, max_attempts + 1):
        try:
            api.upload_folder(
                folder_path=str(local_dir),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=commit_msg,
            )
            return
        except Exception as exc:
            msg = str(exc)
            if "401" in msg or "Invalid user token" in msg:
                raise
            if attempt == max_attempts:
                raise
            wait_s = min(60.0, (2.0 ** min(attempt, 5)) + random.uniform(0.5, 3.5))
            print(
                f"[hf] upload attempt {attempt}/{max_attempts} failed "
                f"({type(exc).__name__}: {str(exc)[:140]}), retrying in {wait_s:.1f}s",
                flush=True,
            )
            time.sleep(wait_s)


def hf_upload_file_retry(
    api: HfApi,
    local_file: Path,
    path_in_repo: str,
    repo_id: str,
    commit_msg: str,
    max_attempts: int = 8,
) -> None:
    """Upload a single marker/manifest file with backoff retry."""
    for attempt in range(1, max_attempts + 1):
        try:
            api.upload_file(
                path_or_fileobj=str(local_file),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=commit_msg,
            )
            return
        except Exception as exc:
            msg = str(exc)
            if "401" in msg or "Invalid user token" in msg:
                raise
            if attempt == max_attempts:
                raise
            wait_s = min(60.0, (2.0 ** min(attempt, 5)) + random.uniform(0.5, 3.5))
            print(
                f"[hf] file upload attempt {attempt}/{max_attempts} failed "
                f"({type(exc).__name__}: {str(exc)[:120]}), retrying in {wait_s:.1f}s",
                flush=True,
            )
            time.sleep(wait_s)


def save_table(df: pd.DataFrame, path_stem: Path) -> Path:
    """Save parquet if pyarrow/fastparquet works, else gzip CSV."""
    p_pq = path_stem.with_suffix(".parquet")
    try:
        df.to_parquet(p_pq, index=False)
        return p_pq
    except Exception:
        p_csv = path_stem.with_suffix(".csv.gz")
        df.to_csv(p_csv, index=False, compression="gzip", lineterminator="\n")
        return p_csv


# ---------------------------------------------------------------------------
# Environment & dataset metadata helpers
# ---------------------------------------------------------------------------
def get_env_versions() -> dict:
    info = {
        "python": sys.version.split()[0],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "shap_backend": "shap.TreeExplainer" if rs._HAVE_SHAP else "lightgbm_pred_contrib",
    }
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "imblearn", "huggingface_hub"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = "missing"
    return info


def md5_dir(pool: str) -> str:
    d = core.RAW_DIRS.get(pool)
    if not d or not d.is_dir():
        return ""
    h = hashlib.md5()
    for f in sorted(d.glob("*.csv")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Per-(pool, target, seed) diagnostic plotting
# ---------------------------------------------------------------------------
def render_fold_figures(
    fig_dir: Path,
    pool: str,
    target: str,
    seed: int,
    preds_df: pd.DataFrame,
    shap_df: pd.DataFrame | None,
) -> None:
    """Generate clean per-fold PNG + PDF figures for HF inspection."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sub = preds_df[preds_df["method"] == "AEFS"]
    if len(sub):
        models = [m for m in ("lightgbm", "random_forest", "svm") if m in set(sub["model"])]
        if models:
            fig, axes = plt.subplots(1, len(models) + 1, figsize=(3.2 * (len(models) + 1), 2.8))
            cols = {"lightgbm": "#0072B2", "random_forest": "#009E73", "svm": "#D55E00"}
            labels = {"lightgbm": "LightGBM", "random_forest": "Random Forest", "svm": "RBF-SVM"}
            ax_roc = axes[-1]
            ax_roc.plot([0, 1], [0, 1], "--", color="#888888", lw=0.9)
            for ax, mod in zip(axes[:-1], models):
                sm = sub[sub["model"] == mod]
                cm = confusion_matrix(sm["y_true"], sm["y_pred"], labels=[0, 1])
                cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
                ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
                for i in range(2):
                    for j in range(2):
                        tc = "white" if cm_pct[i, j] > 55 else "#111111"
                        ax.text(j, i - 0.08, f"{int(cm[i, j])}", ha="center", va="center", color=tc, fontweight="bold")
                        ax.text(j, i + 0.18, f"({cm_pct[i, j]:.1f}%)", ha="center", va="center", color=tc, fontsize=8)
                ax.set_xticks([0, 1])
                ax.set_yticks([0, 1])
                ax.set_xticklabels(["Clean", "Def."], fontsize=8)
                ax.set_yticklabels(["Clean", "Def."], fontsize=8)
                ax.set_title(labels.get(mod, mod), fontsize=9, fontweight="bold")
                try:
                    fpr, tpr, _ = roc_curve(sm["y_true"], sm["y_proba"])
                    ax_roc.plot(fpr, tpr, lw=1.8, color=cols.get(mod, "#333333"),
                                label=f"{labels.get(mod, mod)} ({auc(fpr, tpr):.3f})")
                except ValueError:
                    pass
            ax_roc.set_title("ROC Curve", fontsize=9, fontweight="bold")
            ax_roc.set_xlabel("FPR", fontsize=8)
            ax_roc.set_ylabel("TPR", fontsize=8)
            ax_roc.legend(loc="lower right", fontsize=7)
            fig.suptitle(f"{core.POOL_LABELS.get(pool, pool)} | {target} (seed={seed})", fontsize=10, fontweight="bold")
            fig.tight_layout()
            stem = fig_dir / f"diag_{pool}_{target}_s{seed}"
            fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
            fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
            plt.close(fig)

    if shap_df is not None and len(shap_df):
        agg = shap_df.groupby("feature")["shap_value"].apply(lambda s: float(np.abs(s).mean())).sort_values()
        fig, ax = plt.subplots(figsize=(5.0, max(2.2, 0.35 * len(agg) + 0.8)))
        ax.barh(agg.index, agg.values, color="#0072B2", edgecolor="black", linewidth=0.5)
        ax.set_xlabel("Mean |TreeSHAP phi|")
        ax.set_title(f"AEFS LightGBM TreeSHAP ({pool}/{target}, seed={seed})", fontsize=9.5, fontweight="bold")
        fig.tight_layout()
        stem = fig_dir / f"shap_{pool}_{target}_s{seed}"
        fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Task runners
# ---------------------------------------------------------------------------
def _fit_predict_with_clf(model_name: str, X_tr: pd.DataFrame, y_tr: pd.Series, X_te: pd.DataFrame, feats: list):
    clf = core.make_model(model_name)
    clf.fit(X_tr[feats], y_tr)
    proba = clf.predict_proba(X_te[feats])[:, 1]
    pred = (proba >= 0.5).astype(int)
    return clf, pred, proba


def run_eval_fold(
    fold: dict,
    pool: str,
    target: str,
    methods: list[str],
    models: list[str],
    seed: int,
    save_rf_tera: bool,
    save_checkpoints: bool,
    work_dir: Path,
) -> dict:
    """Run all requested methods/models on one (pool, target, seed) and return summary."""
    fold_dir = work_dir / pool / target / f"seed_{seed}"
    if fold_dir.exists():
        shutil.rmtree(fold_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = fold_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    y_te = fold["y_test"].values.astype(int)
    specs: dict = {}
    stage_trace = {}

    if "AEFS" in methods or any(m in methods for m in ("FilterMI", "WrapperRFE", "MI_DS", "MI_TW")):
        t0 = time.perf_counter()
        X_pre, y_pre = fold["X_presmote"], fold["y_presmote"]
        X_tr_sm, y_tr_sm = fold["X_train"], fold["y_train"]
        proj = fold["project_labels"]

        rup_cand = list(fold["rup_candidates"])
        t1 = time.perf_counter()
        sfs_cand = rs.sequential_forward_selection(X_tr_sm, y_tr_sm, rup_cand)
        t2 = time.perf_counter()
        shap_cand = rs.shap_refine(X_tr_sm, y_tr_sm, sfs_cand, 0.02)
        t3 = time.perf_counter()
        final_feats, jac = rs.stability_check(X_pre, y_pre, proj, shap_cand, 0.30)
        t4 = time.perf_counter()

        specs["AEFS"] = dict(features=final_feats, jaccard=jac, k=len(final_feats))
        stage_trace = {
            "original_nfeat": int(fold["X_all"].shape[1]),
            "after_rup_nfeat": len(rup_cand),
            "after_sfs_nfeat": len(sfs_cand),
            "after_shap_nfeat": len(shap_cand),
            "after_stability_nfeat": len(final_feats),
            "sfs_s": round(t2 - t1, 3),
            "shap_s": round(t3 - t2, 3),
            "stability_s": round(t4 - t3, 3),
            "total_select_s": round(t4 - t0, 3),
            "rup_features": rup_cand,
            "sfs_features": sfs_cand,
            "shap_features": shap_cand,
            "final_features": final_feats,
        }

    k_budget = specs.get("AEFS", {}).get("k")
    metric_rows = []
    pred_rows = []
    cm_records = []
    shap_records = []
    selected_features_map = {}

    for method in methods:
        tm0 = time.perf_counter()
        if method not in specs:
            specs[method] = core.build_method_features(fold, method, k_budget=k_budget)
        spec = specs[method]
        feats = spec["features"]
        selected_features_map[method] = {
            "n_features": len(feats),
            "jaccard": (None if not np.isfinite(spec["jaccard"]) else round(float(spec["jaccard"]), 4)),
            "features": feats,
        }
        if not feats:
            continue

        X_tr, y_tr, X_te = core.training_data_for(fold, method, feats, seed=seed)
        sel_elapsed = time.perf_counter() - tm0

        for model_name in models:
            tf0 = time.perf_counter()
            clf, y_pred, y_proba = _fit_predict_with_clf(model_name, X_tr, y_tr, X_te, feats)
            fit_elapsed = time.perf_counter() - tf0

            sc = core.score_predictions(y_te, y_pred, y_proba)
            cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
            tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

            metric_rows.append({
                "pool": pool,
                "target": target,
                "method": method,
                "model": model_name,
                "seed": seed,
                "n_features": len(feats),
                "mean_jaccard": (round(float(spec["jaccard"]), 4) if np.isfinite(spec["jaccard"]) else np.nan),
                "test_mcc": sc["test_mcc"],
                "test_f1": sc["test_f1"],
                "test_auc_roc": sc["test_auc_roc"],
                "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                "n_test": len(y_te),
                "n_train_smote": len(X_tr),
                "select_s": round(sel_elapsed, 3),
                "fit_predict_s": round(fit_elapsed, 3),
            })
            cm_records.append({
                "pool": pool, "target": target, "method": method,
                "model": model_name, "seed": seed,
                "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                **sc,
            })

            for idx_i in range(len(y_te)):
                pred_rows.append({
                    "pool": pool,
                    "target": target,
                    "method": method,
                    "model": model_name,
                    "seed": seed,
                    "row_idx": idx_i,
                    "y_true": int(y_te[idx_i]),
                    "y_pred": int(y_pred[idx_i]),
                    "y_proba": float(y_proba[idx_i]),
                })

            # Exact TreeSHAP on unseen target modules for AEFS + LightGBM
            if method == "AEFS" and model_name == "lightgbm":
                sh_vals = rs.tree_shap_values(clf, X_te[feats])
                for r_i in range(len(X_te)):
                    for c_i, fname in enumerate(feats):
                        shap_records.append({
                            "pool": pool,
                            "target": target,
                            "seed": seed,
                            "row_idx": r_i,
                            "feature": fname,
                            "feature_value": float(X_te[fname].iloc[r_i]),
                            "shap_value": float(sh_vals[r_i, c_i]),
                        })

            # Checkpoint saving (AEFS models; skip multi-seed RF on TeraPromise beyond seed 42 to prevent >30GB bloat)
            if save_checkpoints and method == "AEFS":
                is_heavy_tera_rf = (pool == "tera" and model_name == "random_forest" and not (seed == 42 and save_rf_tera))
                if model_name == "lightgbm":
                    clf.booster_.save_model(str(ckpt_dir / f"{method}_{model_name}_booster.txt"))
                    joblib.dump(clf, ckpt_dir / f"{method}_{model_name}.joblib", compress=3)
                elif not is_heavy_tera_rf:
                    joblib.dump(clf, ckpt_dir / f"{method}_{model_name}.joblib", compress=3)

    metrics_df = pd.DataFrame(metric_rows)
    preds_df = pd.DataFrame(pred_rows)
    shap_df = pd.DataFrame(shap_records) if shap_records else None

    metrics_df.to_csv(fold_dir / "metrics.csv", index=False, lineterminator="\n")
    (fold_dir / "selected_features.json").write_text(json.dumps(selected_features_map, indent=2), encoding="utf-8")
    (fold_dir / "confusion_matrices.json").write_text(json.dumps(cm_records, indent=2), encoding="utf-8")
    if stage_trace:
        (fold_dir / "stage_trace.json").write_text(json.dumps(stage_trace, indent=2), encoding="utf-8")
    save_table(preds_df, fold_dir / "predictions")
    if shap_df is not None:
        save_table(shap_df, fold_dir / "treeshap")

    render_fold_figures(fold_dir / "figures", pool, target, seed, preds_df, shap_df)

    # Save fold manifest
    meta = {
        "pool": pool,
        "target": target,
        "seed": seed,
        "methods": methods,
        "models": models,
        "metric_rows": len(metrics_df),
        "pred_rows": len(preds_df),
        "shap_rows": (len(shap_df) if shap_df is not None else 0),
        "environment": get_env_versions(),
    }
    (fold_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"fold_dir": fold_dir, "rows": len(metrics_df)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--run-nonce", required=True)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--job-type", required=True, choices=["eval", "sensitivity"])
    ap.add_argument("--pool", required=True, choices=["aeeem", "tera", "nasa", "relink"])
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["AEFS"])
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--save-checkpoints", action="store_true")
    ap.add_argument("--save-rf-tera", action="store_true")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--work-dir", default="/kaggle/working/aefs_runs")
    args = ap.parse_args()

    tok, repo_id = resolve_hf_credentials(args.hf_repo)
    api = HfApi(token=tok)
    who = api.whoami().get("name", "?")
    print(f"[hf] authenticated as {who}, target repo={repo_id}", flush=True)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"[worker] start task={args.task_id} nonce={args.run_nonce} worker={args.worker} "
          f"job={args.job_type} pool={args.pool} targets={args.targets} seeds={args.seeds}", flush=True)

    models = args.models or core.models_for(args.pool)
    data = core.load_pool(args.pool)
    data_md5 = md5_dir(args.pool)

    total_rows = 0
    uploaded_paths = []
    t_task_start = time.perf_counter()

    saved_lgb_params = dict(rs.LGBM_FINAL_PARAMS)
    try:
        if args.job_type == "eval":
            for seed in args.seeds:
                rs.RANDOM_STATE = seed
                rs.LGBM_FINAL_PARAMS["random_state"] = seed
                folds = {f["target"]: f for f in core.generate_lopo_folds(data)}
                for target in args.targets:
                    if target not in folds:
                        raise KeyError(f"Unknown target {target!r} in pool {args.pool!r}")
                    remote_sub = f"runs/{args.task_id}/{args.pool}/{target}/seed_{seed}"
                    # Idempotent skip if ALREADY committed cleanly with same data & methods
                    done_marker = f"{remote_sub}/FOLD_DONE.json"
                    if api.file_exists(repo_id=repo_id, filename=done_marker, repo_type="dataset"):
                        print(f"[skip] already committed on HF: {done_marker}", flush=True)
                        continue

                    res = run_eval_fold(
                        folds[target],
                        args.pool,
                        target,
                        args.methods,
                        models,
                        seed,
                        args.save_rf_tera,
                        args.save_checkpoints,
                        work_dir,
                    )
                    fold_dir = res["fold_dir"]
                    total_rows += res["rows"]
                    (fold_dir / "FOLD_DONE.json").write_text(
                        json.dumps({
                            "task_id": args.task_id,
                            "run_nonce": args.run_nonce,
                            "worker": args.worker,
                            "pool": args.pool,
                            "target": target,
                            "seed": seed,
                            "data_md5": data_md5,
                            "rows": res["rows"],
                        }, indent=2),
                        encoding="utf-8",
                    )
                    print(f"[hf] pushing {remote_sub} ({res['rows']} rows) ...", flush=True)
                    hf_upload_folder_retry(
                        api,
                        fold_dir,
                        remote_sub,
                        repo_id,
                        f"worker={args.worker} task={args.task_id} {args.pool}/{target} seed={seed}",
                    )
                    uploaded_paths.append(remote_sub)
                    # Free disk immediately so Kaggle /kaggle/working never fills up
                    shutil.rmtree(fold_dir, ignore_errors=True)

        elif args.job_type == "sensitivity":
            rs.RANDOM_STATE = 42
            rs.LGBM_FINAL_PARAMS["random_state"] = 42
            folds = {f["target"]: f for f in core.generate_lopo_folds(data)}
            for target in args.targets:
                if target not in folds:
                    raise KeyError(f"Unknown target {target!r} in pool {args.pool!r}")
                remote_sub = f"runs/{args.task_id}/{args.pool}/{target}/sensitivity"
                done_marker = f"{remote_sub}/FOLD_DONE.json"
                if api.file_exists(repo_id=repo_id, filename=done_marker, repo_type="dataset"):
                    print(f"[skip] already committed on HF: {done_marker}", flush=True)
                    continue

                sens_dir = work_dir / args.pool / target / "sensitivity"
                if sens_dir.exists():
                    shutil.rmtree(sens_dir)
                sens_dir.mkdir(parents=True, exist_ok=True)

                rows = core._sensitivity_fold(folds[target], args.pool)
                df = pd.DataFrame(rows, columns=core.SENS_COLUMNS)
                df.to_csv(sens_dir / "sensitivity.csv", index=False, lineterminator="\n")
                total_rows += len(df)
                (sens_dir / "FOLD_DONE.json").write_text(
                    json.dumps({
                        "task_id": args.task_id,
                        "run_nonce": args.run_nonce,
                        "worker": args.worker,
                        "pool": args.pool,
                        "target": target,
                        "data_md5": data_md5,
                        "rows": len(df),
                    }, indent=2),
                    encoding="utf-8",
                )
                print(f"[hf] pushing {remote_sub} ({len(df)} rows) ...", flush=True)
                hf_upload_folder_retry(
                    api,
                    sens_dir,
                    remote_sub,
                    repo_id,
                    f"worker={args.worker} task={args.task_id} sensitivity {args.pool}/{target}",
                )
                uploaded_paths.append(remote_sub)
                shutil.rmtree(sens_dir, ignore_errors=True)
    finally:
        rs.LGBM_FINAL_PARAMS.clear()
        rs.LGBM_FINAL_PARAMS.update(saved_lgb_params)
        rs.RANDOM_STATE = 42

    elapsed_s = round(time.perf_counter() - t_task_start, 1)
    done_path = work_dir / f"{args.task_id}_TASK_DONE.json"
    done_payload = {
        "task_id": args.task_id,
        "run_nonce": args.run_nonce,
        "worker": args.worker,
        "job_type": args.job_type,
        "pool": args.pool,
        "targets": args.targets,
        "methods": args.methods,
        "seeds": args.seeds,
        "data_md5": data_md5,
        "new_rows_written": total_rows,
        "uploaded_paths": uploaded_paths,
        "elapsed_s": elapsed_s,
        "environment": get_env_versions(),
    }
    done_path.write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
    hf_upload_file_retry(
        api,
        done_path,
        f"runs/{args.task_id}/TASK_DONE.json",
        repo_id,
        f"TASK_DONE {args.task_id} worker={args.worker}",
    )
    print(f"TASK_COMPLETE {args.task_id} {args.run_nonce} rows={total_rows} elapsed={elapsed_s}s", flush=True)


if __name__ == "__main__":
    main()

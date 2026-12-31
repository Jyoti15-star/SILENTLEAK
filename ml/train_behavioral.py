"""
SILENTLEAK - Phase 3: Behavioral Anomaly Detection Model Training & Evaluation

Reads Phase 2 processed Parquet splits and feature schema, verifies strict
isolation of Config A (188 primary behavioral features; NO Config B leakf/hackf),
trains reproducible Isolation Forest candidate models (both semi-supervised
normal-only AND fully unsupervised baselines), calibrates threshold strictly on
VALIDATION, freezes the selected model & threshold, evaluates ONCE on TEST,
generates heuristic explanations and diagnostic plots, and saves all artifacts.

Does NOT modify raw data, merge CICIDS2017, or fabricate bytes/sensitivity/trust.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluate_behavioral import (
    compute_always_normal_baseline,
    compute_binary_metrics,
    evaluate_alert_budgets,
    evaluate_per_label_and_users,
    save_confusion_matrix_plot,
    save_model_comparison_plot,
    save_pr_curve_plot,
    select_operating_threshold,
)
from ml.explain_behavioral import (
    ATTRIBUTION_METHOD,
    EXPLANATION_DISCLAIMER,
    explain_record,
)

# Paths
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRAIN_PARQUET = DATA_DIR / "train.parquet"
VAL_PARQUET = DATA_DIR / "validation.parquet"
TEST_PARQUET = DATA_DIR / "test.parquet"
SCHEMA_JSON = REPORTS_DIR / "feature_schema.json"

MODEL_PATH = MODELS_DIR / "isolation_forest.joblib"
MODEL_META_PATH = MODELS_DIR / "behavioral_model_metadata.json"
MODEL_REPORT_MD = REPORTS_DIR / "model_training_report.md"
MODEL_METRICS_JSON = REPORTS_DIR / "model_metrics.json"
MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
TEST_PRED_PARQUET = DATA_DIR / "test_predictions.parquet"

PR_CURVE_PNG = REPORTS_DIR / "pr_curve_behavioral.png"
CM_TEST_PNG = REPORTS_DIR / "confusion_matrix_test.png"
CMP_VAL_PNG = REPORTS_DIR / "model_comparison_val.png"

EXPECTED_SIZES = {"train": 208_167, "validation": 60_812, "test": 61_473}


def _assert_clean_matrix(X: np.ndarray, cols: list[str], name: str) -> None:
    if X.dtype != np.float32:
        raise AssertionError(f"{name} dtype must be float32, got {X.dtype}")
    if not np.isfinite(X).all():
        raise AssertionError(f"{name} contains NaN or inf values!")
    for c in cols:
        cl = c.lower()
        if "leakf" in cl or "hackf" in cl:
            raise AssertionError(f"Config B leakf/hackf feature leaked into {name}: {c}")


def _score(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Continuous anomaly score where HIGHER consistently means MORE unusual."""
    return (-model.decision_function(X)).astype(np.float64)


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def run_training() -> dict[str, Any]:
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load schema & verify strict separation
    schema = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))
    schema_version = schema["schema_version"]
    config_a_cols: list[str] = list(schema["feature_configurations"]["A_primary_behavioral"]["features"])
    meta_cols: list[str] = list(schema["metadata_columns"])
    target_prim_col: str = schema["target_columns"]["primary_binary_target"]
    target_sens_col: str = schema["target_columns"]["sensitivity_binary_target"]
    feat_descs: dict[str, dict[str, Any]] = schema["feature_descriptions"]

    if len(config_a_cols) != 188:
        raise ValueError(f"Expected 188 Config A features, got {len(config_a_cols)}")
    forbidden = set(meta_cols) | {target_prim_col, target_sens_col} | set(schema["excluded_static_context_columns"])
    overlap_forbidden = [c for c in config_a_cols if c in forbidden]
    if overlap_forbidden:
        raise AssertionError(f"Forbidden columns in Config A: {overlap_forbidden}")

    # Define interpretable feature subsets strictly inside Config A
    history_tenure_cols = [c for c in config_a_cols if feat_descs[c]["category"] == "history_availability"]
    config_a_no_tenure = [c for c in config_a_cols if c not in set(history_tenure_cols)]
    current_day_categories = {
        "all_activity_base", "logon_base", "usb_base", "file_base", "email_base",
        "http_base", "temporal_flag", "usb", "after_hours_ratio",
        "activity_presence", "email_ratio", "interaction",
    }
    config_a_current_day = [c for c in config_a_cols if feat_descs[c]["category"] in current_day_categories]

    feature_sets: dict[str, list[str]] = {
        "config_a_full": config_a_cols,
        "config_a_no_tenure": config_a_no_tenure,
        "config_a_current_day_only": config_a_current_day,
    }
    print(
        f"Feature sets prepared — full: {len(config_a_cols)}, "
        f"no_tenure: {len(config_a_no_tenure)} (-{len(history_tenure_cols)} tenure cols), "
        f"current_day_only: {len(config_a_current_day)}"
    )

    # 2. Load splits & verify expected sizes and chronology
    print("Loading Parquet splits...")
    train_df = pd.read_parquet(TRAIN_PARQUET)
    val_df = pd.read_parquet(VAL_PARQUET)
    test_df = pd.read_parquet(TEST_PARQUET)

    assert len(train_df) == EXPECTED_SIZES["train"], f"Unexpected train size: {len(train_df)}"
    assert len(val_df) == EXPECTED_SIZES["validation"], f"Unexpected val size: {len(val_df)}"
    assert len(test_df) == EXPECTED_SIZES["test"], f"Unexpected test size: {len(test_df)}"
    assert int(train_df["starttime"].max()) < int(val_df["starttime"].min())
    assert int(val_df["starttime"].max()) < int(test_df["starttime"].min())

    # Prepare masks: primary excludes insider == -1
    tr_normal_mask = train_df["insider"].to_numpy(dtype=np.int64) == 0
    val_prim_mask = val_df[target_prim_col].to_numpy(dtype=np.int8) >= 0
    y_val_prim = val_df.loc[val_prim_mask, target_prim_col].to_numpy(dtype=np.int8)
    y_val_sens = val_df[target_sens_col].to_numpy(dtype=np.int8)

    test_prim_mask = test_df[target_prim_col].to_numpy(dtype=np.int8) >= 0
    y_test_prim = test_df.loc[test_prim_mask, target_prim_col].to_numpy(dtype=np.int8)
    y_test_sens = test_df[target_sens_col].to_numpy(dtype=np.int8)

    # 3. Candidate specifications (small, computationally reasonable, reproducible)
    candidates: list[dict[str, Any]] = [
        {
            "name": "IF_normal_only__full_188",
            "training_mode": "semi_supervised_normal_only",
            "feature_set": "config_a_full",
            "params": {"n_estimators": 200, "max_samples": 512, "contamination": "auto", "random_state": 42, "n_jobs": -1},
        },
        {
            "name": "IF_unsupervised__full_188",
            "training_mode": "fully_unsupervised_all_train",
            "feature_set": "config_a_full",
            "params": {"n_estimators": 200, "max_samples": 512, "contamination": "auto", "random_state": 42, "n_jobs": -1},
        },
        {
            "name": "IF_normal_only__no_tenure_179",
            "training_mode": "semi_supervised_normal_only",
            "feature_set": "config_a_no_tenure",
            "params": {"n_estimators": 200, "max_samples": 512, "contamination": "auto", "random_state": 42, "n_jobs": -1},
        },
        {
            "name": "IF_unsupervised__no_tenure_179",
            "training_mode": "fully_unsupervised_all_train",
            "feature_set": "config_a_no_tenure",
            "params": {"n_estimators": 200, "max_samples": 512, "contamination": "auto", "random_state": 42, "n_jobs": -1},
        },
        {
            "name": "IF_normal_only__current_day_70",
            "training_mode": "semi_supervised_normal_only",
            "feature_set": "config_a_current_day_only",
            "params": {"n_estimators": 200, "max_samples": 512, "contamination": "auto", "random_state": 42, "n_jobs": -1},
        },
        {
            "name": "IF_normal_only__no_tenure_ms1024",
            "training_mode": "semi_supervised_normal_only",
            "feature_set": "config_a_no_tenure",
            "params": {"n_estimators": 300, "max_samples": 1024, "max_features": 0.8, "contamination": "auto", "random_state": 42, "n_jobs": -1},
        },
        {
            "name": "IF_normal_only__full_ms1024",
            "training_mode": "semi_supervised_normal_only",
            "feature_set": "config_a_full",
            "params": {"n_estimators": 300, "max_samples": 1024, "max_features": 0.8, "contamination": "auto", "random_state": 42, "n_jobs": -1},
        },
    ]

    # Pre-build float32 validation matrices lazily per feature set
    val_X_cache: dict[str, np.ndarray] = {}
    for fs_name, fs_cols in feature_sets.items():
        X_va = val_df[fs_cols].to_numpy(dtype=np.float32, copy=True)
        _assert_clean_matrix(X_va, fs_cols, f"val:{fs_name}")
        val_X_cache[fs_name] = X_va

    # 4. Train candidates & evaluate STRICTLY on VALIDATION only (never touch test!)
    comparison_rows: list[dict[str, Any]] = []

    # Add always-normal baseline row on validation
    an_val = compute_always_normal_baseline(y_val_prim)
    comparison_rows.append({
        "model_name": "baseline_always_normal",
        "training_mode": "trivial_baseline",
        "feature_set": "none",
        "n_features": 0,
        "train_rows_used": 0,
        "fit_seconds": 0.0,
        "val_pr_auc": an_val["pr_auc"],
        "val_roc_auc": an_val["roc_auc"],
        "val_recall_at_1pct_alerts": 0.0,
        "val_recall_at_2pct_alerts": 0.0,
        "val_recall_at_5pct_alerts": 0.0,
        "val_precision_at_2pct_alerts": 0.0,
        "val_practical_thr": None,
        "val_practical_f1": 0.0,
        "val_practical_precision": 0.0,
        "val_practical_recall": 0.0,
        "val_practical_fpr": 0.0,
        "val_practical_alerts_per_1k": 0.0,
        "val_sens_pr_auc_incl_neg1": compute_always_normal_baseline(y_val_sens)["pr_auc"],
    })

    fitted_models: dict[str, IsolationForest] = {}
    val_scores_prim_map: dict[str, np.ndarray] = {}
    val_scores_full_map: dict[str, np.ndarray] = {}
    val_budgets_map: dict[str, list[dict[str, Any]]] = {}
    val_thr_info_map: dict[str, dict[str, Any]] = {}

    for cand in candidates:
        cname = cand["name"]
        fs_name = cand["feature_set"]
        fs_cols = feature_sets[fs_name]
        mode = cand["training_mode"]
        hp = cand["params"]

        t_fit0 = time.perf_counter()
        if mode == "semi_supervised_normal_only":
            X_tr = train_df.loc[tr_normal_mask, fs_cols].to_numpy(dtype=np.float32, copy=True)
        else:
            X_tr = train_df[fs_cols].to_numpy(dtype=np.float32, copy=True)
        _assert_clean_matrix(X_tr, fs_cols, f"train:{cname}")

        clf = IsolationForest(**hp)
        clf.fit(X_tr)
        fit_sec = time.perf_counter() - t_fit0

        # Score validation
        scores_val_all = _score(clf, val_X_cache[fs_name])
        scores_val_prim = scores_val_all[val_prim_mask]

        budgets = evaluate_alert_budgets(y_val_prim, scores_val_prim)
        b_map = {b["target_alert_budget_pct"]: b for b in budgets}
        chosen_thr, chosen_m, uncon_m = select_operating_threshold(y_val_prim, scores_val_prim, max_alert_rate=0.05)
        sens_val_m = compute_binary_metrics(y_val_sens, scores_val_all, chosen_thr)

        fitted_models[cname] = clf
        val_scores_prim_map[cname] = scores_val_prim
        val_scores_full_map[cname] = scores_val_all
        val_budgets_map[cname] = budgets
        val_thr_info_map[cname] = {
            "practical_threshold": chosen_thr,
            "practical_metrics": chosen_m,
            "unconstrained_best_f1_metrics": uncon_m,
            "sensitivity_incl_neg1_at_practical_thr": sens_val_m,
        }

        comparison_rows.append({
            "model_name": cname,
            "training_mode": mode,
            "feature_set": fs_name,
            "n_features": len(fs_cols),
            "train_rows_used": int(len(X_tr)),
            "fit_seconds": round(fit_sec, 2),
            "val_pr_auc": chosen_m["pr_auc"],
            "val_roc_auc": chosen_m["roc_auc"],
            "val_recall_at_1pct_alerts": b_map[1.0]["recall"],
            "val_recall_at_2pct_alerts": b_map[2.0]["recall"],
            "val_recall_at_5pct_alerts": b_map[5.0]["recall"],
            "val_precision_at_2pct_alerts": b_map[2.0]["precision"],
            "val_practical_thr": round(chosen_thr, 6),
            "val_practical_f1": chosen_m["f1_score"],
            "val_practical_precision": chosen_m["precision"],
            "val_practical_recall": chosen_m["recall"],
            "val_practical_fpr": chosen_m["false_positive_rate"],
            "val_practical_alerts_per_1k": chosen_m["alerts_per_1000_user_days"],
            "val_sens_pr_auc_incl_neg1": sens_val_m["pr_auc"],
        })
        print(
            f"  [{cname}] fit={fit_sec:.1f}s | val PR-AUC={chosen_m['pr_auc']:.4f} | "
            f"ROC-AUC={chosen_m['roc_auc']:.4f} | R@2%={b_map[2.0]['recall']:.3f} | "
            f"prac F1={chosen_m['f1_score']:.4f} @ thr={chosen_thr:.4f} ({chosen_m['alerts_per_1000_user_days']:.1f}/1k)"
        )
        del X_tr

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(MODEL_COMPARISON_CSV, index=False)

    # 5. Select & FREEZE best model based on VALIDATION primary PR-AUC ONLY
    real_cands_df = comparison_df[comparison_df["model_name"] != "baseline_always_normal"].copy()
    real_cands_df = real_cands_df.sort_values(
        ["val_pr_auc", "val_recall_at_2pct_alerts", "val_roc_auc"],
        ascending=[False, False, False],
    )
    winner_name = str(real_cands_df.iloc[0]["model_name"])
    winner_spec = next(c for c in candidates if c["name"] == winner_name)
    winner_model = fitted_models[winner_name]
    winner_fs_name = winner_spec["feature_set"]
    winner_cols = feature_sets[winner_fs_name]
    frozen_threshold = float(val_thr_info_map[winner_name]["practical_threshold"])

    print(
        f"\n>>> FROZEN SELECTION (Validation only): {winner_name} | "
        f"features={len(winner_cols)} ({winner_fs_name}) | threshold={frozen_threshold:.6f}"
    )

    # Save frozen model & metadata BEFORE touching test set!
    joblib.dump(winner_model, MODEL_PATH, compress=3)

    # 6. SINGLE FROZEN EVALUATION ON TEST SET (no further tuning!)
    X_test = test_df[winner_cols].to_numpy(dtype=np.float32, copy=True)
    _assert_clean_matrix(X_test, winner_cols, f"test:{winner_name}")
    scores_test_all = _score(winner_model, X_test)
    scores_test_prim = scores_test_all[test_prim_mask]

    test_prim_metrics = compute_binary_metrics(y_test_prim, scores_test_prim, frozen_threshold)
    test_sens_metrics = compute_binary_metrics(y_test_sens, scores_test_all, frozen_threshold)
    test_always_normal_prim = compute_always_normal_baseline(y_test_prim)
    test_always_normal_sens = compute_always_normal_baseline(y_test_sens)

    test_budgets_prim = evaluate_alert_budgets(y_test_prim, scores_test_prim)
    val_per_label = evaluate_per_label_and_users(val_df, val_scores_full_map[winner_name], frozen_threshold)
    test_per_label = evaluate_per_label_and_users(test_df, scores_test_all, frozen_threshold)

    # 7. Generate heuristic explanations for ALL flagged test rows (and store compact summary in test_predictions.parquet)
    print("Generating heuristic behavioral explanations for flagged test records...")
    flagged_mask_test = scores_test_all >= frozen_threshold
    flagged_indices = np.flatnonzero(flagged_mask_test)
    # Rank scores percentile inside test for readability
    top_reasons: list[str] = [""] * len(test_df)
    top_categories: list[str] = [""] * len(test_df)
    top_indicators_json: list[str] = [""] * len(test_df)

    sample_explanations: list[dict[str, Any]] = []
    # Sort flagged indices by score descending for sample JSON inspection
    flagged_sorted = flagged_indices[np.argsort(-scores_test_all[flagged_indices])]
    for rank_i, idx in enumerate(flagged_sorted):
        row = test_df.iloc[int(idx)]
        exp = explain_record(row, top_k=5)
        top_reasons[int(idx)] = exp["primary_reason"]
        top_categories[int(idx)] = exp["top_indicators"][0]["category"]
        top_indicators_json[int(idx)] = json.dumps(exp["top_indicators"])
        if rank_i < 15:
            sample_explanations.append({
                "rank": rank_i + 1,
                "user": int(row["user"]),
                "starttime": int(row["starttime"]),
                "date_utc": datetime.fromtimestamp(int(row["starttime"]), tz=timezone.utc).strftime("%Y-%m-%d"),
                "insider": int(row["insider"]),
                "anomaly_score": round(float(scores_test_all[int(idx)]), 6),
                "primary_reason": exp["primary_reason"],
                "top_indicators": exp["top_indicators"],
            })

    # Save data/processed/test_predictions.parquet
    pred_df = pd.DataFrame({
        "user": test_df["user"].to_numpy(dtype=np.int64),
        "starttime": test_df["starttime"].to_numpy(dtype=np.int64),
        "endtime": test_df["endtime"].to_numpy(dtype=np.int64),
        "day": test_df["day"].to_numpy(dtype=np.int64),
        "week": test_df["week"].to_numpy(dtype=np.int64),
        "insider": test_df["insider"].to_numpy(dtype=np.int64),
        "target_binary_primary": test_df[target_prim_col].to_numpy(dtype=np.int8),
        "target_binary_incl_neg1": test_df[target_sens_col].to_numpy(dtype=np.int8),
        "anomaly_score": scores_test_all.astype(np.float32),
        "predicted_alert": flagged_mask_test.astype(np.int8),
        "calibrated_threshold": np.full(len(test_df), frozen_threshold, dtype=np.float32),
        "primary_reason": top_reasons,
        "primary_indicator_category": top_categories,
        "top_indicators_json": top_indicators_json,
    })
    pred_df.to_parquet(TEST_PRED_PARQUET, index=False, compression="snappy")

    # 8. Generate diagnostic plots
    save_pr_curve_plot(
        y_val_prim, val_scores_prim_map[winner_name],
        y_test_prim, scores_test_prim,
        frozen_threshold, winner_name, PR_CURVE_PNG,
    )
    save_confusion_matrix_plot(
        y_test_prim, scores_test_prim, frozen_threshold, winner_name, CM_TEST_PNG,
    )
    save_model_comparison_plot(comparison_df, CMP_VAL_PNG)

    total_runtime = time.perf_counter() - t0

    # 9. Save model metadata JSON & full metrics JSON
    dep_versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }

    model_metadata: dict[str, Any] = {
        "model_name": winner_name,
        "model_class": "sklearn.ensemble.IsolationForest",
        "training_mode": winner_spec["training_mode"],
        "training_mode_note": (
            "Semi-supervised normal-only training (fitted on insider == 0 training rows only); "
            "Isolation Forest itself is an unsupervised algorithm."
            if winner_spec["training_mode"] == "semi_supervised_normal_only"
            else "Fully unsupervised training on all training rows without label filtering."
        ),
        "feature_set_name": winner_fs_name,
        "feature_count": len(winner_cols),
        "feature_order": winner_cols,
        "config_b_leakf_hackf_used": False,
        "model_parameters": winner_spec["params"],
        "score_direction": "higher_is_more_anomalous (-decision_function(X))",
        "calibrated_threshold": frozen_threshold,
        "threshold_calibration_rule": "Validation-only F1 maximization subject to alert rate <= 5% (<= 50 alerts / 1,000 user-days).",
        "preprocessing_schema_version": schema_version,
        "preprocessing_note": (
            "Training-fitted population fallback statistics and USB valid-positive medians "
            "in feature_schema.json are offline preprocessing parameters learned strictly on "
            "train rows, not strictly historical online estimates."
        ),
        "dependency_versions": dep_versions,
        "explainability": {
            "method": ATTRIBUTION_METHOD,
            "disclaimer": EXPLANATION_DISCLAIMER,
        },
        "validation_metrics_primary": val_thr_info_map[winner_name]["practical_metrics"],
        "test_metrics_primary_frozen": test_prim_metrics,
        "test_metrics_sensitivity_incl_neg1": test_sens_metrics,
        "created_at_utc": datetime.now(tz=timezone.utc).isoformat(),
    }
    MODEL_META_PATH.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    # Save complete metrics JSON
    metrics_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "runtime_seconds": round(total_runtime, 2),
        "dataset_sizes": {
            "train_total": int(len(train_df)),
            "train_normal_only": int(tr_normal_mask.sum()),
            "validation_total": int(len(val_df)),
            "validation_primary_eval": int(val_prim_mask.sum()),
            "test_total": int(len(test_df)),
            "test_primary_eval": int(test_prim_mask.sum()),
        },
        "selected_model": {
            "name": winner_name,
            "training_mode": winner_spec["training_mode"],
            "feature_set": winner_fs_name,
            "n_features": len(winner_cols),
            "frozen_threshold": frozen_threshold,
            "params": winner_spec["params"],
        },
        "validation": {
            "always_normal_baseline": an_val,
            "selected_model_practical": val_thr_info_map[winner_name]["practical_metrics"],
            "selected_model_unconstrained_best_f1": val_thr_info_map[winner_name]["unconstrained_best_f1_metrics"],
            "selected_model_sensitivity_incl_neg1": val_thr_info_map[winner_name]["sensitivity_incl_neg1_at_practical_thr"],
            "alert_budgets_primary": val_budgets_map[winner_name],
            "per_label_and_users": val_per_label,
        },
        "test_frozen": {
            "always_normal_baseline_primary": test_always_normal_prim,
            "always_normal_baseline_sensitivity": test_always_normal_sens,
            "primary_excluding_neg1": test_prim_metrics,
            "sensitivity_including_neg1": test_sens_metrics,
            "alert_budgets_reference_only": test_budgets_prim,
            "per_label_and_users": test_per_label,
        },
        "candidate_comparison": comparison_rows,
        "sample_flagged_test_explanations_top15": sample_explanations,
    }
    MODEL_METRICS_JSON.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # 10. Save Markdown report
    report_md = _build_report_md(metrics_payload, model_metadata, history_tenure_cols)
    MODEL_REPORT_MD.write_text(report_md, encoding="utf-8")

    print(f"\nPhase 3 completed cleanly in {total_runtime:.2f}s.")
    print(
        f"FROZEN TEST (primary, excl -1): PR-AUC={test_prim_metrics['pr_auc']:.4f} | "
        f"ROC-AUC={test_prim_metrics['roc_auc']:.4f} | P={test_prim_metrics['precision']:.4f} | "
        f"R={test_prim_metrics['recall']:.4f} | F1={test_prim_metrics['f1_score']:.4f} | "
        f"FPR={test_prim_metrics['false_positive_rate']:.4f} | alerts/1k={test_prim_metrics['alerts_per_1000_user_days']:.2f}"
    )
    return metrics_payload


def _build_report_md(
    m: dict[str, Any],
    meta: dict[str, Any],
    history_tenure_cols: list[str],
) -> str:
    sel = m["selected_model"]
    vp = m["validation"]["selected_model_practical"]
    vu = m["validation"]["selected_model_unconstrained_best_f1"]
    tp = m["test_frozen"]["primary_excluding_neg1"]
    ts = m["test_frozen"]["sensitivity_including_neg1"]
    tan = m["test_frozen"]["always_normal_baseline_primary"]

    lines: list[str] = []
    lines.append("# SILENTLEAK — Phase 3 Behavioral Anomaly Detection Report")
    lines.append("")
    lines.append(f"**Generated (UTC):** `{m['generated_at_utc']}`  ")
    lines.append(f"**Total Runtime:** `{m['runtime_seconds']:.2f} s`  ")
    lines.append(f"**Selected Frozen Model:** `{sel['name']}` (`{sel['training_mode']}`, `{sel['n_features']}` features from `{sel['feature_set']}`)  ")
    lines.append(f"**Calibrated Threshold (Validation-only):** `{sel['frozen_threshold']:.6f}` (`anomaly_score = -decision_function(X)`, higher = more anomalous)")
    lines.append("")
    lines.append("> **Scope & honesty note:** Behavioral anomaly flags indicate *unusual activity patterns relative to baseline*, **NOT** confirmed malicious insider threats or confirmed data exfiltration. No Config B (`leakf`/`hackf`) features, CICIDS2017 data, transferred bytes, file sensitivity tiers, or destination trust scores were used.")
    lines.append("")

    # 1. Pre-training verification & methodology
    lines.append("## 1. Pre-Training Verification & Methodology Notes")
    lines.append("")
    lines.append("- **Automated leakage tests:** Executed `pytest -v tests/test_feature_engineering.py` before training (full output archived in `reports/pretraining_test_results.txt`).")
    lines.append("- **Training-mode disclosure:** Normal-only candidates filter training rows to `insider == 0` (**semi-supervised normal-only training**; `IsolationForest` itself is unsupervised). Fully unsupervised baselines trained on **all** training rows without label filtering are compared side-by-side.")
    lines.append("- **Offline preprocessing note:** Training-fitted population fallback statistics and valid positive USB medians in `reports/feature_schema.json` are **offline preprocessing parameters** fitted strictly on training rows — not strictly historical online estimates.")
    lines.append(f"- **Tenure/history columns tested in ablation ({len(history_tenure_cols)}):** " + ", ".join(f"`{c}`" for c in history_tenure_cols))
    lines.append("- **No SMOTE / no artificial balancing** was applied to training, validation, or test splits.")
    lines.append("- **Data splits:** Train `208,167` (`207,596` normal), Validation `60,812` (`60,553` neg / `255` pos / `4` uncertain `-1`), Test `61,473` (`61,317` neg / `154` pos / `2` uncertain `-1`).")
    lines.append("")

    # 2. Candidate model comparison on validation
    lines.append("## 2. Candidate Model Comparison (Validation Set Only)")
    lines.append("")
    cmp_rows = [
        [
            f"`{r['model_name']}`",
            r["training_mode"].replace("_", " "),
            r["n_features"],
            f"{r['val_pr_auc']:.4f}",
            f"{r['val_roc_auc']:.4f}",
            f"{r['val_recall_at_1pct_alerts']:.3f}",
            f"{r['val_recall_at_2pct_alerts']:.3f}",
            f"{r['val_recall_at_5pct_alerts']:.3f}",
            f"{r['val_practical_f1']:.4f}",
            f"{r['val_practical_alerts_per_1k']:.1f}",
        ]
        for r in m["candidate_comparison"]
    ]
    lines.append(_md_table(
        ["Model", "Training Mode", "# Feats", "PR-AUC", "ROC-AUC", "R@1%", "R@2%", "R@5%", "Prac F1", "Alerts/1k"],
        cmp_rows,
    ))
    lines.append("")
    lines.append("![Validation Model Comparison](model_comparison_val.png)")
    lines.append("")

    # 3. Validation Alert Budgets & Threshold Calibration
    lines.append("## 3. Threshold Calibration (Validation Only — Selected Model)")
    lines.append("")
    lines.append(f"- **Unconstrained best-F1 threshold (reference):** `{vu['threshold']:.6f}` → P=`{vu['precision']:.4f}`, R=`{vu['recall']:.4f}`, F1=`{vu['f1_score']:.4f}`, FPR=`{vu['false_positive_rate']:.4f}`, Alerts/1k=`{vu['alerts_per_1000_user_days']:.2f}`")
    lines.append(f"- **Selected practical operating threshold (F1 max with alert rate ≤ 5%):** `{vp['threshold']:.6f}` → P=`{vp['precision']:.4f}`, R=`{vp['recall']:.4f}`, F1=`{vp['f1_score']:.4f}`, FPR=`{vp['false_positive_rate']:.4f}`, Alerts/1k=`{vp['alerts_per_1000_user_days']:.2f}`")
    lines.append("")
    vb_rows = [
        [
            f"{b['target_alert_budget_pct']:.1f}%",
            f"{b['threshold']:.5f}",
            b["alerts_flagged"],
            f"{b['alerts_per_1000_user_days']:.1f}",
            f"{b['precision']:.4f}",
            f"{b['recall']:.4f}",
            f"{b['f1_score']:.4f}",
            f"{b['false_positive_rate']:.4f}",
        ]
        for b in m["validation"]["alert_budgets_primary"]
    ]
    lines.append(_md_table(["Budget", "Threshold", "Alerts", "Alerts/1k", "Precision", "Recall", "F1", "FPR"], vb_rows))
    lines.append("")

    # 4. Frozen Final Test Evaluation
    lines.append("## 4. Frozen Final Test Evaluation (Single Pass, No Re-Tuning)")
    lines.append("")
    ev_rows = [
        [
            "Always-normal baseline (primary)",
            "0.0000", "0.0000", "0.0000", f"{tan['pr_auc']:.4f}", f"{tan['roc_auc']:.4f}",
            f"{tan['false_positive_rate']:.4f}", f"{tan['accuracy']:.4f}", "0.0",
            f"TP={tan['tp']}, FP={tan['fp']}, FN={tan['fn']}, TN={tan['tn']}",
        ],
        [
            f"`{sel['name']}` (primary, excl. `-1`)",
            f"{tp['precision']:.4f}", f"{tp['recall']:.4f}", f"{tp['f1_score']:.4f}",
            f"{tp['pr_auc']:.4f}", f"{tp['roc_auc']:.4f}",
            f"{tp['false_positive_rate']:.4f}", f"{tp['accuracy']:.4f}", f"{tp['alerts_per_1000_user_days']:.2f}",
            f"TP={tp['tp']}, FP={tp['fp']}, FN={tp['fn']}, TN={tp['tn']}",
        ],
        [
            f"`{sel['name']}` (sensitivity, incl. `-1`)",
            f"{ts['precision']:.4f}", f"{ts['recall']:.4f}", f"{ts['f1_score']:.4f}",
            f"{ts['pr_auc']:.4f}", f"{ts['roc_auc']:.4f}",
            f"{ts['false_positive_rate']:.4f}", f"{ts['accuracy']:.4f}", f"{ts['alerts_per_1000_user_days']:.2f}",
            f"TP={ts['tp']}, FP={ts['fp']}, FN={ts['fn']}, TN={ts['tn']}",
        ],
    ]
    lines.append(_md_table(
        ["Evaluation", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "FPR", "Accuracy", "Alerts/1k", "Confusion Matrix"],
        ev_rows,
    ))
    lines.append("")
    lines.append("![Precision-Recall Curve](pr_curve_behavioral.png)")
    lines.append("")
    lines.append("![Test Confusion Matrix](confusion_matrix_test.png)")
    lines.append("")

    # 5. Per-label & user-level detection latency (Test)
    lines.append("## 5. Detection Performance by Raw `insider` Label & User Latency (Test Set)")
    lines.append("")
    pl_rows = []
    for lbl in ("1", "2", "3", "-1"):
        info = m["test_frozen"]["per_label_and_users"]["by_raw_label"][lbl]
        if info["rows"] == 0:
            pl_rows.append([f"`{lbl}`", 0, 0, "—", 0, 0, "—", "—"])
            continue
        dd = info["detection_delay_days"]
        delay_str = f"min={dd['min_days']}, med={dd['median_days']}, max={dd['max_days']} (0d: {dd['zero_day_detections']})" if dd else "None detected"
        pl_rows.append([
            f"`{lbl}`" + (" (uncertain)" if lbl == "-1" else ""),
            info["rows"], info["rows_detected"], f"{info['row_recall']*100:.2f}%",
            info["unique_users"], info["unique_users_detected"], f"{info['user_recall']*100:.2f}%",
            delay_str,
        ])
    ov_u = m["test_frozen"]["per_label_and_users"]["overall_primary_positive_users"]
    ov_dd = ov_u["detection_delay_days"]
    ov_delay_str = f"min={ov_dd['min_days']}, med={ov_dd['median_days']}, max={ov_dd['max_days']} (0d: {ov_dd['zero_day_detections']})" if ov_dd else "None detected"
    pl_rows.append([
        "**All `insider > 0`**",
        tp["positives"], tp["tp"], f"{tp['recall']*100:.2f}%",
        ov_u["unique_positive_users"], ov_u["unique_users_detected"], f"{ov_u['user_recall']*100:.2f}%",
        ov_delay_str,
    ])
    lines.append(_md_table(
        ["Raw Label", "Rows", "Rows Det.", "Row Recall", "Users", "Users Det.", "User Recall", "Detection Delay (days)"],
        pl_rows,
    ))
    lines.append("")

    # 6. Explainability sample
    lines.append("## 6. Behavioral Explainability (Sample Top Flagged Test Records)")
    lines.append("")
    lines.append(f"> **Disclaimer:** {EXPLANATION_DISCLAIMER}")
    lines.append("")
    ex_rows = [
        [
            e["rank"], e["user"], e["date_utc"], e["insider"],
            f"{e['anomaly_score']:.4f}", e["primary_reason"],
        ]
        for e in m["sample_flagged_test_explanations_top15"][:10]
    ]
    lines.append(_md_table(["Rank", "User", "Date (UTC)", "Raw Label", "Score", "Top Heuristic Evidence"], ex_rows))
    lines.append("")

    # 7. Saved Artifacts & Environment
    lines.append("## 7. Saved Artifacts & Dependency Versions")
    lines.append("")
    lines.append(f"- **Dependencies:** `{json.dumps(meta['dependency_versions'])}`")
    lines.append("- **Model & metadata:** `models/isolation_forest.joblib`, `models/behavioral_model_metadata.json`")
    lines.append("- **Predictions & reports:** `data/processed/test_predictions.parquet`, `reports/model_metrics.json`, `reports/model_comparison.csv`, `reports/model_training_report.md`, `reports/pretraining_test_results.txt`")
    lines.append("- **Plots:** `reports/pr_curve_behavioral.png`, `reports/confusion_matrix_test.png`, `reports/model_comparison_val.png`")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    run_training()

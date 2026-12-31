"""
SILENTLEAK - Phase 3B: Hybrid Fusion, Threshold Calibration & Benchmark Report

Combines:
- Best validated supervised model (models/supervised_behavioral.joblib)
- Frozen Phase 3 Isolation Forest (models/isolation_forest.joblib)

Fits score normalizers (robust percentile/quantile scaling [p1, p99] -> [0, 1])
STRICTLY on training rows only. Selects fusion weight strictly on VALIDATION
PR-AUC (does NOT force hybrid if standalone supervised performs better).

Calibrates recall-aware operating threshold on validation data only.
Evaluates ONCE on the original test.parquet, explicitly labeled as a
REUSED BENCHMARK (already inspected in Phase 3, NOT a fresh independent test).

Does NOT overwrite any Phase 3 models, metrics, or reports.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluate_behavioral import (
    compute_always_normal_baseline,
    compute_binary_metrics,
    evaluate_alert_budgets,
    evaluate_per_label_and_users,
)
from ml.train_supervised import select_recall_aware_threshold

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRAIN_PARQUET = DATA_DIR / "train.parquet"
VAL_PARQUET = DATA_DIR / "validation.parquet"
TEST_PARQUET = DATA_DIR / "test.parquet"
SCHEMA_JSON = REPORTS_DIR / "feature_schema.json"

# Phase 3 (preserved read-only!)
IF_MODEL_PATH = MODELS_DIR / "isolation_forest.joblib"
IF_META_PATH = MODELS_DIR / "behavioral_model_metadata.json"
PHASE3_METRICS_JSON = REPORTS_DIR / "model_metrics.json"

# Phase 3B supervised inputs
SUP_MODEL_PATH = MODELS_DIR / "supervised_behavioral.joblib"
SUP_META_PATH = MODELS_DIR / "supervised_metadata.json"

# Phase 3B outputs (separate filenames; never overwrite Phase 3!)
HYBRID_META_PATH = MODELS_DIR / "hybrid_metadata.json"
P3B_CMP_CSV = REPORTS_DIR / "phase3b_model_comparison.csv"
P3B_METRICS_JSON = REPORTS_DIR / "phase3b_metrics.json"
P3B_REPORT_MD = REPORTS_DIR / "phase3b_training_report.md"
P3B_CM_PNG = REPORTS_DIR / "phase3b_confusion_matrix.png"
P3B_PR_PNG = REPORTS_DIR / "phase3b_pr_curve.png"


def _fit_minmax_q_scaler(scores_train: np.ndarray, q_low: float = 0.01, q_high: float = 0.99) -> dict[str, float]:
    lo = float(np.quantile(scores_train, q_low))
    hi = float(np.quantile(scores_train, q_high))
    if hi <= lo + 1e-12:
        hi = lo + 1.0
    return {"q_low": q_low, "q_high": q_high, "low": lo, "high": hi}


def _apply_minmax_q_scaler(scores: np.ndarray, params: dict[str, float]) -> np.ndarray:
    scaled = (scores - params["low"]) / (params["high"] - params["low"])
    return np.clip(scaled, 0.0, 1.0).astype(np.float64)


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def _save_pr_plot(
    y_val: np.ndarray,
    s_val: np.ndarray,
    y_test: np.ndarray,
    s_test: np.ndarray,
    s_if_test: np.ndarray,
    thr: float,
    chosen_label: str,
    out_path: Path,
) -> None:
    pv, rv, _ = precision_recall_curve(y_val, s_val)
    pt, rt, _ = precision_recall_curve(y_test, s_test)
    pif, rif, _ = precision_recall_curve(y_test, s_if_test)
    ap_val = average_precision_score(y_val, s_val)
    ap_test = average_precision_score(y_test, s_test)
    ap_if = average_precision_score(y_test, s_if_test)

    vm = compute_binary_metrics(y_val, s_val, thr)
    tm = compute_binary_metrics(y_test, s_test, thr)
    prev = float(np.mean(y_test))

    fig, ax = plt.subplots(figsize=(9.0, 5.6), dpi=140)
    ax.plot(rv, pv, label=f"Phase 3B Val (PR-AUC = {ap_val:.4f})", linewidth=2.0, color="#2563eb")
    ax.plot(rt, pt, label=f"Phase 3B Test — reused benchmark (PR-AUC = {ap_test:.4f})", linewidth=2.2, color="#0d9488")
    ax.plot(rif, pif, label=f"Phase 3 IF Test — preserved (PR-AUC = {ap_if:.4f})", linewidth=1.6, linestyle="--", color="#f59e0b")
    ax.axhline(prev, linestyle=":", color="#64748b", linewidth=1.2, label=f"Test prevalence ({prev*100:.3f}%)")
    ax.scatter([vm["recall"]], [vm["precision"]], s=90, color="#1d4ed8", zorder=5,
               label=f"Val @ thr={thr:.4f} (P={vm['precision']:.3f}, R={vm['recall']:.3f})")
    ax.scatter([tm["recall"]], [tm["precision"]], s=95, marker="D", color="#dc2626", zorder=5,
               label=f"Test @ frozen thr (P={tm['precision']:.3f}, R={tm['recall']:.3f})")

    ax.set_title(f"Phase 3B Precision-Recall Curve — {chosen_label}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_cm_plot(
    y_test: np.ndarray,
    s_test: np.ndarray,
    thr: float,
    chosen_label: str,
    out_path: Path,
) -> None:
    y_pred = (s_test >= thr).astype(np.int8)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), dpi=140)
    labels = ["Normal (0)", "Positive (>0)"]
    for ax, mat, title, fmt in [
        (axes[0], cm, "Counts (Reused Test Benchmark)", "d"),
        (axes[1], cm_norm * 100.0, "Row-Normalized % (Reused Test)", ".2f"),
    ]:
        im = ax.imshow(mat, cmap="Teal" if "Teal" in plt.colormaps() else "Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(title, fontsize=11, fontweight="bold")
        thresh_val = float(mat.max()) * 0.55
        for i in range(2):
            for j in range(2):
                val = mat[i, j]
                txt = f"{val:,}" if fmt == "d" else f"{val:.2f}%"
                color = "white" if val > thresh_val else "#0f172a"
                ax.text(j, i, txt, ha="center", va="center", fontsize=11, fontweight="bold", color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Phase 3B Confusion Matrix — {chosen_label} (thr = {thr:.4f})", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_hybrid_and_report() -> dict[str, Any]:
    t0 = time.perf_counter()

    # Load preserved Phase 3 artifacts (read-only!)
    if_model = joblib.load(IF_MODEL_PATH)
    if_meta = json.loads(IF_META_PATH.read_text(encoding="utf-8"))
    phase3_metrics = json.loads(PHASE3_METRICS_JSON.read_text(encoding="utf-8"))
    if_cols: list[str] = list(if_meta["feature_order"])

    # Load Phase 3B supervised winner
    sup_model = joblib.load(SUP_MODEL_PATH)
    sup_meta = json.loads(SUP_META_PATH.read_text(encoding="utf-8"))
    sup_cols: list[str] = list(sup_meta["feature_order"])
    sup_name: str = sup_meta["selected_supervised_model"]["model_name"]

    schema = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))
    target_prim_col = schema["target_columns"]["primary_binary_target"]
    target_sens_col = schema["target_columns"]["sensitivity_binary_target"]

    # Load splits
    train_df = pd.read_parquet(TRAIN_PARQUET)
    val_df = pd.read_parquet(VAL_PARQUET)
    test_df = pd.read_parquet(TEST_PARQUET)

    tr_prim_mask = train_df[target_prim_col].to_numpy(dtype=np.int8) >= 0
    val_prim_mask = val_df[target_prim_col].to_numpy(dtype=np.int8) >= 0
    test_prim_mask = test_df[target_prim_col].to_numpy(dtype=np.int8) >= 0

    y_val_prim = val_df.loc[val_prim_mask, target_prim_col].to_numpy(dtype=np.int8)
    y_val_sens = val_df[target_sens_col].to_numpy(dtype=np.int8)
    y_test_prim = test_df.loc[test_prim_mask, target_prim_col].to_numpy(dtype=np.int8)
    y_test_sens = test_df[target_sens_col].to_numpy(dtype=np.int8)

    # Raw continuous scores (higher = more suspicious/anomalous)
    print("Scoring train, validation, and reused test benchmark with frozen IF + supervised winner...")
    s_if_tr = -if_model.decision_function(train_df.loc[tr_prim_mask, if_cols].to_numpy(dtype=np.float32))
    s_if_va = -if_model.decision_function(val_df[if_cols].to_numpy(dtype=np.float32))
    s_if_te = -if_model.decision_function(test_df[if_cols].to_numpy(dtype=np.float32))

    s_sup_tr = sup_model.predict_proba(train_df.loc[tr_prim_mask, sup_cols].to_numpy(dtype=np.float32))[:, 1]
    s_sup_va = sup_model.predict_proba(val_df[sup_cols].to_numpy(dtype=np.float32))[:, 1]
    s_sup_te = sup_model.predict_proba(test_df[sup_cols].to_numpy(dtype=np.float32))[:, 1]

    # Fit score normalizers STRICTLY on TRAINING rows only
    if_scaler = _fit_minmax_q_scaler(s_if_tr, q_low=0.01, q_high=0.99)
    sup_scaler = _fit_minmax_q_scaler(s_sup_tr, q_low=0.01, q_high=0.99)

    n_if_va = _apply_minmax_q_scaler(s_if_va, if_scaler)
    n_sup_va = _apply_minmax_q_scaler(s_sup_va, sup_scaler)
    n_if_te = _apply_minmax_q_scaler(s_if_te, if_scaler)
    n_sup_te = _apply_minmax_q_scaler(s_sup_te, sup_scaler)

    # Candidate fusion weights selected strictly on VALIDATION only
    # score = (1 - w_if) * n_sup + w_if * n_if  (composite ranking score, NOT calibrated probability)
    weights = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
    fusion_rows: list[dict[str, Any]] = []
    for w_if in weights:
        sv = (1.0 - w_if) * n_sup_va + w_if * n_if_va
        sv_p = sv[val_prim_mask]
        budgets = evaluate_alert_budgets(y_val_prim, sv_p)
        bmap = {b["target_alert_budget_pct"]: b for b in budgets}
        thr, mop, trule = select_recall_aware_threshold(y_val_prim, sv_p)
        fusion_rows.append({
            "w_if": w_if,
            "w_sup": round(1.0 - w_if, 2),
            "label": "standalone_supervised_norm" if w_if == 0.0 else f"hybrid_w_if_{w_if:.2f}",
            "val_pr_auc": mop["pr_auc"],
            "val_roc_auc": mop["roc_auc"],
            "val_r_at_1pct": bmap[1.0]["recall"],
            "val_r_at_2pct": bmap[2.0]["recall"],
            "val_r_at_5pct": bmap[5.0]["recall"],
            "val_op_thr": round(thr, 6),
            "val_op_rule": trule,
            "val_op_precision": mop["precision"],
            "val_op_recall": mop["recall"],
            "val_op_f1": mop["f1_score"],
            "val_op_fpr": mop["false_positive_rate"],
            "val_op_alerts_per_1k": mop["alerts_per_1000_user_days"],
        })
        print(
            f"  [w_if={w_if:.2f}] val PR-AUC={mop['pr_auc']:.4f} | ROC-AUC={mop['roc_auc']:.4f} | "
            f"R@1/2/5%={bmap[1.0]['recall']:.3f}/{bmap[2.0]['recall']:.3f}/{bmap[5.0]['recall']:.3f} | "
            f"op F1={mop['f1_score']:.4f} @ thr={thr:.4f}"
        )

    # Compare raw standalone supervised probability vs best hybrid fusion strictly on VALIDATION PR-AUC
    sup_raw_budgets = evaluate_alert_budgets(y_val_prim, s_sup_va[val_prim_mask])
    sup_raw_bmap = {b["target_alert_budget_pct"]: b for b in sup_raw_budgets}
    sup_raw_thr, sup_raw_mop, sup_raw_rule = select_recall_aware_threshold(y_val_prim, s_sup_va[val_prim_mask])

    fusion_sorted = sorted(
        fusion_rows,
        key=lambda r: (r["val_pr_auc"], r["val_r_at_2pct"], r["val_r_at_5pct"]),
        reverse=True,
    )
    best_fusion = fusion_sorted[0]

    # Do NOT force hybrid if raw standalone supervised beats or matches hybrid on Validation PR-AUC!
    use_hybrid = (best_fusion["w_if"] > 0.0) and (best_fusion["val_pr_auc"] > sup_raw_mop["pr_auc"] + 1e-5)

    if use_hybrid:
        chosen_kind = "hybrid_fusion"
        chosen_label = f"{sup_name} + IF (w_if={best_fusion['w_if']:.2f})"
        w_if_final = float(best_fusion["w_if"])
        final_val_scores_all = (1.0 - w_if_final) * n_sup_va + w_if_final * n_if_va
        final_test_scores_all = (1.0 - w_if_final) * n_sup_te + w_if_final * n_if_te
        frozen_thr = float(best_fusion["val_op_thr"])
        thr_rule = best_fusion["val_op_rule"]
        val_op_metrics = compute_binary_metrics(y_val_prim, final_val_scores_all[val_prim_mask], frozen_thr)
        val_budgets_final = evaluate_alert_budgets(y_val_prim, final_val_scores_all[val_prim_mask])
        score_desc = f"Uncalibrated composite score: (1 - {w_if_final:.2f}) * norm(supervised) + {w_if_final:.2f} * norm(IF); NOT a calibrated probability."
    else:
        chosen_kind = "standalone_supervised"
        chosen_label = f"{sup_name} (standalone)"
        w_if_final = 0.0
        final_val_scores_all = s_sup_va
        final_test_scores_all = s_sup_te
        frozen_thr = float(sup_raw_thr)
        thr_rule = sup_raw_rule
        val_op_metrics = sup_raw_mop
        val_budgets_final = sup_raw_budgets
        score_desc = "Supervised model raw output score (predict_proba[:, 1]); higher = more suspicious; NOT guaranteed calibrated under domain shift."

    print(f"\n>>> FINAL PHASE 3B SELECTION (Validation only): {chosen_label} | thr={frozen_thr:.6f} | use_hybrid={use_hybrid}")

    # Reused benchmark evaluation on original test.parquet (explicitly labeled as reused!)
    test_prim_metrics = compute_binary_metrics(y_test_prim, final_test_scores_all[test_prim_mask], frozen_thr)
    test_sens_metrics = compute_binary_metrics(y_test_sens, final_test_scores_all, frozen_thr)
    test_budgets_ref = evaluate_alert_budgets(y_test_prim, final_test_scores_all[test_prim_mask])
    test_per_label = evaluate_per_label_and_users(test_df, final_test_scores_all, frozen_thr)
    val_per_label = evaluate_per_label_and_users(val_df, final_val_scores_all, frozen_thr)

    # Also record standalone supervised & best positive-weight hybrid on test purely for transparent comparison table
    best_pos_hyb = max([r for r in fusion_rows if r["w_if"] > 0.0], key=lambda r: r["val_pr_auc"])
    hyb_pos_test_all = (1.0 - best_pos_hyb["w_if"]) * n_sup_te + best_pos_hyb["w_if"] * n_if_te
    hyb_pos_test_m = compute_binary_metrics(y_test_prim, hyb_pos_test_all[test_prim_mask], float(best_pos_hyb["val_op_thr"]))
    sup_raw_test_m = compute_binary_metrics(y_test_prim, s_sup_te[test_prim_mask], float(sup_raw_thr))

    # Build Phase 3B model comparison CSV (all supervised candidates + hybrid fusion + preserved Phase 3 IF)
    cmp_rows = list(sup_meta["all_candidate_results_validation"])
    p3_val = phase3_metrics["validation"]["selected_model_practical"]
    p3_bmap = {b["target_alert_budget_pct"]: b for b in phase3_metrics["validation"]["alert_budgets_primary"]}
    cmp_rows.append({
        "model_name": f"phase3_preserved__{phase3_metrics['selected_model']['name']}",
        "family": "isolation_forest",
        "sampling": "normal_only",
        "feature_set": phase3_metrics["selected_model"]["feature_set"],
        "n_features": phase3_metrics["selected_model"]["n_features"],
        "train_rows_used": phase3_metrics["dataset_sizes"]["train_normal_only"],
        "train_pos_used": 0,
        "fit_seconds": 0.0,
        "val_pr_auc": p3_val["pr_auc"],
        "val_roc_auc": p3_val["roc_auc"],
        "val_r_at_1pct": p3_bmap[1.0]["recall"],
        "val_r_at_2pct": p3_bmap[2.0]["recall"],
        "val_r_at_5pct": p3_bmap[5.0]["recall"],
        "val_p_at_2pct": p3_bmap[2.0]["precision"],
        "val_p_at_5pct": p3_bmap[5.0]["precision"],
        "val_op_thr": p3_val["threshold"],
        "val_op_rule": "phase3_f1_max_le_5pct",
        "val_op_precision": p3_val["precision"],
        "val_op_recall": p3_val["recall"],
        "val_op_f1": p3_val["f1_score"],
        "val_op_fpr": p3_val["false_positive_rate"],
        "val_op_alerts_per_1k": p3_val["alerts_per_1000_user_days"],
        "val_op_pos_users_detected": None,
        "val_op_pos_users_total": None,
    })
    cmp_rows.append({
        "model_name": f"hybrid_best__{sup_name}_w_if_{best_pos_hyb['w_if']:.2f}",
        "family": "hybrid_sup_plus_if",
        "sampling": sup_meta["selected_supervised_model"]["sampling"],
        "feature_set": f"{sup_meta['feature_set_name']}+if_{len(if_cols)}",
        "n_features": len(sup_cols),
        "train_rows_used": sup_meta["selected_supervised_model"]["train_rows_used"],
        "train_pos_used": sup_meta["selected_supervised_model"]["train_pos_used"],
        "fit_seconds": 0.0,
        "val_pr_auc": best_pos_hyb["val_pr_auc"],
        "val_roc_auc": best_pos_hyb["val_roc_auc"],
        "val_r_at_1pct": best_pos_hyb["val_r_at_1pct"],
        "val_r_at_2pct": best_pos_hyb["val_r_at_2pct"],
        "val_r_at_5pct": best_pos_hyb["val_r_at_5pct"],
        "val_p_at_2pct": None,
        "val_p_at_5pct": None,
        "val_op_thr": best_pos_hyb["val_op_thr"],
        "val_op_rule": best_pos_hyb["val_op_rule"],
        "val_op_precision": best_pos_hyb["val_op_precision"],
        "val_op_recall": best_pos_hyb["val_op_recall"],
        "val_op_f1": best_pos_hyb["val_op_f1"],
        "val_op_fpr": best_pos_hyb["val_op_fpr"],
        "val_op_alerts_per_1k": best_pos_hyb["val_op_alerts_per_1k"],
        "val_op_pos_users_detected": None,
        "val_op_pos_users_total": None,
    })
    pd.DataFrame(cmp_rows).to_csv(P3B_CMP_CSV, index=False)

    # Save plots
    _save_pr_plot(
        y_val_prim, final_val_scores_all[val_prim_mask],
        y_test_prim, final_test_scores_all[test_prim_mask],
        s_if_te[test_prim_mask], frozen_thr, chosen_label, P3B_PR_PNG,
    )
    _save_cm_plot(y_test_prim, final_test_scores_all[test_prim_mask], frozen_thr, chosen_label, P3B_CM_PNG)

    # Save hybrid_metadata.json
    hybrid_metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "selected_deployment_kind": chosen_kind,
        "selected_label": chosen_label,
        "hybrid_selected_over_standalone": use_hybrid,
        "fusion_weight_if": w_if_final,
        "fusion_weight_supervised": round(1.0 - w_if_final, 4),
        "score_description": score_desc,
        "score_direction": "higher_is_more_suspicious",
        "operating_threshold": frozen_thr,
        "threshold_calibration_rule": thr_rule,
        "supervised_artifact": {
            "model_path": "models/supervised_behavioral.joblib",
            "model_name": sup_name,
            "feature_set_name": sup_meta["feature_set_name"],
            "feature_count": len(sup_cols),
            "feature_order": sup_cols,
        },
        "isolation_forest_artifact": {
            "model_path": "models/isolation_forest.joblib",
            "model_name": if_meta["model_name"],
            "feature_count": len(if_cols),
            "feature_order": if_cols,
        },
        "train_only_score_normalizers": {
            "fitted_on": "train.parquet (insider >= 0, no val/test data)",
            "if_quantile_minmax": if_scaler,
            "supervised_quantile_minmax": sup_scaler,
        },
        "reused_test_benchmark_warning": (
            "The original CERT test.parquet was already inspected in Phase 3. "
            "All Phase 3B metrics on test.parquet represent a REUSED BENCHMARK, "
            "NOT a fresh independent final test."
        ),
        "validation_metrics_primary": val_op_metrics,
        "test_reused_benchmark_primary": test_prim_metrics,
        "test_reused_benchmark_sensitivity_incl_neg1": test_sens_metrics,
        "dependency_versions": sup_meta["dependency_versions"],
    }
    HYBRID_META_PATH.write_text(json.dumps(hybrid_metadata, indent=2), encoding="utf-8")

    # Save phase3b_metrics.json
    p3b_metrics: dict[str, Any] = {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0 + sup_meta["runtime_seconds"], 2),
        "phase3_preserved_test_primary": phase3_metrics["test_frozen"]["primary_excluding_neg1"],
        "selected_phase3b": {
            "kind": chosen_kind,
            "label": chosen_label,
            "hybrid_selected": use_hybrid,
            "w_if": w_if_final,
            "threshold": frozen_thr,
            "rule": thr_rule,
        },
        "fusion_sweep_validation": fusion_rows,
        "supervised_standalone_validation": sup_raw_mop,
        "supervised_standalone_reused_test": sup_raw_test_m,
        "best_positive_weight_hybrid_validation": best_pos_hyb,
        "best_positive_weight_hybrid_reused_test": hyb_pos_test_m,
        "selected_validation_primary": val_op_metrics,
        "selected_validation_budgets": val_budgets_final,
        "selected_validation_per_label_users": val_per_label,
        "selected_reused_test_primary": test_prim_metrics,
        "selected_reused_test_sensitivity_incl_neg1": test_sens_metrics,
        "selected_reused_test_budgets_reference": test_budgets_ref,
        "selected_reused_test_per_label_users": test_per_label,
        "always_normal_baseline_reused_test": compute_always_normal_baseline(y_test_prim),
        "development_cv_summaries": sup_meta["development_cv_summaries"],
        "collinearity_audit_train_no_tenure_179": sup_meta["collinearity_audit_train_no_tenure_179"],
        "top20_feature_importance": sup_meta["top20_feature_importance_if_available"],
        "candidate_comparison_validation": sup_meta["all_candidate_results_validation"],
    }
    P3B_METRICS_JSON.write_text(json.dumps(p3b_metrics, indent=2), encoding="utf-8")

    # Save Markdown report
    P3B_REPORT_MD.write_text(_build_report_md(p3b_metrics, hybrid_metadata, sup_meta), encoding="utf-8")

    print(
        f"Phase 3B hybrid & reporting finished in {time.perf_counter()-t0:.2f}s.\n"
        f"REUSED TEST BENCHMARK ({chosen_label}, thr={frozen_thr:.4f}): "
        f"PR-AUC={test_prim_metrics['pr_auc']:.4f} | ROC-AUC={test_prim_metrics['roc_auc']:.4f} | "
        f"P={test_prim_metrics['precision']:.4f} | R={test_prim_metrics['recall']:.4f} | "
        f"F1={test_prim_metrics['f1_score']:.4f} | FPR={test_prim_metrics['false_positive_rate']:.4f} | "
        f"alerts/1k={test_prim_metrics['alerts_per_1000_user_days']:.2f}"
    )
    return p3b_metrics


def _build_report_md(m: dict[str, Any], hmeta: dict[str, Any], smeta: dict[str, Any]) -> str:
    p3 = m["phase3_preserved_test_primary"]
    sel = m["selected_phase3b"]
    vp = m["selected_validation_primary"]
    tp = m["selected_reused_test_primary"]
    ts = m["selected_reused_test_sensitivity_incl_neg1"]
    col = m["collinearity_audit_train_no_tenure_179"]

    lines: list[str] = []
    lines.append("# SILENTLEAK — Phase 3B Behavioral ML Performance Improvement Report")
    lines.append("")
    lines.append(f"**Generated (UTC):** `{m['generated_at_utc']}`  ")
    lines.append(f"**Selected Final Phase 3B Model:** `{sel['label']}` (`{sel['kind']}`, `hybrid_selected = {sel['hybrid_selected']}`)  ")
    lines.append(f"**Validation-Calibrated Threshold:** `{sel['threshold']:.6f}` (`{sel['rule']}`)")
    lines.append("")
    lines.append("> **Benchmark Disclosure:** The original `test.parquet` was already inspected in Phase 3. All Phase 3B evaluations on `test.parquet` below are a **reused benchmark**, **NOT** a fresh independent final test. Candidate selection, feature selection, fusion weights, and threshold calibration used **training and validation data only**. Neither CERT nor this prototype validates external attacker detection or confirmed data exfiltration.")
    lines.append("")

    # 1. Diagnosis of Phase 3 Isolation Forest
    lines.append("## 1. Diagnosis of Original Phase 3 Isolation Forest")
    lines.append("")
    lines.append("- **Score distributions vs label structure:** `insider == 2` accounts for **90.6%** of validation positives (`231/255`) and spans multi-week periods (**median 21.5 days/user**). Its median IF score (`-0.0886`) beats median normal (`-0.1572`, driving `0.874–0.900` ROC-AUC), **but its maximum on validation (`-0.0142`) sits below the benign top 1% threshold (`+0.0705`)**.")
    lines.append("- **Benign power-user tail dominance:** In Validation top-50 IF scores, `38/50` rows belonged to just two benign heavy-volume users (`user 150`: 19, `user 844`: 19), alongside `user 497` (`3` normal + `2` `insider=3` rows). Those 2 lucky TPs pulled raw F1-max down to `0.23` alerts/1k (`thr = 0.1569`), yielding `0 TP / 44 FP` on Test.")
    lines.append("- **Train→Val covariate drift:** Largest mean shifts occurred in `http_n_jobf*` (`+0.25σ` to `+0.38σ` across rolling/base columns), reflecting shifting background/scenario activity over time.")
    lines.append("- **Cross-split user overlap:** `6/12` val `lbl 2` users and `2/9` val `lbl 1` users appeared positive in Train (`0/2` for `lbl 3`), underscoring why user-group-disjoint CV is reported alongside chronological evaluation.")
    lines.append(f"- **Train-only collinearity (`no_tenure_179`):** `{col['pairs_abs_r_ge_0_90']}` pairs `|r|>=0.90`, `{col['pairs_abs_r_ge_0_95']}` pairs `|r|>=0.95`, `{col['pairs_abs_r_ge_0_99']}` pairs `|r|>=0.99`.")
    lines.append("- **Preserved Phase 3 artifacts:** All Phase 3 models, metrics, plots, and reports remain untouched.")
    lines.append("")

    # 2. Supervised Model Comparison (Validation Only)
    lines.append("## 2. Supervised Candidate Comparison (Validation Set Only — excl. `insider == -1`)")
    lines.append("")
    c_rows = [
        [
            f"`{r['model_name']}`", r["n_features"], r["train_rows_used"],
            f"{r['val_pr_auc']:.4f}", f"{r['val_roc_auc']:.4f}",
            f"{r['val_r_at_1pct']:.3f}", f"{r['val_r_at_2pct']:.3f}", f"{r['val_r_at_5pct']:.3f}",
            f"{r['val_op_f1']:.4f}", f"{r['val_op_alerts_per_1k']:.1f}",
            f"{r['val_op_pos_users_detected']}/{r['val_op_pos_users_total']}",
        ]
        for r in m["candidate_comparison_validation"]
    ]
    lines.append(_md_table(
        ["Model", "#Feats", "Train Rows", "PR-AUC", "ROC-AUC", "R@1%", "R@2%", "R@5%", "Op F1", "Alerts/1k", "Pos Users Det."],
        c_rows,
    ))
    lines.append("")

    # 3. Internal Chronological & User-Group-Disjoint CV (Train Only)
    lines.append("## 3. Internal Development CV (Inside `train.parquet` Only)")
    lines.append("")
    lines.append("Evaluates both **temporal stability** (expanding monthly folds Aug/Sep/Oct 2010) and **unseen-user generalization** (`StratifiedGroupKFold(n_splits=5)` grouped by `user`, strictly zero user overlap between train and fold val):")
    lines.append("")
    cv_rows = [
        [
            f"`{cname}`",
            f"{cv['chrono_mean_pr_auc']:.4f}",
            f"{cv['chrono_mean_roc_auc']:.4f}",
            f"{cv['user_group_mean_pr_auc']:.4f}",
            f"{cv['user_group_mean_roc_auc']:.4f}",
            f"{cv['user_group_mean_recall_at_2pct']:.3f}",
        ]
        for cname, cv in m["development_cv_summaries"].items()
    ]
    lines.append(_md_table(
        ["Model", "Chrono Mean PR-AUC", "Chrono Mean ROC-AUC", "User-Disjoint PR-AUC", "User-Disjoint ROC-AUC", "User-Disjoint R@2%"],
        cv_rows,
    ))
    lines.append("")

    # 4. Hybrid Fusion Sweep (Validation Only)
    lines.append("## 4. Hybrid Fusion Sweep (Validation Only — Train-Fitted Score Normalizers)")
    lines.append("")
    f_rows = [
        [
            f"{r['w_if']:.2f}", f"{r['w_sup']:.2f}", f"{r['val_pr_auc']:.4f}", f"{r['val_roc_auc']:.4f}",
            f"{r['val_r_at_1pct']:.3f}", f"{r['val_r_at_2pct']:.3f}", f"{r['val_r_at_5pct']:.3f}",
            f"{r['val_op_f1']:.4f}", f"{r['val_op_alerts_per_1k']:.1f}",
        ]
        for r in m["fusion_sweep_validation"]
    ]
    lines.append(_md_table(
        ["`w_if`", "`w_sup`", "Val PR-AUC", "Val ROC-AUC", "R@1%", "R@2%", "R@5%", "Op F1", "Alerts/1k"],
        f_rows,
    ))
    lines.append("")
    lines.append(f"- **Raw standalone supervised Validation PR-AUC:** `{m['supervised_standalone_validation']['pr_auc']:.4f}`")
    lines.append(f"- **Best positive-weight hybrid Validation PR-AUC (`w_if={m['best_positive_weight_hybrid_validation']['w_if']:.2f}`):** `{m['best_positive_weight_hybrid_validation']['val_pr_auc']:.4f}`")
    lines.append(f"- **Decision:** `{sel['kind']}` selected (hybrid is **not** forced when standalone supervised equals or beats fusion).")
    lines.append("")

    # 5. Side-by-Side Comparison vs Original Phase 3 IF (Reused Test Benchmark)
    lines.append("## 5. Comparison vs Original Phase 3 Isolation Forest (`test.parquet` — Reused Benchmark)")
    lines.append("")
    s_t = m["supervised_standalone_reused_test"]
    h_t = m["best_positive_weight_hybrid_reused_test"]
    cmp_final = [
        [
            "Phase 3 IF (preserved, frozen)",
            f"{p3['pr_auc']:.4f}", f"{p3['roc_auc']:.4f}", f"{p3['precision']:.4f}",
            f"{p3['recall']:.4f}", f"{p3['f1_score']:.4f}", f"{p3['false_positive_rate']:.4f}",
            f"{p3['alerts_per_1000_user_days']:.2f}", f"TP={p3['tp']}, FP={p3['fp']}, FN={p3['fn']}",
        ],
        [
            "Phase 3B standalone supervised",
            f"{s_t['pr_auc']:.4f}", f"{s_t['roc_auc']:.4f}", f"{s_t['precision']:.4f}",
            f"{s_t['recall']:.4f}", f"{s_t['f1_score']:.4f}", f"{s_t['false_positive_rate']:.4f}",
            f"{s_t['alerts_per_1000_user_days']:.2f}", f"TP={s_t['tp']}, FP={s_t['fp']}, FN={s_t['fn']}",
        ],
        [
            f"Phase 3B best hybrid (`w_if={m['best_positive_weight_hybrid_validation']['w_if']:.2f}`)",
            f"{h_t['pr_auc']:.4f}", f"{h_t['roc_auc']:.4f}", f"{h_t['precision']:.4f}",
            f"{h_t['recall']:.4f}", f"{h_t['f1_score']:.4f}", f"{h_t['false_positive_rate']:.4f}",
            f"{h_t['alerts_per_1000_user_days']:.2f}", f"TP={h_t['tp']}, FP={h_t['fp']}, FN={h_t['fn']}",
        ],
        [
            f"**Selected: `{sel['label']}` (primary, excl. `-1`)**",
            f"**{tp['pr_auc']:.4f}**", f"**{tp['roc_auc']:.4f}**", f"**{tp['precision']:.4f}**",
            f"**{tp['recall']:.4f}**", f"**{tp['f1_score']:.4f}**", f"**{tp['false_positive_rate']:.4f}**",
            f"**{tp['alerts_per_1000_user_days']:.2f}**", f"TP={tp['tp']}, FP={tp['fp']}, FN={tp['fn']}",
        ],
        [
            f"Selected: `{sel['label']}` (sensitivity, incl. `-1`)",
            f"{ts['pr_auc']:.4f}", f"{ts['roc_auc']:.4f}", f"{ts['precision']:.4f}",
            f"{ts['recall']:.4f}", f"{ts['f1_score']:.4f}", f"{ts['false_positive_rate']:.4f}",
            f"{ts['alerts_per_1000_user_days']:.2f}", f"TP={ts['tp']}, FP={ts['fp']}, FN={ts['fn']}",
        ],
    ]
    lines.append(_md_table(
        ["Model / Evaluation", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "FPR", "Alerts/1k", "Confusion (excl. TN)"],
        cmp_final,
    ))
    lines.append("")
    lines.append("![Phase 3B PR Curve](phase3b_pr_curve.png)")
    lines.append("")
    lines.append("![Phase 3B Confusion Matrix](phase3b_confusion_matrix.png)")
    lines.append("")

    # 6. Per-Label & User-Level Detection (Reused Test Benchmark)
    lines.append("## 6. Per-Label & Unique Positive User Detection (Reused Test Benchmark)")
    lines.append("")
    pl_rows = []
    for lbl in ("1", "2", "3", "-1"):
        info = m["selected_reused_test_per_label_users"]["by_raw_label"][lbl]
        if info["rows"] == 0:
            pl_rows.append([f"`{lbl}`", 0, 0, "—", 0, 0, "—", "—"])
            continue
        dd = info["detection_delay_days"]
        dstr = f"min={dd['min_days']}, med={dd['median_days']}, max={dd['max_days']}" if dd else "None detected"
        pl_rows.append([
            f"`{lbl}`" + (" (uncertain)" if lbl == "-1" else ""),
            info["rows"], info["rows_detected"], f"{info['row_recall']*100:.2f}%",
            info["unique_users"], info["unique_users_detected"], f"{info['user_recall']*100:.2f}%", dstr,
        ])
    ov_u = m["selected_reused_test_per_label_users"]["overall_primary_positive_users"]
    ov_dd = ov_u["detection_delay_days"]
    ov_dstr = f"min={ov_dd['min_days']}, med={ov_dd['median_days']}, max={ov_dd['max_days']}" if ov_dd else "None detected"
    pl_rows.append([
        "**All `insider > 0`**", tp["positives"], tp["tp"], f"{tp['recall']*100:.2f}%",
        ov_u["unique_positive_users"], ov_u["unique_users_detected"], f"{ov_u['user_recall']*100:.2f}%", ov_dstr,
    ])
    lines.append(_md_table(
        ["Raw Label", "Rows", "Det.", "Row Recall", "Users", "Users Det.", "User Recall", "Delay (days)"],
        pl_rows,
    ))
    lines.append("")

    # 7. Validation Alert Budgets & Top Features
    lines.append("## 7. Validation Alert-Budget Trade-offs (Selected Model)")
    lines.append("")
    vb_rows = [
        [
            f"{b['target_alert_budget_pct']:.1f}%", f"{b['threshold']:.5f}", b["alerts_flagged"],
            f"{b['alerts_per_1000_user_days']:.1f}", f"{b['precision']:.4f}", f"{b['recall']:.4f}",
            f"{b['f1_score']:.4f}", f"{b['false_positive_rate']:.4f}",
        ]
        for b in m["selected_validation_budgets"]
    ]
    lines.append(_md_table(["Budget", "Threshold", "Alerts", "Alerts/1k", "Precision", "Recall", "F1", "FPR"], vb_rows))
    lines.append("")
    if m["top20_feature_importance"]:
        lines.append("### Top 15 Supervised Feature Importances / Coefficients")
        fi_rows = []
        for fi in m["top20_feature_importance"][:15]:
            val = fi.get("importance", fi.get("coef"))
            fi_rows.append([f"`{fi['feature']}`", f"{val:.5f}", fi["method"]])
        lines.append(_md_table(["Feature", "Value", "Method"], fi_rows))
        lines.append("")

    # 8. Limitations
    lines.append("## 8. Limitations & Failed/Weak Experiments")
    lines.append("")
    lines.append("1. **Reused benchmark:** `test.parquet` was already seen in Phase 3; future validation should use an independent holdout or synthetic red-team scenarios.")
    lines.append("2. **Unseen-user gap:** Notice the gap between **chronological** CV/Val and **user-group-disjoint** 5-fold CV — supervised models trained on only `46` positive users in Train can partially learn recurring user-level behavioral signatures (`lbl 2` overlap).")
    lines.append("3. **Not calibrated probabilities:** Combined hybrid scores and class-weighted supervised probabilities reflect ranking strength, **not** calibrated real-world probability of data theft.")
    lines.append("4. **Daily aggregation ceiling:** Pre-aggregated daily rows obscure burst sequences and intra-day staging order.")
    lines.append("5. **No external attacker or exact exfiltration proof:** CERT r4.2 covers synthetic insider scenarios only, without transferred bytes, file sensitivity, or destination trust.")
    lines.append("")
    lines.append(f"**Artifacts:** `models/supervised_behavioral.joblib`, `models/hybrid_metadata.json`, `reports/phase3b_model_comparison.csv`, `reports/phase3b_metrics.json`, `reports/phase3b_training_report.md`, `reports/phase3b_pr_curve.png`, `reports/phase3b_confusion_matrix.png`.")
    return "\n".join(lines)


if __name__ == "__main__":
    run_hybrid_and_report()

"""
SILENTLEAK - Phase 3: Evaluation & Visualization Utilities for Behavioral Anomaly Detection

Computes imbalanced classification metrics, alert-budget trade-offs, threshold
calibration (strictly on validation data), per-scenario/per-user detection latency,
and generates Precision-Recall, Confusion Matrix, and model comparison plots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend for Windows/CLI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute full suite of binary metrics given continuous scores (higher = more anomalous)."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    y_pred = (s >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    total = int(len(y))
    n_pos = int(tp + fn)
    n_neg = int(tn + fp)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / n_pos) if n_pos > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / n_neg) if n_neg > 0 else 0.0
    accuracy = float((tp + tn) / total) if total > 0 else 0.0
    alerts = int(tp + fp)
    alerts_per_1k = float(alerts / total * 1000.0) if total > 0 else 0.0

    pr_auc = float(average_precision_score(y, s)) if (0 < n_pos < total) else 0.0
    roc_auc = float(roc_auc_score(y, s)) if (0 < n_pos < total) else 0.0

    return {
        "threshold": float(threshold),
        "total_rows": total,
        "positives": n_pos,
        "negatives": n_neg,
        "prevalence_pct": round(float(n_pos / total * 100.0), 5) if total > 0 else 0.0,
        "alerts_flagged": alerts,
        "alerts_pct": round(float(alerts / total * 100.0), 4) if total > 0 else 0.0,
        "alerts_per_1000_user_days": round(alerts_per_1k, 3),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "false_positive_rate": round(fpr, 6),
        "accuracy": round(accuracy, 6),
    }


def compute_always_normal_baseline(y_true: np.ndarray) -> dict[str, Any]:
    """Metrics for a trivial always-normal predictor (never flags any record)."""
    y = np.asarray(y_true, dtype=np.int8)
    total = int(len(y))
    n_pos = int(np.sum(y == 1))
    n_neg = total - n_pos
    prev = float(n_pos / total) if total > 0 else 0.0
    return {
        "threshold": None,
        "total_rows": total,
        "positives": n_pos,
        "negatives": n_neg,
        "prevalence_pct": round(prev * 100.0, 5),
        "alerts_flagged": 0,
        "alerts_pct": 0.0,
        "alerts_per_1000_user_days": 0.0,
        "tp": 0,
        "fp": 0,
        "fn": n_pos,
        "tn": n_neg,
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "pr_auc": round(prev, 6),
        "roc_auc": 0.5,
        "false_positive_rate": 0.0,
        "accuracy": round(float(n_neg / total), 6) if total > 0 else 0.0,
    }


def evaluate_alert_budgets(
    y_true: np.ndarray,
    scores: np.ndarray,
    budgets: tuple[float, ...] = (0.005, 0.01, 0.02, 0.03, 0.05, 0.10),
) -> list[dict[str, Any]]:
    """Evaluate operating points across fixed validation alert-rate budgets."""
    s = np.asarray(scores, dtype=np.float64)
    results: list[dict[str, Any]] = []
    for rate in budgets:
        thr = float(np.quantile(s, 1.0 - rate))
        m = compute_binary_metrics(y_true, s, thr)
        m["target_alert_budget_pct"] = round(rate * 100.0, 2)
        results.append(m)
    return results


def select_operating_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_alert_rate: float = 0.05,
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    """
    Calibrate alert threshold strictly on validation data:
    - Computes unconstrained best-F1 threshold (for diagnostic reference).
    - Selects practical operating threshold maximizing F1 subject to
      alert rate <= max_alert_rate (<= 50 alerts / 1,000 user-days by default),
      breaking ties by higher recall then higher threshold.
    """
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)

    prec, rec, thr_arr = precision_recall_curve(y, s)
    # prec/rec have len = len(thr_arr) + 1
    p_t = prec[:-1]
    r_t = rec[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_t = np.where((p_t + r_t) > 0, 2.0 * p_t * r_t / (p_t + r_t), 0.0)

    best_idx = int(np.argmax(f1_t))
    unconstrained_thr = float(thr_arr[best_idx])
    unconstrained_metrics = compute_binary_metrics(y, s, unconstrained_thr)

    # Practical budget constraint: alert rate <= max_alert_rate
    # Compute quantile floor corresponding to max_alert_rate (fast & exact)
    min_practical_thr = float(np.quantile(s, 1.0 - max_alert_rate))
    feasible_mask = thr_arr >= min_practical_thr
    if np.any(feasible_mask):
        feasible_idxs = np.flatnonzero(feasible_mask)
        f1_feas = f1_t[feasible_idxs]
        # Tie-break: higher F1, then higher recall, then higher threshold
        max_f1 = float(np.max(f1_feas))
        top_cands = feasible_idxs[np.isclose(f1_feas, max_f1, atol=1e-12)]
        chosen_idx = int(top_cands[np.argmax(r_t[top_cands])])
        chosen_thr = float(thr_arr[chosen_idx])
    else:
        chosen_thr = min_practical_thr

    chosen_metrics = compute_binary_metrics(y, s, chosen_thr)
    return chosen_thr, chosen_metrics, unconstrained_metrics


def evaluate_per_label_and_users(
    df_meta: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    labels_to_report: tuple[int, ...] = (1, 2, 3, -1),
) -> dict[str, Any]:
    """
    Evaluate row-level recall, unique positive user detection, and detection delay
    (in calendar days relative to each user's first positive-labelled day in the split)
    separately for each raw `insider` category.
    """
    insider = df_meta["insider"].to_numpy(dtype=np.int64)
    users = df_meta["user"].to_numpy(dtype=np.int64)
    starts = df_meta["starttime"].to_numpy(dtype=np.int64)
    flagged = np.asarray(scores, dtype=np.float64) >= threshold

    by_label: dict[str, Any] = {}
    for lbl in labels_to_report:
        mask_l = insider == lbl
        n_rows = int(mask_l.sum())
        if n_rows == 0:
            by_label[str(lbl)] = {
                "rows": 0,
                "rows_detected": 0,
                "row_recall": None,
                "unique_users": 0,
                "unique_users_detected": 0,
                "user_recall": None,
                "detection_delay_days": None,
            }
            continue

        n_det = int(np.sum(flagged[mask_l]))
        u_l = np.unique(users[mask_l])
        detected_users = 0
        delays_days: list[float] = []

        for u in u_l:
            mu = mask_l & (users == u)
            u_starts = np.sort(starts[mu])
            first_pos_ts = u_starts[0]
            u_flag_starts = starts[mu & flagged]
            if len(u_flag_starts) > 0:
                detected_users += 1
                first_det_ts = int(np.min(u_flag_starts))
                delays_days.append(round((first_det_ts - first_pos_ts) / 86400.0, 2))

        delay_summary = (
            {
                "min_days": float(np.min(delays_days)),
                "median_days": float(np.median(delays_days)),
                "mean_days": round(float(np.mean(delays_days)), 2),
                "max_days": float(np.max(delays_days)),
                "zero_day_detections": int(sum(1 for d in delays_days if d == 0.0)),
            }
            if delays_days
            else None
        )

        by_label[str(lbl)] = {
            "rows": n_rows,
            "rows_detected": n_det,
            "row_recall": round(float(n_det / n_rows), 6),
            "unique_users": int(len(u_l)),
            "unique_users_detected": int(detected_users),
            "user_recall": round(float(detected_users / len(u_l)), 6),
            "detection_delay_days": delay_summary,
        }

    # Aggregate across primary positives (insider > 0)
    pos_mask = insider > 0
    u_pos = np.unique(users[pos_mask])
    u_pos_det = 0
    all_delays: list[float] = []
    for u in u_pos:
        mu = pos_mask & (users == u)
        first_pos_ts = int(np.min(starts[mu]))
        uf = starts[mu & flagged]
        if len(uf) > 0:
            u_pos_det += 1
            all_delays.append(round((int(np.min(uf)) - first_pos_ts) / 86400.0, 2))

    return {
        "by_raw_label": by_label,
        "overall_primary_positive_users": {
            "unique_positive_users": int(len(u_pos)),
            "unique_users_detected": int(u_pos_det),
            "user_recall": round(float(u_pos_det / len(u_pos)), 6) if len(u_pos) else 0.0,
            "detection_delay_days": (
                {
                    "min_days": float(np.min(all_delays)),
                    "median_days": float(np.median(all_delays)),
                    "mean_days": round(float(np.mean(all_delays)), 2),
                    "max_days": float(np.max(all_delays)),
                    "zero_day_detections": int(sum(1 for d in all_delays if d == 0.0)),
                }
                if all_delays
                else None
            ),
        },
    }


def save_pr_curve_plot(
    y_val: np.ndarray,
    scores_val: np.ndarray,
    y_test: np.ndarray,
    scores_test: np.ndarray,
    threshold: float,
    model_name: str,
    out_path: Path,
) -> None:
    """Plot Validation and Test Precision-Recall curves with calibrated operating point."""
    pv, rv, _ = precision_recall_curve(y_val, scores_val)
    pt, rt, _ = precision_recall_curve(y_test, scores_test)
    ap_val = average_precision_score(y_val, scores_val)
    ap_test = average_precision_score(y_test, scores_test)

    vm = compute_binary_metrics(y_val, scores_val, threshold)
    tm = compute_binary_metrics(y_test, scores_test, threshold)
    prev_test = float(np.mean(y_test))

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=140)
    ax.plot(rv, pv, label=f"Validation (PR-AUC = {ap_val:.4f})", linewidth=2.0, color="#2563eb")
    ax.plot(rt, pt, label=f"Test — frozen (PR-AUC = {ap_test:.4f})", linewidth=2.0, color="#0d9488")
    ax.axhline(prev_test, linestyle="--", color="#64748b", linewidth=1.2, label=f"Test prevalence ({prev_test*100:.3f}%)")
    ax.scatter([vm["recall"]], [vm["precision"]], s=90, color="#1d4ed8", zorder=5,
               label=f"Val @ thr={threshold:.4f} (P={vm['precision']:.3f}, R={vm['recall']:.3f})")
    ax.scatter([tm["recall"]], [tm["precision"]], s=90, marker="D", color="#dc2626", zorder=5,
               label=f"Test @ frozen thr (P={tm['precision']:.3f}, R={tm['recall']:.3f})")

    ax.set_title(f"Precision-Recall Curve — {model_name} (Primary: insider > 0 vs 0)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, max(0.15, min(1.02, float(max(pv.max(), pt.max())) * 1.15)))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_confusion_matrix_plot(
    y_test: np.ndarray,
    scores_test: np.ndarray,
    threshold: float,
    model_name: str,
    out_path: Path,
) -> None:
    """Plot raw-count and row-normalized confusion matrix on the frozen primary test set."""
    y_pred = (scores_test >= threshold).astype(np.int8)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=140)
    labels = ["Normal (0)", "Positive (>0)"]

    for ax, mat, title, fmt in [
        (axes[0], cm, "Counts (Primary Test)", "d"),
        (axes[1], cm_norm * 100.0, "Row-Normalized % (Primary Test)", ".2f"),
    ]:
        im = ax.imshow(mat, cmap="Blues")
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

    fig.suptitle(f"Frozen Test Confusion Matrix — {model_name} (threshold = {threshold:.4f})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_model_comparison_plot(comparison_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Validation PR-AUC and Recall@2%-FPR across candidate models."""
    df = comparison_df.sort_values("val_pr_auc", ascending=True).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=140, sharey=True)

    colors = ["#94a3b8" if "always_normal" in n else "#2563eb" for n in df["model_name"]]
    axes[0].barh(df["model_name"], df["val_pr_auc"], color=colors)
    axes[0].set_title("Validation PR-AUC (Primary)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("PR-AUC / Average Precision")
    axes[0].grid(axis="x", alpha=0.3)
    for idx, val in enumerate(df["val_pr_auc"]):
        axes[0].text(val, idx, f" {val:.4f}", va="center", fontsize=8.5)

    axes[1].barh(df["model_name"], df["val_recall_at_2pct_alerts"], color="#0d9488")
    axes[1].set_title("Validation Recall @ 2% Alert Budget", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_xlim(0.0, 1.05)
    axes[1].grid(axis="x", alpha=0.3)
    for idx, val in enumerate(df["val_recall_at_2pct_alerts"]):
        axes[1].text(val, idx, f" {val:.3f}", va="center", fontsize=8.5)

    fig.suptitle("Phase 3 Candidate Model Comparison (Validation Set Only)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

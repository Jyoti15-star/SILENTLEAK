"""
SILENTLEAK - Phase 3B: Supervised Behavioral Model Comparison & Training

Compares reproducible supervised classifiers on Config A behavioral features
(NO leakf/hackf, NO identifiers, NO timestamps, NO tenure shortcuts, NO SMOTE,
NO static user attributes, NO opaque encodings):
- Logistic Regression (StandardScaler + class_weight='balanced')
- Random Forest (class_weight='balanced_subsample')
- HistGradientBoostingClassifier (balanced sample weights)
- Extra Trees (class_weight='balanced')

Compares:
- Imbalance handling: class weighting vs training-only 20:1 majority undersampling
- Feature configs: current_day_70, no_tenure_179, exfil_compact, hist_dev_and_rolling
- Validation-only selection + inner chronological dev folds + user-group-disjoint 5-fold CV

Saves the winning supervised model artifact to models/supervised_behavioral.joblib
and structured validation/CV summaries to models/supervised_metadata.json (used by
ml/train_hybrid.py for fusion comparison and final Phase 3B reporting).

Does NOT touch Phase 3 artifacts or use the original test set for selection/tuning.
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
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluate_behavioral import (
    compute_binary_metrics,
    evaluate_alert_budgets,
)
from ml.feature_engineering import is_leak_or_hack_col, is_opaque_encoded_col

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRAIN_PARQUET = DATA_DIR / "train.parquet"
VAL_PARQUET = DATA_DIR / "validation.parquet"
SCHEMA_JSON = REPORTS_DIR / "feature_schema.json"

SUP_MODEL_PATH = MODELS_DIR / "supervised_behavioral.joblib"
SUP_META_PATH = MODELS_DIR / "supervised_metadata.json"

RANDOM_STATE = 42


def build_feature_configs(schema: dict[str, Any]) -> dict[str, list[str]]:
    """Build 4 strictly clean Config A feature configurations (zero tenure, zero leakf/hackf)."""
    config_a: list[str] = list(schema["feature_configurations"]["A_primary_behavioral"]["features"])
    descs: dict[str, dict[str, Any]] = schema["feature_descriptions"]

    tenure_set = {c for c in config_a if descs[c]["category"] == "history_availability"}
    no_tenure = [c for c in config_a if c not in tenure_set]

    current_day_cats = {
        "all_activity_base", "logon_base", "usb_base", "file_base", "email_base",
        "http_base", "temporal_flag", "usb", "after_hours_ratio",
        "activity_presence", "email_ratio", "interaction",
    }
    current_day = [c for c in no_tenure if descs[c]["category"] in current_day_cats]

    hist_dev_cats = {
        "baseline_zscore", "rolling_calendar_sum", "rolling_calendar_mean", "slow_leak_trend",
    }
    hist_dev_and_rolling = [c for c in no_tenure if descs[c]["category"] in hist_dev_cats]

    exfil_compact_candidates = [
        # Core daily volume & off-hours
        "n_allact", "n_afterhourallact", "afterhour_ratio_allact", "isweekend", "weekend_afterhour_allact",
        # Logon
        "n_logon", "n_afterhourlogon", "afterhour_ratio_logon",
        # USB & coactivity
        "n_usb", "n_afterhourusb", "afterhour_ratio_usb", "usb_mean_usb_dur", "usb_dur_invalid_flag",
        "usb_file_coactivity",
        # File & sensitive extension proxies (NOT bytes, NOT sensitivity labels)
        "n_file", "n_afterhourfile", "afterhour_ratio_file", "file_n_docf", "file_n_compf", "file_n_exef",
        # Email & external recipients
        "n_email", "n_afterhouremail", "email_mean_n_atts", "email_ext_recipient_share",
        # HTTP cloud & job-site signals
        "http_n_cloudf", "afterhourhttp_n_cloudf", "http_n_jobf", "afterhourhttp_n_jobf",
        # Personal baseline deviations (z-scores)
        "n_allact_zscore_hist", "n_afterhourallact_zscore_hist", "n_logon_zscore_hist",
        "n_usb_zscore_hist", "n_afterhourusb_zscore_hist", "usb_mean_usb_dur_zscore_hist",
        "n_file_zscore_hist", "n_afterhourfile_zscore_hist", "file_n_docf_zscore_hist",
        "email_mean_n_atts_zscore_hist", "http_n_cloudf_zscore_hist", "http_n_jobf_zscore_hist",
        # Rolling 7d vs 30d upward drift (slow-leak trends)
        "n_afterhourallact_roll_7v30_mean_diff", "n_usb_roll_7v30_mean_diff",
        "n_afterhourusb_roll_7v30_mean_diff", "n_file_roll_7v30_mean_diff",
        "n_afterhourfile_roll_7v30_mean_diff", "http_n_cloudf_roll_7v30_mean_diff",
        "http_n_jobf_roll_7v30_mean_diff",
    ]
    no_tenure_set = set(no_tenure)
    exfil_compact = [c for c in exfil_compact_candidates if c in no_tenure_set]

    # Strict safety assertion across ALL 4 configs
    forbidden = (
        set(schema["metadata_columns"])
        | set(schema["excluded_static_context_columns"])
        | {"target_binary_primary", "target_binary_incl_neg1"}
        | tenure_set
    )
    configs = {
        "current_day_70": current_day,
        "no_tenure_179": no_tenure,
        "exfil_compact": exfil_compact,
        "hist_dev_and_rolling": hist_dev_and_rolling,
    }
    for name, cols in configs.items():
        for c in cols:
            if c in forbidden or is_leak_or_hack_col(c) or is_opaque_encoded_col(c):
                raise AssertionError(f"Forbidden feature '{c}' found in config '{name}'!")
    return configs


def select_recall_aware_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    min_recall: float = 0.25,
    max_alert_rate: float = 0.05,
) -> tuple[float, dict[str, Any], str]:
    """
    Validation-only threshold calibration avoiding near-zero recall traps:
    1. Search candidate alert rates in [0.5%, 1.0%, 1.5%, 2.0%, 3.0%, 4.0%, 5.0%].
    2. Prefer operating point with recall >= min_recall maximizing F1 (tie-break: higher precision).
    3. If none achieves min_recall within 5% budget, pick the budget in [1%, 5%]
       maximizing F1 while guaranteeing alerts_per_1000 >= 10 (1% minimum coverage).
    """
    rates = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05)
    cands = []
    for r in rates:
        thr = float(np.quantile(scores, 1.0 - r))
        m = compute_binary_metrics(y_true, scores, thr)
        m["budget_pct"] = r * 100.0
        cands.append((thr, m))

    feasible = [(t, m) for t, m in cands if m["recall"] >= min_recall]
    if feasible:
        feasible.sort(key=lambda x: (x[1]["f1_score"], x[1]["precision"]), reverse=True)
        return feasible[0][0], feasible[0][1], f"max_f1_recall_ge_{min_recall:.2f}_budget_le_{max_alert_rate*100:.0f}pct"

    fallback = [(t, m) for t, m in cands if m["budget_pct"] >= 1.0]
    fallback.sort(key=lambda x: (x[1]["f1_score"], x[1]["recall"]), reverse=True)
    return fallback[0][0], fallback[0][1], f"fallback_max_f1_budget_1_to_{max_alert_rate*100:.0f}pct"


def _make_sample_weights(y: np.ndarray) -> np.ndarray:
    """Inverse-frequency balanced sample weights (sum equals n_samples)."""
    n = len(y)
    n_pos = int(np.sum(y == 1))
    n_neg = n - n_pos
    w_pos = n / (2.0 * max(n_pos, 1))
    w_neg = n / (2.0 * max(n_neg, 1))
    return np.where(y == 1, w_pos, w_neg).astype(np.float64)


def _undersample_train(
    X: np.ndarray,
    y: np.ndarray,
    neg_to_pos_ratio: int = 20,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Training-only majority undersampling (keeps ALL positives)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_keep_neg = min(len(neg_idx), len(pos_idx) * neg_to_pos_ratio)
    keep_neg = rng.choice(neg_idx, size=n_keep_neg, replace=False)
    sel = np.concatenate((pos_idx, keep_neg))
    rng.shuffle(sel)
    return X[sel], y[sel]


def _build_estimator(family: str) -> Any:
    if family == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=0.5, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=RANDOM_STATE,
            )),
        ])
    if family == "random_forest":
        return RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1,
        )
    if family == "hist_gb":
        return HistGradientBoostingClassifier(
            max_iter=200, max_depth=6, learning_rate=0.05,
            min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE,
        )
    if family == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=250, max_depth=14, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
        )
    raise ValueError(f"Unknown model family: {family}")


def _fit_and_predict_proba(family: str, X_tr: np.ndarray, y_tr: np.ndarray, X_eval: np.ndarray) -> tuple[Any, np.ndarray]:
    est = _build_estimator(family)
    if family == "hist_gb":
        sw = _make_sample_weights(y_tr)
        est.fit(X_tr, y_tr, sample_weight=sw)
    else:
        est.fit(X_tr, y_tr)
    probs = est.predict_proba(X_eval)[:, 1].astype(np.float64)
    return est, probs


def _train_collinearity_audit(train_df: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    """Check correlated/redundant feature pairs on training data only."""
    X = train_df[cols].to_numpy(dtype=np.float64)
    std = X.std(axis=0)
    active = [i for i, s in enumerate(std) if s > 1e-12]
    X_a = X[:, active]
    corr = np.corrcoef(X_a, rowvar=False)
    iu_r, iu_c = np.triu_indices(len(active), k=1)
    abs_c = np.abs(corr[iu_r, iu_c])
    return {
        "n_features_checked": len(cols),
        "n_zero_std_in_primary_train": len(cols) - len(active),
        "pairs_abs_r_ge_0_90": int(np.sum(abs_c >= 0.90)),
        "pairs_abs_r_ge_0_95": int(np.sum(abs_c >= 0.95)),
        "pairs_abs_r_ge_0_99": int(np.sum(abs_c >= 0.99)),
    }


def _run_dev_cv(
    family: str,
    sampling: str,
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    cols: list[str],
) -> dict[str, Any]:
    """
    Two internal development validation checks inside train.parquet ONLY:
    1. Expanding chronological monthly folds (Aug, Sep, Oct 2010 — all have positives).
    2. User-group-disjoint 5-fold StratifiedGroupKFold (tests unseen-user generalization).
    """
    X_all = train_df[cols].to_numpy(dtype=np.float32)
    starts = train_df["starttime"].to_numpy(dtype=np.int64)
    users = train_df["user"].to_numpy(dtype=np.int64)

    # 1. Expanding chronological dev folds
    chrono_cutoffs = [
        ("2010-08", "2010-08-01 04:00:00", "2010-09-01 04:00:00"),
        ("2010-09", "2010-09-01 04:00:00", "2010-10-01 04:00:00"),
        ("2010-10", "2010-10-01 04:00:00", "2010-10-29 03:00:00"),
    ]
    chrono_results = []
    for label, s_str, e_str in chrono_cutoffs:
        t1 = int(pd.Timestamp(s_str, tz="UTC").timestamp())
        t2 = int(pd.Timestamp(e_str, tz="UTC").timestamp())
        tr_m = starts < t1
        va_m = (starts >= t1) & (starts < t2)
        if np.sum(y_train[tr_m] == 1) == 0 or np.sum(y_train[va_m] == 1) == 0:
            continue
        Xf_tr, yf_tr = X_all[tr_m], y_train[tr_m]
        if sampling == "undersample_20to1":
            Xf_tr, yf_tr = _undersample_train(Xf_tr, yf_tr, neg_to_pos_ratio=20, seed=RANDOM_STATE)
        _, p_va = _fit_and_predict_proba(family, Xf_tr, yf_tr, X_all[va_m])
        thr_f = float(np.quantile(p_va, 0.98))
        mf = compute_binary_metrics(y_train[va_m], p_va, thr_f)
        chrono_results.append({
            "fold": label,
            "train_rows": int(tr_m.sum()),
            "val_rows": int(va_m.sum()),
            "val_pos": int(np.sum(y_train[va_m] == 1)),
            "pr_auc": mf["pr_auc"],
            "roc_auc": mf["roc_auc"],
            "recall_at_2pct": mf["recall"],
        })

    # 2. User-group-disjoint 5-fold CV
    sgkf = StratifiedGroupKFold(n_splits=5)
    grp_results = []
    for fold_i, (tr_i, va_i) in enumerate(sgkf.split(X_all, y_train, groups=users), start=1):
        # Verify strictly zero user overlap
        assert len(set(users[tr_i]) & set(users[va_i])) == 0
        if np.sum(y_train[va_i] == 1) == 0:
            continue
        Xf_tr, yf_tr = X_all[tr_i], y_train[tr_i]
        if sampling == "undersample_20to1":
            Xf_tr, yf_tr = _undersample_train(Xf_tr, yf_tr, neg_to_pos_ratio=20, seed=RANDOM_STATE + fold_i)
        _, p_va = _fit_and_predict_proba(family, Xf_tr, yf_tr, X_all[va_i])
        thr_g = float(np.quantile(p_va, 0.98))
        mg = compute_binary_metrics(y_train[va_i], p_va, thr_g)
        grp_results.append({
            "fold": fold_i,
            "val_rows": int(len(va_i)),
            "val_pos": int(np.sum(y_train[va_i] == 1)),
            "val_pos_users": int(len(np.unique(users[va_i][y_train[va_i] == 1]))),
            "pr_auc": mg["pr_auc"],
            "roc_auc": mg["roc_auc"],
            "recall_at_2pct": mg["recall"],
        })

    return {
        "chrono_expanding_folds": chrono_results,
        "chrono_mean_pr_auc": round(float(np.mean([r["pr_auc"] for r in chrono_results])), 6) if chrono_results else 0.0,
        "chrono_mean_roc_auc": round(float(np.mean([r["roc_auc"] for r in chrono_results])), 6) if chrono_results else 0.0,
        "user_group_5fold": grp_results,
        "user_group_mean_pr_auc": round(float(np.mean([r["pr_auc"] for r in grp_results])), 6) if grp_results else 0.0,
        "user_group_mean_roc_auc": round(float(np.mean([r["roc_auc"] for r in grp_results])), 6) if grp_results else 0.0,
        "user_group_mean_recall_at_2pct": round(float(np.mean([r["recall_at_2pct"] for r in grp_results])), 6) if grp_results else 0.0,
    }


def run_supervised_experiments() -> dict[str, Any]:
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    schema = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))
    feature_configs = build_feature_configs(schema)
    target_prim_col = schema["target_columns"]["primary_binary_target"]

    print("Feature configurations:", {k: len(v) for k, v in feature_configs.items()})

    # Load train & validation ONLY (test.parquet is NOT loaded during selection/tuning!)
    train_raw = pd.read_parquet(TRAIN_PARQUET)
    val_raw = pd.read_parquet(VAL_PARQUET)

    # Exclude insider == -1 from primary supervised training & primary validation
    tr_mask = train_raw[target_prim_col].to_numpy(dtype=np.int8) >= 0
    va_mask = val_raw[target_prim_col].to_numpy(dtype=np.int8) >= 0
    train_df = train_raw.loc[tr_mask].reset_index(drop=True)
    val_df = val_raw.loc[va_mask].reset_index(drop=True)
    y_train = train_df[target_prim_col].to_numpy(dtype=np.int8)
    y_val = val_df[target_prim_col].to_numpy(dtype=np.int8)

    print(
        f"Primary supervised splits (excl. insider==-1): "
        f"train={len(train_df):,} (pos={int(y_train.sum())}), "
        f"val={len(val_df):,} (pos={int(y_val.sum())})"
    )

    # Train-only collinearity audit on no_tenure_179
    collin_audit = _train_collinearity_audit(train_df, feature_configs["no_tenure_179"])
    print("Train-only collinearity audit (no_tenure_179):", collin_audit)

    # Candidate matrix (compact, diverse, computationally reasonable for Windows laptop)
    experiments: list[tuple[str, str, str]] = [
        # Core 4 families x class_weight on no_tenure_179
        ("logreg", "class_weight", "no_tenure_179"),
        ("random_forest", "class_weight", "no_tenure_179"),
        ("hist_gb", "class_weight", "no_tenure_179"),
        ("extra_trees", "class_weight", "no_tenure_179"),
        # Feature configuration ablations (with hist_gb and logreg)
        ("hist_gb", "class_weight", "current_day_70"),
        ("hist_gb", "class_weight", "exfil_compact"),
        ("hist_gb", "class_weight", "hist_dev_and_rolling"),
        ("logreg", "class_weight", "exfil_compact"),
        ("random_forest", "class_weight", "exfil_compact"),
        ("random_forest", "class_weight", "hist_dev_and_rolling"),
        # Moderate training-only majority undersampling (20:1) comparison
        ("hist_gb", "undersample_20to1", "no_tenure_179"),
        ("hist_gb", "undersample_20to1", "exfil_compact"),
        ("random_forest", "undersample_20to1", "no_tenure_179"),
        ("logreg", "undersample_20to1", "no_tenure_179"),
    ]

    val_X_cache = {k: val_df[v].to_numpy(dtype=np.float32) for k, v in feature_configs.items()}
    tr_X_cache = {k: train_df[v].to_numpy(dtype=np.float32) for k, v in feature_configs.items()}

    results: list[dict[str, Any]] = []
    fitted_estimators: dict[str, Any] = {}

    for family, sampling, fs_name in experiments:
        cols = feature_configs[fs_name]
        name = f"{family}__{sampling}__{fs_name}"
        t_f0 = time.perf_counter()

        X_tr, y_tr = tr_X_cache[fs_name], y_train
        if sampling == "undersample_20to1":
            X_tr, y_tr = _undersample_train(X_tr, y_tr, neg_to_pos_ratio=20, seed=RANDOM_STATE)

        est, p_val = _fit_and_predict_proba(family, X_tr, y_tr, val_X_cache[fs_name])
        fit_sec = time.perf_counter() - t_f0

        budgets = evaluate_alert_budgets(y_val, p_val)
        bmap = {b["target_alert_budget_pct"]: b for b in budgets}
        thr, m_op, thr_rule = select_recall_aware_threshold(y_val, p_val)

        # Unique positive users detected on validation at operating threshold
        val_pos_mask = y_val == 1
        val_pos_users = np.unique(val_df.loc[val_pos_mask, "user"].to_numpy(dtype=np.int64))
        val_flagged = p_val >= thr
        val_det_users = np.unique(val_df.loc[val_pos_mask & val_flagged, "user"].to_numpy(dtype=np.int64))

        fitted_estimators[name] = est
        row = {
            "model_name": name,
            "family": family,
            "sampling": sampling,
            "feature_set": fs_name,
            "n_features": len(cols),
            "train_rows_used": int(len(X_tr)),
            "train_pos_used": int(np.sum(y_tr == 1)),
            "fit_seconds": round(fit_sec, 2),
            "val_pr_auc": m_op["pr_auc"],
            "val_roc_auc": m_op["roc_auc"],
            "val_r_at_1pct": bmap[1.0]["recall"],
            "val_r_at_2pct": bmap[2.0]["recall"],
            "val_r_at_5pct": bmap[5.0]["recall"],
            "val_p_at_2pct": bmap[2.0]["precision"],
            "val_p_at_5pct": bmap[5.0]["precision"],
            "val_op_thr": round(thr, 6),
            "val_op_rule": thr_rule,
            "val_op_precision": m_op["precision"],
            "val_op_recall": m_op["recall"],
            "val_op_f1": m_op["f1_score"],
            "val_op_fpr": m_op["false_positive_rate"],
            "val_op_alerts_per_1k": m_op["alerts_per_1000_user_days"],
            "val_op_pos_users_detected": int(len(val_det_users)),
            "val_op_pos_users_total": int(len(val_pos_users)),
        }
        results.append(row)
        print(
            f"  [{name}] fit={fit_sec:.1f}s | val PR-AUC={m_op['pr_auc']:.4f} | "
            f"ROC-AUC={m_op['roc_auc']:.4f} | R@1/2/5%={bmap[1.0]['recall']:.3f}/{bmap[2.0]['recall']:.3f}/{bmap[5.0]['recall']:.3f} | "
            f"op F1={m_op['f1_score']:.4f} (P={m_op['precision']:.3f}, R={m_op['recall']:.3f}, {m_op['alerts_per_1000_user_days']:.1f}/1k)"
        )

    # Rank strictly by VALIDATION primary PR-AUC (tie-break by R@2%, R@5%)
    results_sorted = sorted(
        results,
        key=lambda r: (r["val_pr_auc"], r["val_r_at_2pct"], r["val_r_at_5pct"]),
        reverse=True,
    )
    winner = results_sorted[0]
    w_name = winner["model_name"]
    w_family = winner["family"]
    w_sampling = winner["sampling"]
    w_fs_name = winner["feature_set"]
    w_cols = feature_configs[w_fs_name]
    w_est = fitted_estimators[w_name]

    print(f"\n>>> BEST VALIDATED SUPERVISED MODEL: {w_name} | PR-AUC={winner['val_pr_auc']:.4f} | ROC-AUC={winner['val_roc_auc']:.4f}")

    # Run inner chronological dev folds + user-group-disjoint 5-fold CV for the TOP 2 distinct model families
    top_cv_candidates: list[dict[str, str]] = []
    seen_families: set[str] = set()
    for r in results_sorted:
        if r["family"] not in seen_families and len(top_cv_candidates) < 2:
            top_cv_candidates.append(r)
            seen_families.add(r["family"])

    cv_summaries: dict[str, Any] = {}
    for r in top_cv_candidates:
        cname = r["model_name"]
        print(f"Running internal chrono + user-group-disjoint 5-fold CV for {cname}...")
        cv_summaries[cname] = _run_dev_cv(
            r["family"], r["sampling"], train_df, y_train, feature_configs[r["feature_set"]],
        )
        print(
            f"  -> Chrono mean PR-AUC={cv_summaries[cname]['chrono_mean_pr_auc']:.4f} | "
            f"User-disjoint 5-fold mean PR-AUC={cv_summaries[cname]['user_group_mean_pr_auc']:.4f}, "
            f"ROC-AUC={cv_summaries[cname]['user_group_mean_roc_auc']:.4f}, "
            f"R@2%={cv_summaries[cname]['user_group_mean_recall_at_2pct']:.3f}"
        )

    # Save best supervised model
    joblib.dump(w_est, SUP_MODEL_PATH, compress=3)

    # Top feature importances / coefficients (for honest interpretability)
    feature_importance_top20: list[dict[str, Any]] = []
    if w_family in ("random_forest", "extra_trees"):
        imps = w_est.feature_importances_
        order = np.argsort(-imps)[:20]
        feature_importance_top20 = [
            {"feature": w_cols[int(i)], "importance": round(float(imps[int(i)]), 6), "method": "mdi_gini_importance"}
            for i in order
        ]
    elif w_family == "logreg":
        coefs = w_est.named_steps["clf"].coef_[0]
        order = np.argsort(-np.abs(coefs))[:20]
        feature_importance_top20 = [
            {"feature": w_cols[int(i)], "coef": round(float(coefs[int(i)]), 6), "method": "standardized_logreg_coef"}
            for i in order
        ]

    sup_meta: dict[str, Any] = {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "random_state": RANDOM_STATE,
        "selected_supervised_model": winner,
        "feature_set_name": w_fs_name,
        "feature_count": len(w_cols),
        "feature_order": w_cols,
        "score_direction": "higher_is_more_suspicious (predict_proba[:, 1])",
        "excluded_insider_neg1_in_training": True,
        "config_b_leakf_hackf_used": False,
        "tenure_features_used": False,
        "smote_used": False,
        "collinearity_audit_train_no_tenure_179": collin_audit,
        "feature_config_counts": {k: len(v) for k, v in feature_configs.items()},
        "all_candidate_results_validation": results_sorted,
        "development_cv_summaries": cv_summaries,
        "top20_feature_importance_if_available": feature_importance_top20,
        "dependency_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    SUP_META_PATH.write_text(json.dumps(sup_meta, indent=2), encoding="utf-8")
    print(f"Saved {SUP_MODEL_PATH} and {SUP_META_PATH} in {sup_meta['runtime_seconds']:.2f}s.")
    return sup_meta


if __name__ == "__main__":
    run_supervised_experiments()

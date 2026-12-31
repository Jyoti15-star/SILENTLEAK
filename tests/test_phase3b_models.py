"""
SILENTLEAK - Phase 3B Automated Tests: Model Inference, Leakage & Preservation Checks
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_engineering import is_leak_or_hack_col, is_opaque_encoded_col

P3_MODEL = PROJECT_ROOT / "models" / "isolation_forest.joblib"
P3_META = PROJECT_ROOT / "models" / "behavioral_model_metadata.json"
P3_METRICS = PROJECT_ROOT / "reports" / "model_metrics.json"

SUP_MODEL = PROJECT_ROOT / "models" / "supervised_behavioral.joblib"
SUP_META = PROJECT_ROOT / "models" / "supervised_metadata.json"
HYB_META = PROJECT_ROOT / "models" / "hybrid_metadata.json"
VAL_PARQUET = PROJECT_ROOT / "data" / "processed" / "validation.parquet"
SCHEMA_JSON = PROJECT_ROOT / "reports" / "feature_schema.json"


def _require_p3b() -> None:
    for p in (SUP_MODEL, SUP_META, HYB_META, VAL_PARQUET, SCHEMA_JSON):
        if not p.exists():
            pytest.skip(f"Phase 3B artifact missing: {p}")


def test_phase3_artifacts_preserved_unchanged() -> None:
    assert P3_MODEL.exists() and P3_META.exists() and P3_METRICS.exists()
    p3m = json.loads(P3_METRICS.read_text(encoding="utf-8"))
    # Confirm original frozen Phase 3 IF metrics were NOT overwritten
    assert p3m["test_frozen"]["primary_excluding_neg1"]["tp"] == 0
    assert p3m["test_frozen"]["primary_excluding_neg1"]["fp"] == 44


def test_supervised_model_allowlist_hygiene_and_leakage_guards() -> None:
    _require_p3b()
    meta = json.loads(SUP_META.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))

    assert meta["excluded_insider_neg1_in_training"] is True
    assert meta["config_b_leakf_hackf_used"] is False
    assert meta["tenure_features_used"] is False
    assert meta["smote_used"] is False

    tenure_cols = {
        c for c, info in schema["feature_descriptions"].items()
        if info["category"] == "history_availability"
    }
    forbidden = (
        set(schema["metadata_columns"])
        | set(schema["excluded_static_context_columns"])
        | {"target_binary_primary", "target_binary_incl_neg1"}
        | tenure_cols
    )
    f_order = meta["feature_order"]
    assert len(f_order) == meta["feature_count"]
    for col in f_order:
        assert col not in forbidden, f"Forbidden column in supervised model: {col}"
        assert not is_leak_or_hack_col(col), f"leakf/hackf leaked: {col}"
        assert not is_opaque_encoded_col(col), f"Opaque column leaked: {col}"


def test_supervised_and_hybrid_deterministic_finite_inference() -> None:
    _require_p3b()
    sup_model = joblib.load(SUP_MODEL)
    sup_meta = json.loads(SUP_META.read_text(encoding="utf-8"))
    if_model = joblib.load(P3_MODEL)
    if_meta = json.loads(P3_META.read_text(encoding="utf-8"))
    hmeta = json.loads(HYB_META.read_text(encoding="utf-8"))

    val_df = pd.read_parquet(VAL_PARQUET).head(256)
    X_sup = val_df[sup_meta["feature_order"]].to_numpy(dtype=np.float32)
    X_if = val_df[if_meta["feature_order"]].to_numpy(dtype=np.float32)

    p1 = sup_model.predict_proba(X_sup)[:, 1]
    p2 = sup_model.predict_proba(X_sup)[:, 1]
    assert np.isfinite(p1).all()
    assert (p1 >= 0.0).all() and (p1 <= 1.0).all()
    np.testing.assert_array_equal(p1, p2)

    # Check train-only normalizer metadata
    assert "train.parquet" in hmeta["train_only_score_normalizers"]["fitted_on"]
    assert "no val/test" in hmeta["train_only_score_normalizers"]["fitted_on"]

    # Check hybrid score computation stays finite and within [0, 1]
    ifs = -if_model.decision_function(X_if)
    if_sc = hmeta["train_only_score_normalizers"]["if_quantile_minmax"]
    sup_sc = hmeta["train_only_score_normalizers"]["supervised_quantile_minmax"]
    n_if = np.clip((ifs - if_sc["low"]) / (if_sc["high"] - if_sc["low"]), 0.0, 1.0)
    n_sup = np.clip((p1 - sup_sc["low"]) / (sup_sc["high"] - sup_sc["low"]), 0.0, 1.0)
    w_if = float(hmeta["fusion_weight_if"])
    hyb = (1.0 - w_if) * n_sup + w_if * n_if
    assert np.isfinite(hyb).all()
    assert (hyb >= 0.0).all() and (hyb <= 1.0).all()

    # Check validation recall is non-zero (avoids Phase 3's 0-recall trap)
    assert hmeta["validation_metrics_primary"]["recall"] > 0.0
    assert "REUSED BENCHMARK" in hmeta["reused_test_benchmark_warning"]

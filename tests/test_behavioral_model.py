"""
SILENTLEAK - Phase 3 Automated Tests: Model Loading, Inference & Explanation Integrity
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

from ml.explain_behavioral import ATTRIBUTION_METHOD, explain_record
from ml.feature_engineering import is_leak_or_hack_col, is_opaque_encoded_col

MODEL_PATH = PROJECT_ROOT / "models" / "isolation_forest.joblib"
META_PATH = PROJECT_ROOT / "models" / "behavioral_model_metadata.json"
TEST_PARQUET = PROJECT_ROOT / "data" / "processed" / "test.parquet"
PRED_PARQUET = PROJECT_ROOT / "data" / "processed" / "test_predictions.parquet"
SCHEMA_PATH = PROJECT_ROOT / "reports" / "feature_schema.json"


def _require_artifacts() -> None:
    for p in (MODEL_PATH, META_PATH, TEST_PARQUET, PRED_PARQUET, SCHEMA_PATH):
        if not p.exists():
            pytest.skip(f"Required artifact not found yet: {p}")


def test_model_loads_and_metadata_is_consistent() -> None:
    _require_artifacts()
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    feature_order = meta["feature_order"]
    assert len(feature_order) == meta["feature_count"]
    assert model.n_features_in_ == meta["feature_count"]
    assert meta["config_b_leakf_hackf_used"] is False
    assert meta["preprocessing_schema_version"] == schema["schema_version"]
    assert "higher_is_more_anomalous" in meta["score_direction"]

    # Ensure zero forbidden/metadata/target/leakf/hackf/opaque columns in feature_order
    forbidden = (
        set(schema["metadata_columns"])
        | set(schema["excluded_static_context_columns"])
        | {"target_binary_primary", "target_binary_incl_neg1"}
    )
    for col in feature_order:
        assert col not in forbidden, f"Forbidden column in model feature_order: {col}"
        assert not is_leak_or_hack_col(col), f"leakf/hackf in primary model: {col}"
        assert not is_opaque_encoded_col(col), f"Opaque column in primary model: {col}"


def test_deterministic_finite_inference_and_threshold_consistency() -> None:
    _require_artifacts()
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    feature_order = meta["feature_order"]
    thr = float(meta["calibrated_threshold"])

    sample_df = pd.read_parquet(TEST_PARQUET).head(256)
    X = sample_df[feature_order].to_numpy(dtype=np.float32)

    s1 = -model.decision_function(X)
    s2 = -model.decision_function(X)
    assert np.isfinite(s1).all(), "Model produced non-finite anomaly scores!"
    np.testing.assert_array_equal(s1, s2)

    # Check saved test_predictions.parquet matches model score direction & threshold
    pred_df = pd.read_parquet(PRED_PARQUET)
    assert len(pred_df) == 61_473
    assert np.isfinite(pred_df["anomaly_score"].to_numpy()).all()
    np.testing.assert_allclose(pred_df["anomaly_score"].head(256).to_numpy(), s1, atol=1e-5)

    expected_alerts = (pred_df["anomaly_score"].to_numpy() >= pred_df["calibrated_threshold"].to_numpy()).astype(np.int8)
    np.testing.assert_array_equal(pred_df["predicted_alert"].to_numpy(dtype=np.int8), expected_alerts)
    assert np.allclose(pred_df["calibrated_threshold"].to_numpy(), thr, atol=1e-6)


def test_heuristic_explainer_outputs_valid_honest_evidence() -> None:
    _require_artifacts()
    test_df = pd.read_parquet(TEST_PARQUET)
    pred_df = pd.read_parquet(PRED_PARQUET)
    top_idx = int(np.argmax(pred_df["anomaly_score"].to_numpy()))
    exp = explain_record(test_df.iloc[top_idx], top_k=5)

    assert exp["attribution_method"] == ATTRIBUTION_METHOD
    assert "NOT mathematically exact" in exp["disclaimer"]
    assert 1 <= len(exp["top_indicators"]) <= 5
    for ind in exp["top_indicators"]:
        assert ind["attribution_method"] == ATTRIBUTION_METHOD
        assert "current_value" in ind and "summary" in ind

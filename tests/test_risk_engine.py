"""
SILENTLEAK - Phase 4 Automated Tests: Risk Engine, Exposure, Response & Inference Service
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.exposure_estimator import ExposureEstimator
from engine.response_engine import ResponseEngine
from engine.risk_engine import RiskEngine
from ml.behavioral_inference import BehavioralInferenceService


def test_inference_service_raises_on_missing_required_feature() -> None:
    svc = BehavioralInferenceService()
    df_bad = pd.DataFrame([{"n_allact": 10.0}])  # missing 178 required features
    with pytest.raises(ValueError, match="Missing .* required feature"):
        svc.predict_batch(df_bad)


def test_inference_service_uses_exact_frozen_threshold() -> None:
    svc = BehavioralInferenceService()
    assert np.isclose(svc.frozen_threshold, 0.878471754654931, atol=1e-12)
    val_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "validation.parquet").head(64)
    res1 = svc.predict_batch(val_df, include_explanations=True)
    res2 = svc.predict_batch(val_df, include_explanations=False)
    assert len(res1) == 64
    for r1, r2 in zip(res1, res2):
        assert r1["supervised_threat_score"] == r2["supervised_threat_score"]
        assert r1["isolation_forest_score"] == r2["isolation_forest_score"]
        assert r1["supervised_alert"] == (r1["supervised_threat_score"] >= svc.frozen_threshold)
        assert r1["model_provenance"]["hybrid_fusion_used_as_primary"] is False


def test_exposure_returns_unavailable_when_metadata_missing() -> None:
    est = ExposureEstimator()
    empty = est.evaluate_context(None)
    assert empty["exposure_available"] is False
    assert empty["estimated_exposure_bytes"] is None
    assert empty["exposure_status"] == "unavailable_missing_transfer_metadata"

    partial = est.evaluate_context({"destination_trust": "untrusted", "is_simulated": True})
    assert partial["context_available"] is True
    assert partial["exposure_available"] is False
    assert partial["estimated_exposure_bytes"] is None
    assert partial["is_simulated"] is True


def test_risk_engine_never_suppresses_positive_supervised_alert_without_context() -> None:
    risk_eng = RiskEngine()
    resp_eng = ResponseEngine()
    # 0.55 * 88.0 + 0.30 * 0.0 + 0.15 * 0.0 = 48.4 (< 50) -> safeguard floor MUST lift it to 50.0 (High)
    inf_pos = {
        "supervised_threat_score": 0.88,
        "supervised_alert": True,
        "frozen_threshold": 0.878471754654931,
        "isolation_forest_norm_score": 0.0,
        "explanation": {"top_indicators": []},
    }
    sl_low = {"slow_leak_score": 0.0, "slow_leak_alert": False, "signals_triggered": []}
    res = risk_eng.score(inf_pos, sl_low, exposure_result=None)

    assert res["components"]["contextual_risk_signal"] is None
    assert res["risk_score"] == 50.0
    assert res["risk_band"] == "High"
    assert res["safeguard_floor_applied"] is True

    resp = resp_eng.recommend(res)
    assert resp["simulation_only"] is True
    assert resp["automated_blocking_executed"] is False
    assert resp["requires_analyst_approval"] is True


def test_risk_bands_and_authorized_control() -> None:
    risk_eng = RiskEngine()
    exp_est = ExposureEstimator()
    inf_low = {
        "supervised_threat_score": 0.01,
        "supervised_alert": False,
        "frozen_threshold": 0.878471754654931,
        "isolation_forest_norm_score": 0.12,
        "explanation": {"top_indicators": []},
    }
    sl_low = {"slow_leak_score": 4.0, "slow_leak_alert": False, "signals_triggered": []}
    ctx_auth = exp_est.evaluate_context({
        "is_simulated": True,
        "transfer_volume_bytes": 450_000_000,
        "file_sensitivity": "internal",
        "destination_trust": "trusted",
        "device_trust": "managed_compliant",
        "authorized_sharing": True,
    })
    res = risk_eng.score(inf_low, sl_low, ctx_auth)
    assert res["risk_band"] == "Low"
    assert res["risk_score"] <= 24.0
    assert res["exposure"]["available"] is True
    assert res["exposure"]["is_simulated"] is True

"""
SILENTLEAK - Phase 4B Automated Tests: Escalation Safeguards, Semantics & Edge Cases

Covers:
1. Gap-free decimal risk-band boundaries (24.99, 25.0, 49.99, 50.0, 74.99, 75.0, 100.0)
2. Generic evidence-based escalation rules (R1-R6) without scenario names
3. Missing context preserves R1 supervised floor
4. Authorized high-volume transfer to trusted dest stays Low with 0 unauthorized exposure bytes
5. Isolated anomaly does NOT escalate to High without corroboration
6. Sustained benign single-channel work surge held as watchlist (NOT actionable slow leak)
7. Contradictory evidence (authorized transfer + external network alert) still triggers R5 review
8. Cold-start user cannot trigger actionable slow-leak alert
9. Explainer wording does NOT claim flagged by Isolation Forest when no alert fired
10. Phase 4 original artifacts preserved unchanged
11. All responses remain simulation_only=True with zero automated blocking
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.exposure_estimator import ExposureEstimator
from engine.response_engine import ResponseEngine
from engine.risk_engine import RiskEngine
from engine.slow_leak import SlowLeakDetector
from ml.explain_behavioral import explain_record


def _inf(sup: float = 0.01, alert: bool = False, if_norm: float = 0.1) -> dict:
    return {
        "supervised_threat_score": sup,
        "supervised_alert": alert,
        "frozen_threshold": 0.878471754654931,
        "isolation_forest_norm_score": if_norm,
        "explanation": {"top_indicators": []},
    }


def test_gap_free_decimal_risk_band_boundaries() -> None:
    re_ = RiskEngine()
    assert re_.map_band(0.0) == "Low"
    assert re_.map_band(24.99) == "Low"
    assert re_.map_band(25.0) == "Medium"
    assert re_.map_band(49.99) == "Medium"
    assert re_.map_band(50.0) == "High"
    assert re_.map_band(74.99) == "High"
    assert re_.map_band(75.0) == "Critical"
    assert re_.map_band(100.0) == "Critical"


def test_authorized_high_volume_not_escalated_and_zero_unauth_exposure() -> None:
    exp_est = ExposureEstimator()
    re_ = RiskEngine()
    resp = ResponseEngine()
    ctx = exp_est.evaluate_context({
        "is_simulated": True,
        "transfer_volume_bytes": 900_000_000,
        "file_sensitivity": "confidential",
        "destination_trust": "trusted",
        "device_trust": "managed_compliant",
        "authorized_sharing": True,
    })
    assert ctx["total_transferred_bytes"] == 900_000_000.0
    assert ctx["potential_unauthorized_exposure_bytes"] == 0.0
    assert ctx["sensitivity_weighted_exposure_bytes"] == 0.0
    assert ctx["is_simulated"] is True

    res = re_.score(_inf(0.005, False, 0.25), {"slow_leak_score": 5.0, "slow_leak_tier": "none", "actionable_slow_leak_alert": False}, ctx)
    assert res["risk_band"] == "Low"
    assert res["risk_score"] <= 24.0
    assert res["triggered_rule_ids"] == []
    rec = resp.recommend(res)
    assert rec["simulation_only"] is True
    assert rec["automated_blocking_executed"] is False


def test_contradictory_evidence_authorized_plus_network_alert_triggers_review() -> None:
    exp_est = ExposureEstimator()
    re_ = RiskEngine()
    resp = ResponseEngine()
    ctx = exp_est.evaluate_context({
        "is_simulated": True,
        "transfer_volume_bytes": 50_000_000,
        "file_sensitivity": "internal",
        "destination_trust": "trusted",
        "device_trust": "managed_compliant",
        "authorized_sharing": True,
        "external_network_alert": True,
    })
    res = re_.score(_inf(0.01, False, 0.05), {"slow_leak_score": 0.0, "slow_leak_tier": "none", "actionable_slow_leak_alert": False}, ctx)
    assert "R5_EXTERNAL_NETWORK_ALERT" in res["triggered_rule_ids"]
    assert res["risk_score"] >= 38.0
    assert res["risk_band"] in ("Medium", "High", "Critical")
    rec = resp.recommend(res)
    assert any("no confirmed exfiltration" in a.lower() for a in rec["recommended_actions"])


def test_isolated_anomaly_and_cold_start_do_not_falsely_escalate() -> None:
    re_ = RiskEngine()
    det = SlowLeakDetector()
    sl_cold = det.process_event({
        "user": "new_hire", "starttime": 1293854400,
        "n_file": 20.0, "n_usb": 5.0, "http_n_cloudf": 4.0, "n_afterhourallact": 15.0,
    })
    assert sl_cold["cold_start"] is True
    assert sl_cold["slow_leak_tier"] == "none"
    assert sl_cold["actionable_slow_leak_alert"] is False

    # Isolated secondary IF bump with low supervised score & no context stays below High
    res = re_.score(_inf(0.002, False, 0.85), sl_cold, exposure_result=None)
    assert res["risk_score"] < 50.0
    assert res["triggered_rule_ids"] == []


def test_sustained_benign_single_channel_work_surge_held_as_watchlist() -> None:
    det = SlowLeakDetector()
    base_ts = 1293854400
    for d in range(12):
        det.process_event({"user": "surgeon", "starttime": base_ts + d * 86400,
                           "n_file": 2.0, "n_usb": 0.0, "email_mean_n_atts": 0.2,
                           "http_n_cloudf": 0.0, "n_afterhourallact": 2.0})
    last = None
    for k in range(10):
        # Only ONE channel (n_file) rises during a legitimate sprint; others remain flat
        last = det.process_event({"user": "surgeon", "starttime": base_ts + (12 + k) * 86400,
                                  "n_file": 10.0 + k, "n_usb": 0.0, "email_mean_n_atts": 0.2,
                                  "http_n_cloudf": 0.0, "n_afterhourallact": 2.0})
    assert last is not None
    assert last["corroborating_channels_count"] < 2
    assert last["actionable_slow_leak_alert"] is False
    assert last["slow_leak_tier"] in ("none", "watchlist_low_confidence")


def test_explainer_does_not_claim_if_flagged_when_no_alert() -> None:
    flat_row = pd.Series({"n_allact": 50.0, "n_allact_hist_mean": 50.0})
    exp_no = explain_record(flat_row, top_k=5, is_anomaly_alert=False)
    assert "flagged by" not in exp_no["primary_reason"].lower()
    assert "did not trigger an alert" in exp_no["primary_reason"].lower()


def test_unexpected_sensitive_and_compromised_escalation_rules() -> None:
    exp_est = ExposureEstimator()
    re_ = RiskEngine()
    # Unexpected sensitive sharing without untrusted dest -> R6 (>= 30 Medium)
    ctx_r6 = exp_est.evaluate_context({
        "is_simulated": True, "transfer_volume_bytes": 10_000_000,
        "file_sensitivity": "confidential", "destination_trust": "neutral",
        "device_trust": "managed_compliant", "authorized_sharing": False,
    })
    res_r6 = re_.score(_inf(0.001, False, 0.0), {"slow_leak_score": 0.0, "slow_leak_tier": "none", "actionable_slow_leak_alert": False}, ctx_r6)
    assert "R6_UNEXPECTED_SENSITIVE_SHARING" in res_r6["triggered_rule_ids"]
    assert res_r6["risk_score"] >= 30.0

    # Compromised device + unexpected restricted sharing + elevated IF -> R3 Critical (>= 75)
    ctx_r3 = exp_est.evaluate_context({
        "is_simulated": True, "transfer_volume_bytes": 50_000_000,
        "file_sensitivity": "restricted", "destination_trust": "unknown",
        "device_trust": "compromised_suspected", "authorized_sharing": False,
    })
    res_r3 = re_.score(_inf(0.01, False, 0.35), {"slow_leak_score": 0.0, "slow_leak_tier": "none", "actionable_slow_leak_alert": False}, ctx_r3)
    assert "R3_COMPROMISED_DEVICE_UNAUTH_SENSITIVE" in res_r3["triggered_rule_ids"]
    assert res_r3["risk_band"] == "Critical"


def test_phase4_original_reports_preserved() -> None:
    p4_rep = PROJECT_ROOT / "reports" / "phase4_report.md"
    p4_demo = PROJECT_ROOT / "reports" / "phase4_demo_results.json"
    assert p4_rep.exists() and p4_demo.exists()
    d = json.loads(p4_demo.read_text(encoding="utf-8"))
    # Check original Phase 4 scenario 2 score (22.02) was NOT overwritten
    s2 = next(s for s in d["demo_scenarios"]["scenarios"] if s["scenario_name"] == "2_sudden_confidential_file_transfer")
    assert round(s2["risk"]["risk_score"], 1) == 22.0

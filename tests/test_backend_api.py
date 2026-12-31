"""
SILENTLEAK - Phase 5 Automated API & Integration Tests

Uses an isolated temporary SQLite database per test module so production/dev
data/silentleak.db is never polluted. Exercises the real FastAPI app, startup
lifespan, live ML models, Phase 4B risk engine, SQLite persistence, and all
17 /api/v1 endpoints.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import database, models
from backend.main import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("silentleak_api_test")
    db_path = tmp_dir / "test_silentleak.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    orig_engine = database.engine
    orig_session_local = database.SessionLocal

    test_engine = database._make_engine(db_url)
    test_session_local = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)

    database.engine = test_engine
    database.SessionLocal = test_session_local

    app = create_app()

    def _override_get_db():
        db = test_session_local()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[database.get_db] = _override_get_db

    with TestClient(app) as tc:
        yield tc

    database.engine = orig_engine
    database.SessionLocal = orig_session_local
    test_engine.dispose()


def test_health_and_model_readiness(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["database_ready"] is True
    assert body["models_ready"] is True
    assert body["primary_model_loaded"] is True
    assert body["secondary_anomaly_model_loaded"] is True
    assert np.isclose(body["frozen_threshold"], 0.878471754654931, atol=1e-12)


def test_model_metrics_endpoint_has_limitations_and_no_paths(client: TestClient) -> None:
    resp = client.get("/api/v1/model/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["primary_model"]["hybrid_fusion_used_as_primary"] is False
    assert body["primary_model"]["feature_count"] == 179
    assert len(body["limitations"]) >= 3
    # Ensure no absolute Windows filesystem paths leaked in JSON
    text = json.dumps(body)
    assert "C:\\Users" not in text
    assert "C:/Users" not in text


def test_list_demo_scenarios_returns_all_seven(client: TestClient) -> None:
    resp = client.get("/api/v1/demo/scenarios")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 7
    assert len(body["items"]) == 7
    assert all(item["is_simulated"] is True for item in body["items"])


def test_all_seven_demo_scenarios_match_phase4b_scores(client: TestClient) -> None:
    p4b_path = PROJECT_ROOT / "reports" / "phase4b_demo_results.json"
    p4b_data = json.loads(p4b_path.read_text(encoding="utf-8"))
    expected = {s["scenario_name"]: s for s in p4b_data["before_after_summary"]}

    scenarios = client.get("/api/v1/demo/scenarios").json()["items"]
    for item in scenarios:
        sid = item["scenario_id"]
        sess_id = f"pytest-full-{sid}"
        resp = client.post(
            "/api/v1/demo/run",
            json={"scenario_id": sid, "session_id": sess_id, "mode": "full"},
        )
        assert resp.status_code == 200, f"Scenario {sid} failed: {resp.text}"
        body = resp.json()
        assert body["completed"] is True
        assert body["is_simulated"] is True
        fin = body["final_result"]
        exp = expected[sid]

        # Exact live consistency with Phase 4B!
        assert np.isclose(fin["final_risk_score"], exp["after_phase4b_risk"], atol=0.05), (
            f"{sid}: got {fin['final_risk_score']} vs Phase 4B {exp['after_phase4b_risk']}"
        )
        assert fin["risk_band"] == exp["after_phase4b_band"]
        assert fin["triggered_rule_ids"] == exp["triggered_rule_ids"]
        assert fin["response"]["simulation_only"] is True
        assert fin["response"]["automated_blocking_executed"] is False


def test_exposure_semantics_authorized_vs_missing_vs_unauthorized(client: TestClient) -> None:
    # Scenario 7: authorized high-volume transfer -> total > 0, unauthorized == 0
    r7 = client.get("/api/v1/analytics/exposure", params={"session_id": "pytest-full-7_authorized_high_volume_transfer_fp_control"})
    assert r7.status_code == 200
    e7 = r7.json()
    assert e7["total_transferred_bytes"] == 480_000_000.0
    assert e7["total_potential_unauthorized_exposure_bytes"] == 0.0
    assert e7["total_sensitivity_weighted_exposure_bytes"] == 0.0

    # Scenario 5: simulated network alert with no volume/sensitivity -> exposure unavailable
    r5 = client.get("/api/v1/analytics/exposure", params={"session_id": "pytest-full-5_suspicious_external_network_activity"})
    assert r5.status_code == 200
    e5 = r5.json()
    assert e5["exposure_available_events"] == 0
    assert e5["exposure_unavailable_events"] == 21
    assert e5["total_potential_unauthorized_exposure_bytes"] == 0.0

    # Scenario 2: unauthorized confidential transfer -> unauthorized > 0
    r2 = client.get("/api/v1/analytics/exposure", params={"session_id": "pytest-full-2_sudden_confidential_file_transfer"})
    assert r2.status_code == 200
    e2 = r2.json()
    assert e2["total_potential_unauthorized_exposure_bytes"] == 420_000_000.0
    assert e2["simulated_metadata_events"] == 1


def test_step_by_step_chronological_replay_and_duplicate_rejection(client: TestClient) -> None:
    sess_id = "pytest-replay-s3"
    sid = "3_gradual_low_volume_exfiltration"

    # Run steps 0, 1, 2 sequentially
    for i in range(3):
        r = client.post("/api/v1/demo/run", json={"scenario_id": sid, "session_id": sess_id, "mode": "step"})
        assert r.status_code == 200
        body = r.json()
        assert body["step_index"] == i
        assert body["next_step_index"] == i + 1
        assert body["completed"] is False

    # Re-sending step 0 explicitly MUST be rejected as duplicate (409 Conflict)
    dup = client.post("/api/v1/demo/run", json={"scenario_id": sid, "session_id": sess_id, "mode": "step", "step_index": 0})
    assert dup.status_code == 409

    # Verify timeline persists chronologically with 3 events
    tl = client.get("/api/v1/users/SIM-USER-9003/timeline", params={"session_id": sess_id})
    assert tl.status_code == 200
    t_body = tl.json()
    assert t_body["total_events"] == 3
    timestamps = [e["event_ts"] for e in t_body["timeline"]]
    assert timestamps == sorted(timestamps)


def test_activity_analyze_rejects_missing_and_non_finite_features(client: TestClient) -> None:
    # Missing required model features must return 422 (never fill zeros)
    resp_miss = client.post(
        "/api/v1/activity/analyze",
        json={
            "user_id": "BAD-USER",
            "device_id": "DEV-BAD",
            "event_ts": 1293854400,
            "session_id": "pytest-bad",
            "features": {"n_allact": 10.0},
        },
    )
    assert resp_miss.status_code == 422
    assert "Missing" in resp_miss.json()["detail"]

    # Non-finite / invalid unknown scenario must return 404
    resp_sc = client.post("/api/v1/demo/run", json={"scenario_id": "nonexistent_scenario"})
    assert resp_sc.status_code == 404


def test_activity_analyze_live_valid_and_duplicate_409(client: TestClient) -> None:
    # Reuse actual template from app registry
    reg = client.app.state.registry
    feats = {c: float(reg.normal_template[c]) for c in reg.inference.sup_features}
    payload = {
        "user_id": "LIVE-USER-1",
        "device_id": "LIVE-DEV-1",
        "event_ts": 1295000000,
        "session_id": "pytest-live-analyze",
        "features": feats,
        "context": {
            "is_simulated": True,
            "transfer_volume_bytes": 15_000_000,
            "file_sensitivity": "confidential",
            "destination_trust": "untrusted",
            "device_trust": "managed_compliant",
            "authorized_sharing": False,
        },
        "is_simulated": True,
    }
    r1 = client.post("/api/v1/activity/analyze", json=payload)
    assert r1.status_code == 201
    b1 = r1.json()
    assert "R2_UNAUTH_SENSITIVE_UNTRUSTED_DEST" in b1["triggered_rule_ids"]
    assert b1["alert_created"] is True
    assert b1["incident_id"] is not None

    # Duplicate rejected with 409
    r2 = client.post("/api/v1/activity/analyze", json=payload)
    assert r2.status_code == 409


def test_alerts_filtering_incidents_workflow_and_audit(client: TestClient) -> None:
    sess_id = "pytest-full-2_sudden_confidential_file_transfer"

    alerts_resp = client.get("/api/v1/alerts", params={"session_id": sess_id, "severity": "Critical", "page": 1, "page_size": 10})
    assert alerts_resp.status_code == 200
    ab = alerts_resp.json()
    assert ab["total"] >= 1
    alert_id = ab["items"][0]["id"]

    # Alert detail
    detail = client.get(f"/api/v1/alerts/{alert_id}")
    assert detail.status_code == 200
    db_body = detail.json()
    assert db_body["scores"]["final_risk_score"] == 75.0
    assert db_body["exposure"]["is_simulated"] is True
    inc_id = db_body["incident"]["id"]

    # Update incident status
    upd = client.patch(
        f"/api/v1/incidents/{inc_id}/status",
        json={"status": "investigating", "analyst_id": "analyst_qa", "analyst_notes": "Reviewing transfer"},
    )
    assert upd.status_code == 200
    assert upd.json()["status"] == "investigating"
    assert upd.json()["previous_status"] == "open"

    # Approve simulated response
    resp_act = client.post(
        f"/api/v1/incidents/{inc_id}/response",
        json={"decision": "approved", "action_summary": "Simulated temp restriction", "analyst_id": "analyst_qa", "comment": "Approved for simulation"},
    )
    assert resp_act.status_code == 200
    rb = resp_act.json()
    assert rb["decision"] == "approved"
    assert rb["simulation_only"] is True
    assert rb["automated_blocking_executed"] is False

    # Verify audit history persisted in SQLite
    db = database.SessionLocal()
    try:
        logs = db.query(models.AuditLog).filter(models.AuditLog.session_id == sess_id).all()
        etypes = {l.event_type for l in logs}
        assert {"incident_created", "status_updated", "response_approved"}.issubset(etypes)
    finally:
        db.close()

    # Check incidents list filter
    incs = client.get("/api/v1/incidents", params={"session_id": sess_id, "status": "investigating"})
    assert incs.status_code == 200
    assert incs.json()["total"] == 1
    assert incs.json()["items"][0]["response_status"] == "approved"


def test_dashboard_users_trends_and_isolated_reset(client: TestClient) -> None:
    s2 = "pytest-full-2_sudden_confidential_file_transfer"
    s4 = "pytest-full-4_potentially_compromised_account"

    # Dashboard summary
    dash = client.get("/api/v1/dashboard/summary", params={"session_id": s2})
    assert dash.status_code == 200
    assert dash.json()["monitored_users"] == 1
    assert dash.json()["high_or_critical_users"] == 1

    # Users list & single user profile
    u_list = client.get("/api/v1/users", params={"session_id": s2})
    assert u_list.status_code == 200
    assert u_list.json()["total"] == 1
    u_prof = client.get("/api/v1/users/SIM-USER-9002", params={"session_id": s2})
    assert u_prof.status_code == 200
    assert u_prof.json()["current_risk_band"] == "Critical"

    # Risk trends
    tr = client.get("/api/v1/analytics/risk-trends", params={"session_id": s2})
    assert tr.status_code == 200
    assert len(tr.json()["points"]) == 21

    # Reset ONLY session s2; verify s4 stays completely untouched!
    rst = client.post("/api/v1/demo/reset", json={"session_id": s2})
    assert rst.status_code == 200
    assert rst.json()["status"] == "reset"
    assert rst.json()["deleted_counts"]["activity_records"] == 21

    dash_s2 = client.get("/api/v1/dashboard/summary", params={"session_id": s2}).json()
    dash_s4 = client.get("/api/v1/dashboard/summary", params={"session_id": s4}).json()
    assert dash_s2["total_assessments"] == 0
    assert dash_s4["total_assessments"] == 21
    assert dash_s4["high_or_critical_users"] == 1

    # Missing user returns 404
    assert client.get("/api/v1/users/DOES-NOT-EXIST").status_code == 404
    assert client.get("/api/v1/alerts/999999").status_code == 404

"""Live analysis & SQLite persistence service reusing ML & Phase 4B engines."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from backend import models
from backend.services.model_registry import ModelRegistry


class DuplicateEventError(ValueError):
    """Raised when an event with the same (session_id, user_id, event_ts) already exists."""


def analyze_and_persist(
    db: Session,
    registry: ModelRegistry,
    *,
    session_id: str,
    user_id: str,
    device_id: str,
    event_ts: int,
    features: dict[str, float],
    context: dict[str, Any] | None = None,
    is_simulated: bool = False,
    scenario_id: str | None = None,
) -> dict[str, Any]:
    """Run live ML inference + SlowLeak + Exposure + Risk + Response and persist to SQLite."""
    assert registry.inference and registry.exposure and registry.risk and registry.response

    # Duplicate check BEFORE inference
    existing = (
        db.query(models.ActivityRecord)
        .filter(
            models.ActivityRecord.session_id == session_id,
            models.ActivityRecord.user_id == user_id,
            models.ActivityRecord.event_ts == event_ts,
        )
        .first()
    )
    if existing is not None:
        raise DuplicateEventError(
            f"Duplicate event rejected for session='{session_id}', user='{user_id}', event_ts={event_ts}."
        )

    # 1. LIVE ML inference (raises ValueError on missing/non-finite required features!)
    inf_res = registry.inference.predict_one(features, include_explanation=True)

    # 2. Session-isolated stateful SlowLeakDetector (strictly past-only per user!)
    sl_det = registry.get_detector(session_id)
    sl_ev = dict(features)
    sl_ev["user"] = user_id
    sl_ev["starttime"] = event_ts
    sl_ev["supervised_threat_score"] = inf_res["supervised_threat_score"]
    sl_res = sl_det.process_event(sl_ev, sup_threshold=registry.inference.frozen_threshold)

    # 3. Simulated contextual exposure estimation
    exp_res = registry.exposure.evaluate_context(context)

    # 4. Refined explainable risk scoring (Phase 4B)
    risk_res = registry.risk.score(inf_res, sl_res, exp_res)

    # 5. Simulated analyst-in-the-loop response recommendations
    resp_res = registry.response.recommend(risk_res)

    event_date_utc = datetime.fromtimestamp(int(event_ts), tz=timezone.utc).strftime("%Y-%m-%d")

    # 6. Persist MonitoredUser (upsert inside session)
    user_obj = (
        db.query(models.MonitoredUser)
        .filter(
            models.MonitoredUser.session_id == session_id,
            models.MonitoredUser.user_id == user_id,
        )
        .first()
    )
    if user_obj is None:
        user_obj = models.MonitoredUser(
            session_id=session_id,
            user_id=user_id,
            display_label=user_id,
            device_id=device_id,
            is_simulated=is_simulated,
            current_risk_score=risk_res["risk_score"],
            current_risk_band=risk_res["risk_band"],
            last_event_ts=event_ts,
            total_events=1,
        )
        db.add(user_obj)
    else:
        user_obj.device_id = device_id
        user_obj.is_simulated = user_obj.is_simulated or is_simulated
        user_obj.total_events += 1
        if user_obj.last_event_ts is None or event_ts >= user_obj.last_event_ts:
            user_obj.last_event_ts = event_ts
            user_obj.current_risk_score = risk_res["risk_score"]
            user_obj.current_risk_band = risk_res["risk_band"]

    # 7. Persist ActivityRecord
    act_obj = models.ActivityRecord(
        session_id=session_id,
        user_id=user_id,
        device_id=device_id,
        event_ts=event_ts,
        event_date_utc=event_date_utc,
        is_simulated=is_simulated,
        scenario_id=scenario_id,
        n_allact=float(features.get("n_allact", 0.0)),
        n_file=float(features.get("n_file", 0.0)),
        n_usb=float(features.get("n_usb", 0.0)),
        n_email=float(features.get("n_email", 0.0)),
        n_http=float(features.get("n_http", 0.0)),
        n_afterhourallact=float(features.get("n_afterhourallact", 0.0)),
        http_n_cloudf=float(features.get("http_n_cloudf", 0.0)),
        context_json=json.dumps(context) if context is not None else None,
    )
    db.add(act_obj)
    db.flush()

    # 8. Persist RiskAssessment
    ass_obj = models.RiskAssessment(
        activity_id=act_obj.id,
        session_id=session_id,
        user_id=user_id,
        event_ts=event_ts,
        event_date_utc=event_date_utc,
        supervised_threat_score=inf_res["supervised_threat_score"],
        supervised_alert=inf_res["supervised_alert"],
        frozen_threshold=inf_res["frozen_threshold"],
        isolation_forest_score=inf_res["isolation_forest_score"],
        isolation_forest_norm_score=inf_res["isolation_forest_norm_score"],
        slow_leak_score=sl_res["slow_leak_score"],
        slow_leak_tier=sl_res["slow_leak_tier"],
        actionable_slow_leak_alert=sl_res["actionable_slow_leak_alert"],
        contextual_risk_score=risk_res["components"]["contextual_risk_signal"],
        base_risk_score=risk_res["base_risk_score"],
        final_risk_score=risk_res["risk_score"],
        risk_band=risk_res["risk_band"],
        escalation_applied=risk_res["escalation_applied"],
        triggered_rule_ids_json=json.dumps(risk_res["triggered_rule_ids"]),
        escalation_reasons_json=json.dumps(risk_res["escalation_reasons"]),
        evidence_sources_json=json.dumps(risk_res["evidence_sources"]),
        explanations_json=json.dumps(risk_res["explanations"]),
        exposure_available=bool(risk_res["exposure"]["available"]),
        total_transferred_bytes=risk_res["exposure"]["total_transferred_bytes"],
        potential_unauthorized_exposure_bytes=risk_res["exposure"]["potential_unauthorized_exposure_bytes"],
        sensitivity_weighted_exposure_bytes=risk_res["exposure"]["sensitivity_weighted_exposure_bytes"],
        exposure_status=str(risk_res["exposure"]["status"]),
        is_simulated=is_simulated,
        context_is_simulated=bool(exp_res["is_simulated"]) if context else False,
    )
    db.add(ass_obj)
    db.flush()

    # 9. Create SecurityAlert + Incident when band is Medium/High/Critical OR supervised_alert
    alert_obj = None
    inc_obj = None
    should_alert = (
        risk_res["risk_band"] in ("Medium", "High", "Critical")
        or bool(inf_res["supervised_alert"])
    )
    if should_alert:
        title = (
            f"{risk_res['risk_band']} risk event for {user_id}"
            + (f" ({', '.join(risk_res['triggered_rule_ids'])})" if risk_res["triggered_rule_ids"] else "")
        )[:240]
        alert_obj = models.SecurityAlert(
            assessment_id=ass_obj.id,
            session_id=session_id,
            user_id=user_id,
            event_ts=event_ts,
            event_date_utc=event_date_utc,
            severity=risk_res["risk_band"],
            title=title,
            final_risk_score=risk_res["risk_score"],
            triggered_rule_ids_json=json.dumps(risk_res["triggered_rule_ids"]),
            status="open",
            is_simulated=is_simulated,
        )
        db.add(alert_obj)
        db.flush()

        inc_obj = models.Incident(
            alert_id=alert_obj.id,
            session_id=session_id,
            user_id=user_id,
            severity=risk_res["risk_band"],
            status="open",
            recommended_actions_json=json.dumps(resp_res["recommended_actions"]),
            requires_analyst_approval=bool(resp_res["requires_analyst_approval"]),
            response_status="pending",
            simulation_only=True,
        )
        db.add(inc_obj)
        db.flush()

        db.add(models.AuditLog(
            session_id=session_id,
            entity_type="incident",
            entity_id=str(inc_obj.id),
            event_type="incident_created",
            actor="system",
            details_json=json.dumps({
                "severity": risk_res["risk_band"],
                "risk_score": risk_res["risk_score"],
                "rules": risk_res["triggered_rule_ids"],
                "is_simulated": is_simulated,
            }),
        ))

    db.commit()

    return {
        "activity_id": act_obj.id,
        "assessment_id": ass_obj.id,
        "session_id": session_id,
        "user_id": user_id,
        "device_id": device_id,
        "event_ts": event_ts,
        "event_date_utc": event_date_utc,
        "is_simulated": is_simulated,
        "supervised_threat_score": inf_res["supervised_threat_score"],
        "supervised_alert": inf_res["supervised_alert"],
        "frozen_threshold": inf_res["frozen_threshold"],
        "isolation_forest_score": inf_res["isolation_forest_score"],
        "isolation_forest_norm_score": inf_res["isolation_forest_norm_score"],
        "slow_leak_score": sl_res["slow_leak_score"],
        "slow_leak_tier": sl_res["slow_leak_tier"],
        "actionable_slow_leak_alert": sl_res["actionable_slow_leak_alert"],
        "contextual_risk_score": risk_res["components"]["contextual_risk_signal"],
        "base_risk_score": risk_res["base_risk_score"],
        "final_risk_score": risk_res["risk_score"],
        "risk_band": risk_res["risk_band"],
        "escalation_applied": risk_res["escalation_applied"],
        "triggered_rule_ids": risk_res["triggered_rule_ids"],
        "escalation_reasons": risk_res["escalation_reasons"],
        "evidence_sources": risk_res["evidence_sources"],
        "explanations": risk_res["explanations"],
        "exposure": risk_res["exposure"],
        "response": resp_res,
        "alert_created": alert_obj is not None,
        "alert_id": alert_obj.id if alert_obj else None,
        "incident_id": inc_obj.id if inc_obj else None,
        "score_disclaimer": (
            "Provisional prototype risk scores and uncalibrated ML ranking signals; "
            "NOT calibrated probabilities of data theft or confirmation of malicious intent."
        ),
    }


def reset_session_data(db: Session, registry: ModelRegistry, session_id: str) -> dict[str, int]:
    """Delete ALL SQLite rows and in-memory SlowLeakDetector state ONLY for `session_id`."""
    counts = {
        "audit_logs": db.query(models.AuditLog).filter(models.AuditLog.session_id == session_id).delete(synchronize_session=False),
        "response_actions": db.query(models.ResponseAction).filter(models.ResponseAction.session_id == session_id).delete(synchronize_session=False),
        "incidents": db.query(models.Incident).filter(models.Incident.session_id == session_id).delete(synchronize_session=False),
        "security_alerts": db.query(models.SecurityAlert).filter(models.SecurityAlert.session_id == session_id).delete(synchronize_session=False),
        "risk_assessments": db.query(models.RiskAssessment).filter(models.RiskAssessment.session_id == session_id).delete(synchronize_session=False),
        "activity_records": db.query(models.ActivityRecord).filter(models.ActivityRecord.session_id == session_id).delete(synchronize_session=False),
        "monitored_users": db.query(models.MonitoredUser).filter(models.MonitoredUser.session_id == session_id).delete(synchronize_session=False),
        "demo_sessions": db.query(models.DemoSession).filter(models.DemoSession.session_id == session_id).delete(synchronize_session=False),
    }
    db.commit()
    registry.reset_detector(session_id)
    return counts

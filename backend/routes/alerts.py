"""Filterable, paginated security alerts endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend import models
from backend.database import get_db

router = APIRouter(tags=["Alerts"])


@router.get("/alerts")
def list_alerts(
    session_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    status: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> dict:
    q = db.query(models.SecurityAlert)
    if session_id:
        q = q.filter(models.SecurityAlert.session_id == session_id)
    if user_id:
        q = q.filter(models.SecurityAlert.user_id == user_id)
    if severity:
        q = q.filter(models.SecurityAlert.severity == severity)
    if status:
        q = q.filter(models.SecurityAlert.status == status)

    total = q.count()
    items = (
        q.order_by(models.SecurityAlert.event_ts.desc(), models.SecurityAlert.final_risk_score.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [
            {
                "id": a.id,
                "assessment_id": a.assessment_id,
                "session_id": a.session_id,
                "user_id": a.user_id,
                "event_ts": a.event_ts,
                "event_date_utc": a.event_date_utc,
                "severity": a.severity,
                "title": a.title,
                "final_risk_score": a.final_risk_score,
                "triggered_rule_ids": json.loads(a.triggered_rule_ids_json),
                "status": a.status,
                "is_simulated": a.is_simulated,
                "incident_id": a.incident.id if a.incident else None,
            }
            for a in items
        ],
    }


@router.get("/alerts/{alert_id}")
def get_alert_detail(alert_id: int, db: Session = Depends(get_db)) -> dict:
    alert = db.query(models.SecurityAlert).filter(models.SecurityAlert.id == alert_id).first()
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")

    ass = alert.assessment
    inc = alert.incident
    return {
        "id": alert.id,
        "session_id": alert.session_id,
        "user_id": alert.user_id,
        "event_ts": alert.event_ts,
        "event_date_utc": alert.event_date_utc,
        "severity": alert.severity,
        "title": alert.title,
        "status": alert.status,
        "is_simulated": alert.is_simulated,
        "scores": {
            "supervised_threat_score": ass.supervised_threat_score,
            "supervised_alert": ass.supervised_alert,
            "frozen_threshold": ass.frozen_threshold,
            "isolation_forest_score": ass.isolation_forest_score,
            "isolation_forest_norm_score": ass.isolation_forest_norm_score,
            "slow_leak_score": ass.slow_leak_score,
            "slow_leak_tier": ass.slow_leak_tier,
            "actionable_slow_leak_alert": ass.actionable_slow_leak_alert,
            "contextual_risk_score": ass.contextual_risk_score,
            "base_risk_score": ass.base_risk_score,
            "final_risk_score": ass.final_risk_score,
            "risk_band": ass.risk_band,
        },
        "escalation_applied": ass.escalation_applied,
        "triggered_rule_ids": json.loads(ass.triggered_rule_ids_json),
        "escalation_reasons": json.loads(ass.escalation_reasons_json),
        "evidence_sources": json.loads(ass.evidence_sources_json),
        "explanations": json.loads(ass.explanations_json),
        "exposure": {
            "available": ass.exposure_available,
            "total_transferred_bytes": ass.total_transferred_bytes,
            "potential_unauthorized_exposure_bytes": ass.potential_unauthorized_exposure_bytes,
            "sensitivity_weighted_exposure_bytes": ass.sensitivity_weighted_exposure_bytes,
            "status": ass.exposure_status,
            "is_simulated": ass.context_is_simulated,
        },
        "incident": (
            {
                "id": inc.id,
                "status": inc.status,
                "response_status": inc.response_status,
                "requires_analyst_approval": inc.requires_analyst_approval,
                "recommended_actions": json.loads(inc.recommended_actions_json),
                "simulation_only": inc.simulation_only,
            }
            if inc
            else None
        ),
        "disclaimer": (
            "Provisional risk assessment; NOT confirmation of malicious intent or data exfiltration. "
            "All response actions are simulation-only."
        ),
    }

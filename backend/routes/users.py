"""Monitored users and chronological user timeline endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend import models
from backend.database import get_db

router = APIRouter(tags=["Users"])


@router.get("/users")
def list_users(
    session_id: str | None = Query(default=None),
    risk_band: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    q = db.query(models.MonitoredUser)
    if session_id:
        q = q.filter(models.MonitoredUser.session_id == session_id)
    if risk_band:
        q = q.filter(models.MonitoredUser.current_risk_band == risk_band)

    users = q.order_by(models.MonitoredUser.current_risk_score.desc()).all()
    return {
        "total": len(users),
        "items": [
            {
                "session_id": u.session_id,
                "user_id": u.user_id,
                "display_label": u.display_label,
                "device_id": u.device_id,
                "is_simulated": u.is_simulated,
                "current_risk_score": u.current_risk_score,
                "current_risk_band": u.current_risk_band,
                "last_event_ts": u.last_event_ts,
                "total_events": u.total_events,
            }
            for u in users
        ],
    }


@router.get("/users/{user_id}")
def get_user(
    user_id: str,
    session_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    q = db.query(models.MonitoredUser).filter(models.MonitoredUser.user_id == user_id)
    if session_id:
        q = q.filter(models.MonitoredUser.session_id == session_id)
    user = q.order_by(models.MonitoredUser.last_event_ts.desc()).first()
    if user is None:
        raise HTTPException(status_code=404, detail=f"User '{user_id}' not found.")

    latest_ass = (
        db.query(models.RiskAssessment)
        .filter(
            models.RiskAssessment.session_id == user.session_id,
            models.RiskAssessment.user_id == user.user_id,
        )
        .order_by(models.RiskAssessment.event_ts.desc())
        .first()
    )
    alerts_count = (
        db.query(models.SecurityAlert)
        .filter(
            models.SecurityAlert.session_id == user.session_id,
            models.SecurityAlert.user_id == user.user_id,
        )
        .count()
    )
    return {
        "session_id": user.session_id,
        "user_id": user.user_id,
        "display_label": user.display_label,
        "device_id": user.device_id,
        "is_simulated": user.is_simulated,
        "current_risk_score": user.current_risk_score,
        "current_risk_band": user.current_risk_band,
        "last_event_ts": user.last_event_ts,
        "total_events": user.total_events,
        "total_alerts": alerts_count,
        "latest_assessment": (
            {
                "event_date_utc": latest_ass.event_date_utc,
                "supervised_threat_score": latest_ass.supervised_threat_score,
                "supervised_alert": latest_ass.supervised_alert,
                "isolation_forest_score": latest_ass.isolation_forest_score,
                "isolation_forest_norm_score": latest_ass.isolation_forest_norm_score,
                "slow_leak_score": latest_ass.slow_leak_score,
                "slow_leak_tier": latest_ass.slow_leak_tier,
                "contextual_risk_score": latest_ass.contextual_risk_score,
                "base_risk_score": latest_ass.base_risk_score,
                "final_risk_score": latest_ass.final_risk_score,
                "risk_band": latest_ass.risk_band,
                "triggered_rule_ids": json.loads(latest_ass.triggered_rule_ids_json),
            }
            if latest_ass
            else None
        ),
    }


@router.get("/users/{user_id}/timeline")
def get_user_timeline(
    user_id: str,
    session_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    q = (
        db.query(models.ActivityRecord, models.RiskAssessment)
        .join(models.RiskAssessment, models.RiskAssessment.activity_id == models.ActivityRecord.id)
        .filter(models.ActivityRecord.user_id == user_id)
    )
    if session_id:
        q = q.filter(models.ActivityRecord.session_id == session_id)
    rows = q.order_by(models.ActivityRecord.event_ts.asc()).all()
    if not rows:
        raise HTTPException(status_code=404, detail=f"No timeline records found for user '{user_id}'.")

    events = [
        {
            "event_ts": act.event_ts,
            "event_date_utc": act.event_date_utc,
            "device_id": act.device_id,
            "is_simulated": act.is_simulated,
            "activity": {
                "n_allact": act.n_allact,
                "n_file": act.n_file,
                "n_usb": act.n_usb,
                "n_email": act.n_email,
                "n_http": act.n_http,
                "n_afterhourallact": act.n_afterhourallact,
                "http_n_cloudf": act.http_n_cloudf,
            },
            "risk": {
                "supervised_threat_score": ass.supervised_threat_score,
                "supervised_alert": ass.supervised_alert,
                "isolation_forest_norm_score": ass.isolation_forest_norm_score,
                "slow_leak_score": ass.slow_leak_score,
                "slow_leak_tier": ass.slow_leak_tier,
                "contextual_risk_score": ass.contextual_risk_score,
                "base_risk_score": ass.base_risk_score,
                "final_risk_score": ass.final_risk_score,
                "risk_band": ass.risk_band,
                "triggered_rule_ids": json.loads(ass.triggered_rule_ids_json),
            },
        }
        for act, ass in rows
    ]
    return {"user_id": user_id, "session_filter": session_id, "total_events": len(events), "timeline": events}

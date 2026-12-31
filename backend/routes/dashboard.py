"""Dashboard summary, analytics trends/exposure, and model metrics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend import models
from backend.database import get_db

router = APIRouter(tags=["Dashboard & Analytics"])


@router.get("/dashboard/summary")
def dashboard_summary(
    session_id: str | None = Query(default=None, description="Optional session filter"),
    db: Session = Depends(get_db),
) -> dict:
    u_q = db.query(models.MonitoredUser)
    a_q = db.query(models.SecurityAlert)
    i_q = db.query(models.Incident)
    r_q = db.query(models.RiskAssessment)

    if session_id:
        u_q = u_q.filter(models.MonitoredUser.session_id == session_id)
        a_q = a_q.filter(models.SecurityAlert.session_id == session_id)
        i_q = i_q.filter(models.Incident.session_id == session_id)
        r_q = r_q.filter(models.RiskAssessment.session_id == session_id)

    users_total = u_q.count()
    assessments_total = r_q.count()
    alerts_total = a_q.count()
    open_incidents = i_q.filter(models.Incident.status == "open").count()
    high_or_crit_users = u_q.filter(models.MonitoredUser.current_risk_band.in_(["High", "Critical"])).count()

    band_counts = {
        band: r_q.filter(models.RiskAssessment.risk_band == band).count()
        for band in ("Low", "Medium", "High", "Critical")
    }
    avg_risk = r_q.with_entities(func.avg(models.RiskAssessment.final_risk_score)).scalar()
    unauth_exp_sum = r_q.with_entities(func.sum(models.RiskAssessment.potential_unauthorized_exposure_bytes)).scalar()
    sim_count = r_q.filter(models.RiskAssessment.is_simulated.is_(True)).count()

    return {
        "session_filter": session_id,
        "monitored_users": users_total,
        "high_or_critical_users": high_or_crit_users,
        "total_assessments": assessments_total,
        "simulated_assessments": sim_count,
        "total_alerts": alerts_total,
        "open_incidents": open_incidents,
        "average_risk_score": round(float(avg_risk), 2) if avg_risk is not None else 0.0,
        "risk_band_distribution": band_counts,
        "total_potential_unauthorized_exposure_bytes": float(unauth_exp_sum) if unauth_exp_sum is not None else 0.0,
        "exposure_note": (
            "Potential unauthorized exposure sums ONLY unauthorized/unknown simulated transfer metadata; "
            "authorized business transfers contribute 0 bytes. Heuristic estimate, not confirmed stolen data."
        ),
        "prototype_notice": "Local research prototype — scores are not calibrated probabilities of data theft.",
    }


@router.get("/analytics/risk-trends")
def analytics_risk_trends(
    session_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    q = db.query(models.RiskAssessment)
    if session_id:
        q = q.filter(models.RiskAssessment.session_id == session_id)
    if user_id:
        q = q.filter(models.RiskAssessment.user_id == user_id)

    rows = q.order_by(models.RiskAssessment.event_ts.asc()).all()
    by_date: dict[str, dict] = {}
    for r in rows:
        bucket = by_date.setdefault(r.event_date_utc, {
            "date_utc": r.event_date_utc,
            "count": 0,
            "sum_risk": 0.0,
            "max_risk": 0.0,
            "sum_slow_leak": 0.0,
            "alerts": 0,
        })
        bucket["count"] += 1
        bucket["sum_risk"] += r.final_risk_score
        bucket["max_risk"] = max(bucket["max_risk"], r.final_risk_score)
        bucket["sum_slow_leak"] += r.slow_leak_score
        if r.risk_band in ("Medium", "High", "Critical") or r.supervised_alert:
            bucket["alerts"] += 1

    series = [
        {
            "date_utc": b["date_utc"],
            "events": b["count"],
            "avg_risk_score": round(b["sum_risk"] / b["count"], 2),
            "max_risk_score": round(b["max_risk"], 2),
            "avg_slow_leak_score": round(b["sum_slow_leak"] / b["count"], 2),
            "alerts": b["alerts"],
        }
        for _, b in sorted(by_date.items())
    ]
    return {"session_filter": session_id, "user_filter": user_id, "points": series}


@router.get("/analytics/exposure")
def analytics_exposure(
    session_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    q = db.query(models.RiskAssessment)
    if session_id:
        q = q.filter(models.RiskAssessment.session_id == session_id)

    rows = q.all()
    available_rows = [r for r in rows if r.exposure_available]
    unavailable_count = len(rows) - len(available_rows)

    total_transferred = sum(float(r.total_transferred_bytes or 0.0) for r in available_rows)
    total_unauth = sum(float(r.potential_unauthorized_exposure_bytes or 0.0) for r in available_rows)
    total_weighted = sum(float(r.sensitivity_weighted_exposure_bytes or 0.0) for r in available_rows)
    sim_rows = sum(1 for r in available_rows if r.context_is_simulated)

    by_user: dict[str, dict] = {}
    for r in available_rows:
        u = by_user.setdefault(r.user_id, {
            "user_id": r.user_id,
            "total_transferred_bytes": 0.0,
            "potential_unauthorized_exposure_bytes": 0.0,
            "sensitivity_weighted_exposure_bytes": 0.0,
            "events_with_metadata": 0,
            "is_simulated": r.context_is_simulated,
        })
        u["total_transferred_bytes"] += float(r.total_transferred_bytes or 0.0)
        u["potential_unauthorized_exposure_bytes"] += float(r.potential_unauthorized_exposure_bytes or 0.0)
        u["sensitivity_weighted_exposure_bytes"] += float(r.sensitivity_weighted_exposure_bytes or 0.0)
        u["events_with_metadata"] += 1

    return {
        "session_filter": session_id,
        "exposure_available_events": len(available_rows),
        "exposure_unavailable_events": unavailable_count,
        "simulated_metadata_events": sim_rows,
        "total_transferred_bytes": round(total_transferred, 0),
        "total_potential_unauthorized_exposure_bytes": round(total_unauth, 0),
        "total_sensitivity_weighted_exposure_bytes": round(total_weighted, 0),
        "by_user": sorted(
            by_user.values(),
            key=lambda x: x["potential_unauthorized_exposure_bytes"],
            reverse=True,
        ),
        "note": (
            "Authorized business transfers are counted in total_transferred_bytes ONLY "
            "and contribute 0 bytes to potential_unauthorized_exposure_bytes. "
            "Sensitivity-weighted exposure is a heuristic quantity from SIMULATED metadata, not confirmed stolen bytes."
        ),
    }


@router.get("/model/metrics")
def model_metrics(request: Request) -> dict:
    return request.app.state.registry.metrics_cache

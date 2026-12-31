"""Incident listing, analyst status updates, and simulated response approval endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend import models
from backend.database import get_db
from backend.schemas import IncidentResponseRequest, IncidentStatusUpdateRequest

router = APIRouter(tags=["Incidents"])


@router.get("/incidents")
def list_incidents(
    session_id: str | None = Query(default=None),
    status: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    q = db.query(models.Incident)
    if session_id:
        q = q.filter(models.Incident.session_id == session_id)
    if status:
        q = q.filter(models.Incident.status == status)
    if severity:
        q = q.filter(models.Incident.severity == severity)

    items = q.order_by(models.Incident.id.desc()).all()
    return {
        "total": len(items),
        "items": [
            {
                "id": inc.id,
                "alert_id": inc.alert_id,
                "session_id": inc.session_id,
                "user_id": inc.user_id,
                "severity": inc.severity,
                "status": inc.status,
                "analyst_notes": inc.analyst_notes,
                "recommended_actions": json.loads(inc.recommended_actions_json),
                "requires_analyst_approval": inc.requires_analyst_approval,
                "response_status": inc.response_status,
                "simulation_only": inc.simulation_only,
                "responses_count": len(inc.responses),
            }
            for inc in items
        ],
    }


@router.patch("/incidents/{incident_id}/status")
def update_incident_status(
    incident_id: int,
    payload: IncidentStatusUpdateRequest,
    db: Session = Depends(get_db),
) -> dict:
    inc = db.query(models.Incident).filter(models.Incident.id == incident_id).first()
    if inc is None:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found.")

    old_status = inc.status
    inc.status = payload.status
    if payload.analyst_notes is not None:
        inc.analyst_notes = payload.analyst_notes
    if inc.alert:
        inc.alert.status = payload.status

    db.add(models.AuditLog(
        session_id=inc.session_id,
        entity_type="incident",
        entity_id=str(inc.id),
        event_type="status_updated",
        actor=payload.analyst_id,
        details_json=json.dumps({
            "old_status": old_status,
            "new_status": payload.status,
            "notes": payload.analyst_notes,
        }),
    ))
    db.commit()
    return {
        "id": inc.id,
        "status": inc.status,
        "previous_status": old_status,
        "analyst_notes": inc.analyst_notes,
        "updated_by": payload.analyst_id,
    }


@router.post("/incidents/{incident_id}/response")
def submit_simulated_response(
    incident_id: int,
    payload: IncidentResponseRequest,
    db: Session = Depends(get_db),
) -> dict:
    inc = db.query(models.Incident).filter(models.Incident.id == incident_id).first()
    if inc is None:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found.")

    action = models.ResponseAction(
        incident_id=inc.id,
        session_id=inc.session_id,
        decision=payload.decision,
        action_summary=payload.action_summary,
        analyst_id=payload.analyst_id,
        comment=payload.comment,
        simulation_only=True,
        automated_blocking_executed=False,
    )
    db.add(action)
    inc.response_status = payload.decision

    db.add(models.AuditLog(
        session_id=inc.session_id,
        entity_type="incident_response",
        entity_id=str(inc.id),
        event_type=f"response_{payload.decision}",
        actor=payload.analyst_id,
        details_json=json.dumps({
            "action_summary": payload.action_summary,
            "comment": payload.comment,
            "simulation_only": True,
            "automated_blocking_executed": False,
        }),
    ))
    db.commit()

    return {
        "response_action_id": action.id,
        "incident_id": inc.id,
        "decision": action.decision,
        "response_status": inc.response_status,
        "action_summary": action.action_summary,
        "analyst_id": action.analyst_id,
        "simulation_only": True,
        "automated_blocking_executed": False,
        "safety_note": "Simulated analyst decision recorded in audit log. No real-world blocking or quarantine executed.",
    }

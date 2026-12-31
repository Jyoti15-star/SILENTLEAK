"""Live behavioral activity analysis endpoint."""

from __future__ import annotations

from uuid import uuid4
from backend.services.custom_activity import CustomActivity, HISTORY, build_custom_days
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.schemas import ActivityAnalyzeRequest, AnalysisResultResponse
from backend.services.pipeline_service import DuplicateEventError, analyze_and_persist

router = APIRouter(tags=["Activity"])


@router.post("/activity/analyze", response_model=AnalysisResultResponse, status_code=201)
def analyze_activity(
    payload: ActivityAnalyzeRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    registry = getattr(request.state, "registry", request.app.state.registry)
    if not registry.ready:
        raise HTTPException(status_code=503, detail="ML models are not ready.")

    ctx_dict = payload.context.model_dump() if payload.context is not None else None
    try:
        return analyze_and_persist(
            db=db,
            registry=registry,
            session_id=payload.session_id,
            user_id=payload.user_id,
            device_id=payload.device_id,
            event_ts=payload.event_ts,
            features=payload.features,
            context=ctx_dict,
            is_simulated=payload.is_simulated,
        )
    except DuplicateEventError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/activity/custom", response_model=AnalysisResultResponse, status_code=201)
def custom_activity(payload: CustomActivity, request: Request, db: Session = Depends(get_db)):
    """Score an independent history and return the last recorded assessment."""
    registry = getattr(request.state, "registry", request.app.state.registry)
    if not registry.ready:
        raise HTTPException(status_code=503, detail="ML models are not ready.")
    session = "custom-" + uuid4().hex
    context = payload.context.model_dump()
    context["is_simulated"] = True
    volume = context["transfer_volume_bytes"]
    if hasattr(request.state, "workspace") and volume is not None and not 0 <= volume <= 10000 * 1048576:
        raise HTTPException(status_code=422, detail="Transfer size must be between 0 and 10000 MB.")
    if context["external_network_alert"]:
        raise HTTPException(status_code=422, detail="Network alerts are not supported here.")
    try:
        for index, (ts, features) in enumerate(build_custom_days(payload, registry)):
            result = analyze_and_persist(
                db=db, registry=registry, session_id=session, scenario_id="custom",
                user_id="SIM-CUSTOM", device_id="SIM-DEVICE", event_ts=ts,
                features=features, is_simulated=True, context=context if index >= HISTORY else None)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

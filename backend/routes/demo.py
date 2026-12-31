"""Interactive demo scenario listing, full execution, step-by-step replay & isolated reset."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from backend import models
from backend.database import get_db
from backend.schemas import DemoResetRequest, DemoRunRequest
from backend.services.pipeline_service import (
    DuplicateEventError,
    analyze_and_persist,
    reset_session_data,
)
from backend.services.scenario_builder import (
    build_scenario_steps,
    list_scenarios,
    scenario_exists,
)

router = APIRouter(tags=["Demo Scenarios"])


@router.get("/demo/scenarios")
def get_demo_scenarios() -> dict:
    items = list_scenarios()
    return {
        "total": len(items),
        "disclaimer": (
            "Synthetic demonstration scenarios only. Every run executes the LIVE ML "
            "and risk-engine pipeline (no hardcoded scores). Context fields are SIMULATED."
        ),
        "items": items,
    }


@router.post("/demo/run")
def run_demo_scenario(
    payload: DemoRunRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    if not scenario_exists(payload.scenario_id):
        raise HTTPException(status_code=404, detail=f"Scenario '{payload.scenario_id}' not found.")

    registry = getattr(request.state, "registry", request.app.state.registry)
    if not registry.ready:
        raise HTTPException(status_code=503, detail="ML models are not ready.")

    session_id = payload.session_id or f"demo-{payload.scenario_id}"
    steps = build_scenario_steps(registry.normal_template, payload.scenario_id)
    total_steps = len(steps)

    sess = db.query(models.DemoSession).filter(models.DemoSession.session_id == session_id).first()
    workspace = getattr(request.state, "workspace", None)
    if workspace and (sess is None or payload.mode == "full"):
        if workspace.runs >= 16:
            raise HTTPException(status_code=429, detail="Run limit reached. Return after 30 minutes of inactivity.")
        workspace.runs += 1
    if sess is None:
        sess = models.DemoSession(
            session_id=session_id,
            scenario_id=payload.scenario_id,
            is_demo=True,
            current_step=0,
            total_steps=total_steps,
            status="active",
        )
        db.add(sess)
        db.commit()

    if payload.mode == "full":
        # Reset this demo session cleanly before running full sequence
        reset_session_data(db, registry, session_id)
        sess = models.DemoSession(
            session_id=session_id,
            scenario_id=payload.scenario_id,
            is_demo=True,
            current_step=total_steps,
            total_steps=total_steps,
            status="completed",
        )
        db.add(sess)
        db.commit()

        results = []
        for s in steps:
            res = analyze_and_persist(
                db=db,
                registry=registry,
                session_id=session_id,
                user_id=s["user_id"],
                device_id=s["device_id"],
                event_ts=s["event_ts"],
                features=s["features"],
                context=s["context"],
                is_simulated=True,
                scenario_id=payload.scenario_id,
            )
            results.append(res)

        return {
            "session_id": session_id,
            "scenario_id": payload.scenario_id,
            "mode": "full",
            "steps_executed": len(results),
            "total_steps": total_steps,
            "completed": True,
            "final_result": results[-1],
            "is_simulated": True,
        }

    # Step-by-step chronological replay mode
    idx = payload.step_index if payload.step_index is not None else sess.current_step
    if idx >= total_steps:
        return {
            "session_id": session_id,
            "scenario_id": payload.scenario_id,
            "mode": "step",
            "step_index": idx,
            "total_steps": total_steps,
            "completed": True,
            "result": None,
            "message": "All replay steps already executed. Call POST /api/v1/demo/reset to replay.",
        }

    s = steps[idx]
    try:
        res = analyze_and_persist(
            db=db,
            registry=registry,
            session_id=session_id,
            user_id=s["user_id"],
            device_id=s["device_id"],
            event_ts=s["event_ts"],
            features=s["features"],
            context=s["context"],
            is_simulated=True,
            scenario_id=payload.scenario_id,
        )
    except DuplicateEventError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    sess.current_step = max(sess.current_step, idx + 1)
    sess.status = "completed" if sess.current_step >= total_steps else "active"
    db.commit()

    return {
        "session_id": session_id,
        "scenario_id": payload.scenario_id,
        "mode": "step",
        "step_index": idx,
        "next_step_index": sess.current_step,
        "total_steps": total_steps,
        "completed": sess.current_step >= total_steps,
        "result": res,
        "is_simulated": True,
    }


@router.post("/demo/reset")
def reset_demo_session(
    payload: DemoResetRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    registry = getattr(request.state, "registry", request.app.state.registry)
    deleted = reset_session_data(db, registry, payload.session_id)
    return {
        "session_id": payload.session_id,
        "status": "reset",
        "deleted_counts": deleted,
        "note": "Only the specified demo session was reset; all other sessions remain untouched.",
    }

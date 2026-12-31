"""Health and readiness endpoint (no internal file paths exposed)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend import config
from backend.database import get_db

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check(request: Request, db: Session = Depends(get_db)) -> dict:
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    registry = request.app.state.registry
    models_ok = bool(registry and registry.ready)
    status = "healthy" if (db_ok and models_ok) else "degraded"

    return {
        "status": status,
        "app_name": config.APP_TITLE,
        "app_version": config.APP_VERSION,
        "database_ready": db_ok,
        "models_ready": models_ok,
        "primary_model_loaded": bool(models_ok and registry.inference and registry.inference.sup_model is not None),
        "secondary_anomaly_model_loaded": bool(models_ok and registry.inference and registry.inference.if_model is not None),
        "frozen_threshold": registry.inference.frozen_threshold if models_ok and registry.inference else None,
        "prototype_notice": "Local research prototype — unauthenticated by default, simulation-only responses.",
    }

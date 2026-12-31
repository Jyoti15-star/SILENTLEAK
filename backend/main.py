"""SILENTLEAK FastAPI Application Entrypoint.

Loads ML models and Phase 4B engines ONCE at startup via lifespan context.
Binds strictly to localhost by default; CORS restricted to configurable local origins.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend import config
from backend.database import get_db, init_db
from backend.routes import activity, alerts, dashboard, demo, health, incidents, users
from backend.services.model_registry import ModelRegistry


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    registry = ModelRegistry()
    registry.load()
    app.state.registry = registry
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title=config.APP_TITLE,
        version=config.APP_VERSION,
        description=(
            "Controlled cybersecurity research prototype for AI-powered behavioral anomaly detection, "
            "slow-leak tracking, explainable risk scoring, and simulated response workflows. "
            "Unauthenticated local development prototype — NOT for production deployment."
        ),
        lifespan=lifespan,
        openapi_url=None if config.PUBLIC_DEMO else "/openapi.json",
    )

    if config.PUBLIC_DEMO:
        from backend.public_demo import DemoGuard, demo_db
        app.dependency_overrides[get_db] = demo_db
        app.add_middleware(DemoGuard)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "X-Demo-Workspace"],
    )

    for r in (
        health.router,
        dashboard.router,
        users.router,
        activity.router,
        alerts.router,
        incidents.router,
        demo.router,
    ):
        app.include_router(r, prefix=config.API_PREFIX)

    return app


app = create_app()

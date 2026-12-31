"""Backend configuration loaded from environment variables with safe localhost defaults."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIG_DIR = PROJECT_ROOT / "config"

DATABASE_URL: str = os.getenv(
    "SILENTLEAK_DATABASE_URL",
    f"sqlite:///{(DATA_DIR / 'silentleak.db').as_posix()}",
)

HOST: str = os.getenv("SILENTLEAK_HOST", "127.0.0.1")
PORT: int = int(os.getenv("SILENTLEAK_PORT", "8000"))

_raw_origins = os.getenv(
    "SILENTLEAK_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
)
CORS_ORIGINS: list[str] = [o.strip().rstrip("/") for o in _raw_origins.split(",") if o.strip()]
PUBLIC_DEMO = os.getenv("SILENTLEAK_PUBLIC_DEMO", "1" if os.getenv("RENDER") == "true" else "0") == "1"
if PUBLIC_DEMO and (not CORS_ORIGINS or "*" in CORS_ORIGINS):
    raise ValueError("Set SILENTLEAK_CORS_ORIGINS to the exact frontend origin.")

RISK_CONFIG_PATH: Path = CONFIG_DIR / "risk_config.json"
VAL_PARQUET_PATH: Path = PROCESSED_DIR / "validation.parquet"
PHASE3_METRICS_PATH: Path = REPORTS_DIR / "model_metrics.json"
PHASE3B_METRICS_PATH: Path = REPORTS_DIR / "phase3b_metrics.json"
PHASE4B_METRICS_PATH: Path = REPORTS_DIR / "phase4b_metrics.json"
FEATURE_SCHEMA_PATH: Path = REPORTS_DIR / "feature_schema.json"

API_PREFIX: str = "/api/v1"
APP_TITLE: str = "SILENTLEAK API"
APP_VERSION: str = "0.5.0-prototype"
DEFAULT_SESSION_ID: str = "default"

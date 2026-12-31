# SILENTLEAK — Phase 5 FastAPI Backend Report

**Generated (UTC):** `2026-12-29T15:50:00Z`  
**Status:** Complete (all 17 `/api/v1` endpoints verified via automated tests and live HTTP smoke tests)  
**Server Stack:** Python `3.14.3`, FastAPI `0.170.2`, Uvicorn `0.58.0`, SQLAlchemy `2.1.10`, Pydantic `2.14.4`, HTTPX `0.29.0`, SQLite (WAL mode, foreign keys enabled)  
**Default Bind / Swagger:** `http://127.0.0.1:8000` | Swagger UI: `http://127.0.0.1:8000/docs`

> **Prototype notice:** Local unauthenticated research prototype. All response recommendations are simulation-only (`simulation_only = True`, `automated_blocking_executed = False`). No frontend or CICIDS2017 network ML model was added in Phase 5.

## 1. Resumed Checkpoint Summary

- Found all 18 `backend/` modules already implemented and backend dependencies installed in `.venv`.
- Completed remaining Phase 5 tasks without rewriting working code or modifying ML models/thresholds:
  - Pinned backend dependencies in `requirements.txt`.
  - Created `README.md` with exact Windows PowerShell setup, startup command, Swagger URL, env vars, and example requests.
  - Added `tests/test_backend_api.py` (10 integration tests using an isolated temporary SQLite DB).
  - Executed the full pytest suite (`41 passed, 1 warning in 19.16s`) -> `reports/phase5_test_results.txt`.
  - Executed live HTTP smoke tests against a running Uvicorn server (`27/27 passed`) -> `reports/phase5_api_results.json`.

## 2. Preserved ML & Risk Pipeline Integration

- Models loaded **once at startup** via FastAPI `lifespan` in `backend/services/model_registry.py`.
- Primary classifier: `hist_gb__undersample_20to1__no_tenure_179 (standalone)` (`179` features, frozen threshold `0.878471754654931`).
- Secondary anomaly signal: preserved Phase 3 `IsolationForest` (`179` features).
- Reuses `BehavioralInferenceService`, `SlowLeakDetector` (session-isolated state), `ExposureEstimator`, `RiskEngine` (Phase 4B generic rules `R1–R6`), and `ResponseEngine`.
- Missing/incomplete required model features are rejected with HTTP `422` (never silently filled with zeros).
- Duplicate `(session_id, user_id, event_ts)` events are rejected with HTTP `409 Conflict`.
- No internal filesystem paths or raw dataset rows are exposed by API responses.

## 3. Verified Endpoints (`17` `/api/v1` paths in OpenAPI)

| Method | Path | Live Smoke Status | Notes |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | `200 PASS` | DB ready, both models loaded, frozen threshold matches |
| `GET` | `/api/v1/dashboard/summary` | `200 PASS` | Session-filterable KPIs & risk-band counts |
| `GET` | `/api/v1/users` | `200 PASS` | Monitored users list |
| `GET` | `/api/v1/users/{user_id}` | `200 PASS` | Profile & latest risk assessment (`404` when absent) |
| `GET` | `/api/v1/users/{user_id}/timeline` | `200 PASS` | Chronological activity & risk history |
| `POST` | `/api/v1/activity/analyze` | `201` (valid) / `409` (dup) / `422` (invalid) | Live inference & SQLite persistence |
| `GET` | `/api/v1/alerts` | `200 PASS` | Filterable & paginated alert list |
| `GET` | `/api/v1/alerts/{alert_id}` | `200 PASS` | Detailed evidence, scores, escalation & exposure |
| `GET` | `/api/v1/incidents` | `200 PASS` | Incident list with response status |
| `PATCH` | `/api/v1/incidents/{incident_id}/status` | `200 PASS` | Updates incident + alert status and appends `AuditLog` |
| `POST` | `/api/v1/incidents/{incident_id}/response` | `200 PASS` | Simulation-only analyst approval/rejection + `AuditLog` |
| `GET` | `/api/v1/demo/scenarios` | `200 PASS` | All 7 synthetic scenarios catalogued |
| `POST` | `/api/v1/demo/run` | `200 PASS` | Full execution (`mode="full"`) & chronological replay (`mode="step"`) |
| `POST` | `/api/v1/demo/reset` | `200 PASS` | Resets only specified session (verified other sessions untouched) |
| `GET` | `/api/v1/analytics/risk-trends` | `200 PASS` | Daily aggregated risk & slow-leak trend points |
| `GET` | `/api/v1/analytics/exposure` | `200 PASS` | Separates total transferred vs potential unauthorized bytes |
| `GET` | `/api/v1/model/metrics` | `200 PASS` | Benchmark metrics + limitations, no internal paths |

## 4. Live Demo Scenario Verification (Matched Phase 4B)

All seven scenarios executed live through `POST /api/v1/demo/run` against the running Uvicorn server and matched Phase 4B results:

| Scenario | Base Risk | Final Risk | Band | Triggered Rules | Exposure Status | Unauth. Bytes |
| --- | --- | --- | --- | --- | --- | --- |
| `1_normal_employee_behavior` | `1.51` | `1.51` | Low | — | `authorized_transfer_no_unauthorized_exposure` | `0` |
| `2_sudden_confidential_file_transfer` | `22.02` | `75.0` | Critical | `R2_UNAUTH_SENSITIVE_UNTRUSTED_DEST` | `estimated_from_simulated_metadata` | `420,000,000` |
| `3_gradual_low_volume_exfiltration` | `37.73` | `62.0` | High | `R4_PERSISTENT_SLOW_LEAK_CORROBORATED`, `R6_UNEXPECTED_SENSITIVE_SHARING` | `estimated_from_simulated_metadata` | `180,000,000` |
| `4_potentially_compromised_account` | `15.06` | `78.0` | Critical | `R3_COMPROMISED_DEVICE_UNAUTH_SENSITIVE` | `estimated_from_simulated_metadata` | `85,000,000` |
| `5_suspicious_external_network_activity` | `13.92` | `52.0` | High | `R5_EXTERNAL_NETWORK_ALERT` | `unavailable_missing_transfer_metadata` | `null` |
| `6_accidental_sensitive_file_sharing` | `5.17` | `30.0` | Medium | `R6_UNEXPECTED_SENSITIVE_SHARING` | `estimated_from_simulated_metadata` | `18,000,000` |
| `7_authorized_high_volume_transfer_fp_control` | `2.47` | `2.47` | Low | — | `authorized_transfer_no_unauthorized_exposure` | `0` |

## 5. Automated Test Results

- **Full pytest suite (`tests/`):** **`41 passed, 1 warning in 19.16s`** (`reports/phase5_test_results.txt`)
  - `tests/test_backend_api.py`: `10 passed`
  - `tests/test_feature_engineering.py`: `8 passed`
  - `tests/test_phase4b_refinements.py`: `8 passed`
  - `tests/test_risk_engine.py`: `5 passed`
  - `tests/test_slow_leak.py`: `4 passed`
  - `tests/test_behavioral_model.py`: `3 passed`
  - `tests/test_phase3b_models.py`: `3 passed`
- **Live HTTP smoke tests (Uvicorn `127.0.0.1:8011`):** **`27/27 passed`** (`reports/phase5_api_results.json`), including Swagger `/docs`, `/openapi.json` (`17` paths), replay step 0, duplicate `409`, invalid feature `422`, incident status patch, simulated response approval, and isolated session reset.

## 6. Startup Command

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

- **Swagger UI:** http://127.0.0.1:8000/docs

## 7. Known Warnings & Remaining Limitations

1. **Deprecation warning (non-blocking):** `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.` — emitted only during pytest TestClient import; runtime FastAPI/Uvicorn unaffected.
2. **In-memory SlowLeakDetector state:** Persisted SQLite activity survives server restarts, whereas per-session `SlowLeakDetector` state in `ModelRegistry` is held in memory (resetting on server restart). Rehydrating detector buffers from SQLite on demand is a straightforward future enhancement.
3. **Unauthenticated local prototype:** No authentication/RBAC/TLS is implemented; bound to `127.0.0.1` with CORS restricted to local frontend origins.
4. **Simulated context & network placeholder:** File sensitivity, transfer bytes, destination/device trust, and external network alerts remain explicitly tagged `SIMULATED`.
5. **Reused ML benchmark:** Phase 3B/4B `test.parquet` metrics remain a reused benchmark, not a fresh independent final test.
6. **Frontend & CICIDS2017:** React dashboard and network intrusion ML integration are deferred to subsequent phases.

## 8. Deliverables

- `backend/` (18 modular files: config, database, models, schemas, services, routes, main)
- `tests/test_backend_api.py`
- `requirements.txt` (updated & pinned)
- `README.md` (Windows setup, startup, Swagger, API table, examples)
- `reports/phase5_backend_report.md`
- `reports/phase5_api_results.json`
- `reports/phase5_test_results.txt`

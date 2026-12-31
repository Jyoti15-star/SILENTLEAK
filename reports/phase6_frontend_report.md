# SILENTLEAK — Phase 6 Frontend Dashboard Report

**Generated (UTC):** `2026-12-29T17:32:00Z`  
**Status:** Complete — all 6 pages built, production bundle verified, backend regression suite passing, and `26/26` live Playwright (Microsoft Edge) end-to-end checks passed with **0 console errors, 0 page errors, and 0 failed API requests**.  
**Stack:** React `18.3.1`, Vite `6.4.6`, Tailwind CSS `3.4.17`, Recharts `2.15.4`, Lucide React `0.469.0`, React Router `6.28.1`  
**Live URLs:** Frontend `http://127.0.0.1:5173` | Backend `http://127.0.0.1:8000` | Swagger `http://127.0.0.1:8000/docs`

> **Prototype notice:** Local unauthenticated research prototype. All contextual metadata and response actions are explicitly tagged **SIMULATED** (`simulation_only = True`, no real blocking or quarantine). No ML models were retrained, and CICIDS2017 network ML integration is deferred.

## 1. Environment & Build Verification

- **Node.js LTS installed via winget:** `v26.15.1` (`npm 11.21.3`).
- **Dependencies:** `172` npm packages installed in `frontend/`.
- **Production build (`npm.cmd --prefix frontend run build`):** Succeeded in `5.69 s`:
  - `dist/index.html` (`1.12 kB`)
  - `dist/assets/index-D8ul9DFn.css` (`19.98 kB`)
  - `dist/assets/index-xXt7mhQv.js` (`668.97 kB`, minified — Vite emits a non-blocking chunk-size advisory >500 kB due to Recharts).
- **Backend regression suite (`pytest -v tests/`):** **`41 passed, 1 warning in 32.36s`** (`reports/phase6_test_results.txt`).

## 2. Implemented Pages & Architecture (`frontend/src/`)

- `api/client.js`: Centralized `/api/v1` HTTP client using `VITE_API_BASE_URL` (default `http://127.0.0.1:8000`), structured error handling, byte/percent formatters (`formatBytes` displays `Unavailable` for `null`/`undefined`, never `0`).
- `context/SessionContext.jsx`: Persistent `session_id` filter across pages, 30s health polling, and reactive `dataVersion` refresh trigger.
- `components/`: `Layout.jsx` (dark navy SOC shell, collapsible desktop sidebar, mobile drawer, tagline, API/ML health pill), `RiskBadge.jsx` (`Low/Medium/High/Critical`, `StatusBadge`, `SimTag`), `StatCard.jsx`, `StateViews.jsx` (`LoadingState`, `ErrorState`, `EmptyState`).
- **6 Pages:**
  1. `OverviewDashboard.jsx` (`/`): KPI cards, health strip, risk score trends (`AreaChart`), risk band distribution (`BarChart`), recent security alerts.
  2. `ThreatMonitoring.jsx` (`/monitoring`): Searchable/filterable monitored users table, device IDs, user investigation panel, escalation rule badges, exposure provenance, signal evolution chart, chronological timeline.
  3. `SlowLeakDetection.jsx` (`/slow-leak`): Watchlist vs actionable stats, slow-leak vs final risk area chart, underlying channel bar chart, session-wide drift, flagged days table.
  4. `AlertsIncidents.jsx` (`/alerts`): Severity/status filters, detailed alert evidence with provenance tags, incident status updates (`PATCH`), simulation-only approve/reject controls (`POST`) with confirmation banner.
  5. `DemoSimulator.jsx` (`/simulator`): Fetches all 7 scenarios live from `/api/v1/demo/scenarios`, supports Run Full Scenario, Play/Pause Replay, Next Step, adjustable Speed (`1.0s` / `0.6s` / `0.25s`), isolated Reset Session, dynamic progression chart, and latest live assessment panel.
  6. `ModelPerformance.jsx` (`/model`): Live `/api/v1/model/metrics` KPIs, primary vs Isolation Forest comparison chart, confusion matrix (`61,284 TN / 33 FP / 16 FN / 138 TP`), slow-leak policy table, reused-benchmark warning, and limitations list.

## 3. Live End-to-End Browser Verification (`26/26 Passed`)

Executed with Playwright (`channel="msedge"`, headless Microsoft Edge) against live FastAPI (`127.0.0.1:8000`) and Vite (`127.0.0.1:5173`). Full machine-readable log: `reports/phase6_e2e_results.json`.

### Bugs Found & Fixed During Verification
1. **`AlertsIncidents.jsx` stale `selectedId` closure:** After saving an incident status or submitting a simulated response, `loadAlerts()` reset selection to `items[0].id`, switching away from the edited alert and wiping the confirmation banner. Fixed with a functional `setSelectedId((prev) => ...)` update and `clearMessage` flag in `loadDetail`.
2. **`OverviewDashboard.jsx` KPI label truncation:** Shortened `"High / Critical Users"` → `"High / Critical"` and `"Potential Unauth. Exposure"` → `"Unauth. Exposure"` so cards fit cleanly at `1440px`.
3. **`ThreatMonitoring.jsx` search icon overlap:** Changed `pl-8` to `!pl-8` so Tailwind utility order does not override left padding over the magnifying glass icon.
4. **`index.html` favicon 404:** Added inline SVG shield favicon to eliminate the `favicon.ico` 404 console error.

### Verified Live Demo Scenario Results (Through Actual UI)

| Scenario | Final Risk (Band) | Base → Final | Slow-Leak | Total Transferred | Unauth. Exposure | Triggered Rules |
| --- | --- | --- | --- | --- | --- | --- |
| `1_normal_employee_behavior` | **`1.5` (Low)** | `1.5 → 1.5` | `0.0` (None) | `1.14 MB` | **`0 B`** | — |
| `2_sudden_confidential_file_transfer` | **`75.0` (Critical)** | `22.0 → 75.0` | `0.0` (None) | `401 MB` | `401 MB` | `R2_UNAUTH_SENSITIVE_UNTRUSTED_DEST` |
| `3_gradual_low_volume_exfiltration` | **`62.0` (High)** | `37.7 → 62.0` | **`97.3` (Actionable)** | `172 MB` | `172 MB` | `R4_PERSISTENT_SLOW_LEAK_CORROBORATED`, `R6_UNEXPECTED_SENSITIVE_SHARING` |
| `4_potentially_compromised_account` | **`78.0` (Critical)** | `15.1 → 78.0` | `0.0` (None) | `81.06 MB` | `81.06 MB` | `R3_COMPROMISED_DEVICE_UNAUTH_SENSITIVE` |
| `5_suspicious_external_network_activity` | **`52.0` (High)** | `13.9 → 52.0` | `0.0` (None) | `Unavailable` | **`Unavailable`** | `R5_EXTERNAL_NETWORK_ALERT` |
| `6_accidental_sensitive_file_sharing` | **`30.0` (Medium)** | `5.2 → 30.0` | `0.0` (None) | `17.17 MB` | `17.17 MB` | `R6_UNEXPECTED_SENSITIVE_SHARING` |
| `7_authorized_high_volume_transfer_fp_control` | **`2.5` (Low)** | `2.5 → 2.5` | `0.0` (None) | `458 MB` | **`0 B`** | — |

### Other Checks Verified
- Chronological replay: `Reset Session` → `Step 0/22`, `Next Step` ×2 → `Step 2/22`, `Speed: Fast (0.25s)` + `Play Replay` + `Pause Replay` → `Step 7/22`.
- Alerts & Incidents: Status updated to `investigating` with notes, `Approve Simulated Response` showed `"no real blocking executed"`, and `Reject Recommendation` confirmed on `SIM-USER-9006`.
- Empty state (`e2e-empty-session`) and offline state (`route.abort()` on `/api/v1/**` showing `Backend Offline` + `Retry`) both verified.
- Responsive layouts: `390×844` (mobile) and `768×1024` (tablet) had **zero horizontal overflow**.
- Console errors: `0` | Page errors: `0` | Failed API requests: `0`.

## 4. Captured Screenshots (`reports/screenshots/`)
- `overview_dashboard.png`
- `threat_monitoring.png`
- `slow_leak_detection.png`
- `alerts_incidents.png`
- `demo_simulator.png`
- `model_performance.png`
- `overview_mobile.png`

## 5. Known Notes & Remaining Limitations
- Chrome was not installed on this machine, so browser verification ran via Playwright driving the locally installed Microsoft Edge browser (`channel="msedge"`).
- Vite production build prints a non-blocking warning that the main JS chunk exceeds `500 kB` (`668.97 kB`, `186.12 kB` gzipped) because Recharts is bundled in one chunk.
- `npm install` printed a deprecation notice for `recharts@2.15.4` (upgrade to v3 optional in future maintenance).
- `pytest` emits a single non-blocking `StarletteDeprecationWarning` regarding `httpx` with `starlette.testclient`.
- Local prototype remains unauthenticated, simulation-only, and without CICIDS2017 network ML integration.

# SILENTLEAK

SILENTLEAK is a hackathon prototype for investigating suspicious data movement. It scores daily account activity, highlights gradual changes across multiple channels and explains why a transfer may need review.

**Local simulation only.** The app has no authentication. It does not inspect live networks, stop transfers, block users or quarantine devices. Run it on localhost using synthetic inputs.

![SILENTLEAK overview showing simulated account risk and alerts](frontend/screenshots/overview.png)

## Features

- **Overview** shows monitored accounts, high-risk accounts, open incidents, estimated exposure and recent alerts.
- **Activity Monitoring** compares earlier low-risk history with recent file, USB, cloud and after-hours actions. Slow Leak Detection highlights watchlist activity and the first actionable warning.
- **Alerts & Incidents** groups related alerts by session, account and activity. Each incident retains its own evidence, status, notes and simulated approval history.
- **Demo Simulator** offers seven replayable scenarios and custom activity over 1–14 days. It calls the same inference pipeline as the analysis API.

[Slow leak example](frontend/screenshots/slow-leak.png) · [Custom activity](frontend/screenshots/custom.png) · [Incident review](frontend/screenshots/alerts.png)

## Architecture and technology

```text
React + Vite + Tailwind CSS + Recharts
          ↕ JSON over HTTP
FastAPI /api/v1  ←  preset replay or custom daily inputs
          ↓
Behavioral inference (scikit-learn) + historical slow-leak analysis
          ↓
Risk scoring + simulated transfer context and exposure estimates
          ↓
SQLAlchemy / SQLite → alerts, incidents and simulated analyst decisions
```

The primary model is a HistGradientBoostingClassifier trained on synthetic CERT r4.2 daily behavior. An Isolation Forest provides a secondary anomaly signal. The feature pipeline uses pandas and NumPy. Historical statistics use past records, including 7-, 14- and 30-day windows. The classifier threshold and the final 0–100 risk score serve different purposes. Neither estimates the probability of theft.

## Hosted hackathon demo

Use [the Render and Vercel setup](DEPLOYMENT.md) for an isolated, temporary simulation. The local defaults share one database and must stay on localhost. Never enter real company data, credentials or personal information in the demo.

## Run locally on Windows

Use PowerShell from the repository root. The project was developed with Python 3.14 and Node.js 26 with npm. The trained models, configuration and aggregate demo template are included. **No raw CSV, processed Parquet files or retraining are needed for the app.** Only load joblib artifacts from trusted sources.

### Terminal 1 — API

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Wait for startup to complete. Check [API health](http://127.0.0.1:8000/api/v1/health). SQLite creates a local database under `data/` automatically. Use a single backend process because the slow-leak detector maintains session history in memory.

### Terminal 2 — dashboard

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run dev
```

Open [the dashboard](http://127.0.0.1:5173). The first launch starts empty. Choose **Demo Simulator → Gradual data leak → Run scenario**. On later launches only the two server commands are required.

## Guided demonstration

1. Open Demo Simulator. Run Everyday work, Gradual data leak or Approved large transfer. Use Play day by day, pause, change speed or advance one day at a time. Each new run gets a fresh session. Reset session removes only that run.
2. Select **Custom Activity** to try your own counts. Enter file, USB, cloud and after-hours actions per day, a transfer size per day (optional), sensitivity, destination trust and approval. Choose 1–14 days and press **Analyze Activity**. Each run generates 30 days of synthetic background records before scoring the repeated inputs. For a comparison try 18 file actions, 5 USB actions, 9 cloud actions, 22 after hours and 15 MB of restricted data going to an untrusted destination. Run once approved and once unauthorized.
3. Review the latest day, then open Activity Monitoring to inspect the account total, history and slow leak view. The first actionable slow leak is marked when present. Compare daily actions separately from estimated exposure. Show all clears the active session filter. All-session counts include separate runs of the same account.
4. In Alerts & Incidents, search or filter, expand a group and select an incident. Status updates and simulated decisions apply only to that record. Benchmark limitations are documented below.

Custom runs use the existing normal CERT validation medians, a generated office profile and training parameters. The original feature transformer recomputes past-only statistics and rolling windows. These synthetic scenarios cannot validate real-world detection. Counts describe actions and do not measure file size. The interface uses 1 MB = 1,048,576 bytes. Missing transfer metadata stays unavailable. Approved transfers can still have behavioral risk. The exposure summary includes known transfers only. A repeated input may trigger different scores as the baseline evolves.

### Interactive API documentation
- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc
- **OpenAPI JSON:** http://127.0.0.1:8000/openapi.json


## Model performance

The original chronological validation set and reused test benchmark exclude uncertain labels. The following metrics describe the primary classifier before contextual risk escalation.

| Split | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chronological validation | 78.69% | 94.12% | 0.8571 | 0.9510 | 0.9997 |
| Reused test benchmark | 80.70% | 89.61% | 0.8492 | 0.9375 | 0.9998 |

At the frozen validation threshold of 0.878472, the reused benchmark contained 61,471 account-days and 154 positives. The classifier flagged 138 positives and 33 negatives and missed 16 positives. The test set had already been inspected in an earlier phase. These results do not constitute an independent final evaluation. Five-fold validation with disjoint users yielded a lower mean PR-AUC of 0.8182. Performance on unseen employees and real incidents remains unverified.

[Training report](reports/phase3b_training_report.md) · [Metrics JSON](reports/phase3b_metrics.json) · [Risk evaluation](reports/phase4b_report.md)

## Runtime files

| Directory | Required files |
| --- | --- |
| `models/` | `supervised_behavioral.joblib`, `isolation_forest.joblib`, `supervised_metadata.json`, `behavioral_model_metadata.json`, `hybrid_metadata.json` |
| `config/` | `risk_config.json`, `normal_template.json` |
| `reports/` | `feature_schema.json`, `model_metrics.json`, `phase3b_metrics.json`, `phase4b_metrics.json` |

Keep these files together. The template stores 179 aggregate feature medians from normal validation records. It contains no individual dataset rows. The schema supplies saved preprocessing parameters for Custom Activity. Historical reports may reference local datasets or earlier dashboard versions.

## Configuration

Defaults work without an environment file. To override the browser API origin, copy `frontend/.env.example` to `frontend/.env` and set `VITE_API_BASE_URL` to the backend origin without `/api/v1`. Browser variables are public. Set `SILENTLEAK_DATABASE_URL` or `SILENTLEAK_CORS_ORIGINS` in the backend process environment to override local storage or comma-separated allowed frontend origins.

## API Endpoints (`/api/v1`)

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Application, database, and model readiness |
| `GET` | `/api/v1/dashboard/summary` | Calculated dashboard KPIs and risk-band distribution |
| `GET` | `/api/v1/users` | Monitored users (filterable by `session_id`, `risk_band`) |
| `GET` | `/api/v1/users/{user_id}` | User profile, latest risk assessment, alert count |
| `GET` | `/api/v1/users/{user_id}/timeline` | Chronological activity and risk history |
| `POST` | `/api/v1/activity/analyze` | Validate and analyze an engineered behavioral activity record |
| `POST` | `/api/v1/activity/custom` | Generate history and score a custom simulation, returning the last assessment and session ID |
| `GET` | `/api/v1/alerts` | Filterable, paginated security alerts |
| `GET` | `/api/v1/alerts/{alert_id}` | Full alert evidence, scores, escalation & exposure |
| `GET` | `/api/v1/incidents` | Incident list with response status |
| `PATCH` | `/api/v1/incidents/{incident_id}/status` | Analyst incident workflow status update |
| `POST` | `/api/v1/incidents/{incident_id}/response` | Approve/reject simulated response (audit-logged) |
| `GET` | `/api/v1/demo/scenarios` | List the 7 deterministic synthetic demo scenarios |
| `POST` | `/api/v1/demo/run` | Run full scenario or step-by-step chronological replay |
| `POST` | `/api/v1/demo/reset` | Reset only the specified demo session |
| `GET` | `/api/v1/analytics/risk-trends` | Daily aggregated risk and slow-leak trends |
| `GET` | `/api/v1/analytics/exposure` | Potential unauthorized exposure vs total transferred bytes |
| `GET` | `/api/v1/model/metrics` | Benchmark metrics and honest evaluation limitations |


## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_backend_api.py
npm.cmd --prefix frontend run build
```

The API tests use temporary SQLite storage and compare all seven scenario results with the saved reference report. The full research test suite also uses excluded data artifacts. For optional browser checks, run `.\.venv\Scripts\python.exe -B -u frontend\verify_ui.py` after the build with Playwright and Microsoft Edge available.

## Scope and limitations

- The input data and context are synthetic. Simulated network warnings are scenario inputs. No live network model is integrated.
- Estimated exposure uses available transfer metadata. Unknown volume stays unavailable. An approved transfer contributes zero unauthorized bytes. Activity counts cannot establish data loss.
- SQLite retains recorded assessments across restarts. In-memory detection history does not survive a server restart. Start a fresh replay for a complete sequence.
- Dataset files are excluded. Research scripts require separately authorized access to the relevant data. CERT r4.2 test data notice — Copyright © 2011 ExactData, LLC, All Rights Reserved.

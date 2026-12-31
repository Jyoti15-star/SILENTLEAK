# Hosting the SILENTLEAK simulation

Use one Render web service and one Vercel Vite project from the same main branch. The names below are suggestions. The exact origins assigned by the platforms must match. Do not put secrets in Vite variables.

## Render

Use New → Blueprint with [render.yaml](render.yaml) at the repository root, or use New → Web Service with these manual settings.

| Setting | Value |
| --- | --- |
| Repository | Jyoti15-star/SILENTLEAK |
| Branch | main |
| Name | silentleak-api |
| Root directory | Leave empty |
| Runtime | Python 3 |
| Instance | Free, one instance |
| Build command | `python -m pip install --only-binary=:all: -r requirements-render.txt` |
| Start command | `python -m uvicorn backend.main:app --host 0.0.0.0 --port $PORT --workers 1` |
| Health check | `/api/v1/health` |
| PYTHON_VERSION | `3.14.3` |
| SILENTLEAK_PUBLIC_DEMO | `1` |
| SILENTLEAK_CORS_ORIGINS | `https://silentleak.vercel.app` if assigned, otherwise the actual production frontend origin |
| OMP_NUM_THREADS | `1` |
| OPENBLAS_NUM_THREADS | `1` |

Render supplies PORT. Keep the start command in the service configuration, not a local PowerShell command. No datasets, disk mount or database credentials are required. Render asks for SILENTLEAK_CORS_ORIGINS when creating a Blueprint. If the Vercel origin changes, update this variable and redeploy Render. Use exact origins separated by commas, without paths, wildcards or trailing slashes.

Visit the service URL followed by `/api/v1/health`. Confirm healthy status, database_ready and models_ready before opening the frontend. The pinned inference dependencies match the model metadata. The Render requirements omit training, plotting, Parquet and test packages.

## Vercel

Import the same repository. Set the production branch to main, root directory to `frontend`, framework to Vite, install command to `npm ci`, build command to `npm run build` and output directory to `dist`. Use Node.js 22.x. [vercel.json](frontend/vercel.json) handles client-side routes on refresh.

Set the Production variable `VITE_API_BASE_URL` to the assigned HTTPS Render origin, for example `https://silentleak-api.onrender.com`. Do not append /api/v1. Deploy again whenever this variable changes. Use the production Vercel URL for judging. Preview domains require separate explicit CORS configuration.

## Before the presentation

1. Open the API health URL early. Free instances can sleep. Check the Vercel production domain against the Render CORS value.
2. Open Demo Simulator and run Gradual data leak. Open Slow Leak Detection and reload /slow-leak to verify SPA routing.
3. Open a private window. Its account list should start empty. Run an approved transfer and confirm zero estimated exposure. Check the first window still has its own history.
4. Keep one browser profile for the presentation. Use synthetic data and fictional notes only.

## Scope

- Public mode only accepts simulated inputs. The raw engineered-record endpoint and interactive API documentation are unavailable. Health, scenario descriptions and benchmark metrics remain readable. Local mode keeps the full API.
- Browser profiles receive a random workspace key stored in local storage and sent in X-Demo-Workspace. Anyone with the key can access that workspace. This is anonymous demo isolation, not user authentication. Tabs at the same origin can share a workspace. Never share keys.
- Each workspace uses a separate in-memory SQLite database and detector state. Restarting or redeploying loses the workspace. Idle workspaces expire after 30 minutes on the next workspace request. Start a new run if the saved filter points at a previous session. A single worker is essential.
- Maximum 32 active workspaces. Per workspace, allow 16 runs and 300 writes before expiry. Public requests allow 8 KiB JSON writes, two concurrent writes and 120 writes per minute across the service. Custom inputs allow 1–14 days, 0–10,000 actions per channel and up to 10,000 MB per day. Limits are basic safeguards. A public visitor can exhaust shared capacity. Do not use this deployment for operational monitoring.
- No real files are transferred or blocked. See the [README](README.md) for benchmark limitations and local instructions.

[Render port binding](https://render.com/docs/web-services) · [Python versions](https://render.com/docs/python-version) · [Free instance limits](https://render.com/docs/free) · [Vercel Vite routing](https://vercel.com/docs/frameworks/frontend/vite)

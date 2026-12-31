/**
 * Centralized API client for SILENTLEAK FastAPI backend (/api/v1).
 * Never returns fake/hardcoded detection data; surfaces HTTP errors cleanly.
 */

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

const API_V1 = `${API_BASE_URL}/api/v1`;

// Anonymous capability for the hosted demo. Never put it in URLs or build variables.
function demoWorkspace() {
  const value = crypto.randomUUID().replaceAll("-", "");
  try {
    const stored = localStorage.getItem("silentleak_workspace");
    if (/^[a-f0-9]{32}$/.test(stored)) return stored;
    localStorage.setItem("silentleak_workspace", value);
  } catch { /* This tab can still run the demo without persistent storage. */ }
  return value;
}
const workspace = import.meta.env.VITE_API_BASE_URL ? demoWorkspace() : null;

export class ApiError extends Error {
  constructor(message, status, detail) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function request(path, { method = "GET", params = null, body = null } = {}) {
  const url = new URL(`${API_V1}${path}`);
  if (params) {
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") {
        url.searchParams.set(k, String(v));
      }
    });
  }

  let res;
  try {
    res = await fetch(url.toString(), {
      method,
      headers: {
        Accept: "application/json",
        ...(workspace ? { "X-Demo-Workspace": workspace } : {}),
        ...(body !== null ? { "Content-Type": "application/json" } : {}),
      },
      ...(body !== null ? { body: JSON.stringify(body) } : {}),
    });
  } catch (networkErr) {
    throw new ApiError(
      `Cannot reach backend at ${API_BASE_URL}. Ensure FastAPI/Uvicorn is running.`,
      0,
      String(networkErr)
    );
  }

  let data = null;
  const text = await res.text();
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }

  if (!res.ok) {
    const detail =
      (data && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))) ||
      `HTTP ${res.status}`;
    throw new ApiError(detail, res.status, data);
  }

  return data;
}

export const api = {
  health: () => request("/health"),

  dashboardSummary: (sessionId) =>
    request("/dashboard/summary", { params: { session_id: sessionId || null } }),

  listUsers: (sessionId, riskBand) =>
    request("/users", { params: { session_id: sessionId || null, risk_band: riskBand || null } }),

  getUser: (userId, sessionId) =>
    request(`/users/${encodeURIComponent(userId)}`, { params: { session_id: sessionId || null } }),

  getUserTimeline: (userId, sessionId) =>
    request(`/users/${encodeURIComponent(userId)}/timeline`, {
      params: { session_id: sessionId || null },
    }),

  listAlerts: ({ sessionId, userId, severity, status, page = 1, pageSize = 20 } = {}) =>
    request("/alerts", {
      params: {
        session_id: sessionId || null,
        user_id: userId || null,
        severity: severity || null,
        status: status || null,
        page,
        page_size: pageSize,
      },
    }),

  getAlertDetail: (alertId) => request(`/alerts/${alertId}`),

  listIncidents: ({ sessionId, status, severity } = {}) =>
    request("/incidents", {
      params: {
        session_id: sessionId || null,
        status: status || null,
        severity: severity || null,
      },
    }),

  updateIncidentStatus: (incidentId, payload) =>
    request(`/incidents/${incidentId}/status`, { method: "PATCH", body: payload }),

  submitIncidentResponse: (incidentId, payload) =>
    request(`/incidents/${incidentId}/response`, { method: "POST", body: payload }),

  customActivity: body => request("/activity/custom", {method:"POST",body}),

  listDemoScenarios: () => request("/demo/scenarios"),

  runDemo: (payload) => request("/demo/run", { method: "POST", body: payload }),

  resetDemo: (sessionId) =>
    request("/demo/reset", { method: "POST", body: { session_id: sessionId } }),

  riskTrends: ({ sessionId, userId } = {}) =>
    request("/analytics/risk-trends", {
      params: { session_id: sessionId || null, user_id: userId || null },
    }),

  exposure: (sessionId) =>
    request("/analytics/exposure", { params: { session_id: sessionId || null } }),

  modelMetrics: () => request("/model/metrics"),
};

export function formatBytes(bytes) {
  if (bytes === null || bytes === undefined) return "Unavailable";
  if (bytes === 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let val = Math.abs(bytes);
  let i = 0;
  while (val >= 1024 && i < units.length - 1) {
    val /= 1024;
    i += 1;
  }
  return `${val >= 100 || i === 0 ? val.toFixed(0) : val.toFixed(2)} ${units[i]}`;
}

export function formatPct(val, digits = 2) {
  if (val === null || val === undefined) return "N/A";
  return `${(Number(val) * 100).toFixed(digits)}%`;
}

export function formatScore(val, digits = 1) {
  if (val === null || val === undefined) return "N/A";
  return Number(val).toFixed(digits);
}

import React from "react";

const BAND_STYLES = {
  Low: "bg-emerald-500/15 text-emerald-400 border-emerald-500/30",
  Medium: "bg-yellow-500/15 text-yellow-400 border-yellow-500/30",
  High: "bg-orange-500/15 text-orange-400 border-orange-500/30",
  Critical: "bg-red-500/15 text-red-400 border-red-500/30",
};

const BAND_DOTS = {
  Low: "bg-emerald-400",
  Medium: "bg-yellow-400",
  High: "bg-orange-400",
  Critical: "bg-red-400",
};

export const RISK_COLORS = {
  Low: "#22c55e",
  Medium: "#eab308",
  High: "#f97316",
  Critical: "#ef4444",
};

export function RiskBadge({ band, score }) {
  const key = band || "Low";
  const style = BAND_STYLES[key] || BAND_STYLES.Low;
  const dot = BAND_DOTS[key] || BAND_DOTS.Low;
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium border whitespace-nowrap ${style}`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${dot}`} />
      <span>{key}</span>
      {score !== undefined && score !== null && (
        <span className="font-mono opacity-90">{Number(score).toFixed(1)}</span>
      )}
    </span>
  );
}

export function StatusBadge({ status }) {
  const map = {
    open: "bg-cyan-500/15 text-cyan-300 border-cyan-500/30",
    investigating: "bg-yellow-500/15 text-yellow-300 border-yellow-500/30",
    escalated: "bg-orange-500/15 text-orange-300 border-orange-500/30",
    resolved: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    false_positive: "bg-slate-500/20 text-slate-300 border-slate-500/30",
    approved: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    rejected: "bg-red-500/15 text-red-300 border-red-500/30",
    pending: "bg-slate-500/20 text-slate-300 border-slate-500/30",
    actionable_alert: "bg-red-500/15 text-red-300 border-red-500/30",
    watchlist_low_confidence: "bg-yellow-500/15 text-yellow-300 border-yellow-500/30",
    none: "bg-slate-500/15 text-slate-400 border-slate-600/30",
  };
  const cls = map[status] || "bg-slate-500/15 text-slate-300 border-slate-600/30";
  const label = String(status || "unknown").replace(/_/g, " ");
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-medium border capitalize whitespace-nowrap ${cls}`}>
      {label}
    </span>
  );
}

export function SimTag({ label = "SIMULATED" }) {
  return (
    <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono font-medium bg-cyan-500/10 text-cyan-300 border border-cyan-500/25 tracking-wide uppercase whitespace-nowrap">
      {label}
    </span>
  );
}

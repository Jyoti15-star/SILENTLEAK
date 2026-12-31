import React from "react";
import { AlertTriangle, Database, Loader2, RefreshCw, WifiOff } from "lucide-react";

export function LoadingState({ label = "Loading activity..." }) {
  return (
    <div className="soc-card p-10 flex flex-col items-center justify-center gap-3 text-soc-muted">
      <Loader2 className="w-6 h-6 animate-spin text-soc-cyan" />
      <p className="text-sm">{label}</p>
    </div>
  );
}

export function ErrorState({ message, onRetry, isOffline = false }) {
  const Icon = isOffline ? WifiOff : AlertTriangle;
  return (
    <div className="soc-card p-6 border-red-500/30 bg-red-500/5 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
      <div className="flex items-start gap-3">
        <Icon className="w-5 h-5 text-red-400 shrink-0 mt-0.5" />
        <div>
          <h3 className="text-sm font-semibold text-red-300">
            {isOffline ? "Backend Offline" : "Request Failed"}
          </h3>
          <p className="text-xs text-soc-muted mt-0.5 break-words">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          onClick={onRetry}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-soc-elevated hover:bg-soc-border border border-soc-border text-soc-text transition-colors shrink-0"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title = "No records found", description, action }) {
  return (
    <div className="soc-card p-10 flex flex-col items-center justify-center text-center gap-2.5">
      <div className="w-10 h-10 rounded-full bg-soc-elevated border border-soc-border flex items-center justify-center">
        <Database className="w-5 h-5 text-soc-muted" />
      </div>
      <h3 className="text-sm font-semibold text-soc-text">{title}</h3>
      {description && <p className="text-xs text-soc-muted max-w-md">{description}</p>}
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}


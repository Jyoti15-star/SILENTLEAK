import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, BrainCircuit, Info } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, formatPct } from "../api/client";
import { useSession } from "../context/SessionContext";
import { StatCard } from "../components/StatCard";
import { ErrorState, LoadingState } from "../components/StateViews";

export default function ModelPerformance() {
  const {health} = useSession();
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const m = await api.modelMetrics();
      setMetrics(m);
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (loading) return <LoadingState label="Loading benchmark model metrics..." />;
  if (error) return <ErrorState message={error.message} isOffline={error.status === 0} onRetry={load} />;
  if (!metrics) return null;

  const pm = metrics.primary_model;
  const valM = pm.validation_primary;
  const testM = pm.reused_test_benchmark_primary;
  const ifM = metrics.secondary_anomaly_model;
  const ifTest = ifM.reused_test_benchmark_primary;

  const compareChart = [
    { metric: "PR-AUC", primary_val: valM.pr_auc, primary_test: testM.pr_auc, if_test: ifTest.pr_auc },
    { metric: "ROC-AUC", primary_val: valM.roc_auc, primary_test: testM.roc_auc, if_test: ifTest.roc_auc },
    { metric: "Precision", primary_val: valM.precision, primary_test: testM.precision, if_test: ifTest.precision },
    { metric: "Recall", primary_val: valM.recall, primary_test: testM.recall, if_test: ifTest.recall },
    { metric: "F1-Score", primary_val: valM.f1_score, primary_test: testM.f1_score, if_test: ifTest.f1_score },
  ];

  const slVal = metrics.slow_leak_policies?.validation || [];
  const slTest = metrics.slow_leak_policies?.reused_test_benchmark || [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Model Performance</h1>
        <p className="text-sm text-soc-muted mt-0.5">
          Technical Details · CERT r4.2 benchmark results, independent of demo sessions
        </p>
      </div>

      {/* Reused benchmark disclaimer */}
      <div className="soc-card p-3.5 border-yellow-500/30 bg-yellow-500/5 flex items-start gap-2.5 text-sm">
        <AlertTriangle className="w-4 h-4 text-yellow-400 shrink-0 mt-0.5" />
        <p className="text-soc-text leading-relaxed">
          <strong className="text-yellow-300">Benchmark Provenance:</strong> Original CERT{" "}
          <span className="font-mono">test.parquet</span> was inspected in Phase 3; Phase 3B/4B test metrics below
          represent a <strong>reused benchmark</strong>, not a fresh independent final test. External attacker
          detection has <strong>not</strong> been independently validated by CERT.
        </p>
      </div>

      {health && <details><summary>System readiness</summary>
        <p>Database {health.database_ready?"ready":"unavailable"} · Primary model {health.primary_model_loaded?"loaded":"unavailable"} · Secondary model {health.secondary_anomaly_model_loaded?"loaded":"unavailable"}</p>
      </details>}
      <div className="grid grid-cols-2 md:grid-cols-3 2xl:grid-cols-6 gap-3">
        <StatCard title="PR-AUC (Test)" value={testM.pr_auc.toFixed(4)} subtitle={`Val: ${valM.pr_auc.toFixed(4)}`} icon={BrainCircuit} accent="cyan" />
        <StatCard title="ROC-AUC (Test)" value={testM.roc_auc.toFixed(4)} subtitle={`Val: ${valM.roc_auc.toFixed(4)}`} accent="cyan" />
        <StatCard title="Precision" value={formatPct(testM.precision, 2)} subtitle={`Val: ${formatPct(valM.precision, 2)}`} accent="green" />
        <StatCard title="Recall" value={formatPct(testM.recall, 2)} subtitle={`Val: ${formatPct(valM.recall, 2)}`} accent="green" />
        <StatCard title="F1-Score" value={testM.f1_score.toFixed(4)} subtitle={`Val: ${valM.f1_score.toFixed(4)}`} accent="yellow" />
        <StatCard title="FPR / Acc" value={formatPct(testM.false_positive_rate, 3)} subtitle={`Acc: ${formatPct(testM.accuracy, 2)}`} accent="orange" />
      </div>

      {/* Chart + Confusion Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="soc-card p-4 lg:col-span-7">
          <h2 className="text-sm font-semibold">Primary Model vs Isolation Forest</h2>
          <p className="text-sm text-soc-muted mb-3">
            Standalone HistGradientBoosting ({pm.feature_count} features, threshold {pm.frozen_threshold.toFixed(4)}) vs IF ({ifM.feature_count} features)
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={compareChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f3252" />
                <XAxis dataKey="metric" tick={{ fill: "#8ea3c2", fontSize: 11 }} stroke="#1f3252" />
                <YAxis domain={[0, 1]} tick={{ fill: "#8ea3c2", fontSize: 11 }} stroke="#1f3252" />
                <Tooltip contentStyle={{ backgroundColor: "#0d1626", borderColor: "#1f3252", borderRadius: 8, fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="primary_val" name="Primary (Val)" fill="#22d3ee" radius={[3, 3, 0, 0]} />
                <Bar dataKey="primary_test" name="Primary (Reused Test)" fill="#22c55e" radius={[3, 3, 0, 0]} />
                <Bar dataKey="if_test" name="Isolation Forest (Test)" fill="#f97316" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="soc-card p-4 lg:col-span-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold">Confusion Matrix (Reused Test — Primary)</h2>
            <p className="text-sm text-soc-muted">
              Excludes uncertain <span className="font-mono">insider == -1</span> (2 rows)
            </p>
          </div>
          <div className="grid grid-cols-2 gap-2.5 text-center">
            <div className="rounded-lg p-4 bg-emerald-500/10 border border-emerald-500/25">
              <div className="text-[10px] uppercase text-emerald-300">True Negatives</div>
              <div className="text-xl font-bold font-mono mt-1">{testM.tn.toLocaleString()}</div>
            </div>
            <div className="rounded-lg p-4 bg-orange-500/10 border border-orange-500/25">
              <div className="text-[10px] uppercase text-orange-300">False Positives</div>
              <div className="text-xl font-bold font-mono mt-1">{testM.fp.toLocaleString()}</div>
            </div>
            <div className="rounded-lg p-4 bg-red-500/10 border border-red-500/25">
              <div className="text-[10px] uppercase text-red-300">False Negatives</div>
              <div className="text-xl font-bold font-mono mt-1">{testM.fn.toLocaleString()}</div>
            </div>
            <div className="rounded-lg p-4 bg-cyan-500/10 border border-cyan-500/25">
              <div className="text-[10px] uppercase text-cyan-300">True Positives</div>
              <div className="text-xl font-bold font-mono mt-1">{testM.tp.toLocaleString()}</div>
            </div>
          </div>
          <div className="text-sm text-soc-muted font-mono">
            Alerts/1,000 user-days: {testM.alerts_per_1000_user_days.toFixed(2)} &bull; Hybrid fusion primary: No
          </div>
        </div>
      </div>

      {/* Slow-leak policy table */}
      {slVal.length > 0 && (
        <div className="soc-card overflow-hidden">
          <div className="p-3.5 border-b border-soc-border text-sm font-semibold uppercase tracking-wider text-soc-muted">
            Slow-Leak Alert Prioritization Comparison (Validation vs Reused Test)
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm font-mono">
              <thead className="bg-soc-panel text-soc-muted text-sm uppercase">
                <tr>
                  <th className="py-2 px-4 font-sans">Split</th>
                  <th className="py-2 px-4 font-sans">Policy</th>
                  <th className="py-2 px-4">TP</th>
                  <th className="py-2 px-4">FP</th>
                  <th className="py-2 px-4">Precision</th>
                  <th className="py-2 px-4">Recall</th>
                  <th className="py-2 px-4">Alerts/1k</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-soc-border">
                {slVal.map((r) => (
                  <tr key={`val-${r.policy}`}>
                    <td className="py-2 px-4 text-cyan-300 font-sans">Validation</td>
                    <td className="py-2 px-4">{r.policy}</td>
                    <td className="py-2 px-4">{r.tp}</td>
                    <td className="py-2 px-4">{r.fp.toLocaleString()}</td>
                    <td className="py-2 px-4">{formatPct(r.precision, 2)}</td>
                    <td className="py-2 px-4">{formatPct(r.recall, 2)}</td>
                    <td className="py-2 px-4">{r.alerts_per_1000_user_days.toFixed(1)}</td>
                  </tr>
                ))}
                {slTest.map((r) => (
                  <tr key={`test-${r.policy}`} className="bg-soc-panel/30">
                    <td className="py-2 px-4 text-soc-muted font-sans">Reused Test</td>
                    <td className="py-2 px-4">{r.policy}</td>
                    <td className="py-2 px-4">{r.tp}</td>
                    <td className="py-2 px-4">{r.fp.toLocaleString()}</td>
                    <td className="py-2 px-4">{formatPct(r.precision, 2)}</td>
                    <td className="py-2 px-4">{formatPct(r.recall, 2)}</td>
                    <td className="py-2 px-4">{r.alerts_per_1000_user_days.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Limitations */}
      <div className="soc-card p-4 space-y-2">
        <div className="flex items-center gap-2 text-sm font-semibold">
          <Info className="w-4 h-4 text-soc-cyan" />
          <span>Model Limitations</span>
        </div>
        <ul className="list-disc list-inside text-sm text-soc-muted space-y-1.5 leading-relaxed">
          {(metrics.limitations || []).map((lim, i) => (
            <li key={i}>{lim}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}


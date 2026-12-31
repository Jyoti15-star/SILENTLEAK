import React from "react";
import {Link} from "react-router-dom";
import {api,formatBytes} from "../api/client";
import {useSession} from "../context/SessionContext";
import {StatCard} from "../components/StatCard";
import {RiskBadge,StatusBadge} from "../components/RiskBadge";
import {EmptyState} from "../components/StateViews";
import {allAlerts,describe,slow,Trend,useRequest,when} from "../components/Investigation";

export default function OverviewDashboard() {
  const {sessionId,dataVersion} = useSession();
  const {state,data} = useRequest(() => Promise.all([
    api.dashboardSummary(sessionId), api.riskTrends({sessionId}),
    allAlerts({sessionId}), api.exposure(sessionId)
  ]),[sessionId,dataVersion]);
  if(state) return state;
  const [summary,trends,alerts,exposure] = data;
  const warning = alerts.find(a => slow(a) && !["resolved","false_positive"].includes(a.status));
  const points = trends.points.map(p => ({...p,date:p.date_utc}));
  return <div className="stack">
    <div className="pair"><h1>Overview</h1>
      <Link className="btn primary" to={summary.monitored_users?"/monitoring":"/simulator"}>
        {summary.monitored_users?"Investigate activity":"Run a demo"} →</Link>
    </div>
    <div className="stats">
      <StatCard title="Monitored Accounts" value={summary.monitored_users}/>
      <StatCard title="High-Risk Accounts" value={summary.high_or_critical_users} subtitle="High or critical"/>
      <StatCard title="Open Incidents" value={summary.open_incidents}/>
      <StatCard title="Estimated Data Exposure" value={formatBytes(exposure.exposure_available_events ? exposure.total_potential_unauthorized_exposure_bytes : null)}
        subtitle={exposure.exposure_available_events ? "Based on known transfers" : "No transfer sizes available"}/>
    </div>
    {warning && <div className="notice pair">
      <div><strong>Possible slow leak · {warning.user_id}</strong><p>Repeated activity across several channels needs review.</p></div>
      <Link to={"/slow-leak?alert="+warning.id}>Investigate slow leak →</Link>
    </div>}
    {!points.length ? <EmptyState title="No activity in this session" description="Run a simulation or show all sessions."/> :
      <section className="panel">
        <div className="pair"><h2>Suspicious activity</h2><small>Flagged assessments per day · UTC</small></div>
        <Trend data={points} series={[[ "alerts","Flagged assessments" ]]}/>
      </section>}
    <section className="panel">
      <div className="pair"><h2>Recent security alerts</h2><Link to="/alerts">View all →</Link></div>
      {alerts.length ? <table className="recent">
        <thead><tr><th>Account</th><th>Activity</th><th>Severity</th><th>Time (UTC)</th><th>Status</th></tr></thead>
        <tbody>{alerts.slice(0,6).map(a => <tr key={a.id}>
          <td>{a.user_id}</td><td><Link to={"/alerts?id="+a.id}>{describe(a)}</Link></td>
          <td><RiskBadge band={a.severity}/></td><td>{when(a)}</td><td><StatusBadge status={a.status}/></td>
        </tr>)}</tbody>
      </table> : <p className="mt-4">No alerts recorded.</p>}
    </section>
    {!!points.length && <details><summary>Risk trends and assessment breakdown</summary>
      <h3>Assessments by risk level</h3>
      {Object.entries(summary.risk_band_distribution).map(([name,count])=>
        <div key={name} className="row"><span className="w-20">{name}</span>
          <progress className="flex-1 h-2 accent-blue-300" value={count} max={summary.total_assessments} aria-label={name}/>{count}</div>)}
      <Trend data={points} score series={[[ "avg_risk_score","Average risk" ],["max_risk_score","Highest risk"]]}/>
      <p>{exposure.exposure_unavailable_events} assessments lacked transfer sizes. Estimated exposure excludes approved transfers and does not confirm data loss.</p>
    </details>}
  </div>;
}
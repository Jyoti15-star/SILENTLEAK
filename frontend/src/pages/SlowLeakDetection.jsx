import React,{useState} from "react";
import RiskHistory from "../components/RiskHistory";
import {useSearchParams} from "react-router-dom";
import {api,formatBytes} from "../api/client";
import {useSession} from "../context/SessionContext";
import {RiskBadge} from "../components/RiskBadge";
import {EmptyState} from "../components/StateViews";
import {allAlerts,describe,slow,Tabs,Technical,Trend,useRequest} from "../components/Investigation";

const key = a=>JSON.stringify([a.session_id,a.user_id]);

export default function SlowLeakDetection() {
  const {sessionId,dataVersion} = useSession();
  const [params] = useSearchParams();
  const [selected,select] = useState(params.get("account"));
  const {state,data} = useRequest(()=>Promise.all([
    api.listUsers(sessionId), api.riskTrends({sessionId}), allAlerts({sessionId})
  ]),[sessionId,dataVersion]);
  if(state) return state;
  const [{items},trends,alerts] = data;
  const lead = alerts.find(a=>String(a.id)===params.get("alert")) || alerts.find(slow);
  const current = items.find(a=>key(a)===selected) || (lead && items.find(a=>key(a)===key(lead))) || items[0];
  return <div className="stack">
    <h1>Activity Monitoring</h1><Tabs/>
    <div className="pair">
      <div><h2>Slow Leak Detection</h2><p>Small, repeated transfers can add up over several days.</p></div>
      {current && <select className="max-w-full md:max-w-xs" aria-label="Account" value={key(current)} onChange={e=>select(e.target.value)}>
        {items.map(a=><option key={key(a)} value={key(a)}>{a.user_id}{items.some(b=>a!==b && b.user_id===a.user_id)?" · "+a.session_id:""}</option>)}
      </select>}
    </div>
    {current ? <History account={current} trends={trends.points} version={dataVersion}/> :
      <EmptyState title="No account history" description="Run the gradual transfer demo to explore a slow leak."/>}
  </div>;
}

function History({account:{user_id:id,session_id:sid},trends,version}) {
  const {state,data} = useRequest(()=>Promise.all([api.getUserTimeline(id,sid),api.exposure(sid)]),[sid,id,version]);
  if(state) return state;
  const [{timeline},exposure] = data;
  const amount = exposure.by_user.find(u=>u.user_id===id);
  let total = 0;
  const points = timeline.map(({event_date_utc:date,activity:a,risk})=>{
    total += a.http_n_cloudf;
    return {date,...a,...risk,cumulative:total};
  });
  const watch = points.filter(p=>p.slow_leak_tier==="watchlist_low_confidence");
  const actionable = points.filter(p=>p.slow_leak_tier==="actionable_alert");
  const flagged = points.filter(p=>p.slow_leak_tier!=="none" || p.triggered_rule_ids.length);
  return <>
    <div className={actionable.length||watch.length?"notice pair":"panel pair"}>
      <div><h3>{actionable.length?"Possible slow leak detected":watch.length?"Repeated activity to watch":"No slow leak flags"}</h3>
        <p>{watch.length} events to watch · {actionable.length} requiring review</p>
        {!!actionable.length && <p>Check file destinations and confirm that repeated transfers were approved.</p>}</div>
      <div><small>Estimated account exposure</small><h2>{formatBytes(amount?.potential_unauthorized_exposure_bytes)}</h2></div>
    </div>
    <RiskHistory timeline={timeline}/>
    <section className="panel"><h2>Cloud file activity over time</h2>
      <p>Running total of cloud file actions. Daily transfer sizes are unavailable.</p>
      <Trend data={points} series={[["cumulative","Cloud file actions to date"],["http_n_cloudf","Daily cloud file actions"]]}/>
    </section>
    <section className="panel"><h2>Daily activity by channel</h2>
      <Trend data={points} series={[["n_file","Files"],["n_usb","USB"],["http_n_cloudf","Cloud"],["n_afterhourallact","After hours"]]}/>
    </section>
    {!!flagged.length && <section className="panel"><h2>Flagged activity</h2>
      {flagged.map((p,i)=><div className="grid grid-cols-[1fr_auto] gap-1 py-3 border-b border-soc-border" key={i}><small>{p.date}</small><RiskBadge band={p.risk_band}/><span className="col-span-2">{describe(p)}</span></div>)}
    </section>}
    <details><summary>Technical details</summary>
      <p>Session {sid} · Peak slow leak score {Math.max(...points.map(p=>p.slow_leak_score)).toFixed(1)}</p>
      <Trend data={points} score series={[["slow_leak_score","Slow leak"],["final_risk_score","Final risk"]]}/>
      <h3>Average slow leak score across the selected session filter</h3>
      <Trend data={trends.map(p=>({...p,date:p.date_utc}))} series={[["avg_slow_leak_score","Average slow leak score"]]}/>
      {flagged.map((p,i)=><div key={i}>{p.date}<Technical risk={p}/></div>)}
    </details>
  </>;
}
import React,{useState} from "react";
import RiskHistory from "../components/RiskHistory";
import {Link} from "react-router-dom";
import {api,formatBytes} from "../api/client";
import {useSession} from "../context/SessionContext";
import {RiskBadge} from "../components/RiskBadge";
import {EmptyState} from "../components/StateViews";
import {describe,evidence,Tabs,Technical,Trend,useRequest} from "../components/Investigation";

export default function ThreatMonitoring() {
  const {sessionId,dataVersion} = useSession();
  const [query,search] = useState("");
  const [band,filter] = useState("");
  const [selected,select] = useState("");
  const {state,data} = useRequest(()=>api.listUsers(sessionId,band),[sessionId,band,dataVersion]);
  const accounts = data?.items.filter(a=>[a.user_id,a.device_id,a.session_id].join(" ").toLowerCase().includes(query.trim().toLowerCase())) || [];
  const key = a=>JSON.stringify([a.session_id,a.user_id]);
  const current = accounts.find(a=>key(a)===selected) || accounts[0];
  return <div className="stack">
    <h1>Activity Monitoring</h1><Tabs/>
    <div className="filters">
      <input aria-label="Search accounts" placeholder="Search account, device or session" value={query} onChange={e=>search(e.target.value)}/>
      <select aria-label="Risk level" value={band} onChange={e=>filter(e.target.value)}>
        <option value="">All risk levels</option>{["Critical","High","Medium","Low"].map(b=><option key={b}>{b}</option>)}
      </select>
    </div>
    {state || (!current ? <EmptyState title="No matching accounts" description="Clear your filters or run a simulation."/> :
      <div className="split">
        <div className="soc-card queue">{accounts.map(a=><button key={key(a)} className={"choice "+(a===current?"selected":"")} onClick={()=>select(key(a))}>
          <div className="pair"><strong>{a.user_id}</strong><RiskBadge band={a.current_risk_band}/></div>
          <small>{a.device_id} · {a.total_events} events</small>
          {accounts.some(b=>a!==b && a.user_id===b.user_id) && <small>{a.session_id}</small>}
        </button>)}</div>
        <Account account={current} version={dataVersion}/>
      </div>)}
  </div>;
}

function Account({account:{user_id:id,session_id:sid},version}) {
  const {state,data} = useRequest(()=>Promise.all([api.getUser(id,sid),api.getUserTimeline(id,sid),api.exposure(sid),
    api.listAlerts({sessionId:sid,userId:id,pageSize:1})]),[id,sid,version]);
  if(state) return state;
  const [profile,{timeline},exposure,alerts] = data;
  const risk = profile.latest_assessment;
  const amount = exposure.by_user.find(u=>u.user_id===id);
  const points = timeline.map(({event_date_utc:date,risk:r})=>({date,...r,anomaly:r.isolation_forest_norm_score*100,model:r.supervised_threat_score*100}));
  return <div className="stack">
    <section className="panel stack">
      <div><div className="pair"><h2>{id}</h2><RiskBadge band={profile.current_risk_band}/></div>
        <p>{profile.device_id} · {profile.total_alerts} {profile.total_alerts===1?"alert":"alerts"}</p></div>
      {risk && <>
        <div><h3>What was detected?</h3><p>{describe(risk)}</p><h3 className="mt-3">Why was it flagged?</h3>
          <p>{evidence(risk)}</p>
          <h3 className="mt-3">What should the security analyst do?</h3><p>{risk.slow_leak_tier==="actionable_alert" ? "Several types of activity have increased over time. Review the pattern and verify the destinations." :
            risk.triggered_rule_ids?.some(id=>id.startsWith("R5_")) ? "Review the network warning and verify the destination." :
            risk.risk_band==="Low" ? "Continue monitoring for changes." : "Verify who received the files and whether the account owner approved the activity."}</p>
        </div>
        <div className="pair"><p>Estimated exposure from known transfers</p><strong>{formatBytes(amount?.potential_unauthorized_exposure_bytes)}</strong></div>
        <div className="row">{alerts.items.length>0 && <Link to={"/alerts?id="+alerts.items[0].id}>Review latest alert →</Link>}
          <Link to={"/slow-leak?account="+encodeURIComponent(JSON.stringify([sid,id]))}>View slow leak history →</Link></div>
        <Technical risk={risk}><p>Session {sid}</p>
          <Trend data={points} score series={[["final_risk_score","Final risk"],["base_risk_score","Base risk"],["slow_leak_score","Slow leak"],["anomaly","Anomaly"],["model","Classifier"]]}/>
        </Technical>
      </>}
    </section>
    <RiskHistory timeline={timeline}/>
    <section className="panel"><h2>Activity timeline</h2><p>Recorded actions per day · UTC</p>
      <div className="scroll"><table><thead><tr>{["Date","All","Files","USB","Cloud","After hours","Risk"].map(h=><th key={h}>{h}</th>)}</tr></thead>
        <tbody>{timeline.map(({activity:a,risk:r,event_date_utc:date,event_ts})=><tr key={event_ts}>
          <td>{date}</td>{[a.n_allact,a.n_file,a.n_usb,a.http_n_cloudf,a.n_afterhourallact].map((n,i)=><td key={i}>{Math.round(n)}</td>)}
          <td><RiskBadge band={r.risk_band}/></td>
        </tr>)}</tbody></table></div>
    </section>
  </div>;
}
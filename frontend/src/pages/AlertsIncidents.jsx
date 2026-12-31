import React,{useState} from "react";
import {useSearchParams} from "react-router-dom";
import {api,formatBytes} from "../api/client";
import {useSession} from "../context/SessionContext";
import {RiskBadge,StatusBadge} from "../components/RiskBadge";
import {EmptyState} from "../components/StateViews";
import {allAlerts,describe,evidence,Technical,useRequest,when} from "../components/Investigation";

const statuses = ["open","investigating","escalated","resolved","false_positive"].map(s=>
  <option key={s} value={s}>{s[0].toUpperCase()+s.slice(1).replace("_"," ")}</option>);

export default function AlertsIncidents() {
  const {sessionId,dataVersion,bumpDataVersion} = useSession();
  const [params,update] = useSearchParams();
  const [severity,setSeverity] = useState("");
  const [status,setStatus] = useState("");
  const [query,search] = useState("");
  const [message,notify] = useState("");
  const {state,data} = useRequest(()=>allAlerts({sessionId,severity,status}),[sessionId,severity,status,dataVersion]);
  const alerts = data?.filter(a=>[a.user_id,describe(a),a.title,a.incident_id,a.session_id].join(" ").toLowerCase().includes(query.trim().toLowerCase())) || [];
  const current = alerts.find(a=>String(a.id)===params.get("id")) || alerts[0];
  const groups = new Map();
  for(const a of alerts) {
    const key = JSON.stringify([a.session_id,a.user_id,describe(a)]);
    if(!groups.has(key)) groups.set(key,[]);
    groups.get(key).push(a);
  }
  function saved(text) {
    notify(text);
    bumpDataVersion();
  }
  return <div className="stack">
    <h1>Alerts &amp; Incidents</h1>
    <div className="filters" onChange={()=>notify("")}>
      <input aria-label="Search alerts" placeholder="Search account, activity or incident number" value={query} onChange={e=>search(e.target.value)}/>
      <select aria-label="Severity" value={severity} onChange={e=>setSeverity(e.target.value)}>
        <option value="">All severities</option>{["Critical","High","Medium","Low"].map(s=><option key={s}>{s}</option>)}
      </select>
      <select aria-label="Status filter" value={status} onChange={e=>setStatus(e.target.value)}><option value="">All statuses</option>{statuses}</select>
    </div>
    {message && <div role="status" className="text-emerald-300">{message}</div>}
    {state || (!current ? <EmptyState title="No matching alerts" description="Clear filters or run a simulation."/> :
      <div className="split">
        <div className="soc-card queue">
          <h3 className="p-4">Security alerts ({alerts.length})</h3>
          {Array.from(groups,([key,items])=>{
            const lead=items[0];
            const entries=items.map(a=><button className={"choice "+(current===a?"selected":"")} key={a.id}
            onClick={()=>{notify("");update({id:String(a.id)},{replace:true});}}>
            <div className="pair"><RiskBadge band={a.severity}/><StatusBadge status={a.status}/></div>
            {items.length===1 && <strong>{describe(a)}</strong>}<small>{a.user_id} · {a.event_date_utc} · Incident #{a.incident_id}</small>
          </button>);
            return items.length===1 ? entries : <details key={key} className="related" open={items.includes(current)}>
              <summary className="p-4">{describe(lead)} · {items.length} alerts
                <small className="block">{lead.user_id} · {items.at(-1).event_date_utc} – {lead.event_date_utc}</small>
                <small className="block">{lead.session_id}</small>
              </summary>{entries}
            </details>;
          })}
        </div>
        <Investigation key={current.id} id={current.id} saved={saved}/>
      </div>)}
  </div>;
}

function Investigation({id,saved}) {
  const {state,data:a} = useRequest(async()=>{
    const alert=await api.getAlertDetail(id);
    const {timeline}=await api.getUserTimeline(alert.user_id,alert.session_id);
    return {...alert,device:timeline.find(e=>e.event_ts===alert.event_ts)?.device_id};
  },[id]);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState("");
  if(state) return state;
  const incident = a.incident;
  async function submit(e) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const decision = e.nativeEvent.submitter?.value;
    const analyst_id = "analyst_dashboard";
    setBusy(true);
    setError("");
    try {
      if(decision) {
        await api.submitIncidentResponse(incident.id,{analyst_id,decision,comment:form.get("comment")||null,
          action_summary:incident.recommended_actions[0] || "Simulated response"});
        saved("Incident #"+incident.id+" · Simulated response "+decision+". No real action was taken.");
      } else {
        const res = await api.updateIncidentStatus(incident.id,{analyst_id,status:form.get("status"),analyst_notes:form.get("notes")||null});
        saved("Incident #"+incident.id+" updated to "+res.status.replace("_"," ")+".");
      }
    } catch(err) { setError(err.message); }
    finally { setBusy(false); }
  }
  return <div className="stack">
    <section className="panel stack">
      <div><div className="pair"><small>Alert #{id} · {when(a)} UTC</small><RiskBadge band={a.severity}/></div>
        <h3>What was detected?</h3><h2>{describe(a)}</h2><p>{a.user_id} · {a.device || "Device unavailable"}</p></div>
      <div><h3>Why was it flagged?</h3>
        <p>{evidence(a)}</p>
        <p>Transferred {formatBytes(a.exposure.total_transferred_bytes)} · Estimated exposure {formatBytes(a.exposure.potential_unauthorized_exposure_bytes)}</p>
        <small>Simulated evidence. An alert alone cannot confirm theft.</small>
      </div>
      <Technical risk={{...a.scores,triggered_rule_ids:a.triggered_rule_ids}}>
        <p>Session {a.session_id}</p><p>{a.escalation_reasons.join(' ')}</p>
        {a.explanations.map((ex,i)=><p key={i}>{ex.message} · {ex.source_type.replaceAll("_"," ")}</p>)}
      </Technical>
    </section>
    {incident && <section className="panel stack">
      <div className="pair"><h2>Incident #{incident.id}</h2><StatusBadge status={incident.status}/></div>
      <div><h3>What should the security analyst do?</h3><small>Simulation only</small>
        <ul className="list-disc pl-5 muted">{incident.recommended_actions.map(act=><li key={act}>{act}</li>)}</ul>
      </div>
      <form className="row" onSubmit={submit}>
        <select name="status" aria-label="Incident status" defaultValue={incident.status}>{statuses}</select>
        <input name="notes" aria-label="Analyst notes" placeholder="Analyst notes"/>
        <button className="btn primary" disabled={busy}>Save status</button>
      </form>
      <div><div className="pair"><h3>Simulated response</h3><StatusBadge status={incident.response_status}/></div>
        <p>Records a decision only. No account or device will be blocked.</p></div>
      <form className="stack" onSubmit={e=>e.nativeEvent.submitter ? submit(e) : e.preventDefault()}>
        <input onKeyDown={e=>{if(e.key==='Enter') e.preventDefault();}} name="comment" aria-label="Response comment" placeholder="Optional comment for the audit log"/>
        <div className="row"><button disabled={busy} className="btn" value="approved">Approve simulated response</button>
          <button disabled={busy} className="btn" value="rejected">Reject recommendation</button></div>
      </form>
      {error && <p role="alert" className="text-red-300">{error}</p>}
    </section>}
  </div>;
}
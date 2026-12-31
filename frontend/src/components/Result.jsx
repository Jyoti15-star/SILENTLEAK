import React from "react";
import {Link} from "react-router-dom";
import {formatBytes} from "../api/client";
import {RiskBadge} from "./RiskBadge";
import {describe,evidence,Technical,Trend} from "./Investigation";

export function Result({latest:r,custom,history}) {
  return <section className="panel stack">
    <div className="pair"><h2>Latest assessment · {r.event_date_utc}</h2>
      <RiskBadge band={r.risk_band} score={custom?r.final_risk_score:undefined}/></div>
    <p>{r.user_id} · {r.device_id}</p>
    <div><h3>What was detected?</h3><p>{describe(r)}</p></div>
    {custom && <small>Transfer and exposure estimates below cover the latest day only. Review the account for the full run.</small>}
    <div className="pair"><span>Transferred · {formatBytes(r.exposure?.total_transferred_bytes)}</span>
      <strong>Estimated exposure · {formatBytes(r.exposure?.potential_unauthorized_exposure_bytes)}</strong></div>
    <div><h3>Why was it flagged?</h3><p>{evidence(r)}</p></div>
    <div><h3>What should the security analyst do?</h3><small>Simulation only</small>
      {r.response?.recommended_actions?.map(action=><p key={action}>{action}</p>)}</div>
    <div className="row"><Link to="/monitoring">Review account →</Link>
      {r.alert_id && <Link to={"/alerts?id="+r.alert_id}>Investigate alert →</Link>}
      {r.slow_leak_tier!=="none" && <Link to="/slow-leak">Review slow leak →</Link>}</div>
    <Technical risk={r}>
      <p>{r.escalation_reasons?.join(" ")}</p>
      {history && <Trend data={history} score series={[["final_risk_score","Final risk"],["base_risk_score","Base risk"],["slow_leak_score","Slow leak"]]}/>}
    </Technical>
  </section>;
}
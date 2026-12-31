import React, {useEffect, useState} from "react";
import {NavLink} from "react-router-dom";
import {LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend} from "recharts";
import {LoadingState, ErrorState} from "./StateViews";
import {api, formatScore} from "../api/client";

export function useRequest(fetchData, deps) {
  const [attempt, retry] = useState(0);
  const [result, set] = useState({});
  const key = JSON.stringify([...deps, attempt]);
  useEffect(() => {
    let active = true;
    fetchData().then(data => active && set({key,data}), error => active && set({key,error}));
    return () => { active = false; };
  }, [key]);
  if (result.key !== key) return {state:<LoadingState/>};
  if (result.error) return {state:<ErrorState message={result.error.message} isOffline={result.error.status===0} onRetry={() => retry(attempt+1)}/>};
  return result;
}

export async function allAlerts(params) {
  const items = [];
  for(let page=1;;page++) {
    const res = await api.listAlerts({...params,page,pageSize:100});
    items.push(...res.items);
    if (!res.items.length || items.length >= res.total) return items;
  }
}

const reasons = {
  R1: "Unusual account behavior",
  R2: "Sensitive files sent to an untrusted destination",
  R3: "Sensitive files shared from a possibly compromised device",
  R4: "Repeated activity suggests a slow leak",
  R5: "External network warning",
  R6: "Unexpected sharing of sensitive files"
};
const checks = {
  R1: "The account’s behavior matches a pattern that needs review.",
  R2: "The destination is untrusted and sharing was not approved.",
  R3: "An unapproved transfer came from a device that may be compromised.",
  R4: "Changes in several types of activity persisted across multiple days.",
  R5: "A simulated network warning calls for a review of the destination.",
  R6: "Sensitive data was shared without the expected approval."
};
export function evidence(a) {
  const reason=a.triggered_rule_ids?.map(id=>checks[id.split("_")[0]]).filter(Boolean).join(" ");
  if(reason) return reason;
  if(a.slow_leak_tier==="watchlist_low_confidence") return "Activity has increased repeatedly. More evidence is needed.";
  if(a.supervised_alert) return checks.R1;
  if(a.risk_band==="Low") return "No escalation rule was triggered for this low-risk record.";
  return "Review the recorded activity and supporting evidence in Technical details.";
}
export const slow = a => a.triggered_rule_ids?.some(id => id.startsWith("R4_"));
export function describe(a) {
  const labels = a.triggered_rule_ids?.map(id => reasons[id.split("_")[0]]).filter(Boolean);
  if (labels?.length) return labels[0];
  if (a.slow_leak_tier === "watchlist_low_confidence") return "Repeated activity to watch";
  if (a.supervised_alert) return reasons.R1;
  return a.risk_band === "Low" ? "Low risk activity" : "Unusual activity to review";
}
export function when(a) {
  return new Date(a.event_ts * 1000).toLocaleString("en-GB",{dateStyle:"medium",timeStyle:"short",timeZone:"UTC"});
}
export function Tabs() {
  return <nav className="tabs"><NavLink to="/monitoring">Accounts</NavLink><NavLink to="/slow-leak">Slow Leak Detection</NavLink></nav>;
}
export function Technical({risk,children}) {
  return <details><summary>Technical details</summary>
    <p>Base risk {formatScore(risk.base_risk_score)} · Final risk {formatScore(risk.final_risk_score)} · Slow leak {formatScore(risk.slow_leak_score)} ({risk.slow_leak_tier})</p>
    {risk.supervised_threat_score != null && <p>Classifier {formatScore(risk.supervised_threat_score,4)} · Alert {risk.supervised_alert ? "yes":"no"} · Isolation Forest (normalized) {formatScore(risk.isolation_forest_norm_score,4)}</p>}
    <p>{risk.triggered_rule_ids?.join(" · ")}</p>{children}
  </details>;
}

export function Trend({data,series,format,score=false}) {
  return <div className="plot">
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{top:12,right:24,bottom:2,left:4}}>
        <CartesianGrid vertical={false} stroke="#2b384d"/>
        <XAxis dataKey="date" tickFormatter={d => new Date(d+"T00:00:00Z").toLocaleDateString("en-GB",{day:"numeric",month:"short",timeZone:"UTC"})} minTickGap={26} tickMargin={9} axisLine={false} tickLine={false}/>
        <YAxis width={format?78:36} tickFormatter={format} allowDecimals={false} domain={score?[0,100]:[0,"auto"]} axisLine={false} tickLine={false}/>
        <Tooltip contentStyle={{background:"#101927",border:"1px solid #39485f",borderRadius:8}} formatter={format}/>
        {series.length>1 && <Legend/>}
        {series.map(([key,label],i)=><Line key={key} dataKey={key} name={label} stroke={["#85b6ff","#f2b861","#55c9b3","#cfabff","#e996ad"][i]} strokeWidth={2.5} dot={data.length<30?{r:2}:false} isAnimationActive={false}/>)}
      </LineChart>
    </ResponsiveContainer>
  </div>;
}
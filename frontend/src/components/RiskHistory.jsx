import React from "react";
import {LineChart,Line,ResponsiveContainer,Tooltip,XAxis,YAxis,CartesianGrid,ReferenceLine} from "recharts";

const colors = {Normal:"#76d4b0",Watchlist:"#e7c45d",Medium:"#efb963",High:"#ff9856",Critical:"#ff7979"};
function stage(r) {
  if(["Critical","High"].includes(r.risk_band)) return r.risk_band;
  if(r.slow_leak_tier==="watchlist_low_confidence") return "Watchlist";
  return r.risk_band==="Low" ? "Normal" : r.risk_band;
}
export default function RiskHistory({timeline}) {
  const points = timeline.map(e=>({...e,level:stage(e.risk),score:e.risk.final_risk_score,date:e.event_date_utc}));
  if(!points.length) return null;
  const watch = points.filter(p=>p.risk.slow_leak_tier==="watchlist_low_confidence");
  const first = points.find(p=>p.risk.slow_leak_tier==="actionable_alert");
  const custom = points[0].device_id==="SIM-DEVICE" && points.length>30;
  const count = custom ? points.length-30 : Math.min(7,Math.ceil(points.length/3));
  const normal = points.slice(0,-count).filter(p=>p.level==="Normal" && p.risk.slow_leak_tier==="none" && !p.risk.supervised_alert);
  const recent = points.slice(-count);
  const mean = (rows,key)=> (rows.reduce((sum,p)=>sum+p.activity[key],0)/rows.length).toFixed(1);
  return <section className="panel stack">
    <div><h2>Risk timeline</h2><small>Recorded risk out of 100 · Higher scores need closer review</small></div>
    <div className="row">{Object.keys(colors).filter(k=>points.some(p=>p.level===k)).map(k=>
      <span key={k} style={{color:colors[k]}}>● {k}</span>)}</div>
    <div className="plot">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={points} margin={{left:0,right:24,top:8}}>
          <CartesianGrid vertical={false} stroke="#2b384d"/>
          <XAxis dataKey="date" tickFormatter={s=>s.slice(5)} minTickGap={24}/>
          <YAxis domain={[0,100]} width={35}/>
          <Tooltip contentStyle={{background:"#101927",borderColor:"#39485f"}} formatter={(v,n,p)=>[v.toFixed(1),p.payload.level]}/>
          {first && <ReferenceLine x={first.date} stroke="#ffc471" strokeDasharray="5 4"/>}
          <Line dataKey="score" stroke="#96b8ec" strokeWidth={2} isAnimationActive={false}
            dot={({cx,cy,payload,index})=><circle key={index} cx={cx} cy={cy} r={payload===first?6:3} fill={colors[payload.level]} stroke="#101927"/>}/>
        </LineChart>
      </ResponsiveContainer>
    </div>
    {watch.length>0 && <p className="text-yellow-200">First watchlist warning · {watch[0].date} ({watch.length} records on watch)</p>}
    {first && <p className="text-amber-200">First actionable slow leak alert · {first.date}</p>}
    <div><h3>Activity comparison</h3>
      {!normal.length ? <p>More low-risk history is needed for comparison.</p> : <>
        <small>Average actions per record · {normal.length} earlier low-risk records without warnings vs. {count} most recent records</small>
        <table><thead><tr><th>Channel</th><th>Normal</th><th>Recent</th></tr></thead>
          <tbody>{[["Files","n_file"],["USB","n_usb"],["Cloud","http_n_cloudf"],["After hours","n_afterhourallact"]].map(([label,key])=>
            <tr key={key}><td>{label}</td><td>{mean(normal,key)}</td><td>{mean(recent,key)}</td></tr>)}</tbody>
        </table>
      </>}
    </div>
  </section>;
}
import React,{useEffect,useState} from "react";
import {Result} from "../components/Result";
import CustomActivity from "../components/CustomActivity";
import {api} from "../api/client";
import {useSession} from "../context/SessionContext";

import {EmptyState} from "../components/StateViews";
import {useRequest} from "../components/Investigation";

// Explanatory copy only. Assessments and recommendations come from the API.
const guides = {
  "1_normal_employee_behavior":["Everyday work","An employee uses their usual device during a normal workday.","Compare routine activity with unusual changes. Check whether any follow-up is needed."],
  "2_sudden_confidential_file_transfer":["Sudden file transfer","Someone copies confidential files after hours to an untrusted destination.","A sudden increase in uploads and USB use can indicate unauthorized sharing. Check the destination."],
  "3_gradual_low_volume_exfiltration":["Gradual data leak","Small increases in file, USB and cloud activity build up over several days.","One day can look ordinary. Look for a pattern across days and verify the transfers."],
  "4_potentially_compromised_account":["Possible account takeover","An employee account sends many attachments over the weekend.","The device may be compromised. Confirm who signed in and where the files went."],
  "5_suspicious_external_network_activity":["External network warning","A simulated network warning accompanies a small change in account activity.","An outside warning can warrant review even when behavior appears routine. Verify the destination."],
  "6_accidental_sensitive_file_sharing":["Accidental sharing","An employee sends a sensitive attachment to the wrong external recipient.","A single email can expose data. Verify the intended recipient and sharing permissions."],
  "7_authorized_high_volume_transfer_fp_control":["Approved large transfer","A regular high-volume user sends files to a trusted internal destination.","Large transfers can be legitimate. Check how approval affects the exposure estimate."]
};
const guide = sc=>guides[sc.scenario_id] || [sc.title,sc.description,"Review the activity and the recommended action."];

export default function DemoSimulator() {
  const {state,data} = useRequest(api.listDemoScenarios,[]);
  const [index,choose] = useState(0);
  const [locked,lock] = useState(false);
  if(state) return state;
  const scenarios = data.items;
  if(!scenarios.length) return <EmptyState title="No scenarios available"/>;
  return <div className="stack">
    <div><h1>Demo Simulator</h1><p>Choose a scenario to see how the system evaluates activity. All accounts and actions are simulated.</p></div>
    <div className="split">
      <div className="soc-card">{scenarios.map((s,i)=><button disabled={locked} key={s.scenario_id} className={"choice "+(index===i?"selected":"")} onClick={()=>choose(i)}>
        <span className="muted mr-3">{String(i+1).padStart(2,"0")}</span>{guide(s)[0]}
      </button>)}
        <button className={"choice "+(index===-1?"selected":"")} disabled={locked} onClick={()=>choose(-1)}>Custom Activity</button></div>
      {index===-1 ? <CustomActivity lock={lock} busy={locked}/> : <Replay key={index} scenario={scenarios[index]} lock={lock}/>}
    </div>
  </div>;
}

function Replay({scenario,lock}) {
  const {setSessionId,bumpDataVersion} = useSession();
  const [title,story,why] = guide(scenario);
  const [session,setSession] = useState(null);
  const [history,record] = useState([]);
  const [latest,result] = useState(null);
  const [playing,play] = useState(false);
  const [busy,setBusy] = useState(false);
  const [speed,setSpeed] = useState(600);
  const [error,setError] = useState("");
  const [completed,finish] = useState(false);
  const paused = !playing && !busy;
  useEffect(()=>lock(!paused),[paused,lock]);

  async function run(mode) {
    if(busy) return;
    setBusy(true);
    setError("");
    try {
      const fresh = mode==="full" || completed || !session;
      const sid = fresh ? "demo-"+scenario.scenario_id.split("_")[0]+"-"+crypto.randomUUID() : session;
      if(mode==="reset") {
        await api.resetDemo(session);
        record([]); result(null); finish(false); setSession(null);
        bumpDataVersion();
        return;
      }
      const response = await api.runDemo({scenario_id:scenario.scenario_id,session_id:sid,mode});
      const current = response.final_result || response.result;
      setSession(sid);
      setSessionId(sid);
      bumpDataVersion();
      finish(response.completed);
      if(response.completed) play(false);
      result(current);
      if(mode==="full") {
        record([]);
        const timeline = await api.getUserTimeline(current.user_id,sid);
        record(timeline.timeline.map(e=>({date:e.event_date_utc,...e.risk})));
      } else if(current) {
        record(prev=>[...(fresh?[]:prev),{date:current.event_date_utc,...current}]);
      }
    } catch(err) {
      play(false); setError(err.message);
    } finally {setBusy(false);}
  }
  useEffect(()=>{
    if(!playing || busy) return;
    const timer = setTimeout(()=>run("step"),speed);
    return ()=>clearTimeout(timer);
  },[playing,busy,speed]);

  return <div className="stack">
    <section className="panel stack">
      <div><h2>{title}</h2><p>{story}</p></div>
      <div><h3>What to look for</h3><p>{why}</p></div>
      <div className="row">
        <button className="btn primary" disabled={!paused} onClick={()=>run("full")}>Run scenario</button>
        <button className="btn" disabled={busy&&!playing} onClick={()=>play(!playing)}>{playing?"Pause":completed?"Replay":history.length?"Resume":"Play day by day"}</button>
        <button className="btn" disabled={!paused||completed} onClick={()=>run("step")}>Next day</button>
        <select aria-label="Replay speed" value={speed} onChange={e=>setSpeed(Number(e.target.value))}>
          <option value={1000}>Slow</option><option value={600}>Normal</option><option value={250}>Fast</option>
        </select>
        <button className="btn" disabled={!paused||!session} onClick={()=>run("reset")}>Reset session</button>
      </div>
      <div><div className="pair"><small>Day {history.length} of {scenario.total_steps}</small>
        <small>{busy?"Processing…":completed?"Complete":playing?"Playing":session?"Paused":"Ready"}</small></div>
        <progress className="w-full h-2 accent-blue-300" max={scenario.total_steps} value={history.length}/></div>
      <small>Run starts a new session. Reset clears only this run.</small>
      {error && <p role="alert" className="text-red-300">{error}</p>}
    </section>
    {latest && <Result latest={latest} history={history}/> }
  </div>;
}

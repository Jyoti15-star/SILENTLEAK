import React,{useState} from "react";
import {api} from "../api/client";
import {useSession} from "../context/SessionContext";
import {Result} from "./Result";
import RiskHistory from "./RiskHistory";

const inputs = [
  ["files","File actions",2],["usb","USB actions",0],["cloud","Cloud file actions",0],
  ["after_hours","After-hours actions",4],["size","Transfer size (MB)",1],["days","Days to repeat",1]
];
const choices = [
  ["file_sensitivity","File sensitivity",["internal","public","confidential","restricted"]],
  ["destination_trust","Destination",["trusted","internal","neutral","unknown","untrusted"]],
  ["approval","Authorization",["approved","unauthorized","unknown"]]
];

export default function CustomActivity({lock,busy}) {
  const {setSessionId,bumpDataVersion} = useSession();
  const [result,set] = useState(null);
  const [error,fail] = useState("");
  async function analyze(e) {
    e.preventDefault();
    const values = Object.fromEntries(new FormData(e.currentTarget));
    lock(true); fail(""); set(null);
    try {
      const r = await api.customActivity({
        files:+values.files,usb:+values.usb,cloud:+values.cloud,after_hours:+values.after_hours,days:+values.days,
        context:{is_simulated:true,file_sensitivity:values.file_sensitivity,destination_trust:values.destination_trust,
          authorized_sharing:values.approval==="unknown"?null:values.approval==="approved",
          transfer_volume_bytes:values.size===""?null:Math.round(+values.size*1048576)}
      });
      setSessionId(r.session_id); bumpDataVersion();
      const {timeline} = await api.getUserTimeline(r.user_id,r.session_id);
      set({r,timeline});
    } catch(err) {fail(err.message);}
    finally {lock(false);}
  }
  return <div className="stack">
    <form className="panel stack" onSubmit={analyze} onChange={()=>{set(null);fail("");}}>
      <div><h2>Custom Activity</h2><p>Enter daily values for 1–14 days. Leave size blank if unknown.</p></div>
      <fieldset disabled={busy} className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        {inputs.map(([name,label,value])=><label key={name}>{label}
          <input className="block w-full mt-1" type="number" name={name} defaultValue={value}
            required={name!=="size"} step={name==="size"?0.001:1} min={name==="days"?1:0} max={name==="days"?14:10000}/>
        </label>)}
        {choices.map(([name,label,list])=><label key={name}>{label}
          <select className="block w-full mt-1" name={name}>{list.map(v=><option key={v} value={v}>{v[0].toUpperCase()+v.slice(1)}</option>)}</select>
        </label>)}
      </fieldset>
      <p>Each run generates 30 days of routine history, then repeats your daily inputs. Transfer details are simulated. No files are moved.</p>
      <details><summary>How background activity is generated</summary>
        <p>We simulate sign-ins, email and web browsing using an office work pattern and normal CERT medians. Files are documents, cloud actions count as web activity, and after-hours actions are distributed across channels. USB durations use training medians. Background days have no transfer metadata.</p>
      </details>
      <button className="btn primary" disabled={busy}>{busy?"Analyzing history…":"Analyze Activity"}</button>
      {error && <p role="alert" className="text-red-300">{error}</p>}
    </form>
    {result && <><Result latest={result.r} custom/><RiskHistory timeline={result.timeline}/></>}
  </div>;
}
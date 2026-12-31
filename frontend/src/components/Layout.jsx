import React, { useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { Shield, LayoutDashboard, Activity, Inbox, PlayCircle, Menu, PanelLeft, X } from "lucide-react";
import { useSession } from "../context/SessionContext";

const links = [
  ["/", "Overview", LayoutDashboard],
  ["/monitoring", "Activity Monitoring", Activity],
  ["/alerts", "Alerts & Incidents", Inbox],
  ["/simulator", "Demo Simulator", PlayCircle],
];

export default function Layout() {
  const { sessionId, setSessionId, health, healthError, refreshHealth } = useSession();
  const [small, collapse] = useState(false);
  const [open, drawer] = useState(false);
  const { pathname } = useLocation();
  const online = health?.status === "healthy";
  return <div className={small ? "shell compact" : "shell"} onKeyDown={e => e.key === "Escape" && drawer(false)}>
    {open && <button className="shade" aria-label="Close navigation" onClick={() => drawer(false)}/>}
    <aside className={open ? "visible" : ""}>
      <div className="brand"><Shield size={23} color="#90baff"/><strong>SILENTLEAK</strong>
        <button aria-label="Toggle sidebar" onClick={() => collapse(!small)}><PanelLeft size={18}/></button>
        <button className="mobile" aria-label="Close menu" onClick={() => drawer(false)}><X/></button>
      </div>
      <nav>{links.map(([path,label,Icon]) => 
        <NavLink key={path} to={path} title={label} aria-label={label} onClick={() => drawer(false)}
          className={({isActive}) => isActive || (path === "/monitoring" && pathname === "/slow-leak") ? "active" : ""}>
          <Icon size={18}/><span>{label}</span>
        </NavLink>
      )}</nav>
    </aside>
    <section>
      <header>
        <button className="mobile" aria-label="Open menu" onClick={() => drawer(true)}><Menu size={21}/></button>
        <strong>Simulation</strong>
        <button className={online ? "text-emerald-300" : healthError ? "text-red-300" : "text-amber-300"} onClick={refreshHealth} title="Refresh system status">
          ● {online ? "System online" : healthError ? "System offline" : health ? "System limited" : "Checking system"}
        </button>
        <form key={sessionId} onSubmit={e => {e.preventDefault(); setSessionId(e.target.scope.value.trim());}}>
          <label htmlFor="scope">Session</label>
          <input id="scope" name="scope" defaultValue={sessionId} title={sessionId || "All sessions"} placeholder="All sessions"/>
          <button>Apply</button>
          {sessionId && <button type="button" onClick={() => setSessionId("")}>Show all</button>}
        </form>
      </header>
      <main><Outlet/></main>
    </section>
  </div>;
}
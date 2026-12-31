import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { SessionProvider } from "./context/SessionContext";
import Layout from "./components/Layout";
import OverviewDashboard from "./pages/OverviewDashboard";
import ThreatMonitoring from "./pages/ThreatMonitoring";
import SlowLeakDetection from "./pages/SlowLeakDetection";
import AlertsIncidents from "./pages/AlertsIncidents";
import DemoSimulator from "./pages/DemoSimulator";

export default function App() {
  return (
    <SessionProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/" element={<OverviewDashboard />} />
            <Route path="/monitoring" element={<ThreatMonitoring />} />
            <Route path="/slow-leak" element={<SlowLeakDetection />} />
            <Route path="/alerts" element={<AlertsIncidents />} />
            <Route path="/simulator" element={<DemoSimulator />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </SessionProvider>
  );
}

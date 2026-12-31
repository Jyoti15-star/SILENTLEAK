import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "../api/client";

const SessionContext = createContext(null);

export function SessionProvider({ children }) {
  const [sessionId, setSessionIdState] = useState(() => {
    try {
      return localStorage.getItem("silentleak_session_id") || "";
    } catch {
      return "";
    }
  });
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);
  const [dataVersion, setDataVersion] = useState(0);

  const setSessionId = useCallback((nextId) => {
    setSessionIdState(nextId);
    try {
      if (nextId) localStorage.setItem("silentleak_session_id", nextId);
      else localStorage.removeItem("silentleak_session_id");
    } catch {
      // ignore storage errors
    }
  }, []);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.health();
      setHealth(h);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err.message || "Backend offline");
    }
  }, []);

  const bumpDataVersion = useCallback(() => {
    setDataVersion((v) => v + 1);
  }, []);

  useEffect(() => {
    refreshHealth();
    const id = setInterval(refreshHealth, 30000);
    return () => clearInterval(id);
  }, [refreshHealth]);

  return (
    <SessionContext.Provider
      value={{
        sessionId,
        setSessionId,
        health,
        healthError,
        refreshHealth,
        dataVersion,
        bumpDataVersion,
      }}
    >
      {children}
    </SessionContext.Provider>
  );
}

export function useSession() {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error("useSession must be used inside SessionProvider");
  return ctx;
}

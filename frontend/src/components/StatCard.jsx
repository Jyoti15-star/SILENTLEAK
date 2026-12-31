import React from "react";

export function StatCard({ title, value, subtitle }) {
  return <div className="soc-card stat">
    <p>{title}</p><strong>{value}</strong>
    {subtitle && <small>{subtitle}</small>}
  </div>;
}
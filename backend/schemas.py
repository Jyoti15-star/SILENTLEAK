"""Pydantic v2 request and response schemas for SILENTLEAK API v1."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SimulatedContextInput(BaseModel):
    is_simulated: bool = True
    transfer_volume_bytes: float | None = Field(default=None, ge=0)
    file_sensitivity: Literal["public", "internal", "confidential", "restricted"] | None = None
    destination_trust: Literal["trusted", "internal", "neutral", "unknown", "untrusted"] | None = None
    device_trust: Literal["managed_compliant", "managed_unverified", "unmanaged", "compromised_suspected"] | None = None
    authorized_sharing: bool | None = None
    external_network_alert: bool = False


class ActivityAnalyzeRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=80)
    device_id: str = Field(default="DEV-0001", min_length=1, max_length=80)
    event_ts: int = Field(..., description="Unix epoch timestamp in seconds")
    session_id: str = Field(default="default", min_length=1, max_length=120)
    features: dict[str, float] = Field(..., description="Engineered behavioral feature dictionary (179 required features)")
    context: SimulatedContextInput | None = None
    is_simulated: bool = False


class IncidentStatusUpdateRequest(BaseModel):
    status: Literal["open", "investigating", "escalated", "resolved", "false_positive"]
    analyst_id: str = Field(default="analyst_local", min_length=1, max_length=80)
    analyst_notes: str | None = Field(default=None, max_length=2000)


class IncidentResponseRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    action_summary: str = Field(default="Simulated containment review", min_length=1, max_length=500)
    analyst_id: str = Field(default="analyst_local", min_length=1, max_length=80)
    comment: str | None = Field(default=None, max_length=2000)


class DemoRunRequest(BaseModel):
    scenario_id: str = Field(..., min_length=1, max_length=120)
    session_id: str | None = Field(default=None, max_length=120)
    mode: Literal["full", "step"] = "full"
    step_index: int | None = Field(default=None, ge=0, description="Optional 0-based step index for replay mode")


class DemoResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=120)


class AnalysisResultResponse(BaseModel):
    activity_id: int
    assessment_id: int
    session_id: str
    user_id: str
    device_id: str
    event_ts: int
    event_date_utc: str
    is_simulated: bool
    supervised_threat_score: float
    supervised_alert: bool
    frozen_threshold: float
    isolation_forest_score: float
    isolation_forest_norm_score: float
    slow_leak_score: float
    slow_leak_tier: str
    actionable_slow_leak_alert: bool
    contextual_risk_score: float | None
    base_risk_score: float
    final_risk_score: float
    risk_band: str
    escalation_applied: bool
    triggered_rule_ids: list[str]
    escalation_reasons: list[str]
    evidence_sources: dict[str, list[str]]
    explanations: list[dict[str, str]]
    exposure: dict[str, Any]
    response: dict[str, Any]
    alert_created: bool
    alert_id: int | None = None
    incident_id: int | None = None
    score_disclaimer: str

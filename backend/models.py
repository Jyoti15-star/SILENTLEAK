"""SQLAlchemy ORM models for SILENTLEAK SQLite persistence."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


class DemoSession(Base):
    __tablename__ = "demo_sessions"

    session_id: Mapped[str] = mapped_column(String(120), primary_key=True)
    scenario_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    current_step: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_steps: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="active", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)


class MonitoredUser(Base):
    __tablename__ = "monitored_users"
    __table_args__ = (UniqueConstraint("session_id", "user_id", name="uq_session_user"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    display_label: Mapped[str] = mapped_column(String(120), nullable=False)
    device_id: Mapped[str] = mapped_column(String(80), default="DEV-UNKNOWN", nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    current_risk_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    current_risk_band: Mapped[str] = mapped_column(String(20), default="Low", nullable=False)
    last_event_ts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_events: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class ActivityRecord(Base):
    __tablename__ = "activity_records"
    __table_args__ = (
        UniqueConstraint("session_id", "user_id", "event_ts", name="uq_session_user_event_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    device_id: Mapped[str] = mapped_column(String(80), default="DEV-UNKNOWN", nullable=False)
    event_ts: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    event_date_utc: Mapped[str] = mapped_column(String(32), nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    scenario_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    n_allact: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    n_file: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    n_usb: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    n_email: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    n_http: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    n_afterhourallact: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    http_n_cloudf: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    context_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    assessment: Mapped[RiskAssessment | None] = relationship(back_populates="activity", uselist=False, cascade="all, delete-orphan")


class RiskAssessment(Base):
    __tablename__ = "risk_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    activity_id: Mapped[int] = mapped_column(ForeignKey("activity_records.id", ondelete="CASCADE"), unique=True, nullable=False)
    session_id: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    event_ts: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    event_date_utc: Mapped[str] = mapped_column(String(32), nullable=False)

    supervised_threat_score: Mapped[float] = mapped_column(Float, nullable=False)
    supervised_alert: Mapped[bool] = mapped_column(Boolean, nullable=False)
    frozen_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    isolation_forest_score: Mapped[float] = mapped_column(Float, nullable=False)
    isolation_forest_norm_score: Mapped[float] = mapped_column(Float, nullable=False)

    slow_leak_score: Mapped[float] = mapped_column(Float, nullable=False)
    slow_leak_tier: Mapped[str] = mapped_column(String(40), nullable=False)
    actionable_slow_leak_alert: Mapped[bool] = mapped_column(Boolean, nullable=False)
    contextual_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    base_risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    final_risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_band: Mapped[str] = mapped_column(String(20), index=True, nullable=False)
    escalation_applied: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    triggered_rule_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    escalation_reasons_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    evidence_sources_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    explanations_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)

    exposure_available: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    total_transferred_bytes: Mapped[float | None] = mapped_column(Float, nullable=True)
    potential_unauthorized_exposure_bytes: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensitivity_weighted_exposure_bytes: Mapped[float | None] = mapped_column(Float, nullable=True)
    exposure_status: Mapped[str] = mapped_column(String(80), nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    context_is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    activity: Mapped[ActivityRecord] = relationship(back_populates="assessment")
    alerts: Mapped[list[SecurityAlert]] = relationship(back_populates="assessment", cascade="all, delete-orphan")


class SecurityAlert(Base):
    __tablename__ = "security_alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    assessment_id: Mapped[int] = mapped_column(ForeignKey("risk_assessments.id", ondelete="CASCADE"), nullable=False)
    session_id: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    event_ts: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    event_date_utc: Mapped[str] = mapped_column(String(32), nullable=False)
    severity: Mapped[str] = mapped_column(String(20), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    final_risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    triggered_rule_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="open", index=True, nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    assessment: Mapped[RiskAssessment] = relationship(back_populates="alerts")
    incident: Mapped[Incident | None] = relationship(back_populates="alert", uselist=False, cascade="all, delete-orphan")


class Incident(Base):
    __tablename__ = "incidents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_id: Mapped[int] = mapped_column(ForeignKey("security_alerts.id", ondelete="CASCADE"), unique=True, nullable=False)
    session_id: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="open", index=True, nullable=False)
    analyst_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    recommended_actions_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    requires_analyst_approval: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    response_status: Mapped[str] = mapped_column(String(40), default="pending", nullable=False)
    simulation_only: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    alert: Mapped[SecurityAlert] = relationship(back_populates="incident")
    responses: Mapped[list[ResponseAction]] = relationship(back_populates="incident", cascade="all, delete-orphan")


class ResponseAction(Base):
    __tablename__ = "response_actions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_id: Mapped[int] = mapped_column(ForeignKey("incidents.id", ondelete="CASCADE"), index=True, nullable=False)
    session_id: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    decision: Mapped[str] = mapped_column(String(30), nullable=False)  # approved | rejected
    action_summary: Mapped[str] = mapped_column(Text, nullable=False)
    analyst_id: Mapped[str] = mapped_column(String(80), default="analyst_local", nullable=False)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    simulation_only: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    automated_blocking_executed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    incident: Mapped[Incident] = relationship(back_populates="responses")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(80), nullable=False)
    event_type: Mapped[str] = mapped_column(String(80), nullable=False)
    actor: Mapped[str] = mapped_column(String(80), default="system", nullable=False)
    details_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

"""Deterministic generator for the 7 SILENTLEAK synthetic demo scenarios.

Reuses the EXACT scenario inputs from Phase 4/4B (simulation/demo_scenarios.py).
Every returned step contains raw feature rows + simulated contextual metadata
so the API executes the LIVE ML & risk pipeline (never hardcoded scores).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

SCENARIO_CATALOG: list[dict[str, Any]] = [
    {
        "scenario_id": "1_normal_employee_behavior",
        "title": "Normal Employee Behavior",
        "description": "Consistent normal daily activity within personal baseline; trusted managed device.",
        "expected_category": "Low",
        "is_simulated": True,
        "is_network_placeholder": False,
        "total_steps": 21,
    },
    {
        "scenario_id": "2_sudden_confidential_file_transfer",
        "title": "Sudden Confidential File Transfer",
        "description": "Abrupt off-hours spike in file archiving, USB usage, and cloud uploads to untrusted destination.",
        "expected_category": "High / Critical",
        "is_simulated": True,
        "is_network_placeholder": False,
        "total_steps": 21,
    },
    {
        "scenario_id": "3_gradual_low_volume_exfiltration",
        "title": "Gradual Low-Volume Data Exfiltration",
        "description": "Slow, steady 12-day ramp-up in file, USB, cloud, and attachment activity designed to stay subtle daily.",
        "expected_category": "High",
        "is_simulated": True,
        "is_network_placeholder": False,
        "total_steps": 22,
    },
    {
        "scenario_id": "4_potentially_compromised_account",
        "title": "Potentially Compromised Account",
        "description": "Weekend off-hours login burst from suspected compromised device with mass external email attachments.",
        "expected_category": "High / Critical",
        "is_simulated": True,
        "is_network_placeholder": False,
        "total_steps": 21,
    },
    {
        "scenario_id": "5_suspicious_external_network_activity",
        "title": "Suspicious External Network Activity",
        "description": "Mild behavioral change paired with simulated external network alert placeholder (pending CICIDS2017 ML).",
        "expected_category": "High (Review)",
        "is_simulated": True,
        "is_network_placeholder": True,
        "total_steps": 21,
    },
    {
        "scenario_id": "6_accidental_sensitive_file_sharing",
        "title": "Accidental Sensitive File Sharing",
        "description": "Single daytime external email attachment misdirected during normal working hours (no USB/cloud spike).",
        "expected_category": "Medium (Verify)",
        "is_simulated": True,
        "is_network_placeholder": False,
        "total_steps": 21,
    },
    {
        "scenario_id": "7_authorized_high_volume_transfer_fp_control",
        "title": "Authorized High-Volume Transfer (FP Control)",
        "description": "Consistently high-volume legitimate business user performing an approved transfer to a trusted internal destination.",
        "expected_category": "Low",
        "is_simulated": True,
        "is_network_placeholder": False,
        "total_steps": 21,
    },
]

_SCENARIO_IDS = {s["scenario_id"] for s in SCENARIO_CATALOG}


def list_scenarios() -> list[dict[str, Any]]:
    return [dict(s) for s in SCENARIO_CATALOG]


def scenario_exists(scenario_id: str) -> bool:
    return scenario_id in _SCENARIO_IDS


def _make_row(template: dict[str, Any], user_id: str, device_id: str, day_ts: int, overrides: dict[str, float]) -> dict[str, Any]:
    r = {k: float(v) for k, v in template.items() if k not in ("user", "starttime", "endtime", "day", "week", "insider")}
    for k, v in overrides.items():
        r[k] = float(v)
    return {
        "user_id": user_id,
        "device_id": device_id,
        "event_ts": day_ts,
        "features": r,
    }


def _normal_days(template: dict[str, Any], user_id: str, device_id: str, base_ts: int, n_days: int) -> list[dict[str, Any]]:
    day_sec = 86400
    rows = []
    for i in range(n_days):
        rows.append(_make_row(template, user_id, device_id, base_ts + i * day_sec, {
            "n_allact": 80.0 + (i % 5) * 2.0,
            "n_afterhourallact": 4.0 + (i % 2),
            "n_file": 2.0,
            "n_afterhourfile": 0.0,
            "file_n_docf": 1.0,
            "n_usb": 0.0,
            "n_afterhourusb": 0.0,
            "usb_mean_usb_dur": 0.0,
            "n_email": 8.0,
            "email_mean_n_atts": 0.3,
            "email_ext_recipient_share": 0.25,
            "http_n_cloudf": 0.0,
            "afterhourhttp_n_cloudf": 0.0,
            "http_n_jobf": 0.0,
            "n_afterhourallact_zscore_hist": 0.1,
            "n_file_zscore_hist": 0.1,
            "n_usb_zscore_hist": 0.0,
            "http_n_cloudf_zscore_hist": 0.0,
            "n_afterhourfile_zscore_hist": 0.0,
            "usb_mean_usb_dur_zscore_hist": 0.0,
            "file_n_docf_zscore_hist": 0.1,
            "email_mean_n_atts_zscore_hist": 0.0,
        }))
    return rows


def build_scenario_steps(template: dict[str, Any], scenario_id: str) -> list[dict[str, Any]]:
    """Build deterministic sequence of {user_id, device_id, event_ts, features, context}."""
    if not scenario_exists(scenario_id):
        raise ValueError(f"Unknown scenario_id: {scenario_id}")

    base_ts = int(pd.Timestamp("2011-01-01 04:00:00", tz="UTC").timestamp())
    day_sec = 86400

    if scenario_id == "1_normal_employee_behavior":
        rows = _normal_days(template, "SIM-USER-9001", "SIM-DEV-01", base_ts, 21)
        final_ctx = {
            "is_simulated": True, "transfer_volume_bytes": 1_200_000,
            "file_sensitivity": "internal", "destination_trust": "internal",
            "device_trust": "managed_compliant", "authorized_sharing": True,
        }
    elif scenario_id == "2_sudden_confidential_file_transfer":
        rows = _normal_days(template, "SIM-USER-9002", "SIM-DEV-02", base_ts, 20)
        rows.append(_make_row(template, "SIM-USER-9002", "SIM-DEV-02", base_ts + 20 * day_sec, {
            "n_allact": 145.0, "n_afterhourallact": 42.0, "afterhour_ratio_allact": 0.29,
            "n_file": 32.0, "n_afterhourfile": 18.0, "file_n_docf": 24.0, "file_n_compf": 4.0,
            "n_usb": 6.0, "n_afterhourusb": 4.0, "usb_mean_usb_dur": 4800.0, "usb_file_coactivity": 1.0,
            "http_n_cloudf": 12.0, "afterhourhttp_n_cloudf": 8.0,
            "n_file_zscore_hist": 10.0, "n_afterhourfile_zscore_hist": 12.0,
            "n_usb_zscore_hist": 8.5, "n_afterhourusb_zscore_hist": 10.0,
            "usb_mean_usb_dur_zscore_hist": 6.5, "file_n_docf_zscore_hist": 9.0,
            "n_afterhourallact_zscore_hist": 7.5, "http_n_cloudf_zscore_hist": 8.0,
        }))
        final_ctx = {
            "is_simulated": True, "transfer_volume_bytes": 420_000_000,
            "file_sensitivity": "confidential", "destination_trust": "untrusted",
            "device_trust": "managed_compliant", "authorized_sharing": False,
        }
    elif scenario_id == "3_gradual_low_volume_exfiltration":
        rows = _normal_days(template, "SIM-USER-9003", "SIM-DEV-03", base_ts, 10)
        for k in range(12):
            rows.append(_make_row(template, "SIM-USER-9003", "SIM-DEV-03", base_ts + (10 + k) * day_sec, {
                "n_allact": 88.0 + k * 2.0, "n_afterhourallact": 9.0 + k * 2.0,
                "n_file": 4.0 + k * 1.2, "n_afterhourfile": 1.0 + (k // 2),
                "file_n_docf": 2.0 + (k * 0.8), "n_usb": 1.0 + (k // 3),
                "n_afterhourusb": 1.0 if k >= 4 else 0.0, "usb_mean_usb_dur": 650.0 + k * 120.0,
                "http_n_cloudf": 1.0 + (k // 2), "email_mean_n_atts": 0.9 + k * 0.2,
                "email_ext_recipient_share": 0.65,
                "n_file_zscore_hist": 2.0 + k * 0.25, "n_afterhourallact_zscore_hist": 1.8 + k * 0.2,
                "n_usb_zscore_hist": 2.0 + k * 0.2, "http_n_cloudf_zscore_hist": 1.9 + k * 0.25,
                "n_afterhourfile_roll_7v30_mean_diff": 2.5, "n_usb_roll_7v30_mean_diff": 1.4,
                "http_n_cloudf_roll_7v30_mean_diff": 2.1,
            }))
        final_ctx = {
            "is_simulated": True, "transfer_volume_bytes": 180_000_000,
            "file_sensitivity": "restricted", "destination_trust": "unknown",
            "device_trust": "managed_unverified", "authorized_sharing": False,
        }
    elif scenario_id == "4_potentially_compromised_account":
        rows = _normal_days(template, "SIM-USER-9004", "SIM-DEV-04", base_ts, 20)
        rows.append(_make_row(template, "SIM-USER-9004", "SIM-DEV-04", base_ts + 20 * day_sec, {
            "n_allact": 160.0, "n_logon": 6.0, "n_afterhourlogon": 4.0, "afterhour_ratio_logon": 0.67,
            "n_afterhourallact": 88.0, "afterhour_ratio_allact": 0.55, "isweekend": 1.0,
            "weekend_afterhour_allact": 88.0, "n_email": 22.0, "afterhouremail_mean_n_exdes": 4.5,
            "email_ext_recipient_share": 0.85, "email_mean_n_atts": 2.8,
            "n_afterhourallact_zscore_hist": 11.0, "n_logon_zscore_hist": 6.0,
            "email_mean_n_atts_zscore_hist": 5.5,
        }))
        final_ctx = {
            "is_simulated": True, "transfer_volume_bytes": 85_000_000,
            "file_sensitivity": "confidential", "destination_trust": "unknown",
            "device_trust": "compromised_suspected", "authorized_sharing": False,
        }
    elif scenario_id == "5_suspicious_external_network_activity":
        rows = _normal_days(template, "SIM-USER-9005", "SIM-DEV-05", base_ts, 20)
        rows.append(_make_row(template, "SIM-USER-9005", "SIM-DEV-05", base_ts + 20 * day_sec, {
            "n_allact": 96.0, "n_afterhourallact": 14.0, "http_n_cloudf": 5.0,
            "n_afterhourallact_zscore_hist": 2.2, "http_n_cloudf_zscore_hist": 3.0,
        }))
        final_ctx = {
            "is_simulated": True, "destination_trust": "untrusted",
            "device_trust": "unmanaged", "external_network_alert": True,
            "authorized_sharing": False,
        }
    elif scenario_id == "6_accidental_sensitive_file_sharing":
        rows = _normal_days(template, "SIM-USER-9006", "SIM-DEV-06", base_ts, 20)
        rows.append(_make_row(template, "SIM-USER-9006", "SIM-DEV-06", base_ts + 20 * day_sec, {
            "n_allact": 86.0, "n_afterhourallact": 4.0, "n_email": 9.0,
            "email_mean_n_atts": 2.0, "email_ext_recipient_share": 0.60,
            "email_mean_n_atts_zscore_hist": 2.8,
        }))
        final_ctx = {
            "is_simulated": True, "transfer_volume_bytes": 18_000_000,
            "file_sensitivity": "confidential", "destination_trust": "neutral",
            "device_trust": "managed_compliant", "authorized_sharing": False,
        }
    else:  # 7_authorized_high_volume_transfer_fp_control
        rows = []
        for i in range(21):
            rows.append(_make_row(template, "SIM-USER-9007", "SIM-DEV-07", base_ts + i * day_sec, {
                "n_allact": 140.0 + (i % 4), "n_afterhourallact": 6.0,
                "n_file": 28.0 + (i % 3), "n_afterhourfile": 0.0, "file_n_docf": 22.0,
                "n_usb": 0.0, "http_n_cloudf": 2.0,
                "n_file_zscore_hist": 0.2, "n_afterhourallact_zscore_hist": 0.1,
                "n_usb_zscore_hist": 0.0, "http_n_cloudf_zscore_hist": 0.1,
            }))
        final_ctx = {
            "is_simulated": True, "transfer_volume_bytes": 480_000_000,
            "file_sensitivity": "internal", "destination_trust": "trusted",
            "device_trust": "managed_compliant", "authorized_sharing": True,
        }

    # Attach context ONLY on final step (earlier steps represent baseline days)
    for i, r in enumerate(rows):
        r["context"] = final_ctx if i == len(rows) - 1 else None
    return rows

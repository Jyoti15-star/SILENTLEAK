"""
SILENTLEAK - Phase 4: Reproducible Synthetic Demo Scenarios (7 Scenarios)

Demonstrates end-to-end behavior of:
- BehavioralInferenceService (Phase 3B supervised + Phase 3 IF)
- SlowLeakDetector (strictly past-only 7d/14d/30d calendar detector)
- ExposureEstimator (explicitly marked SIMULATED contextual overlay)
- RiskEngine (0-100 provisional risk scoring)
- ResponseEngine (simulated analyst-in-the-loop recommendations)

IMPORTANT:
These scenarios are synthetic demonstrations of system behavior, NOT
independent real-world accuracy benchmarks. Every synthetic contextual field
is explicitly marked `is_simulated = True` and `data_source = 'SIMULATED'`.
External network alerts are placeholder simulated context until the
CICIDS2017 network ML module is built in a later phase.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.exposure_estimator import ExposureEstimator
from engine.response_engine import ResponseEngine
from engine.risk_engine import RiskEngine
from engine.slow_leak import SlowLeakDetector
from ml.behavioral_inference import BehavioralInferenceService

DATA_DIR = PROJECT_ROOT / "data" / "processed"
VAL_PARQUET = DATA_DIR / "validation.parquet"


def _make_base_row(
    template: dict[str, Any],
    user: int,
    day_ts: int,
    overrides: dict[str, float],
) -> dict[str, Any]:
    r = dict(template)
    r["user"] = user
    r["starttime"] = day_ts
    for k, v in overrides.items():
        r[k] = float(v)
    return r


def _run_sequence(
    name: str,
    description: str,
    rows: list[dict[str, Any]],
    final_context: dict[str, Any] | None,
    svc: BehavioralInferenceService,
    exposure_est: ExposureEstimator,
    risk_eng: RiskEngine,
    resp_eng: ResponseEngine,
    is_network_placeholder: bool = False,
) -> dict[str, Any]:
    df = pd.DataFrame(rows)
    infs = svc.predict_batch(df, include_explanations=True)
    sl_det = SlowLeakDetector()

    last_sl = None
    for idx, r in enumerate(rows):
        ev = dict(r)
        ev["supervised_threat_score"] = infs[idx]["supervised_threat_score"]
        last_sl = sl_det.process_event(ev, sup_threshold=svc.frozen_threshold)

    assert last_sl is not None
    exp_res = exposure_est.evaluate_context(final_context)
    risk_res = risk_eng.score(infs[-1], last_sl, exp_res)
    resp_res = resp_eng.recommend(risk_res)

    return {
        "scenario_name": name,
        "description": description,
        "is_synthetic_demonstration": True,
        "is_simulated_network_placeholder": is_network_placeholder,
        "sequence_length_days": len(rows),
        "final_day_inference": {
            "supervised_threat_score": round(infs[-1]["supervised_threat_score"], 5),
            "supervised_alert": infs[-1]["supervised_alert"],
            "frozen_threshold": infs[-1]["frozen_threshold"],
            "isolation_forest_score": round(infs[-1]["isolation_forest_score"], 5),
            "isolation_forest_norm_score": round(infs[-1]["isolation_forest_norm_score"], 4),
        },
        "slow_leak": {
            "slow_leak_score": last_sl["slow_leak_score"],
            "slow_leak_alert": last_sl["slow_leak_alert"],
            "persistence_score": last_sl["persistence_score"],
            "cumulative_deviation_score": last_sl["cumulative_deviation_score"],
            "trend_score": last_sl["trend_score"],
            "window_stats": last_sl["window_stats"],
            "signals_triggered": last_sl["signals_triggered"],
        },
        "simulated_context_input": final_context,
        "exposure": risk_res["exposure"],
        "risk": {
            "base_risk_score": risk_res["base_risk_score"],
            "risk_score": risk_res["risk_score"],
            "risk_band": risk_res["risk_band"],
            "escalation_applied": risk_res["escalation_applied"],
            "escalation_reasons": risk_res["escalation_reasons"],
            "triggered_rule_ids": risk_res["triggered_rule_ids"],
            "components": risk_res["components"],
            "weights_used": risk_res["weights_used"],
            "safeguard_floor_applied": risk_res["safeguard_floor_applied"],
            "explanations": risk_res["explanations"],
        },
        "response": resp_res,
    }


def run_all_demo_scenarios() -> dict[str, Any]:
    svc = BehavioralInferenceService()
    exp_est = ExposureEstimator()
    risk_eng = RiskEngine()
    resp_eng = ResponseEngine()

    # Use median normal validation feature row as neutral starting template (guaranteed 179 valid schema columns!)
    val_df = pd.read_parquet(VAL_PARQUET)
    norm_df = val_df[val_df["insider"] == 0]
    template: dict[str, Any] = norm_df.median(numeric_only=True).to_dict()
    base_ts = int(pd.Timestamp("2011-01-01 04:00:00", tz="UTC").timestamp())
    day_sec = 86400

    # Helper to build 20 normal baseline days
    def normal_days(user: int, n_days: int = 20) -> list[dict[str, Any]]:
        return [
            _make_base_row(template, user, base_ts + i * day_sec, {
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
            })
            for i in range(n_days)
        ]

    scenarios: list[dict[str, Any]] = []

    # 1. Normal employee behavior
    s1_rows = normal_days(9001, 21)
    scenarios.append(_run_sequence(
        "1_normal_employee_behavior",
        "Consistent normal daily activity within personal baseline; trusted managed device.",
        s1_rows,
        {
            "is_simulated": True,
            "transfer_volume_bytes": 1_200_000,
            "file_sensitivity": "internal",
            "destination_trust": "internal",
            "device_trust": "managed_compliant",
            "authorized_sharing": True,
        },
        svc, exp_est, risk_eng, resp_eng,
    ))

    # 2. Sudden confidential file transfer
    s2_rows = normal_days(9002, 20) + [
        _make_base_row(template, 9002, base_ts + 20 * day_sec, {
            "n_allact": 145.0, "n_afterhourallact": 42.0, "afterhour_ratio_allact": 0.29,
            "n_file": 32.0, "n_afterhourfile": 18.0, "file_n_docf": 24.0, "file_n_compf": 4.0,
            "n_usb": 6.0, "n_afterhourusb": 4.0, "usb_mean_usb_dur": 4800.0, "usb_file_coactivity": 1.0,
            "http_n_cloudf": 12.0, "afterhourhttp_n_cloudf": 8.0,
            "n_file_zscore_hist": 10.0, "n_afterhourfile_zscore_hist": 12.0,
            "n_usb_zscore_hist": 8.5, "n_afterhourusb_zscore_hist": 10.0,
            "usb_mean_usb_dur_zscore_hist": 6.5, "file_n_docf_zscore_hist": 9.0,
            "n_afterhourallact_zscore_hist": 7.5, "http_n_cloudf_zscore_hist": 8.0,
        })
    ]
    scenarios.append(_run_sequence(
        "2_sudden_confidential_file_transfer",
        "Abrupt off-hours spike in file archiving, USB usage, and cloud uploads to untrusted destination.",
        s2_rows,
        {
            "is_simulated": True,
            "transfer_volume_bytes": 420_000_000,
            "file_sensitivity": "confidential",
            "destination_trust": "untrusted",
            "device_trust": "managed_compliant",
            "authorized_sharing": False,
        },
        svc, exp_est, risk_eng, resp_eng,
    ))

    # 3. Gradual low-volume data exfiltration (slow leak)
    s3_rows = normal_days(9003, 10)
    for k in range(12):
        s3_rows.append(_make_base_row(template, 9003, base_ts + (10 + k) * day_sec, {
            "n_allact": 88.0 + k * 2.0,
            "n_afterhourallact": 9.0 + k * 2.0,
            "n_file": 4.0 + k * 1.2,
            "n_afterhourfile": 1.0 + (k // 2),
            "file_n_docf": 2.0 + (k * 0.8),
            "n_usb": 1.0 + (k // 3),
            "n_afterhourusb": 1.0 if k >= 4 else 0.0,
            "usb_mean_usb_dur": 650.0 + k * 120.0,
            "http_n_cloudf": 1.0 + (k // 2),
            "email_mean_n_atts": 0.9 + k * 0.2,
            "email_ext_recipient_share": 0.65,
            "n_file_zscore_hist": 2.0 + k * 0.25,
            "n_afterhourallact_zscore_hist": 1.8 + k * 0.2,
            "n_usb_zscore_hist": 2.0 + k * 0.2,
            "http_n_cloudf_zscore_hist": 1.9 + k * 0.25,
            "n_afterhourfile_roll_7v30_mean_diff": 2.5,
            "n_usb_roll_7v30_mean_diff": 1.4,
            "http_n_cloudf_roll_7v30_mean_diff": 2.1,
        }))
    scenarios.append(_run_sequence(
        "3_gradual_low_volume_exfiltration",
        "Slow, steady 12-day ramp-up in file, USB, cloud, and attachment activity designed to stay subtle daily.",
        s3_rows,
        {
            "is_simulated": True,
            "transfer_volume_bytes": 180_000_000,
            "file_sensitivity": "restricted",
            "destination_trust": "unknown",
            "device_trust": "managed_unverified",
            "authorized_sharing": False,
        },
        svc, exp_est, risk_eng, resp_eng,
    ))

    # 4. Potentially compromised account
    s4_rows = normal_days(9004, 20) + [
        _make_base_row(template, 9004, base_ts + 20 * day_sec, {
            "n_allact": 160.0, "n_logon": 6.0, "n_afterhourlogon": 4.0, "afterhour_ratio_logon": 0.67,
            "n_afterhourallact": 88.0, "afterhour_ratio_allact": 0.55, "isweekend": 1.0,
            "weekend_afterhour_allact": 88.0, "n_email": 22.0, "afterhouremail_mean_n_exdes": 4.5,
            "email_ext_recipient_share": 0.85, "email_mean_n_atts": 2.8,
            "n_afterhourallact_zscore_hist": 11.0, "n_logon_zscore_hist": 6.0,
            "email_mean_n_atts_zscore_hist": 5.5,
        })
    ]
    scenarios.append(_run_sequence(
        "4_potentially_compromised_account",
        "Weekend off-hours login burst from suspected compromised device with mass external email attachments.",
        s4_rows,
        {
            "is_simulated": True,
            "transfer_volume_bytes": 85_000_000,
            "file_sensitivity": "confidential",
            "destination_trust": "unknown",
            "device_trust": "compromised_suspected",
            "authorized_sharing": False,
        },
        svc, exp_est, risk_eng, resp_eng,
    ))

    # 5. Suspicious external network activity (simulated context placeholder)
    s5_rows = normal_days(9005, 20) + [
        _make_base_row(template, 9005, base_ts + 20 * day_sec, {
            "n_allact": 96.0, "n_afterhourallact": 14.0, "http_n_cloudf": 5.0,
            "n_afterhourallact_zscore_hist": 2.2, "http_n_cloudf_zscore_hist": 3.0,
        })
    ]
    scenarios.append(_run_sequence(
        "5_suspicious_external_network_activity",
        "Mild behavioral change paired with simulated external network alert placeholder (pending CICIDS2017 ML).",
        s5_rows,
        {
            "is_simulated": True,
            "destination_trust": "untrusted",
            "device_trust": "unmanaged",
            "external_network_alert": True,
            "authorized_sharing": False,
        },
        svc, exp_est, risk_eng, resp_eng,
        is_network_placeholder=True,
    ))

    # 6. Accidental sensitive file sharing
    s6_rows = normal_days(9006, 20) + [
        _make_base_row(template, 9006, base_ts + 20 * day_sec, {
            "n_allact": 86.0, "n_afterhourallact": 4.0, "n_email": 9.0,
            "email_mean_n_atts": 2.0, "email_ext_recipient_share": 0.60,
            "email_mean_n_atts_zscore_hist": 2.8,
        })
    ]
    scenarios.append(_run_sequence(
        "6_accidental_sensitive_file_sharing",
        "Single daytime external email attachment misdirected during normal working hours (no USB/cloud spike).",
        s6_rows,
        {
            "is_simulated": True,
            "transfer_volume_bytes": 18_000_000,
            "file_sensitivity": "confidential",
            "destination_trust": "neutral",
            "device_trust": "managed_compliant",
            "authorized_sharing": False,
        },
        svc, exp_est, risk_eng, resp_eng,
    ))

    # 7. Authorized high-volume transfer (false-positive control)
    s7_rows = [
        _make_base_row(template, 9007, base_ts + i * day_sec, {
            "n_allact": 140.0 + (i % 4),
            "n_afterhourallact": 6.0,
            "n_file": 28.0 + (i % 3),
            "n_afterhourfile": 0.0,
            "file_n_docf": 22.0,
            "n_usb": 0.0,
            "http_n_cloudf": 2.0,
            "n_file_zscore_hist": 0.2,
            "n_afterhourallact_zscore_hist": 0.1,
            "n_usb_zscore_hist": 0.0,
            "http_n_cloudf_zscore_hist": 0.1,
        })
        for i in range(21)
    ]
    scenarios.append(_run_sequence(
        "7_authorized_high_volume_transfer_fp_control",
        "Consistently high-volume legitimate business user performing an approved transfer to a trusted internal destination.",
        s7_rows,
        {
            "is_simulated": True,
            "transfer_volume_bytes": 480_000_000,
            "file_sensitivity": "internal",
            "destination_trust": "trusted",
            "device_trust": "managed_compliant",
            "authorized_sharing": True,
        },
        svc, exp_est, risk_eng, resp_eng,
    ))

    return {
        "disclaimer": (
            "Synthetic demonstration scenarios only. Do NOT interpret these results as "
            "independent real-world accuracy. All contextual metadata fields are SIMULATED."
        ),
        "scenario_count": len(scenarios),
        "scenarios": scenarios,
    }


if __name__ == "__main__":
    out = run_all_demo_scenarios()
    out_path = PROJECT_ROOT / "reports" / "phase4_demo_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for s in out["scenarios"]:
        print(
            f"  [{s['scenario_name']}] risk={s['risk']['risk_score']:.1f} ({s['risk']['risk_band']}) | "
            f"sup={s['final_day_inference']['supervised_threat_score']:.4f} | "
            f"IF={s['final_day_inference']['isolation_forest_norm_score']:.2f} | "
            f"slow={s['slow_leak']['slow_leak_score']:.1f} | "
            f"exp_avail={s['exposure']['available']}"
        )

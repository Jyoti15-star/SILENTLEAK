"""
SILENTLEAK - Phase 4B: Validation-Only Slow-Leak Policy Calibration,
Before-vs-After Demo Comparison & Reused Test Benchmark Report.

Preserves ALL Phase 3, Phase 3B, and Phase 4 artifacts untouched.
Uses ONLY chronological validation.parquet to evaluate/select refined
slow-leak prioritization policy — NEVER tunes on reused test.parquet.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.slow_leak import SlowLeakDetector
from ml.behavioral_inference import BehavioralInferenceService
from simulation.demo_scenarios import run_all_demo_scenarios

DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

VAL_PARQUET = DATA_DIR / "validation.parquet"
TEST_PARQUET = DATA_DIR / "test.parquet"

P4_DEMO_JSON = REPORTS_DIR / "phase4_demo_results.json"
P4B_DEMO_JSON = REPORTS_DIR / "phase4b_demo_results.json"
P4B_METRICS_JSON = REPORTS_DIR / "phase4b_metrics.json"
P4B_REPORT_MD = REPORTS_DIR / "phase4b_report.md"


def _eval_mask(
    insider: np.ndarray,
    sup_alert: np.ndarray,
    alert_mask: np.ndarray,
    label: str,
) -> dict[str, Any]:
    prim_mask = insider >= 0
    neg_mask = insider == 0
    pos_mask = insider > 0
    n_tot = int(prim_mask.sum())
    n_neg = int(neg_mask.sum())
    n_pos = int(pos_mask.sum())

    tp = int(np.sum(alert_mask & pos_mask))
    fp = int(np.sum(alert_mask & neg_mask))
    fn = int(np.sum((~alert_mask) & pos_mask))

    prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
    rec = float(tp / n_pos) if n_pos else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = float(fp / n_neg) if n_neg else 0.0
    alerts_1k = float((tp + fp) / n_tot * 1000.0) if n_tot else 0.0
    extra = int(np.sum((~sup_alert) & alert_mask & pos_mask))

    return {
        "policy": label,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(f1, 5),
        "fpr": round(fpr, 5),
        "alerts_flagged": tp + fp,
        "alerts_per_1000_user_days": round(alerts_1k, 2),
        "incremental_pos_rows_beyond_supervised": extra,
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def _apply_policy(df: pd.DataFrame, thr: float, min_obs30: int, min_elev7: int, min_corr: int, min_pers: float) -> np.ndarray:
    return (
        (df["slow_leak_score"].to_numpy() >= thr)
        & (df["obs_days_30d"].to_numpy() >= min_obs30)
        & (df["elevated_days_7d"].to_numpy() >= min_elev7)
        & (df["corroborating_channels_count"].to_numpy() >= min_corr)
        & (df["persistence_score"].to_numpy() >= min_pers)
    )


def main() -> None:
    t0 = time.perf_counter()
    svc = BehavioralInferenceService()

    # 1. Rerun all 7 existing synthetic demo scenarios WITHOUT changing inputs
    print("=== Rerunning 7 existing synthetic scenarios (inputs unchanged) ===")
    p4_prev = json.loads(P4_DEMO_JSON.read_text(encoding="utf-8"))
    p4_by_name = {s["scenario_name"]: s for s in p4_prev["demo_scenarios"]["scenarios"]}

    p4b_demo = run_all_demo_scenarios()
    # Attach before/after comparison fields transparently in report JSON
    comparison_scenarios = []
    for s in p4b_demo["scenarios"]:
        nm = s["scenario_name"]
        old = p4_by_name[nm]
        comparison_scenarios.append({
            "scenario_name": nm,
            "before_phase4_risk": old["risk"]["risk_score"],
            "before_phase4_band": old["risk"]["risk_band"],
            "base_risk_score": s["risk"].get("base_risk_score", s["risk"]["risk_score"]),
            "after_phase4b_risk": s["risk"]["risk_score"],
            "after_phase4b_band": s["risk"]["risk_band"],
            "triggered_rule_ids": s["risk"].get("triggered_rule_ids", []),
            "escalation_reasons": s["risk"].get("escalation_reasons", []),
            "total_transferred_bytes": s["exposure"].get("total_transferred_bytes"),
            "potential_unauthorized_exposure_bytes": s["exposure"].get("potential_unauthorized_exposure_bytes"),
            "exposure_status": s["exposure"].get("status"),
            "recommended_actions": s["response"]["recommended_actions"],
            "requires_analyst_approval": s["response"]["requires_analyst_approval"],
            "simulation_only": s["response"]["simulation_only"],
        })
        print(
            f"  [{nm}] {old['risk']['risk_score']:.1f} ({old['risk']['risk_band']}) -> "
            f"{s['risk']['risk_score']:.1f} ({s['risk']['risk_band']}) | "
            f"rules={s['risk'].get('triggered_rule_ids', [])}"
        )

    # Save phase4b_demo_results.json (preserve phase4_demo_results.json!)
    p4b_demo_payload = {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "inputs_unchanged_from_phase4": True,
        "demo_scenarios": p4b_demo,
        "before_after_summary": comparison_scenarios,
    }
    P4B_DEMO_JSON.write_text(json.dumps(p4b_demo_payload, indent=2), encoding="utf-8")

    # 2. Slow-leak policy evaluation & calibration STRICTLY on VALIDATION data
    print("\n=== Running SlowLeakDetector on VALIDATION for policy selection ===")
    val_df = pd.read_parquet(VAL_PARQUET)
    val_sup = svc.sup_model.predict_proba(val_df[svc.sup_features].to_numpy(dtype=np.float32))[:, 1].astype(np.float64)
    sl_val_det = SlowLeakDetector()
    sl_val = sl_val_det.process_dataframe(val_df, sup_scores=val_sup, sup_threshold=svc.frozen_threshold)

    val_ins = val_df["insider"].to_numpy(dtype=np.int64)
    val_sup_alert = val_sup >= svc.frozen_threshold

    val_orig = _eval_mask(val_ins, val_sup_alert, sl_val["slow_leak_alert"].to_numpy(dtype=bool), "original_thr45")
    policy_grid = [
        ("watchlist_thr45_orig", 45.0, 0, 0, 0, 0.0),
        ("refined_cfg_70_corr2_p55", 70.0, 10, 2, 2, 55.0),
        ("strict_75_corr2_p60", 75.0, 10, 3, 2, 60.0),
        ("very_strict_80_corr3_p70", 80.0, 14, 3, 3, 70.0),
    ]
    val_policy_results = []
    for pname, thr, mo, me, mc, mp in policy_grid:
        mask = _apply_policy(sl_val, thr, mo, me, mc, mp)
        val_policy_results.append(_eval_mask(val_ins, val_sup_alert, mask, pname))

    for vr in val_policy_results:
        print(
            f"  VAL [{vr['policy']}] TP={vr['tp']} FP={vr['fp']} | P={vr['precision']:.4f} R={vr['recall']:.4f} "
            f"F1={vr['f1']:.4f} FPR={vr['fpr']:.4f} alerts/1k={vr['alerts_per_1000_user_days']:.1f} extra={vr['incremental_pos_rows_beyond_supervised']}"
        )

    # 3. Single read-only comparison on reused TEST benchmark (NO tuning on test!)
    print("\n=== Comparing policies on reused TEST benchmark (no tuning on test) ===")
    test_df = pd.read_parquet(TEST_PARQUET)
    test_sup = svc.sup_model.predict_proba(test_df[svc.sup_features].to_numpy(dtype=np.float32))[:, 1].astype(np.float64)
    sl_test_det = SlowLeakDetector()
    sl_test = sl_test_det.process_dataframe(test_df, sup_scores=test_sup, sup_threshold=svc.frozen_threshold)

    test_ins = test_df["insider"].to_numpy(dtype=np.int64)
    test_sup_alert = test_sup >= svc.frozen_threshold

    test_policy_results = []
    for pname, thr, mo, me, mc, mp in policy_grid:
        mask = _apply_policy(sl_test, thr, mo, me, mc, mp)
        test_policy_results.append(_eval_mask(test_ins, test_sup_alert, mask, pname))

    for tr in test_policy_results:
        print(
            f"  TEST [{tr['policy']}] TP={tr['tp']} FP={tr['fp']} | P={tr['precision']:.4f} R={tr['recall']:.4f} "
            f"F1={tr['f1']:.4f} FPR={tr['fpr']:.4f} alerts/1k={tr['alerts_per_1000_user_days']:.1f} extra={tr['incremental_pos_rows_beyond_supervised']}"
        )

    elapsed = time.perf_counter() - t0
    metrics = {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "runtime_seconds": round(elapsed, 2),
        "frozen_supervised_threshold": svc.frozen_threshold,
        "validation_note": "All refined policy comparisons evaluated on chronological validation.parquet without test tuning.",
        "test_note": "Reused benchmark (already inspected in Phase 3/3B/4) — reported for transparency only, NOT tuned on.",
        "slow_leak_policies_validation": val_policy_results,
        "slow_leak_policies_reused_test": test_policy_results,
        "demo_before_after": comparison_scenarios,
    }
    P4B_METRICS_JSON.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # 4. Write Phase 4B Markdown report
    lines: list[str] = []
    lines.append("# SILENTLEAK — Phase 4B Risk Engine Refinement Report")
    lines.append("")
    lines.append(f"**Generated (UTC):** `{metrics['generated_at_utc']}`  ")
    lines.append(f"**Runtime:** `{elapsed:.2f} s`  ")
    lines.append("**Preserved artifacts:** All Phase 3, Phase 3B, and Phase 4 models, predictions, and reports left unchanged.  ")
    lines.append("**Frozen primary model:** Standalone `HistGradientBoostingClassifier` (`179` features, threshold `0.878471754654931`).")
    lines.append("")

    lines.append("## 1. Generic Evidence-Based Escalation Safeguards (`config/risk_config.json`)")
    lines.append("")
    lines.append("Transparent `base_risk_score` is preserved separately from `risk_score`. Generic rules (NO scenario names hardcoded):")
    lines.append("- `R1_SUPERVISED_ALERT`: Positive supervised alert ⇒ min `50.0` (`High`).")
    lines.append("- `R2_UNAUTH_SENSITIVE_UNTRUSTED_DEST`: Unexpected `confidential`/`restricted` transfer to `untrusted` destination ⇒ min `60.0` (`High`), or `75.0` (`Critical`) if corroborated by elevated behavioral ML.")
    lines.append("- `R3_COMPROMISED_DEVICE_UNAUTH_SENSITIVE`: Suspected compromised device + unexpected sensitive sharing ⇒ min `68.0` (`High`), or `78.0` (`Critical`) if corroborated by elevated behavioral ML.")
    lines.append("- `R4_PERSISTENT_SLOW_LEAK_CORROBORATED`: Actionable persistent multi-channel slow-leak (`score >= 70`, `obs_30d >= 10`, `elev_7d >= 2`, `corr_channels >= 2`, `persistence >= 55`) ⇒ min `50.0` (`High`), or `62.0` (`High`) with unauthorized/untrusted context.")
    lines.append("- `R5_EXTERNAL_NETWORK_ALERT`: Simulated external network alert ⇒ min `38.0` (`Medium` security review, explicitly NOT confirmed exfiltration), or `52.0` (`High`) on untrusted destination + unmanaged/compromised device.")
    lines.append("- `R6_UNEXPECTED_SENSITIVE_SHARING`: Unexpected sensitive sharing ⇒ min `30.0` (`Medium` verification even if ML scores are low).")
    lines.append("- **Authorized control:** Explicitly authorized business transfers to trusted/internal destinations on managed devices (no positive ML/network/slow-leak alert) stay restrained at `<= 24.0` (`Low`), with `potential_unauthorized_exposure_bytes = 0`.")
    lines.append("- **Decimal risk bands (gap-free):** `Low [0, 25)`, `Medium [25, 50)`, `High [50, 75)`, `Critical [75, 100]`.")
    lines.append("")

    lines.append("## 2. Before vs After: 7 Synthetic Demo Scenarios (Inputs Unchanged)")
    lines.append("")
    lines.append("> **Disclaimer:** Synthetic demonstrations only (NOT real-world accuracy). All contextual fields are `SIMULATED`.")
    lines.append("")
    d_rows = [
        [
            f"`{c['scenario_name']}`",
            f"{c['before_phase4_risk']:.1f} ({c['before_phase4_band']})",
            f"{c['base_risk_score']:.1f}",
            f"**{c['after_phase4b_risk']:.1f} ({c['after_phase4b_band']})**",
            ", ".join(c["triggered_rule_ids"]) or "—",
            "Yes" if c["requires_analyst_approval"] else "No",
        ]
        for c in comparison_scenarios
    ]
    lines.append(_md_table(
        ["Scenario", "Phase 4 Risk", "Base Score", "Phase 4B Final Risk", "Triggered Rules", "Approval"],
        d_rows,
    ))
    lines.append("")

    lines.append("## 3. Slow-Leak Alert Prioritization Policy Comparison")
    lines.append("")
    lines.append("### Validation Set (Policy Selection — No Test Tuning)")
    v_rows = [
        [f"`{r['policy']}`", r["tp"], r["fp"], f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}", f"{r['fpr']:.4f}", f"{r['alerts_per_1000_user_days']:.1f}", r["incremental_pos_rows_beyond_supervised"]]
        for r in val_policy_results
    ]
    lines.append(_md_table(["Policy", "TP", "FP", "Precision", "Recall", "F1", "FPR", "Alerts/1k", "Extra vs Sup"], v_rows))
    lines.append("")
    lines.append("### Reused Test Benchmark (Read-Only Comparison)")
    t_rows = [
        [f"`{r['policy']}`", r["tp"], r["fp"], f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}", f"{r['fpr']:.4f}", f"{r['alerts_per_1000_user_days']:.1f}", r["incremental_pos_rows_beyond_supervised"]]
        for r in test_policy_results
    ]
    lines.append(_md_table(["Policy", "TP", "FP", "Precision", "Recall", "F1", "FPR", "Alerts/1k", "Extra vs Sup"], t_rows))
    lines.append("")

    lines.append("## 4. Explanation & Exposure Semantics Fixes")
    lines.append("")
    lines.append("- `ml/explain_behavioral.py`: When no anomaly alert was triggered, fallback wording no longer claims the employee was \"flagged by Isolation Forest\".")
    lines.append("- `engine/exposure_estimator.py`: Distinguishes `total_transferred_bytes` from `potential_unauthorized_exposure_bytes` (`0` for authorized transfers) and labels sensitivity-weighted exposure as a heuristic quantity (NOT actual stolen bytes), preserving explicit `SIMULATED` labels.")
    lines.append("- `engine/response_engine.py`: Simulation-only recommendations (`simulation_only=True`, `automated_blocking_executed=False`).")
    lines.append("")

    lines.append("## 5. Remaining Limitations")
    lines.append("")
    lines.append("1. **Slow-leak heuristic precision tradeoff:** Even stricter corroboration reduces false alerts dramatically, **but** heuristic multi-channel persistence still generates benign false positives and misses subtle single-channel leaks — always interpret it alongside the supervised classifier and analyst review.")
    lines.append("2. **Provisional rules:** Escalation floors and heuristic weights are engineering safeguards for a research prototype, not calibrated probabilities of data theft.")
    lines.append("3. **Simulated context & network alerts:** File sensitivity, transfer bytes, destination/device trust, and external network alerts are simulated placeholders until real telemetry or the CICIDS2017 network ML module is integrated.")
    lines.append("4. **Reused test benchmark:** `test.parquet` was already seen in prior phases.")
    lines.append("")
    P4B_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {P4B_DEMO_JSON}, {P4B_METRICS_JSON}, and {P4B_REPORT_MD}")


if __name__ == "__main__":
    main()

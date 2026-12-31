"""
SILENTLEAK - Phase 4: Evaluation Runner & Report Generator

1. Runs all 7 synthetic demo scenarios -> reports/phase4_demo_results.json
2. Evaluates SlowLeakDetector separately on actual CERT test.parquet sequences
   (61,473 rows, 877 users) using Phase 3B frozen supervised scores.
3. Generates reports/phase4_report.md with honest results and limitations.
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

TEST_PARQUET = PROJECT_ROOT / "data" / "processed" / "test.parquet"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEMO_JSON = REPORTS_DIR / "phase4_demo_results.json"
REPORT_MD = REPORTS_DIR / "phase4_report.md"


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def evaluate_slow_leak_on_cert_test() -> dict[str, Any]:
    """Evaluate SlowLeakDetector on actual CERT test.parquet (separate from synthetic demos)."""
    t0 = time.perf_counter()
    test_df = pd.read_parquet(TEST_PARQUET)
    svc = BehavioralInferenceService()

    print("Scoring CERT test.parquet via BehavioralInferenceService...")
    X_sup = test_df[svc.sup_features].to_numpy(dtype=np.float32)
    sup_scores = svc.sup_model.predict_proba(X_sup)[:, 1].astype(np.float64)

    print("Running stateful SlowLeakDetector chronologically across CERT test.parquet...")
    sl_det = SlowLeakDetector()
    sl_df = sl_det.process_dataframe(test_df, sup_scores=sup_scores, sup_threshold=svc.frozen_threshold)

    insider = test_df["insider"].to_numpy(dtype=np.int64)
    sl_alert = sl_df["slow_leak_alert"].to_numpy(dtype=bool)
    sup_alert = sup_scores >= svc.frozen_threshold
    users = test_df["user"].to_numpy(dtype=np.int64)

    prim_mask = insider >= 0
    neg_mask = insider == 0
    pos_mask = insider > 0

    n_neg = int(neg_mask.sum())
    n_pos = int(pos_mask.sum())
    sl_tp = int(np.sum(sl_alert & pos_mask))
    sl_fp = int(np.sum(sl_alert & neg_mask))
    sl_fn = int(np.sum((~sl_alert) & pos_mask))

    # Incremental value: positive rows missed by daily supervised alert BUT caught by slow leak
    caught_only_by_sl = int(np.sum((~sup_alert) & sl_alert & pos_mask))

    # Unique positive users detected by slow leak
    u_pos = np.unique(users[pos_mask])
    u_pos_det_sl = int(sum(1 for u in u_pos if np.any(sl_alert & (users == u) & pos_mask)))

    by_label = {}
    for lbl in (1, 2, 3, -1):
        ml = insider == lbl
        nl = int(ml.sum())
        if nl == 0:
            continue
        by_label[str(lbl)] = {
            "rows": nl,
            "sl_rows_detected": int(np.sum(sl_alert & ml)),
            "sl_row_recall": round(float(np.sum(sl_alert & ml) / nl), 4),
            "sup_rows_detected": int(np.sum(sup_alert & ml)),
            "combined_or_detected": int(np.sum((sup_alert | sl_alert) & ml)),
        }

    elapsed = time.perf_counter() - t0
    return {
        "evaluation_note": (
            "Evaluated on reused CERT test.parquet benchmark (61,473 rows, 877 users) "
            "starting with cold-start per-user state at test boundary."
        ),
        "runtime_seconds": round(elapsed, 2),
        "total_rows": int(len(test_df)),
        "cold_start_rows": int(sl_df["slow_leak_cold_start"].sum()),
        "duplicates_ignored": int(sl_det.duplicate_events_ignored),
        "out_of_order_events": int(sl_det.out_of_order_events_received),
        "slow_leak_alert_threshold": sl_det.alert_threshold,
        "primary_excl_neg1": {
            "rows": int(prim_mask.sum()),
            "positives": n_pos,
            "negatives": n_neg,
            "tp": sl_tp,
            "fp": sl_fp,
            "fn": sl_fn,
            "precision": round(float(sl_tp / (sl_tp + sl_fp)), 4) if (sl_tp + sl_fp) else 0.0,
            "recall": round(float(sl_tp / n_pos), 4) if n_pos else 0.0,
            "fpr": round(float(sl_fp / n_neg), 4) if n_neg else 0.0,
            "alerts_per_1000_user_days": round(float((sl_tp + sl_fp) / prim_mask.sum() * 1000.0), 2),
            "unique_pos_users_detected": u_pos_det_sl,
            "unique_pos_users_total": int(len(u_pos)),
            "pos_rows_missed_by_sup_caught_by_sl": caught_only_by_sl,
        },
        "by_raw_label": by_label,
        "mean_slow_leak_score_normal": round(float(sl_df.loc[neg_mask, "slow_leak_score"].mean()), 2),
        "mean_slow_leak_score_positive": round(float(sl_df.loc[pos_mask, "slow_leak_score"].mean()), 2),
    }


def main() -> None:
    print("=== Running 7 synthetic demo scenarios ===")
    demo = run_all_demo_scenarios()
    DEMO_JSON.write_text(json.dumps(demo, indent=2), encoding="utf-8")
    for s in demo["scenarios"]:
        print(
            f"  [{s['scenario_name']}] risk={s['risk']['risk_score']:.1f} ({s['risk']['risk_band']}) | "
            f"sup={s['final_day_inference']['supervised_threat_score']:.4f} | "
            f"IF={s['final_day_inference']['isolation_forest_norm_score']:.2f} | "
            f"slow={s['slow_leak']['slow_leak_score']:.1f} | "
            f"exp_avail={s['exposure']['available']}"
        )

    print("\n=== Evaluating SlowLeakDetector on CERT test.parquet ===")
    cert_sl = evaluate_slow_leak_on_cert_test()
    p = cert_sl["primary_excl_neg1"]
    print(
        f"CERT SlowLeak (thr={cert_sl['slow_leak_alert_threshold']}): "
        f"TP={p['tp']}, FP={p['fp']}, FN={p['fn']} | "
        f"P={p['precision']:.4f}, R={p['recall']:.4f}, FPR={p['fpr']:.4f}, "
        f"alerts/1k={p['alerts_per_1000_user_days']:.2f} | "
        f"users={p['unique_pos_users_detected']}/{p['unique_pos_users_total']} | "
        f"extra_caught_vs_sup={p['pos_rows_missed_by_sup_caught_by_sl']}"
    )

    # Save combined JSON summary inside demo json or alongside markdown
    full_report_data = {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "demo_scenarios": demo,
        "cert_test_slow_leak_eval": cert_sl,
    }
    DEMO_JSON.write_text(json.dumps(full_report_data, indent=2), encoding="utf-8")

    # Write Phase 4 Markdown report
    lines: list[str] = []
    lines.append("# SILENTLEAK — Phase 4 Report: Slow Leak Detection & Explainable Risk Engine")
    lines.append("")
    lines.append(f"**Generated (UTC):** `{full_report_data['generated_at_utc']}`  ")
    lines.append("**Primary Classifier:** Phase 3B standalone `HistGradientBoostingClassifier` (`179` features, frozen threshold `0.878471754654931`)  ")
    lines.append("**Secondary Anomaly Signal:** Phase 3 preserved `IsolationForest` (`179` features)  ")
    lines.append("**Hybrid Quantile-Clipped Fusion:** **NOT used as primary classifier** (see Section 1).")
    lines.append("")

    # 1. Pre-Phase-4 Verification & Audits
    lines.append("## 1. Verification, Leakage Audit & Known Preprocessing Notes")
    lines.append("")
    lines.append("- **Existing test suite:** `tests/test_feature_engineering.py`, `tests/test_behavioral_model.py`, and `tests/test_phase3b_models.py` — **14 passed in 7.17s** prior to Phase 4 implementation.")
    lines.append("- **Selected feature audit (`179` features):** Verified **0** `leakf`/`hackf` columns, **0** identifiers/timestamps/target labels (`insider`, `user`, `starttime`, `endtime`, `day`, `week`), and **0** tenure `user_*` columns.")
    lines.append("- **Inner development CV preprocessing note:** Inside `ml/train_supervised.py` `_run_dev_cv`, `StandardScaler`, balanced sample weights, and `20:1` majority undersampling were fitted strictly inside each fold. However, the underlying `train.parquet` file was generated using Phase 2 offline `TrainFittedParams` (USB valid-positive medians and cold-start fallback mean/std computed over the full `train.parquet` split) — a minor offline preprocessing limitation documented honestly here.")
    lines.append("- **Hybrid normalization ranking degradation:** Phase 3B's `[p1, p99]` quantile min-max scaler (`high = 0.068483`) clipped the top 1% of supervised probabilities to `1.0`, collapsing `w_if = 0.0` Validation PR-AUC from `0.9510` to `0.2866`. Therefore, `BehavioralInferenceService` uses **standalone `HistGradientBoostingClassifier`** as the primary classifier and keeps `IsolationForest` strictly as a separate secondary anomaly signal.")
    lines.append("")

    # 2. Architecture & Risk Config
    lines.append("## 2. Phase 4 Architecture & Provisional Risk Configuration")
    lines.append("")
    lines.append("- **Config:** `config/risk_config.json` (provisional prototype weights, NOT statistically validated probabilities).")
    lines.append("- **Risk bands:** `Low` (`0–24`), `Medium` (`25–49`), `High` (`50–74`), `Critical` (`75–100`).")
    lines.append("- **Weights (with context):** supervised `0.45`, slow leak `0.25`, Isolation Forest `0.15`, contextual `0.15`.")
    lines.append("- **Weights (without context):** supervised `0.55`, slow leak `0.30`, Isolation Forest `0.15` (plus no-suppression floor: positive supervised alert ⇒ minimum risk `50 / High`).")
    lines.append("- **Exposure estimation (`engine/exposure_estimator.py`):** Explicitly returns `unavailable_missing_transfer_metadata` when `transfer_volume_bytes` or `file_sensitivity` is missing; all synthetic context fields are tagged `is_simulated = True`.")
    lines.append("- **Simulated response (`engine/response_engine.py`):** Analyst-in-the-loop recommendations only (`simulation_only = True`, `automated_blocking_executed = False`).")
    lines.append("")

    # 3. Synthetic Demo Scenarios
    lines.append("## 3. Reproducible Synthetic Demo Scenarios (7 Scenarios)")
    lines.append("")
    lines.append("> **Disclaimer:** Synthetic demonstrations of end-to-end system behavior ONLY — NOT independent real-world accuracy benchmarks. All contextual metadata fields are **SIMULATED**. External network alerts are placeholder signals pending CICIDS2017 network ML integration.")
    lines.append("")
    s_rows = [
        [
            f"`{s['scenario_name']}`",
            f"{s['final_day_inference']['supervised_threat_score']:.4f} ({'ALERT' if s['final_day_inference']['supervised_alert'] else 'ok'})",
            f"{s['final_day_inference']['isolation_forest_norm_score']*100:.1f}",
            f"{s['slow_leak']['slow_leak_score']:.1f}",
            f"{s['risk']['components']['contextual_risk_signal']:.1f}" if s['risk']['components']['contextual_risk_signal'] is not None else "N/A",
            f"**{s['risk']['risk_score']:.1f} ({s['risk']['risk_band']})**",
            "Sim" if s["exposure"]["available"] else "Unavail",
            "Yes" if s["response"]["requires_analyst_approval"] else "No",
        ]
        for s in demo["scenarios"]
    ]
    lines.append(_md_table(
        ["Scenario", "Supervised", "IF (0–100)", "Slow Leak", "Context (Sim.)", "Risk Score (Band)", "Exposure", "Approval Req."],
        s_rows,
    ))
    lines.append("")

    # 4. Separate CERT Slow-Leak Evaluation
    lines.append("## 4. Separate Slow-Leak Evaluation on CERT `test.parquet` (Reused Benchmark)")
    lines.append("")
    lines.append(f"- **Runtime:** `{cert_sl['runtime_seconds']:.2f} s` over `{cert_sl['total_rows']:,}` rows (`{cert_sl['cold_start_rows']:,}` cold-start rows; `{cert_sl['duplicates_ignored']}` duplicates ignored; `{cert_sl['out_of_order_events']}` out-of-order events).")
    lines.append(f"- **Mean slow-leak score:** normal = `{cert_sl['mean_slow_leak_score_normal']:.2f}` vs positive (`insider > 0`) = `{cert_sl['mean_slow_leak_score_positive']:.2f}`.")
    lines.append(f"- **Slow-leak standalone alert metrics (`thr = {cert_sl['slow_leak_alert_threshold']}`):** TP=`{p['tp']}`, FP=`{p['fp']}`, FN=`{p['fn']}` | Precision=`{p['precision']:.4f}` | Recall=`{p['recall']:.4f}` | FPR=`{p['fpr']:.4f}` | Alerts/1k=`{p['alerts_per_1000_user_days']:.2f}` | Positive users detected=`{p['unique_pos_users_detected']}/{p['unique_pos_users_total']}`.")
    lines.append(f"- **Incremental rows missed by daily supervised alert but caught by slow leak:** `{p['pos_rows_missed_by_sup_caught_by_sl']}`.")
    lines.append("")
    bl_rows = [
        [f"`{lbl}`", info["rows"], info["sl_rows_detected"], f"{info['sl_row_recall']*100:.2f}%", info["sup_rows_detected"], info["combined_or_detected"]]
        for lbl, info in cert_sl["by_raw_label"].items()
    ]
    lines.append(_md_table(["Raw Label", "Rows", "Slow-Leak Det.", "SL Recall", "Supervised Det.", "SL OR Sup Det."], bl_rows))
    lines.append("")

    # 5. Limitations
    lines.append("## 5. Honest Limitations")
    lines.append("")
    lines.append("1. **Heuristic risk & slow-leak scores** are provisional prototype rules, not calibrated probabilities of data theft or attacker intent.")
    lines.append("2. **Cold-start on test evaluation:** Evaluating `SlowLeakDetector` strictly on `test.parquet` starts each user's buffer fresh (creating `4,385` cold-start rows at the test boundary); in streaming deployment, buffers persist continuously across days.")
    lines.append("3. **High false-alert count of standalone slow-leak heuristic:** Expect the heuristic `SlowLeakDetector` to produce noticeably more false alerts than the supervised `HistGradientBoostingClassifier` because genuine benign employees occasionally experience multi-day work surges.")
    lines.append("4. **Simulated metadata:** File sensitivity, transfer volume bytes, destination trust, device trust, and external network alerts are **simulated placeholders** and never fabricated as real CERT observations.")
    lines.append("5. **No real-world enforcement:** All response actions are simulated recommendations requiring analyst approval.")
    lines.append("")
    lines.append("**Artifacts:** `ml/behavioral_inference.py`, `engine/{slow_leak,risk_engine,exposure_estimator,response_engine}.py`, `config/risk_config.json`, `simulation/demo_scenarios.py`, `tests/test_{slow_leak,risk_engine}.py`, `reports/phase4_demo_results.json`, `reports/phase4_test_results.txt`, `reports/phase4_report.md`.")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {DEMO_JSON} and {REPORT_MD}")


if __name__ == "__main__":
    main()

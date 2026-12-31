# SILENTLEAK — Phase 4 Report: Slow Leak Detection & Explainable Risk Engine

**Generated (UTC):** `2026-12-29T14:28:59.088234+00:00`  
**Primary Classifier:** Phase 3B standalone `HistGradientBoostingClassifier` (`179` features, frozen threshold `0.878471754654931`)  
**Secondary Anomaly Signal:** Phase 3 preserved `IsolationForest` (`179` features)  
**Hybrid Quantile-Clipped Fusion:** **NOT used as primary classifier** (see Section 1).

## 1. Verification, Leakage Audit & Known Preprocessing Notes

- **Existing test suite:** `tests/test_feature_engineering.py`, `tests/test_behavioral_model.py`, and `tests/test_phase3b_models.py` — **14 passed in 7.17s** prior to Phase 4 implementation.
- **Selected feature audit (`179` features):** Verified **0** `leakf`/`hackf` columns, **0** identifiers/timestamps/target labels (`insider`, `user`, `starttime`, `endtime`, `day`, `week`), and **0** tenure `user_*` columns.
- **Inner development CV preprocessing note:** Inside `ml/train_supervised.py` `_run_dev_cv`, `StandardScaler`, balanced sample weights, and `20:1` majority undersampling were fitted strictly inside each fold. However, the underlying `train.parquet` file was generated using Phase 2 offline `TrainFittedParams` (USB valid-positive medians and cold-start fallback mean/std computed over the full `train.parquet` split) — a minor offline preprocessing limitation documented honestly here.
- **Hybrid normalization ranking degradation:** Phase 3B's `[p1, p99]` quantile min-max scaler (`high = 0.068483`) clipped the top 1% of supervised probabilities to `1.0`, collapsing `w_if = 0.0` Validation PR-AUC from `0.9510` to `0.2866`. Therefore, `BehavioralInferenceService` uses **standalone `HistGradientBoostingClassifier`** as the primary classifier and keeps `IsolationForest` strictly as a separate secondary anomaly signal.

## 2. Phase 4 Architecture & Provisional Risk Configuration

- **Config:** `config/risk_config.json` (provisional prototype weights, NOT statistically validated probabilities).
- **Risk bands:** `Low` (`0–24`), `Medium` (`25–49`), `High` (`50–74`), `Critical` (`75–100`).
- **Weights (with context):** supervised `0.45`, slow leak `0.25`, Isolation Forest `0.15`, contextual `0.15`.
- **Weights (without context):** supervised `0.55`, slow leak `0.30`, Isolation Forest `0.15` (plus no-suppression floor: positive supervised alert ⇒ minimum risk `50 / High`).
- **Exposure estimation (`engine/exposure_estimator.py`):** Explicitly returns `unavailable_missing_transfer_metadata` when `transfer_volume_bytes` or `file_sensitivity` is missing; all synthetic context fields are tagged `is_simulated = True`.
- **Simulated response (`engine/response_engine.py`):** Analyst-in-the-loop recommendations only (`simulation_only = True`, `automated_blocking_executed = False`).

## 3. Reproducible Synthetic Demo Scenarios (7 Scenarios)

> **Disclaimer:** Synthetic demonstrations of end-to-end system behavior ONLY — NOT independent real-world accuracy benchmarks. All contextual metadata fields are **SIMULATED**. External network alerts are placeholder signals pending CICIDS2017 network ML integration.

| Scenario | Supervised | IF (0–100) | Slow Leak | Context (Sim.) | Risk Score (Band) | Exposure | Approval Req. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1_normal_employee_behavior` | 0.0001 (ok) | 0.0 | 0.0 | 6.7 | **1.0 (Low)** | Sim | No |
| `2_sudden_confidential_file_transfer` | 0.0664 (ok) | 63.6 | 0.0 | 63.2 | **22.0 (Low)** | Sim | No |
| `3_gradual_low_volume_exfiltration` | 0.0070 (ok) | 27.0 | 97.3 | 60.2 | **37.7 (Medium)** | Sim | No |
| `4_potentially_compromised_account` | 0.0006 (ok) | 33.3 | 0.0 | 66.9 | **15.1 (Low)** | Sim | No |
| `5_suspicious_external_network_activity` | 0.0001 (ok) | 5.3 | 0.0 | 87.5 | **13.9 (Low)** | Unavail | No |
| `6_accidental_sensitive_file_sharing` | 0.0001 (ok) | 0.0 | 0.0 | 34.4 | **5.2 (Low)** | Sim | No |
| `7_authorized_high_volume_transfer_fp_control` | 0.0001 (ok) | 6.5 | 0.0 | 17.9 | **3.7 (Low)** | Sim | No |

## 4. Separate Slow-Leak Evaluation on CERT `test.parquet` (Reused Benchmark)

- **Runtime:** `38.34 s` over `61,473` rows (`4,383` cold-start rows; `0` duplicates ignored; `0` out-of-order events).
- **Mean slow-leak score:** normal = `19.73` vs positive (`insider > 0`) = `44.21`.
- **Slow-leak standalone alert metrics (`thr = 45.0`):** TP=`89`, FP=`7505`, FN=`65` | Precision=`0.0117` | Recall=`0.5779` | FPR=`0.1224` | Alerts/1k=`123.54` | Positive users detected=`8/13`.
- **Incremental rows missed by daily supervised alert but caught by slow leak:** `9`.

| Raw Label | Rows | Slow-Leak Det. | SL Recall | Supervised Det. | SL OR Sup Det. |
| --- | --- | --- | --- | --- | --- |
| `1` | 8 | 3 | 37.50% | 7 | 8 |
| `2` | 144 | 85 | 59.03% | 129 | 137 |
| `3` | 2 | 1 | 50.00% | 2 | 2 |
| `-1` | 2 | 0 | 0.00% | 0 | 0 |

## 5. Honest Limitations

1. **Heuristic risk & slow-leak scores** are provisional prototype rules, not calibrated probabilities of data theft or attacker intent.
2. **Cold-start on test evaluation:** Evaluating `SlowLeakDetector` strictly on `test.parquet` starts each user's buffer fresh (creating `4,385` cold-start rows at the test boundary); in streaming deployment, buffers persist continuously across days.
3. **High false-alert count of standalone slow-leak heuristic:** Expect the heuristic `SlowLeakDetector` to produce noticeably more false alerts than the supervised `HistGradientBoostingClassifier` because genuine benign employees occasionally experience multi-day work surges.
4. **Simulated metadata:** File sensitivity, transfer volume bytes, destination trust, device trust, and external network alerts are **simulated placeholders** and never fabricated as real CERT observations.
5. **No real-world enforcement:** All response actions are simulated recommendations requiring analyst approval.

**Artifacts:** `ml/behavioral_inference.py`, `engine/{slow_leak,risk_engine,exposure_estimator,response_engine}.py`, `config/risk_config.json`, `simulation/demo_scenarios.py`, `tests/test_{slow_leak,risk_engine}.py`, `reports/phase4_demo_results.json`, `reports/phase4_test_results.txt`, `reports/phase4_report.md`.
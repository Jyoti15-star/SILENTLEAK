# SILENTLEAK — Phase 4B Risk Engine Refinement Report

**Generated (UTC):** `2026-12-29T15:04:02.803958+00:00`  
**Runtime:** `62.58 s`  
**Preserved artifacts:** All Phase 3, Phase 3B, and Phase 4 models, predictions, and reports left unchanged.  
**Frozen primary model:** Standalone `HistGradientBoostingClassifier` (`179` features, threshold `0.878471754654931`).

## 1. Generic Evidence-Based Escalation Safeguards (`config/risk_config.json`)

Transparent `base_risk_score` is preserved separately from `risk_score`. Generic rules (NO scenario names hardcoded):
- `R1_SUPERVISED_ALERT`: Positive supervised alert ⇒ min `50.0` (`High`).
- `R2_UNAUTH_SENSITIVE_UNTRUSTED_DEST`: Unexpected `confidential`/`restricted` transfer to `untrusted` destination ⇒ min `60.0` (`High`), or `75.0` (`Critical`) if corroborated by elevated behavioral ML.
- `R3_COMPROMISED_DEVICE_UNAUTH_SENSITIVE`: Suspected compromised device + unexpected sensitive sharing ⇒ min `68.0` (`High`), or `78.0` (`Critical`) if corroborated by elevated behavioral ML.
- `R4_PERSISTENT_SLOW_LEAK_CORROBORATED`: Actionable persistent multi-channel slow-leak (`score >= 70`, `obs_30d >= 10`, `elev_7d >= 2`, `corr_channels >= 2`, `persistence >= 55`) ⇒ min `50.0` (`High`), or `62.0` (`High`) with unauthorized/untrusted context.
- `R5_EXTERNAL_NETWORK_ALERT`: Simulated external network alert ⇒ min `38.0` (`Medium` security review, explicitly NOT confirmed exfiltration), or `52.0` (`High`) on untrusted destination + unmanaged/compromised device.
- `R6_UNEXPECTED_SENSITIVE_SHARING`: Unexpected sensitive sharing ⇒ min `30.0` (`Medium` verification even if ML scores are low).
- **Authorized control:** Explicitly authorized business transfers to trusted/internal destinations on managed devices (no positive ML/network/slow-leak alert) stay restrained at `<= 24.0` (`Low`), with `potential_unauthorized_exposure_bytes = 0`.
- **Decimal risk bands (gap-free):** `Low [0, 25)`, `Medium [25, 50)`, `High [50, 75)`, `Critical [75, 100]`.

## 2. Before vs After: 7 Synthetic Demo Scenarios (Inputs Unchanged)

> **Disclaimer:** Synthetic demonstrations only (NOT real-world accuracy). All contextual fields are `SIMULATED`.

| Scenario | Phase 4 Risk | Base Score | Phase 4B Final Risk | Triggered Rules | Approval |
| --- | --- | --- | --- | --- | --- |
| `1_normal_employee_behavior` | 1.0 (Low) | 1.5 | **1.5 (Low)** | — | No |
| `2_sudden_confidential_file_transfer` | 22.0 (Low) | 22.0 | **75.0 (Critical)** | R2_UNAUTH_SENSITIVE_UNTRUSTED_DEST | Yes |
| `3_gradual_low_volume_exfiltration` | 37.7 (Medium) | 37.7 | **62.0 (High)** | R4_PERSISTENT_SLOW_LEAK_CORROBORATED, R6_UNEXPECTED_SENSITIVE_SHARING | Yes |
| `4_potentially_compromised_account` | 15.1 (Low) | 15.1 | **78.0 (Critical)** | R3_COMPROMISED_DEVICE_UNAUTH_SENSITIVE | Yes |
| `5_suspicious_external_network_activity` | 13.9 (Low) | 13.9 | **52.0 (High)** | R5_EXTERNAL_NETWORK_ALERT | Yes |
| `6_accidental_sensitive_file_sharing` | 5.2 (Low) | 5.2 | **30.0 (Medium)** | R6_UNEXPECTED_SENSITIVE_SHARING | No |
| `7_authorized_high_volume_transfer_fp_control` | 3.7 (Low) | 2.5 | **2.5 (Low)** | — | No |

## 3. Slow-Leak Alert Prioritization Policy Comparison

### Validation Set (Policy Selection — No Test Tuning)
| Policy | TP | FP | Precision | Recall | F1 | FPR | Alerts/1k | Extra vs Sup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `watchlist_thr45_orig` | 134 | 5840 | 0.0224 | 0.5255 | 0.0430 | 0.0964 | 98.2 | 11 |
| `refined_cfg_70_corr2_p55` | 52 | 606 | 0.0790 | 0.2039 | 0.1139 | 0.0100 | 10.8 | 1 |
| `strict_75_corr2_p60` | 39 | 289 | 0.1189 | 0.1529 | 0.1338 | 0.0048 | 5.4 | 1 |
| `very_strict_80_corr3_p70` | 21 | 73 | 0.2234 | 0.0824 | 0.1203 | 0.0012 | 1.6 | 0 |

### Reused Test Benchmark (Read-Only Comparison)
| Policy | TP | FP | Precision | Recall | F1 | FPR | Alerts/1k | Extra vs Sup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `watchlist_thr45_orig` | 89 | 7505 | 0.0117 | 0.5779 | 0.0230 | 0.1224 | 123.5 | 9 |
| `refined_cfg_70_corr2_p55` | 33 | 563 | 0.0554 | 0.2143 | 0.0880 | 0.0092 | 9.7 | 4 |
| `strict_75_corr2_p60` | 22 | 256 | 0.0791 | 0.1429 | 0.1018 | 0.0042 | 4.5 | 4 |
| `very_strict_80_corr3_p70` | 10 | 72 | 0.1220 | 0.0649 | 0.0848 | 0.0012 | 1.3 | 2 |

## 4. Explanation & Exposure Semantics Fixes

- `ml/explain_behavioral.py`: When no anomaly alert was triggered, fallback wording no longer claims the employee was "flagged by Isolation Forest".
- `engine/exposure_estimator.py`: Distinguishes `total_transferred_bytes` from `potential_unauthorized_exposure_bytes` (`0` for authorized transfers) and labels sensitivity-weighted exposure as a heuristic quantity (NOT actual stolen bytes), preserving explicit `SIMULATED` labels.
- `engine/response_engine.py`: Simulation-only recommendations (`simulation_only=True`, `automated_blocking_executed=False`).

## 5. Remaining Limitations

1. **Slow-leak heuristic precision tradeoff:** Even stricter corroboration reduces false alerts dramatically, **but** heuristic multi-channel persistence still generates benign false positives and misses subtle single-channel leaks — always interpret it alongside the supervised classifier and analyst review.
2. **Provisional rules:** Escalation floors and heuristic weights are engineering safeguards for a research prototype, not calibrated probabilities of data theft.
3. **Simulated context & network alerts:** File sensitivity, transfer bytes, destination/device trust, and external network alerts are simulated placeholders until real telemetry or the CICIDS2017 network ML module is integrated.
4. **Reused test benchmark:** `test.parquet` was already seen in prior phases.

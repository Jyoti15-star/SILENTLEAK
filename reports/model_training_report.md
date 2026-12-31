# SILENTLEAK — Phase 3 Behavioral Anomaly Detection Report

**Generated (UTC):** `2026-12-29T13:18:34.711218+00:00`  
**Total Runtime:** `106.42 s`  
**Selected Frozen Model:** `IF_normal_only__no_tenure_ms1024` (`semi_supervised_normal_only`, `179` features from `config_a_no_tenure`)  
**Calibrated Threshold (Validation-only):** `0.156938` (`anomaly_score = -decision_function(X)`, higher = more anomalous)

> **Scope & honesty note:** Behavioral anomaly flags indicate *unusual activity patterns relative to baseline*, **NOT** confirmed malicious insider threats or confirmed data exfiltration. No Config B (`leakf`/`hackf`) features, CICIDS2017 data, transferred bytes, file sensitivity tiers, or destination trust scores were used.

## 1. Pre-Training Verification & Methodology Notes

- **Automated leakage tests:** Executed `pytest -v tests/test_feature_engineering.py` before training (full output archived in `reports/pretraining_test_results.txt`).
- **Training-mode disclosure:** Normal-only candidates filter training rows to `insider == 0` (**semi-supervised normal-only training**; `IsolationForest` itself is unsupervised). Fully unsupervised baselines trained on **all** training rows without label filtering are compared side-by-side.
- **Offline preprocessing note:** Training-fitted population fallback statistics and valid positive USB medians in `reports/feature_schema.json` are **offline preprocessing parameters** fitted strictly on training rows — not strictly historical online estimates.
- **Tenure/history columns tested in ablation (9):** `user_prior_obs_count`, `user_has_prior_obs`, `user_days_since_prev_obs`, `user_used_pop_fallback`, `user_hist_obs_count_7d`, `user_hist_obs_count_14d`, `user_hist_obs_count_30d`, `user_has_sufficient_hist_7d`, `user_has_sufficient_hist_30d`
- **No SMOTE / no artificial balancing** was applied to training, validation, or test splits.
- **Data splits:** Train `208,167` (`207,596` normal), Validation `60,812` (`60,553` neg / `255` pos / `4` uncertain `-1`), Test `61,473` (`61,317` neg / `154` pos / `2` uncertain `-1`).

## 2. Candidate Model Comparison (Validation Set Only)

| Model | Training Mode | # Feats | PR-AUC | ROC-AUC | R@1% | R@2% | R@5% | Prac F1 | Alerts/1k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_always_normal` | trivial baseline | 0 | 0.0042 | 0.5000 | 0.000 | 0.000 | 0.000 | 0.0000 | 0.0 |
| `IF_normal_only__full_188` | semi supervised normal only | 188 | 0.0158 | 0.8725 | 0.008 | 0.012 | 0.043 | 0.0137 | 0.6 |
| `IF_unsupervised__full_188` | fully unsupervised all train | 188 | 0.0160 | 0.8769 | 0.008 | 0.012 | 0.059 | 0.0148 | 0.3 |
| `IF_normal_only__no_tenure_179` | semi supervised normal only | 179 | 0.0151 | 0.8729 | 0.012 | 0.020 | 0.051 | 0.0123 | 1.2 |
| `IF_unsupervised__no_tenure_179` | fully unsupervised all train | 179 | 0.0153 | 0.8731 | 0.008 | 0.020 | 0.035 | 0.0138 | 0.6 |
| `IF_normal_only__current_day_70` | semi supervised normal only | 70 | 0.0145 | 0.8467 | 0.031 | 0.051 | 0.137 | 0.0213 | 50.0 |
| `IF_normal_only__no_tenure_ms1024` | semi supervised normal only | 179 | 0.0164 | 0.8743 | 0.012 | 0.020 | 0.071 | 0.0149 | 0.2 |
| `IF_normal_only__full_ms1024` | semi supervised normal only | 188 | 0.0149 | 0.8703 | 0.008 | 0.016 | 0.051 | 0.0143 | 0.4 |

![Validation Model Comparison](model_comparison_val.png)

## 3. Threshold Calibration (Validation Only — Selected Model)

- **Unconstrained best-F1 threshold (reference):** `-0.114874` → P=`0.0186`, R=`0.8902`, F1=`0.0365`, FPR=`0.1973`, Alerts/1k=`200.25`
- **Selected practical operating threshold (F1 max with alert rate ≤ 5%):** `0.156938` → P=`0.1429`, R=`0.0078`, F1=`0.0149`, FPR=`0.0002`, Alerts/1k=`0.23`

| Budget | Threshold | Alerts | Alerts/1k | Precision | Recall | F1 | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5% | 0.09536 | 305 | 5.0 | 0.0066 | 0.0078 | 0.0071 | 0.0050 |
| 1.0% | 0.07053 | 609 | 10.0 | 0.0049 | 0.0118 | 0.0069 | 0.0100 |
| 2.0% | 0.03740 | 1217 | 20.0 | 0.0041 | 0.0196 | 0.0068 | 0.0200 |
| 3.0% | 0.01458 | 1825 | 30.0 | 0.0038 | 0.0275 | 0.0067 | 0.0300 |
| 5.0% | -0.02066 | 3041 | 50.0 | 0.0059 | 0.0706 | 0.0109 | 0.0499 |
| 10.0% | -0.07504 | 6081 | 100.0 | 0.0158 | 0.3765 | 0.0303 | 0.0988 |

## 4. Frozen Final Test Evaluation (Single Pass, No Re-Tuning)

| Evaluation | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | Accuracy | Alerts/1k | Confusion Matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Always-normal baseline (primary) | 0.0000 | 0.0000 | 0.0000 | 0.0025 | 0.5000 | 0.0000 | 0.9975 | 0.0 | TP=0, FP=0, FN=154, TN=61317 |
| `IF_normal_only__no_tenure_ms1024` (primary, excl. `-1`) | 0.0000 | 0.0000 | 0.0000 | 0.0112 | 0.8998 | 0.0007 | 0.9968 | 0.72 | TP=0, FP=44, FN=154, TN=61273 |
| `IF_normal_only__no_tenure_ms1024` (sensitivity, incl. `-1`) | 0.0000 | 0.0000 | 0.0000 | 0.0112 | 0.8947 | 0.0007 | 0.9967 | 0.72 | TP=0, FP=44, FN=156, TN=61273 |

![Precision-Recall Curve](pr_curve_behavioral.png)

![Test Confusion Matrix](confusion_matrix_test.png)

## 5. Detection Performance by Raw `insider` Label & User Latency (Test Set)

| Raw Label | Rows | Rows Det. | Row Recall | Users | Users Det. | User Recall | Detection Delay (days) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1` | 8 | 0 | 0.00% | 4 | 0 | 0.00% | None detected |
| `2` | 144 | 0 | 0.00% | 8 | 0 | 0.00% | None detected |
| `3` | 2 | 0 | 0.00% | 1 | 0 | 0.00% | None detected |
| `-1` (uncertain) | 2 | 0 | 0.00% | 1 | 0 | 0.00% | None detected |
| **All `insider > 0`** | 154 | 0 | 0.00% | 13 | 0 | 0.00% | None detected |

## 6. Behavioral Explainability (Sample Top Flagged Test Records)

> **Disclaimer:** Heuristic behavioral evidence derived from observed daily activity, strictly past-only personal baselines, and rolling calendar trends. NOT mathematically exact Isolation Forest feature attributions and NOT confirmation of malicious intent or data exfiltration.

| Rank | User | Date (UTC) | Raw Label | Score | Top Heuristic Evidence |
| --- | --- | --- | --- | --- | --- |
| 1 | 150 | 2011-02-11 | 0 | 0.2028 | After-hours events (39, 18.8% of day) are 2.3σ above prior mean (15.67). |
| 2 | 150 | 2011-02-10 | 0 | 0.1985 | After-hours file events (27) are 3.4σ above prior mean (6.14). |
| 3 | 150 | 2011-02-16 | 0 | 0.1881 | Job-site HTTP visits (8) are 1.6σ above prior mean (2.03). |
| 4 | 150 | 2011-02-14 | 0 | 0.1876 | Prior 7d mean after-hours file count (15.80) increased vs prior 30d mean (7.57, +8.23/day). |
| 5 | 150 | 2011-03-01 | 0 | 0.1869 | n_email (6.0) is 3.0σ below personal prior mean (10.51). |
| 6 | 150 | 2011-02-17 | 0 | 0.1864 | Prior 7d mean after-hours file count (14.00) increased vs prior 30d mean (7.30, +6.70/day). |
| 7 | 150 | 2011-04-18 | 0 | 0.1861 | File event count (45) is 2.1σ above personal prior mean (29.50). |
| 8 | 150 | 2011-03-02 | 0 | 0.1826 | Mean USB session duration (5566s) is 4.9σ above prior mean (710s). |
| 9 | 150 | 2011-03-24 | 0 | 0.1813 | Observed 1 executable file event(s) (rare signal). |
| 10 | 150 | 2011-02-21 | 0 | 0.1806 | Document file count (45) is 3.1σ above prior mean (24.60); no sensitivity tier available. |

## 7. Saved Artifacts & Dependency Versions

- **Dependencies:** `{"python": "3.14.3", "numpy": "2.6.0", "pandas": "3.1.2", "scikit_learn": "1.10.0", "joblib": "1.6.0"}`
- **Model & metadata:** `models/isolation_forest.joblib`, `models/behavioral_model_metadata.json`
- **Predictions & reports:** `data/processed/test_predictions.parquet`, `reports/model_metrics.json`, `reports/model_comparison.csv`, `reports/model_training_report.md`, `reports/pretraining_test_results.txt`
- **Plots:** `reports/pr_curve_behavioral.png`, `reports/confusion_matrix_test.png`, `reports/model_comparison_val.png`

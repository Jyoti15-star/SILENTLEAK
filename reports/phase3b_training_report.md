# SILENTLEAK — Phase 3B Behavioral ML Performance Improvement Report

**Generated (UTC):** `2026-12-29T14:06:11.847538+00:00`  
**Selected Final Phase 3B Model:** `hist_gb__undersample_20to1__no_tenure_179 (standalone)` (`standalone_supervised`, `hybrid_selected = False`)  
**Validation-Calibrated Threshold:** `0.878472` (`max_f1_recall_ge_0.25_budget_le_5pct`)

> **Benchmark Disclosure:** The original `test.parquet` was already inspected in Phase 3. All Phase 3B evaluations on `test.parquet` below are a **reused benchmark**, **NOT** a fresh independent final test. Candidate selection, feature selection, fusion weights, and threshold calibration used **training and validation data only**. Neither CERT nor this prototype validates external attacker detection or confirmed data exfiltration.

## 1. Diagnosis of Original Phase 3 Isolation Forest

- **Score distributions vs label structure:** `insider == 2` accounts for **90.6%** of validation positives (`231/255`) and spans multi-week periods (**median 21.5 days/user**). Its median IF score (`-0.0886`) beats median normal (`-0.1572`, driving `0.874–0.900` ROC-AUC), **but its maximum on validation (`-0.0142`) sits below the benign top 1% threshold (`+0.0705`)**.
- **Benign power-user tail dominance:** In Validation top-50 IF scores, `38/50` rows belonged to just two benign heavy-volume users (`user 150`: 19, `user 844`: 19), alongside `user 497` (`3` normal + `2` `insider=3` rows). Those 2 lucky TPs pulled raw F1-max down to `0.23` alerts/1k (`thr = 0.1569`), yielding `0 TP / 44 FP` on Test.
- **Train→Val covariate drift:** Largest mean shifts occurred in `http_n_jobf*` (`+0.25σ` to `+0.38σ` across rolling/base columns), reflecting shifting background/scenario activity over time.
- **Cross-split user overlap:** `6/12` val `lbl 2` users and `2/9` val `lbl 1` users appeared positive in Train (`0/2` for `lbl 3`), underscoring why user-group-disjoint CV is reported alongside chronological evaluation.
- **Train-only collinearity (`no_tenure_179`):** `346` pairs `|r|>=0.90`, `265` pairs `|r|>=0.95`, `33` pairs `|r|>=0.99`.
- **Preserved Phase 3 artifacts:** All Phase 3 models, metrics, plots, and reports remain untouched.

## 2. Supervised Candidate Comparison (Validation Set Only — excl. `insider == -1`)

| Model | #Feats | Train Rows | PR-AUC | ROC-AUC | R@1% | R@2% | R@5% | Op F1 | Alerts/1k | Pos Users Det. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hist_gb__undersample_20to1__no_tenure_179` | 179 | 11697 | 0.9510 | 0.9997 | 0.996 | 1.000 | 1.000 | 0.8571 | 5.0 | 22/23 |
| `hist_gb__class_weight__no_tenure_179` | 179 | 208153 | 0.9347 | 0.9996 | 0.992 | 0.992 | 1.000 | 0.8500 | 5.0 | 22/23 |
| `hist_gb__class_weight__hist_dev_and_rolling` | 83 | 208153 | 0.8850 | 0.9991 | 0.965 | 0.996 | 1.000 | 0.7714 | 5.0 | 22/23 |
| `hist_gb__undersample_20to1__exfil_compact` | 47 | 11697 | 0.8446 | 0.9982 | 0.922 | 0.969 | 0.996 | 0.7643 | 5.0 | 22/23 |
| `hist_gb__class_weight__exfil_compact` | 47 | 208153 | 0.8339 | 0.9980 | 0.918 | 0.965 | 1.000 | 0.7536 | 5.0 | 22/23 |
| `random_forest__undersample_20to1__no_tenure_179` | 179 | 11697 | 0.8335 | 0.9988 | 0.976 | 0.992 | 1.000 | 0.7143 | 5.0 | 21/23 |
| `random_forest__class_weight__no_tenure_179` | 179 | 208153 | 0.7423 | 0.9984 | 0.980 | 0.992 | 0.996 | 0.6857 | 5.0 | 20/23 |
| `random_forest__class_weight__exfil_compact` | 47 | 208153 | 0.7321 | 0.9957 | 0.859 | 0.937 | 0.980 | 0.6464 | 5.0 | 22/23 |
| `hist_gb__class_weight__current_day_70` | 70 | 208153 | 0.6583 | 0.9870 | 0.800 | 0.855 | 0.945 | 0.5714 | 5.0 | 21/23 |
| `extra_trees__class_weight__no_tenure_179` | 179 | 208153 | 0.5960 | 0.9954 | 0.792 | 0.980 | 0.992 | 0.5679 | 5.0 | 20/23 |
| `random_forest__class_weight__hist_dev_and_rolling` | 83 | 208153 | 0.5717 | 0.9960 | 0.824 | 0.976 | 0.992 | 0.5107 | 5.0 | 13/23 |
| `logreg__class_weight__no_tenure_179` | 179 | 208153 | 0.3808 | 0.9852 | 0.678 | 0.843 | 0.953 | 0.4464 | 5.0 | 19/23 |
| `logreg__undersample_20to1__no_tenure_179` | 179 | 11697 | 0.3222 | 0.9853 | 0.655 | 0.820 | 0.957 | 0.4071 | 5.0 | 19/23 |
| `logreg__class_weight__exfil_compact` | 47 | 208153 | 0.0760 | 0.9487 | 0.200 | 0.396 | 0.733 | 0.1372 | 20.0 | 20/23 |

## 3. Internal Development CV (Inside `train.parquet` Only)

Evaluates both **temporal stability** (expanding monthly folds Aug/Sep/Oct 2010) and **unseen-user generalization** (`StratifiedGroupKFold(n_splits=5)` grouped by `user`, strictly zero user overlap between train and fold val):

| Model | Chrono Mean PR-AUC | Chrono Mean ROC-AUC | User-Disjoint PR-AUC | User-Disjoint ROC-AUC | User-Disjoint R@2% |
| --- | --- | --- | --- | --- | --- |
| `hist_gb__undersample_20to1__no_tenure_179` | 0.8594 | 0.9978 | 0.8182 | 0.9967 | 0.928 |
| `random_forest__undersample_20to1__no_tenure_179` | 0.5380 | 0.9955 | 0.5789 | 0.9937 | 0.929 |

## 4. Hybrid Fusion Sweep (Validation Only — Train-Fitted Score Normalizers)

| `w_if` | `w_sup` | Val PR-AUC | Val ROC-AUC | R@1% | R@2% | R@5% | Op F1 | Alerts/1k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 1.00 | 0.2866 | 0.9948 | 0.996 | 1.000 | 1.000 | 0.4452 | 14.6 |
| 0.05 | 0.95 | 0.2400 | 0.9941 | 0.608 | 1.000 | 1.000 | 0.4349 | 15.0 |
| 0.10 | 0.90 | 0.2389 | 0.9941 | 0.604 | 1.000 | 1.000 | 0.4349 | 15.0 |
| 0.20 | 0.80 | 0.2359 | 0.9940 | 0.592 | 1.000 | 1.000 | 0.4366 | 15.0 |
| 0.30 | 0.70 | 0.2313 | 0.9938 | 0.592 | 1.000 | 1.000 | 0.4366 | 15.0 |
| 0.50 | 0.50 | 0.2047 | 0.9927 | 0.545 | 1.000 | 1.000 | 0.3836 | 15.0 |

- **Raw standalone supervised Validation PR-AUC:** `0.9510`
- **Best positive-weight hybrid Validation PR-AUC (`w_if=0.05`):** `0.2400`
- **Decision:** `standalone_supervised` selected (hybrid is **not** forced when standalone supervised equals or beats fusion).

## 5. Comparison vs Original Phase 3 Isolation Forest (`test.parquet` — Reused Benchmark)

| Model / Evaluation | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | Alerts/1k | Confusion (excl. TN) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 3 IF (preserved, frozen) | 0.0112 | 0.8998 | 0.0000 | 0.0000 | 0.0000 | 0.0007 | 0.72 | TP=0, FP=44, FN=154 |
| Phase 3B standalone supervised | 0.9375 | 0.9998 | 0.8070 | 0.8961 | 0.8492 | 0.0005 | 2.78 | TP=138, FP=33, FN=16 |
| Phase 3B best hybrid (`w_if=0.05`) | 0.2242 | 0.9961 | 0.2151 | 1.0000 | 0.3540 | 0.0092 | 11.65 | TP=154, FP=562, FN=0 |
| **Selected: `hist_gb__undersample_20to1__no_tenure_179 (standalone)` (primary, excl. `-1`)** | **0.9375** | **0.9998** | **0.8070** | **0.8961** | **0.8492** | **0.0005** | **2.78** | TP=138, FP=33, FN=16 |
| Selected: `hist_gb__undersample_20to1__no_tenure_179 (standalone)` (sensitivity, incl. `-1`) | 0.9262 | 0.9988 | 0.8070 | 0.8846 | 0.8440 | 0.0005 | 2.78 | TP=138, FP=33, FN=18 |

![Phase 3B PR Curve](phase3b_pr_curve.png)

![Phase 3B Confusion Matrix](phase3b_confusion_matrix.png)

## 6. Per-Label & Unique Positive User Detection (Reused Test Benchmark)

| Raw Label | Rows | Det. | Row Recall | Users | Users Det. | User Recall | Delay (days) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1` | 8 | 7 | 87.50% | 4 | 4 | 100.00% | min=0.0, med=0.0, max=0.0 |
| `2` | 144 | 129 | 89.58% | 8 | 8 | 100.00% | min=0.0, med=0.0, max=4.0 |
| `3` | 2 | 2 | 100.00% | 1 | 1 | 100.00% | min=0.0, med=0.0, max=0.0 |
| `-1` (uncertain) | 2 | 0 | 0.00% | 1 | 0 | 0.00% | None detected |
| **All `insider > 0`** | 154 | 138 | 89.61% | 13 | 13 | 100.00% | min=0.0, med=0.0, max=4.0 |

## 7. Validation Alert-Budget Trade-offs (Selected Model)

| Budget | Threshold | Alerts | Alerts/1k | Precision | Recall | F1 | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5% | 0.87847 | 305 | 5.0 | 0.7869 | 0.9412 | 0.8571 | 0.0011 |
| 1.0% | 0.18076 | 609 | 10.0 | 0.4171 | 0.9961 | 0.5880 | 0.0059 |
| 2.0% | 0.03064 | 1217 | 20.0 | 0.2095 | 1.0000 | 0.3465 | 0.0159 |
| 3.0% | 0.01190 | 1825 | 30.0 | 0.1397 | 1.0000 | 0.2452 | 0.0259 |
| 5.0% | 0.00377 | 3041 | 50.0 | 0.0839 | 1.0000 | 0.1547 | 0.0460 |
| 10.0% | 0.00105 | 6081 | 100.0 | 0.0419 | 1.0000 | 0.0805 | 0.0962 |

## 8. Limitations & Failed/Weak Experiments

1. **Reused benchmark:** `test.parquet` was already seen in Phase 3; future validation should use an independent holdout or synthetic red-team scenarios.
2. **Unseen-user gap:** Notice the gap between **chronological** CV/Val and **user-group-disjoint** 5-fold CV — supervised models trained on only `46` positive users in Train can partially learn recurring user-level behavioral signatures (`lbl 2` overlap).
3. **Not calibrated probabilities:** Combined hybrid scores and class-weighted supervised probabilities reflect ranking strength, **not** calibrated real-world probability of data theft.
4. **Daily aggregation ceiling:** Pre-aggregated daily rows obscure burst sequences and intra-day staging order.
5. **No external attacker or exact exfiltration proof:** CERT r4.2 covers synthetic insider scenarios only, without transferred bytes, file sensitivity, or destination trust.

**Artifacts:** `models/supervised_behavioral.joblib`, `models/hybrid_metadata.json`, `reports/phase3b_model_comparison.csv`, `reports/phase3b_metrics.json`, `reports/phase3b_training_report.md`, `reports/phase3b_pr_curve.png`, `reports/phase3b_confusion_matrix.png`.
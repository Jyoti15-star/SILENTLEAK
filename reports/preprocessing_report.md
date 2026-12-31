# SILENTLEAK — Phase 2 Preprocessing & Feature Engineering Report

**Generated (UTC):** `2026-12-29T11:17:32.195338+00:00`  
**Source Dataset:** `data/cert/dayr4.2.csv` (preserved unchanged; no CICIDS2017 merge)  
**Runtime:** `11.92 s`

## 1. Original vs Processed Dimensions & Raw Validation

| Metric | Value |
| --- | --- |
| Raw Dimensions | 330,452 rows × 508 columns |
| Raw Missing / Infinite Cells | 0 / 0 |
| Raw Duplicate `(user, starttime)` Keys | 0 |
| Processed Total Rows (Train + Val + Test) | 330,452 |
| Processed Total Parquet Columns (metadata + targets + Config B) | 219 |
| Config A — Primary Behavioral Features (no `leakf`/`hackf`) | 188 |
| Config B — Extended Ablation Features (incl. `leakf`/`hackf`) | 211 |
| `train.parquet` Size | 43,714,222 bytes (41.69 MiB) |
| `validation.parquet` Size | 14,316,697 bytes (13.65 MiB) |
| `test.parquet` Size | 14,491,170 bytes (13.82 MiB) |

## 2. Negative USB Duration Investigation & Handling

EDA identified negative values exclusively in USB duration columns (plus label `-1` in `insider`). Empirical inspection confirmed every negative USB duration is the exact sentinel **`-1.0`** (consistent with unpaired USB Connect events averaged into the daily mean), occurring across **84 rows** — all with `insider == 0`.

| Column | Negative Cells (`-1.0`) | Train-Only Positive Median Replacement |
| --- | --- | --- |
| `usb_mean_usb_dur` | 72 | 1172.0000 |
| `workhourusb_mean_usb_dur` | 73 | 1201.0000 |
| `afterhourusb_mean_usb_dur` | 11 | 446.0000 |

- **Total rows with any negative USB duration:** `84` (by `insider` label: `{'0': 84}`).
- **Handling applied:** Replaced `< 0` sentinel values with **train-only median of strictly positive durations** (avoiding conflation with zero-activity `0.0`), and added binary indicator `usb_dur_invalid_flag` (`1.0` where any raw USB duration `< 0`, else `0.0`).

## 3. Excluded & Removed Features (Train-Only Pruning)

| Category | Count | Reason |
| --- | --- | --- |
| Metadata retained separately | 6 | Identifiers, timestamps & raw label (`user`, `starttime`, `endtime`, `day`, `week`, `insider`) — never in model allowlists. |
| Static user/context attributes | 11 | Quasi-identifiers / memorization risk (`role`, `b_unit`, `f_unit`, `dept`, `team`, `ITAdmin`, `O`, `C`, `E`, `A`, `N`). |
| Undocumented encodings | 264 | All `*_n-pc0..3`, `*_n-disk0..1`, `*Xemail1`, `*exbccmail1` columns lack a verified lookup dictionary in this repo. |
| Other omitted redundant/sub-category cols | 168 | `isweekday` (exact complement of `isweekend`) and redundant per-subtype `mean_*` columns already summarized at channel level. |
| Train-only constant candidate cols dropped | 2 | `file_mean_file_depth`, `file_n_otherf` |
| Train-only exact duplicate candidate cols dropped | 0 | None |
| Near-constant behavioral features | Retained | Rare signals (e.g., `file_n_exef`, `afterhourusb`, `http_n_cloudf`) preserved intentionally because anomalies are rare. |

## 4. Chronological Split Boundaries & Label Distributions

- **Train:** `starttime < 2010-10-29 03:00:00 UTC`
- **Validation:** `2010-10-29 03:00:00 UTC <= starttime < 2011-02-06 04:00:00 UTC`
- **Test:** `starttime >= 2011-02-06 04:00:00 UTC`
- **Overlapping `(user, starttime)` keys across splits:** Train∩Val=`0`, Train∩Test=`0`, Val∩Test=`0`

| Split | Rows | Users | Date Range (UTC) | Primary (pos / neg / unc) | Sens. incl -1 (pos / neg) | Raw `insider` counts |
| --- | --- | --- | --- | --- | --- | --- |
| `train` | 208,167 | 1000 | 2010-01-02 → 2010-10-28 | 557 / 207,596 / 14 | 571 / 207,596 | {'-1': 14, '0': 207596, '1': 57, '2': 486, '3': 14} |
| `validation` | 60,812 | 922 | 2010-10-29 → 2011-02-05 | 255 / 60,553 / 4 | 259 / 60,553 | {'-1': 4, '0': 60553, '1': 20, '2': 231, '3': 4} |
| `test` | 61,473 | 877 | 2011-02-06 → 2011-05-17 | 154 / 61,317 / 2 | 156 / 61,317 | {'-1': 2, '0': 61317, '1': 8, '2': 144, '3': 2} |

## 5. Cold-Start Handling & History Availability

- **Calendar day alignment:** `starttime` converts cleanly to `23:00 America/New_York` across all 501 dates (zero DST drift).
- **Minimum prior observations before using individual baseline:** `5` strictly earlier observed rows (`day_idx[j] < day_idx[i]`).
- **Fallback statistics:** Computed strictly on **training rows only**; flagged via `user_used_pop_fallback = 1.0`.
- **Zero-std protection:** If a user has ≥5 prior rows with zero std (e.g., flat-zero USB history), denominator falls back to train-only population std so sudden spikes yield finite, meaningful z-scores (clipped to `[-20.0, 20.0]`).

| Split | First Obs (`prior=0`) | Used Pop Fallback (`prior<5`) | Insufficient 7d (`<3 obs`) | Insufficient 30d (`<5 obs`) |
| --- | --- | --- | --- | --- |
| `train` | 1,000 | 5,000 | 3,000 | 5,000 |
| `validation` | 0 | 0 | 0 | 0 |
| `test` | 0 | 0 | 0 | 0 |

## 6. Feature Set Summary & Formulas

- **Config A (Primary Behavioral — 188 features):** `54` base behavioral columns + `134` engineered columns. **Zero** `leakf`/`hackf` features.
- **Config B (Extended Ablation — 211 features):** Config A + `23` `leakf`/`hackf` features and their causal baselines/rollings.

### Newly Engineered Feature Families
| Family | Formula / Definition |
| --- | --- |
| `usb_dur_invalid_flag` | `1.0` if any raw USB mean duration `< 0`, else `0.0`. |
| `afterhour_ratio_{ch}` (6 cols) | `n_afterhour{ch} / n_{ch}` when `n_{ch} > 0`, else `0.0` (`allact, logon, usb, file, email, http`). |
| `has_activity_{ch}` (6 cols) | `1.0` if `n_{ch} > 0`, else `0.0` (disambiguates zero-denominator from workhour-only). |
| `email_ext_recipient_share` | `clip(email_mean_n_exdes / email_mean_n_des, 0, 1)` when `email_mean_n_des > 0`, else `0.0`. |
| `weekend_afterhour_allact` | `isweekend * n_afterhourallact`. |
| `usb_file_coactivity` | `1.0` if `n_usb > 0 and n_file > 0` on same day, else `0.0`. |
| History indicators (8 cols) | `user_prior_obs_count`, `user_has_prior_obs`, `user_days_since_prev_obs`, `user_used_pop_fallback`, `user_hist_obs_count_{7,14,30}d`, `user_has_sufficient_hist_{7,30}d`. |
| Expanding baselines (39 primary + 6 ext) | `{ch}_hist_mean`, `{ch}_hist_std`, `{ch}_zscore_hist` using ONLY strictly earlier rows (`day_idx[j] < day_idx[i]`), train-only fallback when `< 5` prior obs or zero std. |
| Calendar rolling windows (70 primary + 14 ext) | `{ch}_roll_{7,14,30}d_sum`, `{ch}_roll_{7,14,30}d_mean` over observed days in `[d-W, d-1]`, plus `{ch}_roll_7v30_mean_diff`. |

> **Data honesty note:** `file_mean_file_len` is NOT claimed to be transferred bytes. No simulated file sensitivity, transfer volume, or destination trust/reputation metadata was fabricated in Phase 2.

### Full Config A Feature Allowlist
```text
n_allact, n_workhourallact, n_afterhourallact, n_logon, n_workhourlogon, n_afterhourlogon, n_usb, n_workhourusb, n_afterhourusb, usb_mean_usb_dur, workhourusb_mean_usb_dur, afterhourusb_mean_usb_dur, n_file, n_workhourfile, n_afterhourfile, file_mean_file_len, file_mean_file_nwords, file_n_compf, file_n_phof, file_n_docf, file_n_txtf, file_n_exef, afterhourfile_n_compf, afterhourfile_n_phof, afterhourfile_n_docf, afterhourfile_n_txtf, afterhourfile_n_exef, n_email, n_workhouremail, n_afterhouremail, email_mean_n_des, email_mean_n_atts, email_mean_n_exdes, email_mean_n_bccdes, email_mean_email_size, email_mean_email_text_slen, email_mean_email_text_nwords, afterhouremail_mean_n_exdes, afterhouremail_mean_n_atts, afterhouremail_mean_email_size, n_http, n_workhourhttp, n_afterhourhttp, http_mean_url_len, http_mean_url_depth, http_mean_http_c_len, http_mean_http_c_nwords, http_n_otherf, http_n_socnetf, http_n_cloudf, http_n_jobf, afterhourhttp_n_cloudf, afterhourhttp_n_jobf, isweekend, usb_dur_invalid_flag, afterhour_ratio_allact, has_activity_allact, afterhour_ratio_logon, has_activity_logon, afterhour_ratio_usb, has_activity_usb, afterhour_ratio_file, has_activity_file, afterhour_ratio_email, has_activity_email, afterhour_ratio_http, has_activity_http, email_ext_recipient_share, weekend_afterhour_allact, usb_file_coactivity, user_prior_obs_count, user_has_prior_obs, user_days_since_prev_obs, user_used_pop_fallback, user_hist_obs_count_7d, user_hist_obs_count_14d, user_hist_obs_count_30d, user_has_sufficient_hist_7d, user_has_sufficient_hist_30d, n_allact_hist_mean, n_allact_hist_std, n_allact_zscore_hist, n_afterhourallact_hist_mean, n_afterhourallact_hist_std, n_afterhourallact_zscore_hist, n_logon_hist_mean, n_logon_hist_std, n_logon_zscore_hist, n_usb_hist_mean, n_usb_hist_std, n_usb_zscore_hist, n_afterhourusb_hist_mean, n_afterhourusb_hist_std, n_afterhourusb_zscore_hist, usb_mean_usb_dur_hist_mean, usb_mean_usb_dur_hist_std, usb_mean_usb_dur_zscore_hist, n_file_hist_mean, n_file_hist_std, n_file_zscore_hist, n_afterhourfile_hist_mean, n_afterhourfile_hist_std, n_afterhourfile_zscore_hist, file_n_docf_hist_mean, file_n_docf_hist_std, file_n_docf_zscore_hist, n_email_hist_mean, n_email_hist_std, n_email_zscore_hist, email_mean_n_atts_hist_mean, email_mean_n_atts_hist_std, email_mean_n_atts_zscore_hist, http_n_cloudf_hist_mean, http_n_cloudf_hist_std, http_n_cloudf_zscore_hist, http_n_jobf_hist_mean, http_n_jobf_hist_std, http_n_jobf_zscore_hist, n_allact_roll_7d_sum, n_allact_roll_7d_mean, n_allact_roll_14d_sum, n_allact_roll_14d_mean, n_allact_roll_30d_sum, n_allact_roll_30d_mean, n_allact_roll_7v30_mean_diff, n_afterhourallact_roll_7d_sum, n_afterhourallact_roll_7d_mean, n_afterhourallact_roll_14d_sum, n_afterhourallact_roll_14d_mean, n_afterhourallact_roll_30d_sum, n_afterhourallact_roll_30d_mean, n_afterhourallact_roll_7v30_mean_diff, n_usb_roll_7d_sum, n_usb_roll_7d_mean, n_usb_roll_14d_sum, n_usb_roll_14d_mean, n_usb_roll_30d_sum, n_usb_roll_30d_mean, n_usb_roll_7v30_mean_diff, n_afterhourusb_roll_7d_sum, n_afterhourusb_roll_7d_mean, n_afterhourusb_roll_14d_sum, n_afterhourusb_roll_14d_mean, n_afterhourusb_roll_30d_sum, n_afterhourusb_roll_30d_mean, n_afterhourusb_roll_7v30_mean_diff, n_file_roll_7d_sum, n_file_roll_7d_mean, n_file_roll_14d_sum, n_file_roll_14d_mean, n_file_roll_30d_sum, n_file_roll_30d_mean, n_file_roll_7v30_mean_diff, n_afterhourfile_roll_7d_sum, n_afterhourfile_roll_7d_mean, n_afterhourfile_roll_14d_sum, n_afterhourfile_roll_14d_mean, n_afterhourfile_roll_30d_sum, n_afterhourfile_roll_30d_mean, n_afterhourfile_roll_7v30_mean_diff, file_n_docf_roll_7d_sum, file_n_docf_roll_7d_mean, file_n_docf_roll_14d_sum, file_n_docf_roll_14d_mean, file_n_docf_roll_30d_sum, file_n_docf_roll_30d_mean, file_n_docf_roll_7v30_mean_diff, email_mean_n_atts_roll_7d_sum, email_mean_n_atts_roll_7d_mean, email_mean_n_atts_roll_14d_sum, email_mean_n_atts_roll_14d_mean, email_mean_n_atts_roll_30d_sum, email_mean_n_atts_roll_30d_mean, email_mean_n_atts_roll_7v30_mean_diff, http_n_cloudf_roll_7d_sum, http_n_cloudf_roll_7d_mean, http_n_cloudf_roll_14d_sum, http_n_cloudf_roll_14d_mean, http_n_cloudf_roll_30d_sum, http_n_cloudf_roll_30d_mean, http_n_cloudf_roll_7v30_mean_diff, http_n_jobf_roll_7d_sum, http_n_jobf_roll_7d_mean, http_n_jobf_roll_14d_sum, http_n_jobf_roll_14d_mean, http_n_jobf_roll_30d_sum, http_n_jobf_roll_30d_mean, http_n_jobf_roll_7v30_mean_diff
```

### Config B Extended-Only Features (`leakf`/`hackf` ablation)
```text
http_n_leakf, afterhourhttp_n_leakf, http_n_hackf, http_n_leakf_hist_mean, http_n_leakf_hist_std, http_n_leakf_zscore_hist, http_n_hackf_hist_mean, http_n_hackf_hist_std, http_n_hackf_zscore_hist, http_n_leakf_roll_7d_sum, http_n_leakf_roll_7d_mean, http_n_leakf_roll_14d_sum, http_n_leakf_roll_14d_mean, http_n_leakf_roll_30d_sum, http_n_leakf_roll_30d_mean, http_n_leakf_roll_7v30_mean_diff, http_n_hackf_roll_7d_sum, http_n_hackf_roll_7d_mean, http_n_hackf_roll_14d_sum, http_n_hackf_roll_14d_mean, http_n_hackf_roll_30d_sum, http_n_hackf_roll_30d_mean, http_n_hackf_roll_7v30_mean_diff
```

## 7. Post-Processing Data Quality & Leakage Checks

| Split / Config | NaN Count | Inf Count |
| --- | --- | --- |
| train_primary | 0 | 0 |
| val_primary | 0 | 0 |
| test_primary | 0 | 0 |
| train_extended | 0 | 0 |
| val_extended | 0 | 0 |
| test_extended | 0 | 0 |

- **Non-numeric model features:** `[]`
- **`leakf`/`hackf` columns in Config A:** `[]`
- **Automated pytest verification:** Run `pytest tests/test_feature_engineering.py` to confirm future-mutation invariance, current-row exclusion, calendar-window gap handling, zero-std safety, and split integrity.

## 8. Assumptions & Unresolved Limitations

1. Negative USB durations (`-1.0`) are treated as unpaired/unknown duration sentinels; raw source logs are ignored in this phase, so exact original Connect/Disconnect causes are unverified.
2. Calendar rolling means divide by **observed** days within `[d-W, d-1]` rather than calendar length `W`, preserving signal magnitude across weekends/leave days while `user_hist_obs_count_{W}d` explicitly reports day coverage.
3. Undocumented encodings (`pc0..3`, `disk0..1`, `Xemail1`, `exbccmail1`) and static user/context attributes (`role`, `dept`, `team`, `ITAdmin`, `O–N`) are excluded from model inputs to prevent memorization and unverified assumptions.
4. `insider == -1` (20 rows, 2 users sharing exact dates with `insider == 3`) is preserved in raw `insider` and marked `-1` (uncertain) in `target_binary_primary`, with sensitivity evaluation supported via `target_binary_incl_neg1`.
5. Actual transferred bytes (USB/HTTP/file), file sensitivity labels, and destination trust/reputation scores do not exist in `dayr4.2.csv` and are intentionally NOT fabricated here.
6. Validation and test Parquet files are stored in `float32` for feature columns (computed internally in `float64` before downcast); final finite checks confirmed 0 NaN / 0 inf post-cast.

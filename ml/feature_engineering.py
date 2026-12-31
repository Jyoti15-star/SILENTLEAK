"""
SILENTLEAK - Phase 2: Leakage-Safe Behavioral Feature Engineering

Implements strictly past-only (causal) feature engineering for CERT r4.2 daily
behavioral records:
- Safe handling of negative USB duration sentinel values (-1.0) with explicit flag
- Zero-denominator-safe after-hours ratios and activity presence indicators
- Compact weekend and cross-channel co-activity indicators
- Per-user strictly past-only expanding baselines (mean, std, z-score)
- Exact calendar-based 7-day, 14-day, and 30-day historical rolling windows
  (excluding current day and any future observations; distinguishing missing
  observation days from genuine zero-activity days)
- History availability and cold-start population fallback indicators
- Separate Primary (Config A, excluding all leakf/hackf) and Extended (Config B,
  including leakf/hackf for later ablation) feature allowlists

All learned statistics (USB valid-positive medians, population fallback mean/std,
constant/duplicate column lists) are fitted STRICTLY on the training split.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature Configuration Constants
# ---------------------------------------------------------------------------

METADATA_COLS: tuple[str, ...] = (
    "user",
    "starttime",
    "endtime",
    "day",
    "week",
    "insider",
)

EXCLUDED_STATIC_CONTEXT_COLS: tuple[str, ...] = (
    "role",
    "b_unit",
    "f_unit",
    "dept",
    "team",
    "ITAdmin",
    "O",
    "C",
    "E",
    "A",
    "N",
)

OPAQUE_SUBSTRINGS: tuple[str, ...] = (
    "n-pc",
    "n-disk",
    "Xemail1",
    "exbccmail1",
)

USB_DURATION_COLS: tuple[str, ...] = (
    "usb_mean_usb_dur",
    "workhourusb_mean_usb_dur",
    "afterhourusb_mean_usb_dur",
)

# Compact, interpretable primary base behavioral columns (NO leakf / hackf,
# NO undocumented pc/disk/Xemail/exbccmail encodings, NO static user attributes).
PRIMARY_BASE_CANDIDATES: tuple[str, ...] = (
    # Overall daily activity
    "n_allact",
    "n_workhourallact",
    "n_afterhourallact",
    # Login activity
    "n_logon",
    "n_workhourlogon",
    "n_afterhourlogon",
    # USB activity
    "n_usb",
    "n_workhourusb",
    "n_afterhourusb",
    "usb_mean_usb_dur",
    "workhourusb_mean_usb_dur",
    "afterhourusb_mean_usb_dur",
    # File activity & file-type counts (note: file_mean_file_len is NOT bytes)
    "n_file",
    "n_workhourfile",
    "n_afterhourfile",
    "file_mean_file_len",
    "file_mean_file_depth",
    "file_mean_file_nwords",
    "file_n_otherf",
    "file_n_compf",
    "file_n_phof",
    "file_n_docf",
    "file_n_txtf",
    "file_n_exef",
    "afterhourfile_n_compf",
    "afterhourfile_n_phof",
    "afterhourfile_n_docf",
    "afterhourfile_n_txtf",
    "afterhourfile_n_exef",
    # Email activity
    "n_email",
    "n_workhouremail",
    "n_afterhouremail",
    "email_mean_n_des",
    "email_mean_n_atts",
    "email_mean_n_exdes",
    "email_mean_n_bccdes",
    "email_mean_email_size",
    "email_mean_email_text_slen",
    "email_mean_email_text_nwords",
    "afterhouremail_mean_n_exdes",
    "afterhouremail_mean_n_atts",
    "afterhouremail_mean_email_size",
    # HTTP activity & non-leak/non-hack category counts
    "n_http",
    "n_workhourhttp",
    "n_afterhourhttp",
    "http_mean_url_len",
    "http_mean_url_depth",
    "http_mean_http_c_len",
    "http_mean_http_c_nwords",
    "http_n_otherf",
    "http_n_socnetf",
    "http_n_cloudf",
    "http_n_jobf",
    "afterhourhttp_n_cloudf",
    "afterhourhttp_n_jobf",
    # Weekend indicator (isweekday omitted because isweekday + isweekend == 1)
    "isweekend",
)

# Extended ablation-only base columns (EXCLUDED from primary Config A).
EXTENDED_ONLY_BASE_CANDIDATES: tuple[str, ...] = (
    "http_n_leakf",
    "afterhourhttp_n_leakf",
    "http_n_hackf",
)

# Channels for safe after-hours ratios: n_afterhour{ch} / n_{ch}
AFTERHOUR_RATIO_CHANNELS: tuple[str, ...] = (
    "allact",
    "logon",
    "usb",
    "file",
    "email",
    "http",
)

# Compact high-signal channels for per-user strictly past-only expanding baselines
PRIMARY_BASELINE_CHANNELS: tuple[str, ...] = (
    "n_allact",
    "n_afterhourallact",
    "n_logon",
    "n_usb",
    "n_afterhourusb",
    "usb_mean_usb_dur",
    "n_file",
    "n_afterhourfile",
    "file_n_docf",
    "n_email",
    "email_mean_n_atts",
    "http_n_cloudf",
    "http_n_jobf",
)

# Compact high-signal channels for calendar-based 7d / 14d / 30d slow-leak rollings
PRIMARY_ROLLING_CHANNELS: tuple[str, ...] = (
    "n_allact",
    "n_afterhourallact",
    "n_usb",
    "n_afterhourusb",
    "n_file",
    "n_afterhourfile",
    "file_n_docf",
    "email_mean_n_atts",
    "http_n_cloudf",
    "http_n_jobf",
)

# Extended-only baseline & rolling channels (Config B only; never in Config A)
EXTENDED_ONLY_BASELINE_CHANNELS: tuple[str, ...] = (
    "http_n_leakf",
    "http_n_hackf",
)

EXTENDED_ONLY_ROLLING_CHANNELS: tuple[str, ...] = (
    "http_n_leakf",
    "http_n_hackf",
)

ROLLING_WINDOWS_DAYS: tuple[int, ...] = (7, 14, 30)
MIN_USER_HISTORY: int = 5
ZSCORE_CLIP: float = 20.0
EPS: float = 1e-9

# Local timezone observed in EDA (all 501 starttime values align to 23:00 America/New_York)
DAY_TIMEZONE: str = "America/New_York"
DAY_EPOCH = np.datetime64("2010-01-01", "D")


@dataclass
class TrainFittedParams:
    """Parameters learned strictly from the training split ONLY."""

    usb_valid_positive_medians: dict[str, float] = field(default_factory=dict)
    pop_means: dict[str, float] = field(default_factory=dict)
    pop_stds: dict[str, float] = field(default_factory=dict)
    constant_cols_dropped_train: list[str] = field(default_factory=list)
    duplicate_cols_dropped_train: dict[str, str] = field(default_factory=dict)
    kept_primary_base_cols: list[str] = field(default_factory=list)
    kept_extended_only_base_cols: list[str] = field(default_factory=list)
    min_user_history: int = MIN_USER_HISTORY
    rolling_windows_days: tuple[int, ...] = ROLLING_WINDOWS_DAYS
    zscore_clip: float = ZSCORE_CLIP


def is_opaque_encoded_col(col_name: str) -> bool:
    return any(sub in col_name for sub in OPAQUE_SUBSTRINGS)


def is_leak_or_hack_col(col_name: str) -> bool:
    cl = col_name.lower()
    return ("leakf" in cl) or ("hackf" in cl)


def compute_calendar_day_index(starttime_epoch: np.ndarray) -> np.ndarray:
    """Convert Unix epoch seconds into exact DST-safe integer calendar day indices."""
    dt = pd.to_datetime(starttime_epoch, unit="s", utc=True).tz_convert(DAY_TIMEZONE)
    local_dates = dt.normalize().tz_localize(None).to_numpy(dtype="datetime64[D]")
    return (local_dates - DAY_EPOCH).astype(np.int64)


def _column_digest(arr: np.ndarray) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


def fit_train_params(train_df: pd.DataFrame) -> TrainFittedParams:
    """Fit all preprocessing and fallback statistics strictly on training rows."""
    params = TrainFittedParams()

    # 1. Fit valid positive medians for USB duration sentinel replacement
    for col in USB_DURATION_COLS:
        if col in train_df.columns:
            vals = train_df[col].to_numpy(dtype=np.float64)
            pos = vals[vals > 0.0]
            params.usb_valid_positive_medians[col] = float(np.median(pos)) if len(pos) else 0.0

    # 2. Identify constant and exact duplicate features on training candidates ONLY
    all_candidates = [
        c for c in list(PRIMARY_BASE_CANDIDATES) + list(EXTENDED_ONLY_BASE_CANDIDATES)
        if c in train_df.columns
    ]

    non_constant: list[str] = []
    for col in all_candidates:
        vals = train_df[col].to_numpy(dtype=np.float64)
        # Apply train-only USB cleaning when evaluating variance/duplicates
        if col in params.usb_valid_positive_medians:
            vals = np.where(vals < 0.0, params.usb_valid_positive_medians[col], vals)
        if np.all(vals == vals[0]):
            params.constant_cols_dropped_train.append(col)
        else:
            non_constant.append(col)

    seen_digests: dict[str, str] = {}
    kept_set: set[str] = set()
    for col in non_constant:
        vals = train_df[col].to_numpy(dtype=np.float64)
        if col in params.usb_valid_positive_medians:
            vals = np.where(vals < 0.0, params.usb_valid_positive_medians[col], vals)
        dg = _column_digest(vals)
        if dg in seen_digests:
            params.duplicate_cols_dropped_train[col] = seen_digests[dg]
        else:
            seen_digests[dg] = col
            kept_set.add(col)

    params.kept_primary_base_cols = [c for c in PRIMARY_BASE_CANDIDATES if c in kept_set]
    params.kept_extended_only_base_cols = [c for c in EXTENDED_ONLY_BASE_CANDIDATES if c in kept_set]

    # 3. Fit population fallback mean & std strictly on training rows ONLY
    baseline_cols = list(PRIMARY_BASELINE_CHANNELS) + list(EXTENDED_ONLY_BASELINE_CHANNELS)
    for col in baseline_cols:
        if col not in train_df.columns:
            continue
        vals = train_df[col].to_numpy(dtype=np.float64)
        if col in params.usb_valid_positive_medians:
            vals = np.where(vals < 0.0, params.usb_valid_positive_medians[col], vals)
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        params.pop_means[col] = mu
        params.pop_stds[col] = sd

    return params


def clean_usb_durations(
    df: pd.DataFrame,
    params: TrainFittedParams,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Replace negative USB duration sentinels (-1.0) using train-only positive medians
    and emit explicit invalid-duration indicator flags.
    """
    out = df.copy()
    stats: dict[str, int] = {"rows_with_any_negative_usb_dur": 0}
    any_neg = np.zeros(len(out), dtype=bool)

    for col in USB_DURATION_COLS:
        if col not in out.columns:
            continue
        vals = out[col].to_numpy(dtype=np.float64)
        neg_mask = vals < 0.0
        n_neg = int(neg_mask.sum())
        stats[f"negative_cells_{col}"] = n_neg
        any_neg |= neg_mask
        if n_neg > 0:
            fill_val = params.usb_valid_positive_medians.get(col, 0.0)
            out[col] = np.where(neg_mask, fill_val, vals)

    out["usb_dur_invalid_flag"] = any_neg.astype(np.float64)
    stats["rows_with_any_negative_usb_dur"] = int(any_neg.sum())
    return out, stats


def build_ratio_and_interaction_features(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build zero-denominator-safe after-hours ratios and interpretable interactions."""
    feats: dict[str, np.ndarray] = {}

    for ch in AFTERHOUR_RATIO_CHANNELS:
        tot_col = f"n_{ch}"
        aft_col = f"n_afterhour{ch}"
        if tot_col in df.columns and aft_col in df.columns:
            tot = df[tot_col].to_numpy(dtype=np.float64)
            aft = df[aft_col].to_numpy(dtype=np.float64)
            has_act = tot > 0.0
            ratio = np.zeros_like(tot, dtype=np.float64)
            np.divide(aft, tot, out=ratio, where=has_act)
            feats[f"afterhour_ratio_{ch}"] = np.clip(ratio, 0.0, 1.0)
            feats[f"has_activity_{ch}"] = has_act.astype(np.float64)

    if "email_mean_n_exdes" in df.columns and "email_mean_n_des" in df.columns:
        exdes = df["email_mean_n_exdes"].to_numpy(dtype=np.float64)
        ndes = df["email_mean_n_des"].to_numpy(dtype=np.float64)
        share = np.zeros_like(ndes, dtype=np.float64)
        np.divide(exdes, ndes, out=share, where=ndes > 0.0)
        feats["email_ext_recipient_share"] = np.clip(share, 0.0, 1.0)

    if "isweekend" in df.columns and "n_afterhourallact" in df.columns:
        wknd = df["isweekend"].to_numpy(dtype=np.float64)
        aft_all = df["n_afterhourallact"].to_numpy(dtype=np.float64)
        feats["weekend_afterhour_allact"] = wknd * aft_all

    if "n_usb" in df.columns and "n_file" in df.columns:
        usb = df["n_usb"].to_numpy(dtype=np.float64)
        fil = df["n_file"].to_numpy(dtype=np.float64)
        feats["usb_file_coactivity"] = ((usb > 0.0) & (fil > 0.0)).astype(np.float64)

    return feats


def _build_causal_user_features_sorted(
    users: np.ndarray,
    day_idx: np.ndarray,
    channel_arrays: dict[str, np.ndarray],
    params: TrainFittedParams,
    baseline_channels: list[str],
    rolling_channels: list[str],
) -> dict[str, np.ndarray]:
    """
    Core strictly past-only baseline & calendar rolling engine.
    Assumes rows are already sorted by (user, starttime) ascending.

    Every feature at index i uses ONLY rows j from the same user with
    day_idx[j] < day_idx[i] (strictly earlier calendar days — never current,
    never same-day duplicate, never future).
    """
    n = len(users)
    windows = params.rolling_windows_days
    min_hist = params.min_user_history
    z_clip = params.zscore_clip

    # Allocate output arrays (float64 for full numerical accuracy)
    out: dict[str, np.ndarray] = {
        "user_prior_obs_count": np.zeros(n, dtype=np.float64),
        "user_has_prior_obs": np.zeros(n, dtype=np.float64),
        "user_days_since_prev_obs": np.zeros(n, dtype=np.float64),
        "user_used_pop_fallback": np.ones(n, dtype=np.float64),
    }
    for w in windows:
        out[f"user_hist_obs_count_{w}d"] = np.zeros(n, dtype=np.float64)
    out["user_has_sufficient_hist_7d"] = np.zeros(n, dtype=np.float64)
    out["user_has_sufficient_hist_30d"] = np.zeros(n, dtype=np.float64)

    for col in baseline_channels:
        out[f"{col}_hist_mean"] = np.zeros(n, dtype=np.float64)
        out[f"{col}_hist_std"] = np.zeros(n, dtype=np.float64)
        out[f"{col}_zscore_hist"] = np.zeros(n, dtype=np.float64)

    for col in rolling_channels:
        for w in windows:
            out[f"{col}_roll_{w}d_sum"] = np.zeros(n, dtype=np.float64)
            out[f"{col}_roll_{w}d_mean"] = np.zeros(n, dtype=np.float64)
        out[f"{col}_roll_7v30_mean_diff"] = np.zeros(n, dtype=np.float64)

    if n == 0:
        return out

    # Find contiguous user group boundaries
    change_pts = np.flatnonzero(users[1:] != users[:-1]) + 1
    starts = np.concatenate(([0], change_pts))
    ends = np.concatenate((change_pts, [n]))

    for s, e in zip(starts, ends):
        m = e - s
        d = day_idx[s:e]

        # Strictly earlier index boundary for every position in this user's timeline
        # Using side="left" on d guarantees day_idx[j] < day_idx[i] strictly.
        right = np.searchsorted(d, d, side="left")
        out["user_prior_obs_count"][s:e] = right.astype(np.float64)
        has_prior = right > 0
        out["user_has_prior_obs"][s:e] = has_prior.astype(np.float64)
        out["user_used_pop_fallback"][s:e] = (right < min_hist).astype(np.float64)

        days_since = np.zeros(m, dtype=np.float64)
        if np.any(has_prior):
            prev_day = d[right[has_prior] - 1]
            days_since[has_prior] = (d[has_prior] - prev_day).astype(np.float64)
        out["user_days_since_prev_obs"][s:e] = days_since

        # Window index bounds for calendar windows [d_i - W, d_i - 1]
        win_bounds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for w in windows:
            left = np.searchsorted(d, d - w, side="left")
            cnt_w = (right - left).astype(np.float64)
            win_bounds[w] = (left, cnt_w)
            out[f"user_hist_obs_count_{w}d"][s:e] = cnt_w

        out["user_has_sufficient_hist_7d"][s:e] = (win_bounds[7][1] >= 3.0).astype(np.float64)
        out["user_has_sufficient_hist_30d"][s:e] = (win_bounds[30][1] >= 5.0).astype(np.float64)

        use_user_hist = right >= min_hist
        use_user_std = right >= max(min_hist, 2)

        # Strictly past-only expanding baselines (shifted by x[0] to prevent cancellation)
        for col in baseline_channels:
            x = channel_arrays[col][s:e]
            x0 = x[0]
            xs = x - x0

            pref_s = np.empty(m + 1, dtype=np.float64)
            pref_ss = np.empty(m + 1, dtype=np.float64)
            pref_s[0] = 0.0
            pref_ss[0] = 0.0
            np.cumsum(xs, out=pref_s[1:])
            np.cumsum(xs * xs, out=pref_ss[1:])

            n_prev = right.astype(np.float64)
            s_prev = pref_s[right]
            ss_prev = pref_ss[right]

            mu_pop = params.pop_means.get(col, 0.0)
            sd_pop = params.pop_stds.get(col, 0.0)
            safe_pop_sd = sd_pop if sd_pop > EPS else 1.0

            mu_user = np.full(m, mu_pop, dtype=np.float64)
            sd_user = np.full(m, sd_pop, dtype=np.float64)

            if np.any(use_user_hist):
                np_sub = n_prev[use_user_hist]
                mean_shifted = s_prev[use_user_hist] / np_sub
                mu_user[use_user_hist] = x0 + mean_shifted
            if np.any(use_user_std):
                np_sub = n_prev[use_user_std]
                s_sub = s_prev[use_user_std]
                ss_sub = ss_prev[use_user_std]
                var = (ss_sub - (s_sub * s_sub) / np_sub) / (np_sub - 1.0)
                sd_user[use_user_std] = np.sqrt(np.maximum(var, 0.0))

            # Safe denominator: if user's prior history has zero std, fall back to
            # train-only population std so a sudden spike from flat-zero history
            # produces a finite, meaningful deviation score instead of NaN/inf or 0.
            safe_sd = np.where(sd_user > EPS, sd_user, safe_pop_sd)
            z = np.clip((x - mu_user) / safe_sd, -z_clip, z_clip)

            out[f"{col}_hist_mean"][s:e] = mu_user
            out[f"{col}_hist_std"][s:e] = sd_user
            out[f"{col}_zscore_hist"][s:e] = z

        # Exact calendar-based strictly past-only rolling windows [d_i - W, d_i - 1]
        for col in rolling_channels:
            x = channel_arrays[col][s:e]
            pref = np.empty(m + 1, dtype=np.float64)
            pref[0] = 0.0
            np.cumsum(x, out=pref[1:])

            means_by_w: dict[int, np.ndarray] = {}
            for w in windows:
                left, cnt_w = win_bounds[w]
                rsum = pref[right] - pref[left]
                rmean = np.zeros(m, dtype=np.float64)
                nz = cnt_w > 0.0
                np.divide(rsum, cnt_w, out=rmean, where=nz)
                out[f"{col}_roll_{w}d_sum"][s:e] = rsum
                out[f"{col}_roll_{w}d_mean"][s:e] = rmean
                means_by_w[w] = rmean

            if 7 in means_by_w and 30 in means_by_w:
                out[f"{col}_roll_7v30_mean_diff"][s:e] = means_by_w[7] - means_by_w[30]

    return out


def transform_features(
    df: pd.DataFrame,
    params: TrainFittedParams,
    include_extended: bool = True,
) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, int]]:
    """
    Transform raw chronologically ordered records into metadata + engineered
    behavioral features (strictly causal per user, zero future leakage).

    Returns:
        result_df: DataFrame sorted by ['starttime', 'user'] containing metadata,
                   target helpers, Config A primary features, and (optionally)
                   Config B extended-only leakf/hackf features.
        feature_lists: dict with keys:
                       'metadata', 'targets', 'primary_features',
                       'extended_only_features', 'extended_features'
        usb_stats: negative USB duration cleaning statistics.
    """
    required = {"user", "starttime"}
    missing_req = required - set(df.columns)
    if missing_req:
        raise ValueError(f"Missing required columns for causal feature engineering: {sorted(missing_req)}")

    # 1. Clean negative USB durations using train-only medians (adds usb_dur_invalid_flag)
    work_df, usb_stats = clean_usb_durations(df, params)

    # 2. Sort deterministically by (user, starttime) for causal engine
    sort_idx = np.lexsort((
        work_df["starttime"].to_numpy(dtype=np.int64),
        work_df["user"].to_numpy(dtype=np.int64),
    ))
    work_sorted = work_df.iloc[sort_idx].reset_index(drop=True)

    users_s = work_sorted["user"].to_numpy(dtype=np.int64)
    starts_s = work_sorted["starttime"].to_numpy(dtype=np.int64)
    day_idx_s = compute_calendar_day_index(starts_s)

    # 3. Collect channels for baseline & rolling computation
    primary_base_ch = [c for c in PRIMARY_BASELINE_CHANNELS if c in work_sorted.columns]
    primary_roll_ch = [c for c in PRIMARY_ROLLING_CHANNELS if c in work_sorted.columns]
    ext_base_ch = [c for c in EXTENDED_ONLY_BASELINE_CHANNELS if include_extended and c in work_sorted.columns]
    ext_roll_ch = [c for c in EXTENDED_ONLY_ROLLING_CHANNELS if include_extended and c in work_sorted.columns]

    all_needed_ch = list(dict.fromkeys(primary_base_ch + primary_roll_ch + ext_base_ch + ext_roll_ch))
    channel_arrays = {c: work_sorted[c].to_numpy(dtype=np.float64) for c in all_needed_ch}

    # 4. Run causal baseline & rolling computation
    causal_feats = _build_causal_user_features_sorted(
        users=users_s,
        day_idx=day_idx_s,
        channel_arrays=channel_arrays,
        params=params,
        baseline_channels=primary_base_ch + ext_base_ch,
        rolling_channels=primary_roll_ch + ext_roll_ch,
    )

    # 5. Build ratio & interaction features (same-day interpretable behavioral ratios)
    ratio_feats = build_ratio_and_interaction_features(work_sorted)

    # 6. Assemble output columns with explicit separation of metadata / targets / features
    out_cols: dict[str, np.ndarray] = {}

    meta_present = [c for c in METADATA_COLS if c in work_sorted.columns]
    for c in meta_present:
        out_cols[c] = work_sorted[c].to_numpy()

    target_cols: list[str] = []
    if "insider" in work_sorted.columns:
        ins = work_sorted["insider"].to_numpy(dtype=np.int64)
        # Primary evaluation: insider > 0 => 1, insider == 0 => 0, insider == -1 => -1 (uncertain)
        t_primary = np.where(ins > 0, 1, np.where(ins == 0, 0, -1)).astype(np.int8)
        # Sensitivity evaluation: insider != 0 => 1, insider == 0 => 0
        t_incl_neg1 = (ins != 0).astype(np.int8)
        out_cols["target_binary_primary"] = t_primary
        out_cols["target_binary_incl_neg1"] = t_incl_neg1
        target_cols = ["target_binary_primary", "target_binary_incl_neg1"]

    # Primary base behavioral columns (kept after train-only constant & dup removal)
    primary_features: list[str] = []
    for c in params.kept_primary_base_cols:
        if c in work_sorted.columns:
            out_cols[c] = work_sorted[c].to_numpy(dtype=np.float32)
            primary_features.append(c)

    # Explicit USB invalid sentinel flag
    out_cols["usb_dur_invalid_flag"] = work_sorted["usb_dur_invalid_flag"].to_numpy(dtype=np.float32)
    primary_features.append("usb_dur_invalid_flag")

    # Ratio & interaction features
    for k, arr in ratio_feats.items():
        out_cols[k] = arr.astype(np.float32)
        primary_features.append(k)

    # Causal features: separate strictly between Config A (no leakf/hackf) and Config B-only
    extended_only_features: list[str] = []
    if include_extended:
        for c in params.kept_extended_only_base_cols:
            if c in work_sorted.columns:
                out_cols[c] = work_sorted[c].to_numpy(dtype=np.float32)
                extended_only_features.append(c)

    for k, arr in causal_feats.items():
        arr32 = arr.astype(np.float32)
        out_cols[k] = arr32
        if is_leak_or_hack_col(k):
            if include_extended:
                extended_only_features.append(k)
        else:
            primary_features.append(k)

    result_df = pd.DataFrame(out_cols)

    # Final canonical chronological sort order: ['starttime', 'user']
    result_df = result_df.sort_values(["starttime", "user"], kind="mergesort").reset_index(drop=True)

    # Safety assertion: Config A must never contain leakf/hackf, metadata, static, or opaque cols
    forbidden = set(METADATA_COLS) | set(EXCLUDED_STATIC_CONTEXT_COLS) | set(target_cols)
    for col in primary_features:
        if col in forbidden or is_leak_or_hack_col(col) or is_opaque_encoded_col(col):
            raise AssertionError(f"Forbidden column leaked into primary feature allowlist: {col}")

    feature_lists = {
        "metadata": meta_present,
        "targets": target_cols,
        "primary_features": primary_features,
        "extended_only_features": extended_only_features,
        "extended_features": primary_features + extended_only_features,
    }
    return result_df, feature_lists, usb_stats


def get_feature_descriptions(feature_lists: dict[str, list[str]]) -> dict[str, dict[str, Any]]:
    """Generate honest, non-fabricated descriptions and category tags for every feature."""
    desc: dict[str, dict[str, Any]] = {}
    all_feats = feature_lists["extended_features"]
    ext_only = set(feature_lists["extended_only_features"])

    for col in all_feats:
        config_scope = "extended_ablation_only" if col in ext_only else "primary_and_extended"
        if col == "usb_dur_invalid_flag":
            info = ("usb", "1 if any raw USB mean duration column contained negative sentinel (<0), else 0.")
        elif col.startswith("afterhour_ratio_"):
            ch = col.replace("afterhour_ratio_", "")
            info = ("after_hours_ratio", f"n_afterhour{ch} / n_{ch} when n_{ch} > 0, else 0.0.")
        elif col.startswith("has_activity_"):
            ch = col.replace("has_activity_", "")
            info = ("activity_presence", f"1.0 if n_{ch} > 0, else 0.0 (distinguishes zero-denominator from workhour-only).")
        elif col == "email_ext_recipient_share":
            info = ("email_ratio", "clip(email_mean_n_exdes / email_mean_n_des, 0, 1) when email_mean_n_des > 0, else 0.0.")
        elif col == "weekend_afterhour_allact":
            info = ("interaction", "isweekend * n_afterhourallact.")
        elif col == "usb_file_coactivity":
            info = ("interaction", "1.0 if n_usb > 0 and n_file > 0 on the same day, else 0.0.")
        elif col.startswith("user_"):
            info = ("history_availability", "Strictly past-only per-user observation history / fallback indicator.")
        elif col.endswith("_hist_mean"):
            ch = col[: -len("_hist_mean")]
            info = ("baseline_mean", f"Strictly past-only per-user expanding mean of {ch} (train-only pop fallback if < {MIN_USER_HISTORY} prior obs).")
        elif col.endswith("_hist_std"):
            ch = col[: -len("_hist_std")]
            info = ("baseline_std", f"Strictly past-only per-user expanding sample std of {ch} (train-only pop fallback if < {MIN_USER_HISTORY} prior obs).")
        elif col.endswith("_zscore_hist"):
            ch = col[: -len("_zscore_hist")]
            info = ("baseline_zscore", f"clip(({ch} - hist_mean) / safe_std, -{ZSCORE_CLIP}, {ZSCORE_CLIP}); safe_std falls back to train pop std if hist_std == 0.")
        elif "_roll_" in col and col.endswith("_sum"):
            ch, rest = col.split("_roll_")
            w = rest.replace("d_sum", "")
            info = ("rolling_calendar_sum", f"Sum of {ch} over strictly earlier observed days in calendar window [d - {w}, d - 1].")
        elif "_roll_" in col and col.endswith("_mean"):
            ch, rest = col.split("_roll_")
            w = rest.replace("d_mean", "")
            info = ("rolling_calendar_mean", f"Mean of {ch} across strictly earlier OBSERVED days in calendar window [d - {w}, d - 1] (0.0 if none observed).")
        elif col.endswith("_roll_7v30_mean_diff"):
            ch = col[: -len("_roll_7v30_mean_diff")]
            info = ("slow_leak_trend", f"{ch}_roll_7d_mean - {ch}_roll_30d_mean (strictly past-only gradual shift indicator).")
        elif col == "file_mean_file_len":
            info = ("file_base", "Mean file length metric from source CSV (NOT confirmed as file size in bytes).")
        elif col == "email_mean_email_size":
            info = ("email_base", "Mean daily email size from source CSV (averaged per email, not total bytes transferred).")
        elif col.startswith("usb_mean_") or col.endswith("_mean_usb_dur"):
            info = ("usb_base", "Mean USB session duration with negative -1.0 sentinels replaced by train-only positive median.")
        elif is_leak_or_hack_col(col):
            info = ("http_threat_category_ablation", "URL category count with extreme label exclusivity in EDA; excluded from Config A primary set.")
        elif col == "isweekend":
            info = ("temporal_flag", "Binary weekend indicator (isweekday dropped as exact complement 1 - isweekend).")
        elif "file" in col:
            info = ("file_base", "Daily file activity count/statistic from source CSV (no sensitivity tier available).")
        elif "email" in col:
            info = ("email_base", "Daily email activity count/statistic from source CSV.")
        elif "http" in col:
            info = ("http_base", "Daily HTTP activity count/statistic from source CSV (no domain trust score available).")
        elif "usb" in col:
            info = ("usb_base", "Daily USB activity count from source CSV.")
        elif "logon" in col:
            info = ("logon_base", "Daily logon activity count from source CSV.")
        else:
            info = ("all_activity_base", "Daily aggregate activity count from source CSV.")

        desc[col] = {
            "category": info[0],
            "config_scope": config_scope,
            "description": info[1],
        }
    return desc

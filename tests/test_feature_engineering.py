"""
SILENTLEAK - Phase 2 Automated Tests: Leakage Prevention & Feature Integrity

Tests cover:
1. Future-mutation invariance (changing future rows CANNOT alter any earlier feature)
2. Current-row exclusion from its own baseline and rolling windows
3. Calendar-based rolling window gap handling (missing days vs genuine zero days)
4. Zero-denominator ratio safety & zero-std historical baseline safety
5. Cold-start population fallback uses train-only statistics & sets indicator
6. Negative USB duration sentinel cleaning & flag
7. Config A strictly excludes all leakf/hackf, metadata, static, and opaque columns
8. End-to-end validation of generated Parquet splits & feature_schema.json (if present)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_engineering import (
    EXCLUDED_STATIC_CONTEXT_COLS,
    EXTENDED_ONLY_BASE_CANDIDATES,
    METADATA_COLS,
    MIN_USER_HISTORY,
    PRIMARY_BASE_CANDIDATES,
    fit_train_params,
    is_leak_or_hack_col,
    is_opaque_encoded_col,
    transform_features,
)


def _make_synthetic_df() -> pd.DataFrame:
    """Create a small multi-user synthetic dataframe with realistic day spacing & gaps."""
    base_ts = int(pd.Timestamp("2010-06-01 04:00:00", tz="UTC").timestamp())
    day_sec = 86400

    rows = []
    # User 1: 12 observations with a 5-day gap between day 5 and day 10
    u1_days = [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15]
    for idx, d in enumerate(u1_days):
        n_usb = 0 if idx < 7 else (idx - 6) * 2  # Flat zero history then sudden spike!
        usb_dur = -1.0 if idx == 9 else (0.0 if n_usb == 0 else 120.0 * idx)
        rows.append(_row(user=1, ts=base_ts + d * day_sec, n_allact=50 + idx * 5, n_afterhourallact=5 + idx,
                         n_usb=n_usb, usb_dur=usb_dur, n_file=idx, n_afterhourfile=1 if idx % 2 else 0,
                         n_http=40 + idx, http_n_leakf=1 if idx == 11 else 0, insider=1 if idx == 11 else 0))

    # User 2: 8 consecutive observations including zero-activity channel days
    for d in range(8):
        rows.append(_row(user=2, ts=base_ts + d * day_sec, n_allact=20, n_afterhourallact=0,
                         n_usb=0, usb_dur=0.0, n_file=0, n_afterhourfile=0,
                         n_http=0, http_n_leakf=0, insider=0))

    return pd.DataFrame(rows)


def _row(
    user: int,
    ts: int,
    n_allact: int,
    n_afterhourallact: int,
    n_usb: int,
    usb_dur: float,
    n_file: int,
    n_afterhourfile: int,
    n_http: int,
    http_n_leakf: int,
    insider: int,
) -> dict:
    r: dict = {
        "user": user,
        "starttime": ts,
        "endtime": ts + 86400,
        "day": 100,
        "week": 14,
        "isweekday": 1,
        "isweekend": 0,
        "insider": insider,
    }
    for c in EXCLUDED_STATIC_CONTEXT_COLS:
        r[c] = 1
    for c in list(PRIMARY_BASE_CANDIDATES) + list(EXTENDED_ONLY_BASE_CANDIDATES):
        r.setdefault(c, 0.0)
    r["n_allact"] = float(n_allact)
    r["n_workhourallact"] = float(n_allact - n_afterhourallact)
    r["n_afterhourallact"] = float(n_afterhourallact)
    r["n_logon"] = 2.0
    r["n_workhourlogon"] = 2.0
    r["n_usb"] = float(n_usb)
    r["n_workhourusb"] = float(n_usb)
    r["usb_mean_usb_dur"] = float(usb_dur)
    r["workhourusb_mean_usb_dur"] = float(usb_dur)
    r["n_file"] = float(n_file)
    r["n_workhourfile"] = float(max(n_file - n_afterhourfile, 0))
    r["n_afterhourfile"] = float(n_afterhourfile)
    r["file_n_docf"] = float(n_file)
    r["n_email"] = 5.0
    r["n_workhouremail"] = 5.0
    r["email_mean_n_des"] = 2.0
    r["email_mean_n_exdes"] = 1.0
    r["n_http"] = float(n_http)
    r["n_workhourhttp"] = float(n_http)
    r["http_n_leakf"] = float(http_n_leakf)
    r["http_n_hackf"] = 0.0
    # Add an opaque column to verify it never enters model allowlist
    r["allact_n-pc0"] = float(n_allact)
    r["email_n-Xemail1"] = 1.0
    return r


def test_future_mutation_cannot_change_earlier_features() -> None:
    df = _make_synthetic_df()
    # Fit params on early rows only
    cutoff_ts = int(df.loc[df["user"] == 1, "starttime"].sort_values().iloc[7])
    params = fit_train_params(df[df["starttime"] < cutoff_ts])

    out_orig, flists, _ = transform_features(df, params, include_extended=True)
    feat_cols = flists["extended_features"]

    # Wildly mutate ALL rows with starttime >= cutoff_ts (and flip insider labels!)
    df_mut = df.copy()
    fut_mask = df_mut["starttime"] >= cutoff_ts
    df_mut.loc[fut_mask, "n_allact"] = 99999.0
    df_mut.loc[fut_mask, "n_afterhourallact"] = 88888.0
    df_mut.loc[fut_mask, "n_usb"] = 777.0
    df_mut.loc[fut_mask, "usb_mean_usb_dur"] = 55555.0
    df_mut.loc[fut_mask, "n_file"] = 4444.0
    df_mut.loc[fut_mask, "http_n_cloudf"] = 3333.0
    df_mut.loc[fut_mask, "http_n_leakf"] = 999.0
    df_mut.loc[fut_mask, "insider"] = 3

    out_mut, _, _ = transform_features(df_mut, params, include_extended=True)

    # Every earlier row (starttime < cutoff_ts) must be BIT-FOR-BIT identical!
    early_orig = out_orig[out_orig["starttime"] < cutoff_ts][feat_cols].to_numpy()
    early_mut = out_mut[out_mut["starttime"] < cutoff_ts][feat_cols].to_numpy()
    np.testing.assert_array_equal(early_orig, early_mut)


def test_current_row_excluded_from_own_baseline_and_rolling() -> None:
    df = _make_synthetic_df()
    params = fit_train_params(df)
    out, _, _ = transform_features(df, params, include_extended=True)

    # Spike only the LAST row of user 1
    u1_last_ts = int(df.loc[df["user"] == 1, "starttime"].max())
    df_spike = df.copy()
    df_spike.loc[(df_spike["user"] == 1) & (df_spike["starttime"] == u1_last_ts), "n_allact"] = 50000.0
    out_spike, _, _ = transform_features(df_spike, params, include_extended=True)

    r_orig = out[(out["user"] == 1) & (out["starttime"] == u1_last_ts)].iloc[0]
    r_spike = out_spike[(out_spike["user"] == 1) & (out_spike["starttime"] == u1_last_ts)].iloc[0]

    # Current row's baseline mean, std, and rolling sums/means MUST NOT change when current value spikes
    assert r_orig["n_allact_hist_mean"] == r_spike["n_allact_hist_mean"]
    assert r_orig["n_allact_hist_std"] == r_spike["n_allact_hist_std"]
    for w in (7, 14, 30):
        assert r_orig[f"n_allact_roll_{w}d_sum"] == r_spike[f"n_allact_roll_{w}d_sum"]
        assert r_orig[f"n_allact_roll_{w}d_mean"] == r_spike[f"n_allact_roll_{w}d_mean"]

    # Meanwhile its z-score MUST jump up significantly!
    assert r_spike["n_allact_zscore_hist"] > r_orig["n_allact_zscore_hist"]


def test_calendar_window_gap_vs_zero_activity() -> None:
    df = _make_synthetic_df()
    params = fit_train_params(df)
    out, _, _ = transform_features(df, params, include_extended=True)

    # User 1 has days [0,1,2,3,4,5, 10,11,...]
    # On day 10 (index 6), strictly earlier 7d calendar window is [3, 9]:
    # ONLY days 3, 4, 5 are observed (3 obs, NOT 6!).
    u1_rows = out[out["user"] == 1].sort_values("starttime").reset_index(drop=True)
    day10 = u1_rows.iloc[6]
    assert day10["user_prior_obs_count"] == 6.0
    assert day10["user_hist_obs_count_7d"] == 3.0
    assert day10["user_days_since_prev_obs"] == 5.0
    # Expected 7d sum for n_allact on day 10 = values at idx 3,4,5 => (50+15)+(50+20)+(50+25) = 210
    assert np.isclose(day10["n_allact_roll_7d_sum"], 210.0)
    assert np.isclose(day10["n_allact_roll_7d_mean"], 70.0)

    # User 2 has 8 consecutive days with n_http == 0 -> genuine zero activity, NOT missing days!
    u2_day7 = out[out["user"] == 2].sort_values("starttime").iloc[7]
    assert u2_day7["user_hist_obs_count_7d"] == 7.0
    assert u2_day7["afterhour_ratio_http"] == 0.0
    assert u2_day7["has_activity_http"] == 0.0


def test_cold_start_and_zero_std_safety() -> None:
    df = _make_synthetic_df()
    params = fit_train_params(df)
    out, flists, _ = transform_features(df, params, include_extended=True)

    u1_rows = out[out["user"] == 1].sort_values("starttime").reset_index(drop=True)
    # First MIN_USER_HISTORY rows must use pop fallback
    for i in range(MIN_USER_HISTORY):
        assert u1_rows.iloc[i]["user_used_pop_fallback"] == 1.0
        assert np.isclose(u1_rows.iloc[i]["n_allact_hist_mean"], params.pop_means["n_allact"], rtol=1e-5)
    assert u1_rows.iloc[MIN_USER_HISTORY]["user_used_pop_fallback"] == 0.0

    # On idx 7, User 1 has 7 prior days of n_usb == 0 (zero std) then jumps to n_usb == 2!
    # Z-score must be finite and strictly positive (using train pop std fallback, not NaN/inf/0).
    row7 = u1_rows.iloc[7]
    assert row7["n_usb_hist_std"] == 0.0
    assert np.isfinite(row7["n_usb_zscore_hist"])
    assert row7["n_usb_zscore_hist"] > 0.0

    # Entire matrix must be finite
    arr = out[flists["extended_features"]].to_numpy(dtype=np.float64)
    assert np.isfinite(arr).all()


def test_negative_usb_duration_cleaned_and_flagged() -> None:
    df = _make_synthetic_df()
    params = fit_train_params(df)
    out, _, usb_stats = transform_features(df, params, include_extended=True)

    assert usb_stats["rows_with_any_negative_usb_dur"] == 1
    assert (out["usb_mean_usb_dur"] >= 0.0).all()
    assert out["usb_dur_invalid_flag"].sum() == 1.0
    flagged = out[out["usb_dur_invalid_flag"] == 1.0].iloc[0]
    assert np.isclose(flagged["usb_mean_usb_dur"], params.usb_valid_positive_medians["usb_mean_usb_dur"], rtol=1e-5)


def test_config_a_excludes_leakf_hackf_metadata_static_opaque() -> None:
    df = _make_synthetic_df()
    params = fit_train_params(df)
    _, flists, _ = transform_features(df, params, include_extended=True)

    prim = flists["primary_features"]
    ext = flists["extended_features"]
    forbidden = set(METADATA_COLS) | set(EXCLUDED_STATIC_CONTEXT_COLS) | set(flists["targets"])

    for col in prim:
        assert col not in forbidden, f"Forbidden column in Config A: {col}"
        assert not is_leak_or_hack_col(col), f"leakf/hackf in Config A: {col}"
        assert not is_opaque_encoded_col(col), f"Opaque column in Config A: {col}"

    # Verify Config B actually adds leakf/hackf features when present & non-constant
    assert len(ext) > len(prim)
    assert any(is_leak_or_hack_col(c) for c in flists["extended_only_features"])


def test_label_does_not_affect_baselines() -> None:
    df = _make_synthetic_df()
    params = fit_train_params(df)
    out1, flists, _ = transform_features(df, params, include_extended=True)

    df_flip = df.copy()
    df_flip["insider"] = 3 - df_flip["insider"]  # flip all labels
    out2, _, _ = transform_features(df_flip, params, include_extended=True)

    cols = flists["extended_features"]
    np.testing.assert_array_equal(out1[cols].to_numpy(), out2[cols].to_numpy())


def test_processed_parquet_artifacts_if_generated() -> None:
    train_p = PROJECT_ROOT / "data" / "processed" / "train.parquet"
    val_p = PROJECT_ROOT / "data" / "processed" / "validation.parquet"
    test_p = PROJECT_ROOT / "data" / "processed" / "test.parquet"
    schema_p = PROJECT_ROOT / "reports" / "feature_schema.json"
    if not (train_p.exists() and val_p.exists() and test_p.exists() and schema_p.exists()):
        pytest.skip("Processed Parquet artifacts not generated yet.")

    schema = json.loads(schema_p.read_text(encoding="utf-8"))
    prim_cols = schema["feature_configurations"]["A_primary_behavioral"]["features"]
    ext_cols = schema["feature_configurations"]["B_extended_ablation"]["features"]

    # Check schema hygiene
    assert all(not is_leak_or_hack_col(c) for c in prim_cols)
    assert len(ext_cols) > len(prim_cols)

    tr = pd.read_parquet(train_p)
    va = pd.read_parquet(val_p)
    te = pd.read_parquet(test_p)

    # Row total & strict chronological boundaries
    assert len(tr) + len(va) + len(te) == 330_452
    assert tr["starttime"].max() < va["starttime"].min()
    assert va["starttime"].max() < te["starttime"].min()

    # Zero overlapping (user, starttime) keys
    def keys(d: pd.DataFrame) -> set[tuple[int, int]]:
        return set(zip(d["user"].to_numpy(), d["starttime"].to_numpy()))

    assert len(keys(tr) & keys(va)) == 0
    assert len(keys(tr) & keys(te)) == 0
    assert len(keys(va) & keys(te)) == 0

    # Zero NaN/inf across all splits & Config B
    for name, df_s in (("train", tr), ("val", va), ("test", te)):
        arr = df_s[ext_cols].to_numpy(dtype=np.float64, copy=False)
        assert np.isfinite(arr).all(), f"Non-finite values in {name}"

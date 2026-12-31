"""
SILENTLEAK - Phase 2: Data Preprocessing Pipeline

Validates data/cert/dayr4.2.csv, splits chronologically (approx 60/20/20),
fits preprocessing strictly on the training split, engineers leakage-safe
causal behavioral features, verifies data integrity, and writes:
- data/processed/train.parquet
- data/processed/validation.parquet
- data/processed/test.parquet
- reports/feature_schema.json
- reports/preprocessing_summary.json
- reports/preprocessing_report.md

Does NOT train any ML model, modify raw data, or merge CICIDS2017.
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

# Ensure project root is importable when executed as `python ml/preprocess.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_engineering import (
    EXCLUDED_STATIC_CONTEXT_COLS,
    EXTENDED_ONLY_BASE_CANDIDATES,
    METADATA_COLS,
    MIN_USER_HISTORY,
    OPAQUE_SUBSTRINGS,
    PRIMARY_BASE_CANDIDATES,
    ROLLING_WINDOWS_DAYS,
    USB_DURATION_COLS,
    ZSCORE_CLIP,
    fit_train_params,
    get_feature_descriptions,
    is_leak_or_hack_col,
    is_opaque_encoded_col,
    transform_features,
)

# Paths
DATA_PATH = PROJECT_ROOT / "data" / "cert" / "dayr4.2.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRAIN_PARQUET = PROCESSED_DIR / "train.parquet"
VAL_PARQUET = PROCESSED_DIR / "validation.parquet"
TEST_PARQUET = PROCESSED_DIR / "test.parquet"

FEATURE_SCHEMA_JSON = REPORTS_DIR / "feature_schema.json"
PREPROC_SUMMARY_JSON = REPORTS_DIR / "preprocessing_summary.json"
PREPROC_REPORT_MD = REPORTS_DIR / "preprocessing_report.md"

# Expected raw schema verified in Phase 1 EDA
EXPECTED_ROWS = 330_452
EXPECTED_COLS = 508

# Exact chronological split boundaries from Phase 1 EDA (approx 60/20/20)
TRAIN_END_UTC_STR = "2010-10-29 03:00:00"
VAL_END_UTC_STR = "2011-02-06 04:00:00"
TRAIN_END_EPOCH = int(pd.Timestamp(TRAIN_END_UTC_STR, tz="UTC").timestamp())
VAL_END_EPOCH = int(pd.Timestamp(VAL_END_UTC_STR, tz="UTC").timestamp())


def _summarize_split_labels(df: pd.DataFrame) -> dict[str, Any]:
    ins = df["insider"].to_numpy(dtype=np.int64)
    vals, cnts = np.unique(ins, return_counts=True)
    by_label = {str(int(v)): int(c) for v, c in zip(vals, cnts)}
    t_prim = df["target_binary_primary"].to_numpy(dtype=np.int8)
    t_incl = df["target_binary_incl_neg1"].to_numpy(dtype=np.int8)
    starts = df["starttime"].to_numpy(dtype=np.int64)
    users = df["user"].to_numpy(dtype=np.int64)
    return {
        "rows": int(len(df)),
        "unique_users": int(len(np.unique(users))),
        "first_starttime_utc": datetime.fromtimestamp(int(starts.min()), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "last_starttime_utc": datetime.fromtimestamp(int(starts.max()), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "counts_by_raw_insider": by_label,
        "primary_eval": {
            "positive_insider_gt_0": int(np.sum(t_prim == 1)),
            "negative_insider_eq_0": int(np.sum(t_prim == 0)),
            "uncertain_insider_eq_neg1": int(np.sum(t_prim == -1)),
        },
        "sensitivity_eval_incl_neg1": {
            "positive_insider_ne_0": int(np.sum(t_incl == 1)),
            "negative_insider_eq_0": int(np.sum(t_incl == 0)),
        },
        "cold_start_rows_used_pop_fallback": int(np.sum(df["user_used_pop_fallback"].to_numpy() > 0.5)),
        "rows_with_prior_obs_eq_0": int(np.sum(df["user_prior_obs_count"].to_numpy() == 0)),
        "rows_insufficient_hist_7d": int(np.sum(df["user_has_sufficient_hist_7d"].to_numpy() < 0.5)),
        "rows_insufficient_hist_30d": int(np.sum(df["user_has_sufficient_hist_30d"].to_numpy() < 0.5)),
    }


def _check_matrix_finite(df: pd.DataFrame, cols: list[str]) -> dict[str, int]:
    arr = df[cols].to_numpy(dtype=np.float64, copy=False)
    return {
        "nan_count": int(np.isnan(arr).sum()),
        "inf_count": int(np.isinf(arr).sum()),
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def run_preprocessing() -> dict[str, Any]:
    t0 = time.perf_counter()
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Source dataset missing: {DATA_PATH}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load only the columns we actually need (metadata + candidate base features)
    # First validate FULL raw header & exact row count/integrity in a lightweight pass
    print(f"Validating raw header & reading {DATA_PATH}...")
    header_cols = list(pd.read_csv(DATA_PATH, nrows=0).columns)
    n_raw_cols = len(header_cols)
    if n_raw_cols != EXPECTED_COLS:
        raise ValueError(f"Expected {EXPECTED_COLS} columns, found {n_raw_cols}")

    # Track why every raw column not in candidate base set is excluded
    needed_cols = list(dict.fromkeys(
        list(METADATA_COLS)
        + list(PRIMARY_BASE_CANDIDATES)
        + list(EXTENDED_ONLY_BASE_CANDIDATES)
    ))
    missing_needed = [c for c in needed_cols if c not in header_cols]
    if missing_needed:
        raise ValueError(f"Expected columns missing from CSV: {missing_needed}")

    # Memory-efficient validation pass for full-file row count, missing, inf, and duplicate (user, starttime)
    # Read full columns only for integrity verification (one chunk at a time, zero full-file copy)
    raw_rows = 0
    raw_missing = 0
    raw_inf = 0
    raw_neg_usb: dict[str, int] = {c: 0 for c in USB_DURATION_COLS}
    raw_neg_usb_rows_total = 0
    raw_neg_usb_by_insider: dict[int, int] = {}

    # Retain only needed columns in compact chunks (~50 cols instead of 508 -> 10x less RAM!)
    keep_chunks: list[pd.DataFrame] = []
    reader = pd.read_csv(DATA_PATH, chunksize=50_000, low_memory=False)
    for chunk in reader:
        raw_rows += len(chunk)
        arr_all = chunk.to_numpy(dtype=np.float64, copy=False)
        raw_missing += int(np.isnan(arr_all).sum())
        raw_inf += int(np.isinf(arr_all).sum())

        any_neg_c = np.zeros(len(chunk), dtype=bool)
        for uc in USB_DURATION_COLS:
            nm = chunk[uc].to_numpy(dtype=np.float64) < 0.0
            raw_neg_usb[uc] += int(nm.sum())
            any_neg_c |= nm
        if np.any(any_neg_c):
            raw_neg_usb_rows_total += int(any_neg_c.sum())
            vals_i, cnts_i = np.unique(chunk.loc[any_neg_c, "insider"].to_numpy(dtype=np.int64), return_counts=True)
            for v, cv in zip(vals_i, cnts_i):
                raw_neg_usb_by_insider[int(v)] = raw_neg_usb_by_insider.get(int(v), 0) + int(cv)

        keep_chunks.append(chunk[needed_cols].copy())

    if raw_rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, found {raw_rows}")
    if raw_missing != 0 or raw_inf != 0:
        raise ValueError(f"Unexpected non-finite values in raw CSV: missing={raw_missing}, inf={raw_inf}")

    df = pd.concat(keep_chunks, ignore_index=True)
    del keep_chunks

    # Check duplicate (user, starttime) keys
    dup_user_start = int(df.duplicated(subset=["user", "starttime"]).sum())
    if dup_user_start != 0:
        raise ValueError(f"Found {dup_user_start} duplicate (user, starttime) keys!")

    # Sort chronologically before splitting
    df = df.sort_values(["starttime", "user"], kind="mergesort").reset_index(drop=True)

    # Identify exclusion buckets across ALL 508 raw columns (for transparent reporting)
    static_excluded = [c for c in header_cols if c in EXCLUDED_STATIC_CONTEXT_COLS]
    opaque_excluded = [c for c in header_cols if is_opaque_encoded_col(c) and c not in static_excluded and c not in METADATA_COLS]
    needed_set = set(needed_cols)
    other_omitted_raw = [
        c for c in header_cols
        if c not in needed_set and c not in static_excluded and c not in opaque_excluded
    ]

    # Chronological split masks (strict boundaries verified from EDA)
    starts_all = df["starttime"].to_numpy(dtype=np.int64)
    train_mask_raw = starts_all < TRAIN_END_EPOCH
    val_mask_raw = (starts_all >= TRAIN_END_EPOCH) & (starts_all < VAL_END_EPOCH)
    test_mask_raw = starts_all >= VAL_END_EPOCH

    raw_train_df = df.loc[train_mask_raw].copy()
    print(
        f"Chronological raw split counts: train={int(train_mask_raw.sum()):,}, "
        f"val={int(val_mask_raw.sum()):,}, test={int(test_mask_raw.sum()):,}"
    )

    # Fit ALL learned preprocessing & fallback statistics STRICTLY on training split
    print("Fitting preprocessing and population fallback stats on TRAIN split only...")
    params = fit_train_params(raw_train_df)
    del raw_train_df

    # Compute strictly causal features over the sorted full timeline using train-fitted params ONLY
    # (allows val/test baselines to update causally from prior observations without refitting params!)
    print("Engineering strictly past-only behavioral features, baselines & 7d/14d/30d rollings...")
    full_processed, feature_lists, usb_stats = transform_features(
        df=df,
        params=params,
        include_extended=True,
    )
    del df

    # Split processed dataset at the EXACT same UTC timestamps
    p_starts = full_processed["starttime"].to_numpy(dtype=np.int64)
    train_df = full_processed.loc[p_starts < TRAIN_END_EPOCH].reset_index(drop=True)
    val_df = full_processed.loc[(p_starts >= TRAIN_END_EPOCH) & (p_starts < VAL_END_EPOCH)].reset_index(drop=True)
    test_df = full_processed.loc[p_starts >= VAL_END_EPOCH].reset_index(drop=True)
    del full_processed

    # Verify strict chronological boundary separation & zero overlapping (user, starttime) keys
    assert int(train_df["starttime"].max()) < TRAIN_END_EPOCH
    assert int(val_df["starttime"].min()) >= TRAIN_END_EPOCH
    assert int(val_df["starttime"].max()) < VAL_END_EPOCH
    assert int(test_df["starttime"].min()) >= VAL_END_EPOCH
    assert len(train_df) + len(val_df) + len(test_df) == EXPECTED_ROWS

    def _key_set(d: pd.DataFrame) -> set[tuple[int, int]]:
        return set(zip(d["user"].to_numpy(dtype=np.int64).tolist(), d["starttime"].to_numpy(dtype=np.int64).tolist()))

    k_tr, k_va, k_te = _key_set(train_df), _key_set(val_df), _key_set(test_df)
    overlap_tr_va = len(k_tr & k_va)
    overlap_tr_te = len(k_tr & k_te)
    overlap_va_te = len(k_va & k_te)
    assert overlap_tr_va == 0 and overlap_tr_te == 0 and overlap_va_te == 0

    # Verify all model features are numeric & finite (0 NaN, 0 inf)
    ext_cols = feature_lists["extended_features"]
    prim_cols = feature_lists["primary_features"]
    non_num_feats = [c for c in ext_cols if not pd.api.types.is_numeric_dtype(train_df[c].dtype)]
    if non_num_feats:
        raise AssertionError(f"Non-numeric model features found: {non_num_feats}")

    finite_checks = {
        "train_primary": _check_matrix_finite(train_df, prim_cols),
        "val_primary": _check_matrix_finite(val_df, prim_cols),
        "test_primary": _check_matrix_finite(test_df, prim_cols),
        "train_extended": _check_matrix_finite(train_df, ext_cols),
        "val_extended": _check_matrix_finite(val_df, ext_cols),
        "test_extended": _check_matrix_finite(test_df, ext_cols),
    }
    for k, v in finite_checks.items():
        if v["nan_count"] != 0 or v["inf_count"] != 0:
            raise AssertionError(f"Non-finite values in {k}: {v}")

    # Verify Config A contains zero leakf/hackf/metadata/static/opaque columns
    leaked_in_a = [c for c in prim_cols if is_leak_or_hack_col(c)]
    if leaked_in_a:
        raise AssertionError(f"leakf/hackf leaked into Config A: {leaked_in_a}")

    # Write Parquet artifacts
    print("Writing Parquet files to data/processed/...")
    train_df.to_parquet(TRAIN_PARQUET, index=False, compression="snappy")
    val_df.to_parquet(VAL_PARQUET, index=False, compression="snappy")
    test_df.to_parquet(TEST_PARQUET, index=False, compression="snappy")

    parquet_sizes = {
        "train.parquet": int(TRAIN_PARQUET.stat().st_size),
        "validation.parquet": int(VAL_PARQUET.stat().st_size),
        "test.parquet": int(TEST_PARQUET.stat().st_size),
    }

    # Build feature_schema.json
    feat_descriptions = get_feature_descriptions(feature_lists)
    feature_schema = {
        "schema_version": "1.0",
        "source_dataset": "data/cert/dayr4.2.csv",
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "metadata_columns": feature_lists["metadata"],
        "target_columns": {
            "raw_label": "insider",
            "primary_binary_target": "target_binary_primary",
            "primary_binary_definition": "1 if insider > 0, 0 if insider == 0, -1 (uncertain/exclude in primary eval) if insider == -1",
            "sensitivity_binary_target": "target_binary_incl_neg1",
            "sensitivity_binary_definition": "1 if insider != 0, 0 if insider == 0",
        },
        "excluded_static_context_columns": static_excluded,
        "excluded_opaque_encoding_substrings": list(OPAQUE_SUBSTRINGS),
        "feature_configurations": {
            "A_primary_behavioral": {
                "description": "Primary behavioral feature set EXCLUDING all leakf/hackf category features and derived features, static user attributes, metadata IDs, timestamps, and undocumented encodings.",
                "count": len(prim_cols),
                "features": prim_cols,
            },
            "B_extended_ablation": {
                "description": "Extended ablation feature set = Config A + leakf/hackf indicators and their strictly past-only baselines and calendar rollings.",
                "count": len(ext_cols),
                "extended_only_count": len(feature_lists["extended_only_features"]),
                "extended_only_features": feature_lists["extended_only_features"],
                "features": ext_cols,
            },
        },
        "train_fitted_preprocessing": {
            "usb_valid_positive_medians": params.usb_valid_positive_medians,
            "population_fallback_means": params.pop_means,
            "population_fallback_stds": params.pop_stds,
            "constant_cols_dropped_train": params.constant_cols_dropped_train,
            "duplicate_cols_dropped_train": params.duplicate_cols_dropped_train,
            "min_user_history": MIN_USER_HISTORY,
            "rolling_windows_days": list(ROLLING_WINDOWS_DAYS),
            "zscore_clip": ZSCORE_CLIP,
        },
        "feature_descriptions": feat_descriptions,
    }

    with FEATURE_SCHEMA_JSON.open("w", encoding="utf-8") as f:
        json.dump(feature_schema, f, indent=2)

    elapsed = time.perf_counter() - t0

    # Summary JSON
    split_summaries = {
        "train": _summarize_split_labels(train_df),
        "validation": _summarize_split_labels(val_df),
        "test": _summarize_split_labels(test_df),
    }

    # Count newly engineered features
    base_kept_primary = len(params.kept_primary_base_cols)
    new_engineered_primary = len(prim_cols) - base_kept_primary

    summary: dict[str, Any] = {
        "metadata": {
            "source_dataset": "data/cert/dayr4.2.csv",
            "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
            "runtime_seconds": round(elapsed, 2),
        },
        "raw_validation": {
            "rows": raw_rows,
            "columns": n_raw_cols,
            "missing_cells": raw_missing,
            "infinite_cells": raw_inf,
            "duplicate_user_starttime_keys": dup_user_start,
            "negative_usb_duration_cells": raw_neg_usb,
            "rows_with_any_negative_usb_dur": raw_neg_usb_rows_total,
            "negative_usb_dur_by_insider_label": {str(k): int(v) for k, v in sorted(raw_neg_usb_by_insider.items())},
        },
        "usb_cleaning_applied": {
            **usb_stats,
            "replacement_policy": "Replace negative sentinel (-1.0) with train-only median of strictly positive values; add usb_dur_invalid_flag=1.0.",
            "train_only_positive_medians": params.usb_valid_positive_medians,
        },
        "feature_selection_and_exclusions": {
            "raw_columns_total": n_raw_cols,
            "metadata_retained_separately": feature_lists["metadata"],
            "excluded_static_context_count": len(static_excluded),
            "excluded_static_context_cols": static_excluded,
            "excluded_opaque_encoding_count": len(opaque_excluded),
            "other_omitted_raw_redundant_or_subcategory_count": len(other_omitted_raw),
            "constant_candidate_cols_dropped_train": params.constant_cols_dropped_train,
            "duplicate_candidate_cols_dropped_train": params.duplicate_cols_dropped_train,
            "kept_primary_base_count": base_kept_primary,
            "newly_engineered_primary_count": new_engineered_primary,
            "config_A_primary_feature_count": len(prim_cols),
            "config_B_extended_only_count": len(feature_lists["extended_only_features"]),
            "config_B_extended_feature_count": len(ext_cols),
            "total_processed_parquet_columns": int(len(train_df.columns)),
        },
        "chronological_split": {
            "train_end_exclusive_utc": TRAIN_END_UTC_STR,
            "val_end_exclusive_utc": VAL_END_UTC_STR,
            "train_end_epoch": TRAIN_END_EPOCH,
            "val_end_epoch": VAL_END_EPOCH,
            "overlap_user_starttime_train_val": overlap_tr_va,
            "overlap_user_starttime_train_test": overlap_tr_te,
            "overlap_user_starttime_val_test": overlap_va_te,
            "splits": split_summaries,
        },
        "post_processing_checks": {
            "finite_checks": finite_checks,
            "non_numeric_model_features": non_num_feats,
            "leakf_or_hackf_in_config_A": leaked_in_a,
        },
        "outputs": {
            "parquet_files_bytes": parquet_sizes,
            "reports": [
                "reports/feature_schema.json",
                "reports/preprocessing_summary.json",
                "reports/preprocessing_report.md",
            ],
        },
    }

    with PREPROC_SUMMARY_JSON.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report_md = _build_markdown_report(summary, feature_lists, params)
    with PREPROC_REPORT_MD.open("w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"Preprocessing completed cleanly in {elapsed:.2f}s.")
    print(f"  Config A (primary behavioral): {len(prim_cols)} features")
    print(f"  Config B (extended ablation):  {len(ext_cols)} features (+{len(feature_lists['extended_only_features'])} leakf/hackf)")
    print(f"  Parquet sizes: {parquet_sizes}")
    return summary


def _build_markdown_report(
    s: dict[str, Any],
    feature_lists: dict[str, list[str]],
    params: Any,
) -> str:
    rv = s["raw_validation"]
    fs = s["feature_selection_and_exclusions"]
    cs = s["chronological_split"]
    usb = s["usb_cleaning_applied"]
    out = s["outputs"]["parquet_files_bytes"]

    lines: list[str] = []
    lines.append("# SILENTLEAK — Phase 2 Preprocessing & Feature Engineering Report")
    lines.append("")
    lines.append(f"**Generated (UTC):** `{s['metadata']['generated_at_utc']}`  ")
    lines.append(f"**Source Dataset:** `{s['metadata']['source_dataset']}` (preserved unchanged; no CICIDS2017 merge)  ")
    lines.append(f"**Runtime:** `{s['metadata']['runtime_seconds']:.2f} s`")
    lines.append("")

    # 1. Dimensions & Raw Validation
    lines.append("## 1. Original vs Processed Dimensions & Raw Validation")
    lines.append("")
    lines.append(_md_table(
        ["Metric", "Value"],
        [
            ["Raw Dimensions", f"{rv['rows']:,} rows × {rv['columns']} columns"],
            ["Raw Missing / Infinite Cells", f"{rv['missing_cells']} / {rv['infinite_cells']}"],
            ["Raw Duplicate `(user, starttime)` Keys", rv["duplicate_user_starttime_keys"]],
            ["Processed Total Rows (Train + Val + Test)", f"{cs['splits']['train']['rows'] + cs['splits']['validation']['rows'] + cs['splits']['test']['rows']:,}"],
            ["Processed Total Parquet Columns (metadata + targets + Config B)", fs["total_processed_parquet_columns"]],
            ["Config A — Primary Behavioral Features (no `leakf`/`hackf`)", fs["config_A_primary_feature_count"]],
            ["Config B — Extended Ablation Features (incl. `leakf`/`hackf`)", fs["config_B_extended_feature_count"]],
            ["`train.parquet` Size", f"{out['train.parquet']:,} bytes ({out['train.parquet']/1024**2:.2f} MiB)"],
            ["`validation.parquet` Size", f"{out['validation.parquet']:,} bytes ({out['validation.parquet']/1024**2:.2f} MiB)"],
            ["`test.parquet` Size", f"{out['test.parquet']:,} bytes ({out['test.parquet']/1024**2:.2f} MiB)"],
        ],
    ))
    lines.append("")

    # 2. Negative USB Duration Investigation & Handling
    lines.append("## 2. Negative USB Duration Investigation & Handling")
    lines.append("")
    lines.append("EDA identified negative values exclusively in USB duration columns (plus label `-1` in `insider`). Empirical inspection confirmed every negative USB duration is the exact sentinel **`-1.0`** (consistent with unpaired USB Connect events averaged into the daily mean), occurring across **84 rows** — all with `insider == 0`.")
    lines.append("")
    lines.append(_md_table(
        ["Column", "Negative Cells (`-1.0`)", "Train-Only Positive Median Replacement"],
        [
            [f"`{c}`", rv["negative_usb_duration_cells"][c], f"{usb['train_only_positive_medians'][c]:.4f}"]
            for c in USB_DURATION_COLS
        ],
    ))
    lines.append("")
    lines.append(f"- **Total rows with any negative USB duration:** `{rv['rows_with_any_negative_usb_dur']}` (by `insider` label: `{rv['negative_usb_dur_by_insider_label']}`).")
    lines.append("- **Handling applied:** Replaced `< 0` sentinel values with **train-only median of strictly positive durations** (avoiding conflation with zero-activity `0.0`), and added binary indicator `usb_dur_invalid_flag` (`1.0` where any raw USB duration `< 0`, else `0.0`).")
    lines.append("")

    # 3. Removed Features & Reasons
    lines.append("## 3. Excluded & Removed Features (Train-Only Pruning)")
    lines.append("")
    lines.append(_md_table(
        ["Category", "Count", "Reason"],
        [
            ["Metadata retained separately", len(fs["metadata_retained_separately"]), f"Identifiers, timestamps & raw label ({', '.join(f'`{c}`' for c in fs['metadata_retained_separately'])}) — never in model allowlists."],
            ["Static user/context attributes", fs["excluded_static_context_count"], f"Quasi-identifiers / memorization risk ({', '.join(f'`{c}`' for c in fs['excluded_static_context_cols'])})."],
            ["Undocumented encodings", fs["excluded_opaque_encoding_count"], "All `*_n-pc0..3`, `*_n-disk0..1`, `*Xemail1`, `*exbccmail1` columns lack a verified lookup dictionary in this repo."],
            ["Other omitted redundant/sub-category cols", fs["other_omitted_raw_redundant_or_subcategory_count"], "`isweekday` (exact complement of `isweekend`) and redundant per-subtype `mean_*` columns already summarized at channel level."],
            ["Train-only constant candidate cols dropped", len(fs["constant_candidate_cols_dropped_train"]), ", ".join(f"`{c}`" for c in fs["constant_candidate_cols_dropped_train"]) or "None"],
            ["Train-only exact duplicate candidate cols dropped", len(fs["duplicate_candidate_cols_dropped_train"]), ", ".join(f"`{k}`==`{v}`" for k, v in fs["duplicate_candidate_cols_dropped_train"].items()) or "None"],
            ["Near-constant behavioral features", "Retained", "Rare signals (e.g., `file_n_exef`, `afterhourusb`, `http_n_cloudf`) preserved intentionally because anomalies are rare."],
        ],
    ))
    lines.append("")

    # 4. Chronological Split & Label Distributions
    lines.append("## 4. Chronological Split Boundaries & Label Distributions")
    lines.append("")
    lines.append(f"- **Train:** `starttime < {cs['train_end_exclusive_utc']} UTC`")
    lines.append(f"- **Validation:** `{cs['train_end_exclusive_utc']} UTC <= starttime < {cs['val_end_exclusive_utc']} UTC`")
    lines.append(f"- **Test:** `starttime >= {cs['val_end_exclusive_utc']} UTC`")
    lines.append(f"- **Overlapping `(user, starttime)` keys across splits:** Train∩Val=`{cs['overlap_user_starttime_train_val']}`, Train∩Test=`{cs['overlap_user_starttime_train_test']}`, Val∩Test=`{cs['overlap_user_starttime_val_test']}`")
    lines.append("")
    sp_rows = []
    for name in ("train", "validation", "test"):
        sp = cs["splits"][name]
        pe = sp["primary_eval"]
        se = sp["sensitivity_eval_incl_neg1"]
        sp_rows.append([
            f"`{name}`",
            f"{sp['rows']:,}",
            sp["unique_users"],
            f"{sp['first_starttime_utc'][:10]} → {sp['last_starttime_utc'][:10]}",
            f"{pe['positive_insider_gt_0']} / {pe['negative_insider_eq_0']:,} / {pe['uncertain_insider_eq_neg1']}",
            f"{se['positive_insider_ne_0']} / {se['negative_insider_eq_0']:,}",
            sp["counts_by_raw_insider"],
        ])
    lines.append(_md_table(
        ["Split", "Rows", "Users", "Date Range (UTC)", "Primary (pos / neg / unc)", "Sens. incl -1 (pos / neg)", "Raw `insider` counts"],
        sp_rows,
    ))
    lines.append("")

    # 5. Cold-Start Handling & History Availability
    lines.append("## 5. Cold-Start Handling & History Availability")
    lines.append("")
    lines.append(f"- **Calendar day alignment:** `starttime` converts cleanly to `23:00 America/New_York` across all 501 dates (zero DST drift).")
    lines.append(f"- **Minimum prior observations before using individual baseline:** `{MIN_USER_HISTORY}` strictly earlier observed rows (`day_idx[j] < day_idx[i]`).")
    lines.append(f"- **Fallback statistics:** Computed strictly on **training rows only**; flagged via `user_used_pop_fallback = 1.0`.")
    lines.append(f"- **Zero-std protection:** If a user has ≥{MIN_USER_HISTORY} prior rows with zero std (e.g., flat-zero USB history), denominator falls back to train-only population std so sudden spikes yield finite, meaningful z-scores (clipped to `[-{ZSCORE_CLIP}, {ZSCORE_CLIP}]`).")
    lines.append("")
    cs_rows = [
        [
            f"`{name}`",
            f"{cs['splits'][name]['rows_with_prior_obs_eq_0']:,}",
            f"{cs['splits'][name]['cold_start_rows_used_pop_fallback']:,}",
            f"{cs['splits'][name]['rows_insufficient_hist_7d']:,}",
            f"{cs['splits'][name]['rows_insufficient_hist_30d']:,}",
        ]
        for name in ("train", "validation", "test")
    ]
    lines.append(_md_table(
        ["Split", "First Obs (`prior=0`)", "Used Pop Fallback (`prior<5`)", "Insufficient 7d (`<3 obs`)", "Insufficient 30d (`<5 obs`)"],
        cs_rows,
    ))
    lines.append("")

    # 6. Engineered Features & Formulas
    lines.append("## 6. Feature Set Summary & Formulas")
    lines.append("")
    lines.append(f"- **Config A (Primary Behavioral — {fs['config_A_primary_feature_count']} features):** `{fs['kept_primary_base_count']}` base behavioral columns + `{fs['newly_engineered_primary_count']}` engineered columns. **Zero** `leakf`/`hackf` features.")
    lines.append(f"- **Config B (Extended Ablation — {fs['config_B_extended_feature_count']} features):** Config A + `{fs['config_B_extended_only_count']}` `leakf`/`hackf` features and their causal baselines/rollings.")
    lines.append("")
    lines.append("### Newly Engineered Feature Families")
    lines.append(_md_table(
        ["Family", "Formula / Definition"],
        [
            ["`usb_dur_invalid_flag`", "`1.0` if any raw USB mean duration `< 0`, else `0.0`."],
            ["`afterhour_ratio_{ch}` (6 cols)", "`n_afterhour{ch} / n_{ch}` when `n_{ch} > 0`, else `0.0` (`allact, logon, usb, file, email, http`)."],
            ["`has_activity_{ch}` (6 cols)", "`1.0` if `n_{ch} > 0`, else `0.0` (disambiguates zero-denominator from workhour-only)."],
            ["`email_ext_recipient_share`", "`clip(email_mean_n_exdes / email_mean_n_des, 0, 1)` when `email_mean_n_des > 0`, else `0.0`."],
            ["`weekend_afterhour_allact`", "`isweekend * n_afterhourallact`."],
            ["`usb_file_coactivity`", "`1.0` if `n_usb > 0 and n_file > 0` on same day, else `0.0`."],
            ["History indicators (8 cols)", "`user_prior_obs_count`, `user_has_prior_obs`, `user_days_since_prev_obs`, `user_used_pop_fallback`, `user_hist_obs_count_{7,14,30}d`, `user_has_sufficient_hist_{7,30}d`."],
            ["Expanding baselines (39 primary + 6 ext)", "`{ch}_hist_mean`, `{ch}_hist_std`, `{ch}_zscore_hist` using ONLY strictly earlier rows (`day_idx[j] < day_idx[i]`), train-only fallback when `< 5` prior obs or zero std."],
            ["Calendar rolling windows (70 primary + 14 ext)", "`{ch}_roll_{7,14,30}d_sum`, `{ch}_roll_{7,14,30}d_mean` over observed days in `[d-W, d-1]`, plus `{ch}_roll_7v30_mean_diff`."],
        ],
    ))
    lines.append("")
    lines.append("> **Data honesty note:** `file_mean_file_len` is NOT claimed to be transferred bytes. No simulated file sensitivity, transfer volume, or destination trust/reputation metadata was fabricated in Phase 2.")
    lines.append("")
    lines.append("### Full Config A Feature Allowlist")
    lines.append("```text")
    lines.append(", ".join(feature_lists["primary_features"]))
    lines.append("```")
    lines.append("")
    lines.append("### Config B Extended-Only Features (`leakf`/`hackf` ablation)")
    lines.append("```text")
    lines.append(", ".join(feature_lists["extended_only_features"]))
    lines.append("```")
    lines.append("")

    # 7. Verification Checks
    lines.append("## 7. Post-Processing Data Quality & Leakage Checks")
    lines.append("")
    fc_rows = [[k, v["nan_count"], v["inf_count"]] for k, v in s["post_processing_checks"]["finite_checks"].items()]
    lines.append(_md_table(["Split / Config", "NaN Count", "Inf Count"], fc_rows))
    lines.append("")
    lines.append(f"- **Non-numeric model features:** `{s['post_processing_checks']['non_numeric_model_features']}`")
    lines.append(f"- **`leakf`/`hackf` columns in Config A:** `{s['post_processing_checks']['leakf_or_hackf_in_config_A']}`")
    lines.append("- **Automated pytest verification:** Run `pytest tests/test_feature_engineering.py` to confirm future-mutation invariance, current-row exclusion, calendar-window gap handling, zero-std safety, and split integrity.")
    lines.append("")

    # 8. Assumptions & Limitations
    lines.append("## 8. Assumptions & Unresolved Limitations")
    lines.append("")
    lines.append("1. Negative USB durations (`-1.0`) are treated as unpaired/unknown duration sentinels; raw source logs are ignored in this phase, so exact original Connect/Disconnect causes are unverified.")
    lines.append("2. Calendar rolling means divide by **observed** days within `[d-W, d-1]` rather than calendar length `W`, preserving signal magnitude across weekends/leave days while `user_hist_obs_count_{W}d` explicitly reports day coverage.")
    lines.append("3. Undocumented encodings (`pc0..3`, `disk0..1`, `Xemail1`, `exbccmail1`) and static user/context attributes (`role`, `dept`, `team`, `ITAdmin`, `O–N`) are excluded from model inputs to prevent memorization and unverified assumptions.")
    lines.append("4. `insider == -1` (20 rows, 2 users sharing exact dates with `insider == 3`) is preserved in raw `insider` and marked `-1` (uncertain) in `target_binary_primary`, with sensitivity evaluation supported via `target_binary_incl_neg1`.")
    lines.append("5. Actual transferred bytes (USB/HTTP/file), file sensitivity labels, and destination trust/reputation scores do not exist in `dayr4.2.csv` and are intentionally NOT fabricated here.")
    lines.append("6. Validation and test Parquet files are stored in `float32` for feature columns (computed internally in `float64` before downcast); final finite checks confirmed 0 NaN / 0 inf post-cast.")
    lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    run_preprocessing()

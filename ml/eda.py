"""
SILENTLEAK - Phase 1: Memory-Efficient Exploratory Data Analysis for CERT r4.2 (dayr4.2.csv)

Performs a SINGLE-PASS chunked scan over data/cert/dayr4.2.csv to compute:
- Dimensions, file size, column names, observed dtypes
- Sample rows (head + sample non-zero label rows)
- Missing, infinite, constant, and near-constant features
- Exact duplicate rows & duplicate (user, starttime[, endtime]) keys
- Temporal structure, Unix epoch validation, chronological ordering, active ranges
- User identifier statistics and static-attribute stability per user
- Target label distribution, scenario breakdowns, and class imbalance
- Normal vs malicious feature statistics (streaming mean, std, min, max, nonzero rate)
- Algebraic/structural redundancy & exact streaming Pearson correlation (Chan's algorithm)
- High-correlation pairs & feature-target correlations
- Audit for rolling-window features, leakage candidates, bytes/sensitivity/trust columns
- Concrete chronological train/val/test split analysis using actual label timestamps

Outputs:
- reports/eda_summary.json
- reports/eda_report.md
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "cert" / "dayr4.2.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
SUMMARY_JSON_PATH = REPORTS_DIR / "eda_summary.json"
REPORT_MD_PATH = REPORTS_DIR / "eda_report.md"
CHUNK_SIZE = 25_000


class ChanCovarianceAccumulator:
    """Numerically stable single-pass streaming mean and covariance (Chan et al., 1979)."""

    def __init__(self, n_features: int) -> None:
        self.n_features = n_features
        self.count = 0
        self.mean = np.zeros(n_features, dtype=np.float64)
        self.M2 = np.zeros((n_features, n_features), dtype=np.float64)

    def update(self, X: np.ndarray) -> None:
        n_b = X.shape[0]
        if n_b == 0:
            return
        mean_b = X.mean(axis=0)
        centered_b = X - mean_b
        M2_b = centered_b.T @ centered_b
        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.M2 = M2_b
            return
        n_a = self.count
        n_ab = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / n_ab)
        self.M2 = self.M2 + M2_b + np.outer(delta, delta) * (n_a * n_b / n_ab)
        self.count = n_ab

    def correlation_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        if self.count <= 1:
            return np.zeros((self.n_features, self.n_features)), np.zeros(self.n_features)
        var = np.diag(self.M2) / (self.count - 1)
        std = np.sqrt(np.maximum(var, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.outer(std, std)
            corr = (self.M2 / (self.count - 1)) / denom
        corr = np.where(np.isfinite(corr), corr, 0.0)
        return corr, std


def fmt_bytes(num_bytes: int) -> str:
    mib = num_bytes / (1024 ** 2)
    mb = num_bytes / (1000 ** 2)
    return f"{num_bytes:,} bytes ({mib:.2f} MiB / {mb:.2f} MB)"


def to_native(obj: Any) -> Any:
    """Convert numpy/pandas scalars to JSON-serializable native Python types."""
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def classify_columns(columns: list[str]) -> dict[str, list[str]]:
    """Group columns strictly by observed prefix/name structure."""
    groups: dict[str, list[str]] = {
        "temporal_metadata": [],
        "user_and_context": [],
        "all_activity": [],
        "logon": [],
        "usb": [],
        "file": [],
        "email": [],
        "http": [],
        "target_candidate": [],
        "other": [],
    }
    temporal_names = {"starttime", "endtime", "day", "week", "isweekday", "isweekend"}
    context_names = {"user", "role", "b_unit", "f_unit", "dept", "team", "ITAdmin", "O", "C", "E", "A", "N"}
    target_names = {"insider", "label", "target", "class", "malicious", "scenario", "anomaly"}

    for col in columns:
        cl = col.lower()
        if col in temporal_names:
            groups["temporal_metadata"].append(col)
        elif col in context_names:
            groups["user_and_context"].append(col)
        elif cl in target_names:
            groups["target_candidate"].append(col)
        elif "allact" in cl:
            groups["all_activity"].append(col)
        elif "logon" in cl:
            groups["logon"].append(col)
        elif "usb" in cl:
            groups["usb"].append(col)
        elif "file" in cl:
            groups["file"].append(col)
        elif "email" in cl or "mail" in cl:
            groups["email"].append(col)
        elif "http" in cl or "url" in cl:
            groups["http"].append(col)
        else:
            groups["other"].append(col)
    return groups


def check_identities(df: pd.DataFrame, identity_stats: dict[str, dict[str, Any]]) -> None:
    """Verify exact additive relationships between aggregate columns and their sub-components."""
    checks: list[tuple[str, str, list[str]]] = [
        ("isweekday_plus_isweekend_eq_1", "__CONST_1__", ["isweekday", "isweekend"]),
        ("n_allact_eq_work_plus_after", "n_allact", ["n_workhourallact", "n_afterhourallact"]),
        ("n_logon_eq_work_plus_after", "n_logon", ["n_workhourlogon", "n_afterhourlogon"]),
        ("n_usb_eq_work_plus_after", "n_usb", ["n_workhourusb", "n_afterhourusb"]),
        ("n_file_eq_work_plus_after", "n_file", ["n_workhourfile", "n_afterhourfile"]),
        ("n_email_eq_work_plus_after", "n_email", ["n_workhouremail", "n_afterhouremail"]),
        ("n_http_eq_work_plus_after", "n_http", ["n_workhourhttp", "n_afterhourhttp"]),
        ("n_allact_eq_sum_channels", "n_allact", ["n_logon", "n_usb", "n_file", "n_email", "n_http"]),
        ("n_allact_eq_sum_pc", "n_allact", ["allact_n-pc0", "allact_n-pc1", "allact_n-pc2", "allact_n-pc3"]),
        ("n_logon_eq_sum_pc", "n_logon", ["logon_n-pc0", "logon_n-pc1", "logon_n-pc2", "logon_n-pc3"]),
        ("n_usb_eq_sum_pc", "n_usb", ["usb_n-pc0", "usb_n-pc1", "usb_n-pc2", "usb_n-pc3"]),
        ("n_file_eq_sum_pc", "n_file", ["file_n-pc0", "file_n-pc1", "file_n-pc2", "file_n-pc3"]),
        ("n_file_eq_sum_disk", "n_file", ["file_n-disk0", "file_n-disk1"]),
        (
            "n_file_eq_sum_types",
            "n_file",
            ["file_n_otherf", "file_n_compf", "file_n_phof", "file_n_docf", "file_n_txtf", "file_n_exef"],
        ),
        ("n_email_eq_sum_pc", "n_email", ["email_n-pc0", "email_n-pc1", "email_n-pc2", "email_n-pc3"]),
        ("n_http_eq_sum_pc", "n_http", ["http_n-pc0", "http_n-pc1", "http_n-pc2", "http_n-pc3"]),
        (
            "n_http_eq_sum_types",
            "n_http",
            [
                "http_n_otherf",
                "http_n_socnetf",
                "http_n_cloudf",
                "http_n_jobf",
                "http_n_leakf",
                "http_n_hackf",
            ],
        ),
    ]
    cols_set = set(df.columns)
    for name, lhs_col, rhs_cols in checks:
        if any(c not in cols_set for c in rhs_cols):
            continue
        if lhs_col != "__CONST_1__" and lhs_col not in cols_set:
            continue
        lhs = np.ones(len(df), dtype=np.float64) if lhs_col == "__CONST_1__" else df[lhs_col].to_numpy(dtype=np.float64)
        rhs = np.zeros(len(df), dtype=np.float64)
        for c in rhs_cols:
            rhs += df[c].to_numpy(dtype=np.float64)
        diff = np.abs(lhs - rhs)
        mismatches = int(np.sum(diff > 1e-6))
        max_diff = float(np.max(diff)) if len(diff) else 0.0
        st = identity_stats.setdefault(name, {"lhs": lhs_col, "rhs": rhs_cols, "mismatches": 0, "max_diff": 0.0})
        st["mismatches"] += mismatches
        if max_diff > st["max_diff"]:
            st["max_diff"] = max_diff


def run_eda() -> dict[str, Any]:
    t0 = time.perf_counter()
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    file_size_bytes = DATA_PATH.stat().st_size

    # Read header only first
    header_df = pd.read_csv(DATA_PATH, nrows=0)
    columns = list(header_df.columns)
    n_cols = len(columns)
    col_groups = classify_columns(columns)

    # Identify keyword-matched columns for audit
    rolling_keywords = re.compile(
        r"(rolling|roll_|_roll|window|win_|_win|\blag\b|lag_|_lag|prev_|ma\d+|_ema\b|\bema_|cum_|cumsum|trend|zscore|baseline|_std|_var|delta|diff|ratio)",
        re.IGNORECASE,
    )
    rolling_hits = [c for c in columns if rolling_keywords.search(c)]

    bytes_sens_trust_keywords = re.compile(
        r"(byte|size|len|vol|transfer|upload|download|sens|conf|secret|classif|trust|reput|dest|domain|ext|ip|port)",
        re.IGNORECASE,
    )
    bytes_sens_trust_hits = [c for c in columns if bytes_sens_trust_keywords.search(c)]

    candidate_label_cols = [
        c for c in columns if re.search(r"(insider|label|target|class|malic|scenario|anomal|threat|attack)", c, re.IGNORECASE)
    ]

    # Per-column accumulators (populated on chunk 0 once numeric columns are confirmed)
    total_rows = 0
    chunk_count = 0
    dtypes_seen: dict[str, set[str]] = {c: set() for c in columns}
    missing_counts = np.zeros(n_cols, dtype=np.int64)
    inf_counts = np.zeros(n_cols, dtype=np.int64)
    non_int_float_seen = np.zeros(n_cols, dtype=bool)
    non_numeric_cols: set[str] = set()

    # Numeric value trackers (exact min/max/sum/sum_sq/nonzero/zero)
    col_min = np.full(n_cols, np.inf, dtype=np.float64)
    col_max = np.full(n_cols, -np.inf, dtype=np.float64)
    col_sum = np.zeros(n_cols, dtype=np.float64)
    col_sum_sq = np.zeros(n_cols, dtype=np.float64)
    col_nonzero = np.zeros(n_cols, dtype=np.int64)
    col_zero = np.zeros(n_cols, dtype=np.int64)
    col_neg = np.zeros(n_cols, dtype=np.int64)
    col_valid = np.zeros(n_cols, dtype=np.int64)

    # Track small set of unique values per column (up to 15) to identify binary/constant/categorical columns
    unique_samples: list[set[float] | None] = [set() for _ in range(n_cols)]
    MAX_UNIQUE_TRACK = 15

    # Track collision-free streaming cryptographic hash per column (exact duplicate column detection)
    col_hashers = [hashlib.blake2b(digest_size=16) for _ in range(n_cols)]
    # Track per-label counts of key threat-intel HTTP columns (shortcut/leakage audit)
    exclusive_audit_cols = [c for c in ["http_n_leakf", "http_n_hackf", "http_n_cloudf", "http_n_jobf"] if c in columns]
    audit_by_label: dict[str, dict[int, dict[str, int]]] = {c: defaultdict(lambda: {"rows": 0, "nonzero_rows": 0, "sum": 0}) for c in exclusive_audit_cols}

    # Class-conditional accumulators (normal: insider==0 vs malicious: insider!=0)
    normal_rows = 0
    mal_rows = 0
    norm_sum = np.zeros(n_cols, dtype=np.float64)
    norm_sum_sq = np.zeros(n_cols, dtype=np.float64)
    norm_nonzero = np.zeros(n_cols, dtype=np.int64)
    mal_sum = np.zeros(n_cols, dtype=np.float64)
    mal_sum_sq = np.zeros(n_cols, dtype=np.float64)
    mal_nonzero = np.zeros(n_cols, dtype=np.int64)

    # Streaming covariance accumulator (float64) for exact correlation matrix
    cov_acc: ChanCovarianceAccumulator | None = None

    # Compact per-row arrays for exact chronology, duplicate keys, user stats, and split simulation
    user_chunks: list[np.ndarray] = []
    start_chunks: list[np.ndarray] = []
    end_chunks: list[np.ndarray] = []
    day_chunks: list[np.ndarray] = []
    week_chunks: list[np.ndarray] = []
    insider_chunks: list[np.ndarray] = []
    row_hash_chunks: list[np.ndarray] = []

    # Static user attribute stability tracker
    static_cols = [c for c in ["role", "b_unit", "f_unit", "dept", "team", "ITAdmin", "O", "C", "E", "A", "N"] if c in columns]
    user_static_first: dict[int, tuple[Any, ...]] = {}
    static_col_changed: dict[str, set[int]] = {c: set() for c in static_cols}

    # Check weekday/weekend agreement with starttime UTC
    duration_counter: Counter[int] = Counter()
    weekday_mismatch_utc = 0
    weekend_mismatch_utc = 0

    # Sample records
    sample_head: list[dict[str, Any]] = []
    sample_malicious_by_label: dict[int, dict[str, Any]] = {}
    sample_key_cols = [
        c
        for c in [
            "starttime", "endtime", "user", "day", "week", "isweekday", "isweekend",
            "role", "dept", "ITAdmin", "n_allact", "n_logon", "n_usb", "usb_mean_usb_dur",
            "n_file", "n_afterhourfile", "n_email", "email_mean_n_atts", "email_mean_n_exdes",
            "email_mean_email_size", "email_n-Xemail1", "email_n-exbccmail1",
            "n_http", "http_n_cloudf", "http_n_jobf", "http_n_leakf", "http_n_hackf",
            "n_afterhourallact", "insider",
        ]
        if c in columns
    ]

    # Exact identity checks
    identity_stats: dict[str, dict[str, Any]] = {}

    # Track insider counts
    insider_counter: Counter[int] = Counter()
    label_users: dict[int, set[int]] = defaultdict(set)

    # Single-pass chunked read
    has_insider = "insider" in columns
    has_user = "user" in columns
    has_start = "starttime" in columns
    has_end = "endtime" in columns

    # Check file-wide timestamp monotonicity
    prev_last_start: int | None = None
    start_decreasing_transitions = 0

    print(f"Starting single-pass chunked EDA on {DATA_PATH} ({fmt_bytes(file_size_bytes)})...")
    reader = pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE, low_memory=False)

    for chunk in reader:
        chunk_count += 1
        n_rows = len(chunk)
        total_rows += n_rows

        if not sample_head:
            sample_head = chunk[sample_key_cols].head(5).to_dict(orient="records")

        # Observe dtypes
        for c in columns:
            dtypes_seen[c].add(str(chunk[c].dtype))

        # Exact missing values
        na_counts = chunk.isna().sum().to_numpy(dtype=np.int64)
        missing_counts += na_counts

        # Check numeric matrix
        non_num_in_chunk = [c for c in columns if not pd.api.types.is_numeric_dtype(chunk[c].dtype)]
        if non_num_in_chunk:
            non_numeric_cols.update(non_num_in_chunk)
            num_df = chunk.apply(pd.to_numeric, errors="coerce")
        else:
            num_df = chunk

        X = num_df.to_numpy(dtype=np.float64, copy=False)

        # Infinite counts
        inf_mask = np.isinf(X)
        inf_counts += inf_mask.sum(axis=0)

        # Valid (finite) mask
        finite_mask = np.isfinite(X)
        col_valid += finite_mask.sum(axis=0)

        # Safe copy replacing non-finite with 0 for fast vectorized sums
        X_safe = np.where(finite_mask, X, 0.0)

        # Min / max on finite entries
        with np.errstate(invalid="ignore"):
            X_for_min = np.where(finite_mask, X, np.inf)
            X_for_max = np.where(finite_mask, X, -np.inf)
            col_min = np.minimum(col_min, X_for_min.min(axis=0))
            col_max = np.maximum(col_max, X_for_max.max(axis=0))

        # Vectorized sums
        col_sum += X_safe.sum(axis=0)
        col_sum_sq += np.einsum("ij,ij->j", X_safe, X_safe)
        col_nonzero += (finite_mask & (X != 0.0)).sum(axis=0)
        col_zero += (finite_mask & (X == 0.0)).sum(axis=0)
        col_neg += (finite_mask & (X < 0.0)).sum(axis=0)

        # Check non-integer float values
        has_frac = np.any(finite_mask & (X != np.floor(X)), axis=0)
        non_int_float_seen |= has_frac

        # Exact unique tracking for small-cardinality columns
        for j in range(n_cols):
            uset = unique_samples[j]
            if uset is not None:
                vals = np.unique(X[finite_mask[:, j], j])
                if len(vals) > MAX_UNIQUE_TRACK:
                    unique_samples[j] = None
                else:
                    for v in vals:
                        uset.add(float(v))
                        if len(uset) > MAX_UNIQUE_TRACK:
                            unique_samples[j] = None
                            break

        # Collision-free streaming hash per column (canonicalized NaN float64 bytes)
        X_canon = np.where(finite_mask, X, np.nan)
        for j in range(n_cols):
            col_hashers[j].update(np.ascontiguousarray(X_canon[:, j], dtype=np.float64).tobytes())

        # Streaming correlation matrix (replace any non-finite with 0 only if needed)
        if cov_acc is None:
            cov_acc = ChanCovarianceAccumulator(n_cols)
        cov_acc.update(X_safe)

        # Exact row hashes for full-row duplicate check
        row_hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype=np.uint64)
        row_hash_chunks.append(row_hashes)

        # Compact key arrays
        if has_user:
            user_arr = chunk["user"].to_numpy(dtype=np.int64)
            user_chunks.append(user_arr)
        if has_start:
            start_arr = chunk["starttime"].to_numpy(dtype=np.int64)
            start_chunks.append(start_arr)
            if prev_last_start is not None and start_arr[0] < prev_last_start:
                start_decreasing_transitions += 1
            if len(start_arr) > 1:
                start_decreasing_transitions += int(np.sum(start_arr[1:] < start_arr[:-1]))
            prev_last_start = int(start_arr[-1])
        if has_end:
            end_arr = chunk["endtime"].to_numpy(dtype=np.int64)
            end_chunks.append(end_arr)
        if has_start and has_end:
            durs = end_arr - start_arr
            vals, cnts = np.unique(durs, return_counts=True)
            for v, c_v in zip(vals, cnts):
                duration_counter[int(v)] += int(c_v)
        # Check weekday/weekend agreement with starttime UTC
        if has_start and "isweekday" in columns and "isweekend" in columns:
            # Unix epoch day 0 (1970-01-01) was Thursday (weekday index 3 when Mon=0..Sun=6)
            dt_wd = ((start_arr // 86400) + 3) % 7
            exp_is_weekday = (dt_wd < 5).astype(np.int64)
            exp_is_weekend = (dt_wd >= 5).astype(np.int64)
            weekday_mismatch_utc += int(np.sum(chunk["isweekday"].to_numpy(dtype=np.int64) != exp_is_weekday))
            weekend_mismatch_utc += int(np.sum(chunk["isweekend"].to_numpy(dtype=np.int64) != exp_is_weekend))
        if "day" in columns:
            day_chunks.append(chunk["day"].to_numpy(dtype=np.int64))
        if "week" in columns:
            week_chunks.append(chunk["week"].to_numpy(dtype=np.int64))

        # Target label distribution & class-conditional feature stats
        if has_insider:
            ins_arr = chunk["insider"].to_numpy(dtype=np.int64)
            insider_chunks.append(ins_arr)
            vals, cnts = np.unique(ins_arr, return_counts=True)
            for v, c_v in zip(vals, cnts):
                insider_counter[int(v)] += int(c_v)
            for ac in exclusive_audit_cols:
                ac_arr = chunk[ac].to_numpy(dtype=np.float64)
                for v in vals:
                    vi = int(v)
                    m_v = ins_arr == v
                    audit_by_label[ac][vi]["rows"] += int(m_v.sum())
                    audit_by_label[ac][vi]["nonzero_rows"] += int(np.sum(ac_arr[m_v] > 0))
                    audit_by_label[ac][vi]["sum"] += int(np.sum(ac_arr[m_v]))
            if has_user:
                for v in vals:
                    u_sub = np.unique(user_arr[ins_arr == v])
                    label_users[int(v)].update(int(u) for u in u_sub)

            norm_mask = ins_arr == 0
            mal_mask = ins_arr != 0
            n_norm_c = int(norm_mask.sum())
            n_mal_c = int(mal_mask.sum())
            normal_rows += n_norm_c
            mal_rows += n_mal_c
            if n_norm_c > 0:
                Xn = X_safe[norm_mask]
                norm_sum += Xn.sum(axis=0)
                norm_sum_sq += np.einsum("ij,ij->j", Xn, Xn)
                norm_nonzero += (finite_mask[norm_mask] & (X[norm_mask] != 0.0)).sum(axis=0)
            if n_mal_c > 0:
                Xm = X_safe[mal_mask]
                mal_sum += Xm.sum(axis=0)
                mal_sum_sq += np.einsum("ij,ij->j", Xm, Xm)
                mal_nonzero += (finite_mask[mal_mask] & (X[mal_mask] != 0.0)).sum(axis=0)
                # Grab one sample row per distinct malicious label
                for v in vals:
                    vi = int(v)
                    if vi != 0 and vi not in sample_malicious_by_label:
                        idx = int(np.where(ins_arr == v)[0][0])
                        sample_malicious_by_label[vi] = chunk.iloc[idx][sample_key_cols].to_dict()

        # Static user attribute stability check (vectorized per-chunk dedup)
        if has_user and static_cols:
            dedup = chunk[["user"] + static_cols].drop_duplicates()
            for row in dedup.itertuples(index=False, name=None):
                uid = int(row[0])
                vals_t = row[1:]
                if uid not in user_static_first:
                    user_static_first[uid] = vals_t
                else:
                    first_t = user_static_first[uid]
                    for k_i, sc in enumerate(static_cols):
                        if vals_t[k_i] != first_t[k_i]:
                            static_col_changed[sc].add(uid)

        # Algebraic/structural identity checks
        check_identities(chunk, identity_stats)

        if chunk_count % 5 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  Processed chunk {chunk_count} ({total_rows:,} rows) in {elapsed:.1f}s...")

    scan_elapsed = time.perf_counter() - t0
    print(f"Single-pass scan finished: {total_rows:,} rows x {n_cols} cols in {scan_elapsed:.2f}s.")

    # Concatenate compact arrays
    users = np.concatenate(user_chunks) if user_chunks else np.array([], dtype=np.int64)
    starts = np.concatenate(start_chunks) if start_chunks else np.array([], dtype=np.int64)
    ends = np.concatenate(end_chunks) if end_chunks else np.array([], dtype=np.int64)
    days = np.concatenate(day_chunks) if day_chunks else np.array([], dtype=np.int64)
    weeks = np.concatenate(week_chunks) if week_chunks else np.array([], dtype=np.int64)
    insiders = np.concatenate(insider_chunks) if insider_chunks else np.array([], dtype=np.int64)
    all_row_hashes = np.concatenate(row_hash_chunks) if row_hash_chunks else np.array([], dtype=np.uint64)

    # Exact duplicate checks
    unique_row_hashes = len(np.unique(all_row_hashes))
    dup_row_hash_count = total_rows - unique_row_hashes

    dup_user_start = 0
    dup_user_start_end = 0
    if len(users) and len(starts):
        us_keys = np.column_stack((users, starts))
        _, us_counts = np.unique(us_keys, axis=0, return_counts=True)
        dup_user_start = int(np.sum(us_counts - 1))
    if len(users) and len(starts) and len(ends):
        use_keys = np.column_stack((users, starts, ends))
        _, use_counts = np.unique(use_keys, axis=0, return_counts=True)
        dup_user_start_end = int(np.sum(use_counts - 1))

    # Constant, binary, near-constant, and negative-value columns
    constant_cols: list[str] = []
    near_constant_cols: list[dict[str, Any]] = []
    binary_cols: list[str] = []
    cols_with_negatives: list[str] = []

    for j, c in enumerate(columns):
        if col_valid[j] == 0 or col_min[j] == col_max[j]:
            constant_cols.append(c)
        else:
            zero_frac = float(col_zero[j] / max(col_valid[j], 1))
            if zero_frac >= 0.999:
                near_constant_cols.append({
                    "column": c,
                    "zero_pct": round(zero_frac * 100.0, 4),
                    "nonzero_count": int(col_nonzero[j]),
                    "min": float(col_min[j]),
                    "max": float(col_max[j]),
                })
        uset = unique_samples[j]
        if uset is not None and uset.issubset({0.0, 1.0}) and len(uset) == 2:
            binary_cols.append(c)
        if col_neg[j] > 0:
            cols_with_negatives.append(c)

    # Exact duplicate columns (via collision-free streaming blake2b-128 digest)
    col_fp_map: dict[str, list[str]] = defaultdict(list)
    const_set_early = set(constant_cols)
    for j, c in enumerate(columns):
        fp = col_hashers[j].hexdigest()
        col_fp_map[fp].append(c)
    exact_dup_col_groups = [grp for grp in col_fp_map.values() if len(grp) > 1]
    non_const_dup_col_groups = [
        grp for grp in exact_dup_col_groups if all(c not in const_set_early for c in grp)
    ]

    # Check exact date overlap between insider == -1 and insider == 3 (if both present)
    neg1_vs_3_overlap: dict[str, Any] = {}
    if has_insider and len(insiders) and (-1 in insider_counter) and (3 in insider_counter):
        d_neg1 = set(int(x) for x in np.unique(starts[insiders == -1]))
        d_3 = set(int(x) for x in np.unique(starts[insiders == 3]))
        neg1_vs_3_overlap = {
            "unique_dates_label_neg1": len(d_neg1),
            "unique_dates_label_3": len(d_3),
            "shared_dates": len(d_neg1 & d_3),
            "exact_date_set_match": d_neg1 == d_3,
            "users_label_neg1": sorted(int(u) for u in label_users[-1]),
            "users_label_3": sorted(int(u) for u in label_users[3]),
        }

    # Correlation analysis (exact full-dataset Pearson correlation)
    assert cov_acc is not None
    corr_matrix, col_std = cov_acc.correlation_matrix()
    const_set = set(constant_cols)
    active_indices = [j for j, c in enumerate(columns) if c not in const_set and col_std[j] > 0]

    # Feature-target correlation (with binary insider > 0)
    top_target_corrs: list[dict[str, Any]] = []
    if has_insider:
        ins_idx = columns.index("insider")
        # Compute exact binary target correlation via sums already gathered!
        # Wait: we have norm_sum and mal_sum, which gives EXACT point-biserial correlation with binary (insider > 0)!
        if normal_rows > 0 and mal_rows > 0:
            p = mal_rows / total_rows
            q = 1.0 - p
            sqrt_pq = math.sqrt(p * q)
            for j, c in enumerate(columns):
                if c == "insider" or c in const_set or col_std[j] <= 0:
                    continue
                mu1 = mal_sum[j] / mal_rows
                mu0 = norm_sum[j] / normal_rows
                # Population std matching Chan's covariance
                pop_std = col_std[j] * math.sqrt((total_rows - 1) / total_rows)
                if pop_std > 0:
                    r_bin = ((mu1 - mu0) / pop_std) * sqrt_pq
                    r_multi = float(corr_matrix[j, ins_idx])
                    top_target_corrs.append({
                        "column": c,
                        "point_biserial_binary_r": round(float(r_bin), 5),
                        "abs_binary_r": round(abs(float(r_bin)), 5),
                        "pearson_raw_insider_r": round(r_multi, 5),
                        "mean_normal": float(mu0),
                        "mean_malicious": float(mu1),
                        "nonzero_pct_normal": round(float(norm_nonzero[j] / normal_rows * 100.0), 4),
                        "nonzero_pct_malicious": round(float(mal_nonzero[j] / mal_rows * 100.0), 4),
                    })
            top_target_corrs.sort(key=lambda x: x["abs_binary_r"], reverse=True)

    # High collinearity pairs (|r| >= 0.99, excluding constant columns and self-pairs)
    high_corr_pairs_099 = []
    high_corr_count_095 = 0
    high_corr_count_099 = 0
    sub_corr = corr_matrix[np.ix_(active_indices, active_indices)]
    iu_r, iu_c = np.triu_indices(len(active_indices), k=1)
    abs_vals = np.abs(sub_corr[iu_r, iu_c])
    high_corr_count_095 = int(np.sum(abs_vals >= 0.95))
    idx_099 = np.where(abs_vals >= 0.99)[0]
    high_corr_count_099 = int(len(idx_099))
    # Sort top 40 highest pairs
    if len(idx_099) > 0:
        order = np.argsort(-abs_vals[idx_099])[:40]
        for k in order:
            p_i = active_indices[int(iu_r[idx_099[k]])]
            p_j = active_indices[int(iu_c[idx_099[k]])]
            high_corr_pairs_099.append({
                "col_a": columns[p_i],
                "col_b": columns[p_j],
                "pearson_r": round(float(corr_matrix[p_i, p_j]), 5),
            })

    # Temporal summary
    min_start = int(starts.min()) if len(starts) else 0
    max_start = int(starts.max()) if len(starts) else 0
    min_end = int(ends.min()) if len(ends) else 0
    max_end = int(ends.max()) if len(ends) else 0
    min_start_iso = datetime.fromtimestamp(min_start, tz=timezone.utc).isoformat()
    max_start_iso = datetime.fromtimestamp(max_start, tz=timezone.utc).isoformat()
    min_end_iso = datetime.fromtimestamp(min_end, tz=timezone.utc).isoformat()
    max_end_iso = datetime.fromtimestamp(max_end, tz=timezone.utc).isoformat()

    # Check if timestamps match exact day boundaries
    start_dates = pd.to_datetime(starts, unit="s", utc=True)
    unique_dates = int(np.unique(starts).size)
    unique_start_hours = sorted({int(h) for h in np.unique(start_dates.hour)})
    unique_start_minutes = sorted({int(m) for m in np.unique(start_dates.minute)})
    total_span_days = (max_start - min_start) / 86400.0

    # Monthly distribution of normal vs malicious rows
    months_str = start_dates.strftime("%Y-%m").to_numpy()
    monthly_dist: list[dict[str, Any]] = []
    for m in sorted(np.unique(months_str)):
        mask_m = months_str == m
        tot_m = int(mask_m.sum())
        mal_m = int(np.sum(insiders[mask_m] != 0)) if has_insider else 0
        norm_m = tot_m - mal_m
        by_lbl = {}
        if has_insider:
            vals_m, cnts_m = np.unique(insiders[mask_m], return_counts=True)
            for v, cv in zip(vals_m, cnts_m):
                if int(v) != 0:
                    by_lbl[str(int(v))] = int(cv)
        monthly_dist.append({
            "month": str(m),
            "total_rows": tot_m,
            "normal_rows": norm_m,
            "malicious_rows": mal_m,
            "malicious_pct": round(mal_m / max(tot_m, 1) * 100.0, 4),
            "malicious_by_label": by_lbl,
        })

    # Per-user statistics
    u_ids, u_counts = np.unique(users, return_counts=True)
    n_unique_users = int(len(u_ids))
    user_stats = {
        "unique_users": n_unique_users,
        "min_user_id": int(u_ids.min()),
        "max_user_id": int(u_ids.max()),
        "records_per_user_min": int(u_counts.min()),
        "records_per_user_p10": float(np.percentile(u_counts, 10)),
        "records_per_user_median": float(np.median(u_counts)),
        "records_per_user_mean": round(float(u_counts.mean()), 2),
        "records_per_user_p90": float(np.percentile(u_counts, 90)),
        "records_per_user_max": int(u_counts.max()),
    }

    # Check if any user appears with >1 malicious label value
    user_mal_labels: dict[int, list[int]] = defaultdict(list)
    for lbl, uset in label_users.items():
        if lbl != 0:
            for u in uset:
                user_mal_labels[u].append(lbl)
    users_with_multiple_mal_labels = {str(u): sorted(ls) for u, ls in user_mal_labels.items() if len(ls) > 1}
    total_malicious_users = len(user_mal_labels)

    # Check static attribute changes per user
    static_stability = {
        sc: {"users_with_changing_value": len(static_col_changed[sc])}
        for sc in static_cols
    }

    # Label distribution with date ranges & user counts
    label_summary: list[dict[str, Any]] = []
    for lbl in sorted(insider_counter.keys()):
        cnt = insider_counter[lbl]
        mask_l = insiders == lbl
        l_starts = starts[mask_l]
        l_min_iso = datetime.fromtimestamp(int(l_starts.min()), tz=timezone.utc).strftime("%Y-%m-%d")
        l_max_iso = datetime.fromtimestamp(int(l_starts.max()), tz=timezone.utc).strftime("%Y-%m-%d")
        label_summary.append({
            "label": int(lbl),
            "rows": int(cnt),
            "pct_of_total": round(cnt / total_rows * 100.0, 5),
            "unique_users": int(len(label_users[lbl])),
            "first_date_utc": l_min_iso,
            "last_date_utc": l_max_iso,
        })

    # Candidate chronological split analysis (60/20/20 and 70/15/15 by unique timestamps)
    uniq_starts = np.sort(np.unique(starts))
    split_candidates: dict[str, Any] = {}
    for split_name, (p_tr, p_va) in [("60_20_20_chronological", (0.60, 0.80)), ("70_15_15_chronological", (0.70, 0.85))]:
        t1 = int(uniq_starts[int(len(uniq_starts) * p_tr)])
        t2 = int(uniq_starts[int(len(uniq_starts) * p_va)])
        masks = {
            "train": starts < t1,
            "val": (starts >= t1) & (starts < t2),
            "test": starts >= t2,
        }
        split_info: dict[str, Any] = {
            "train_end_exclusive_utc": datetime.fromtimestamp(t1, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "val_end_exclusive_utc": datetime.fromtimestamp(t2, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "splits": {},
        }
        u_sets = {}
        for sname, smask in masks.items():
            s_ins = insiders[smask]
            s_u = np.unique(users[smask])
            u_sets[sname] = set(int(x) for x in s_u)
            by_lbl = {str(int(v)): int(c_v) for v, c_v in zip(*np.unique(s_ins, return_counts=True))}
            s_mal = int(np.sum(s_ins != 0))
            s_tot = int(smask.sum())
            split_info["splits"][sname] = {
                "rows": s_tot,
                "pct_rows": round(s_tot / total_rows * 100.0, 2),
                "unique_users": int(len(s_u)),
                "malicious_rows": s_mal,
                "malicious_pct": round(s_mal / max(s_tot, 1) * 100.0, 4),
                "counts_by_label": by_lbl,
                "first_date_utc": datetime.fromtimestamp(int(starts[smask].min()), tz=timezone.utc).strftime("%Y-%m-%d"),
                "last_date_utc": datetime.fromtimestamp(int(starts[smask].max()), tz=timezone.utc).strftime("%Y-%m-%d"),
            }
        split_info["unseen_users_in_val"] = len(u_sets["val"] - u_sets["train"])
        split_info["unseen_users_in_test"] = len(u_sets["test"] - u_sets["train"] - u_sets["val"])
        split_candidates[split_name] = split_info

    # Inspect key quantitative columns (for bytes/size/sensitivity/trust + behavioral capabilities)
    key_feature_names = [
        "n_allact", "n_workhourallact", "n_afterhourallact",
        "n_logon", "n_workhourlogon", "n_afterhourlogon",
        "n_usb", "usb_mean_usb_dur", "n_workhourusb", "n_afterhourusb",
        "n_file", "n_workhourfile", "n_afterhourfile",
        "file_mean_file_len", "file_mean_file_depth", "file_mean_file_nwords",
        "file_n-disk0", "file_n-disk1",
        "file_n_otherf", "file_n_compf", "file_n_phof", "file_n_docf", "file_n_txtf", "file_n_exef",
        "n_email", "n_workhouremail", "n_afterhouremail",
        "email_mean_n_des", "email_mean_n_atts", "email_mean_n_exdes", "email_mean_n_bccdes",
        "email_mean_email_size", "email_mean_email_text_slen", "email_mean_email_text_nwords",
        "email_n-Xemail1", "email_n-exbccmail1",
        "n_http", "n_workhourhttp", "n_afterhourhttp",
        "http_mean_url_len", "http_mean_url_depth", "http_mean_http_c_len", "http_mean_http_c_nwords",
        "http_n_otherf", "http_n_socnetf", "http_n_cloudf", "http_n_jobf", "http_n_leakf", "http_n_hackf",
        "O", "C", "E", "A", "N", "ITAdmin", "role", "b_unit", "f_unit", "dept", "team",
    ]
    key_feature_stats: dict[str, dict[str, Any]] = {}
    for kf in key_feature_names:
        if kf not in columns:
            continue
        j = columns.index(kf)
        mean_all = float(col_sum[j] / max(col_valid[j], 1))
        var_all = max(float(col_sum_sq[j] / max(col_valid[j], 1) - mean_all ** 2), 0.0)
        key_feature_stats[kf] = {
            "min": float(col_min[j]),
            "max": float(col_max[j]),
            "mean": round(mean_all, 4),
            "std": round(math.sqrt(var_all), 4),
            "nonzero_pct": round(float(col_nonzero[j] / max(col_valid[j], 1) * 100.0), 4),
            "mean_normal": round(float(norm_sum[j] / max(normal_rows, 1)), 4),
            "mean_malicious": round(float(mal_sum[j] / max(mal_rows, 1)), 4),
            "nonzero_pct_normal": round(float(norm_nonzero[j] / max(normal_rows, 1) * 100.0), 4),
            "nonzero_pct_malicious": round(float(mal_nonzero[j] / max(mal_rows, 1) * 100.0), 4),
        }

    # Column schema table (compact list of all columns)
    column_schema: list[dict[str, Any]] = []
    for j, c in enumerate(columns):
        raw_dtypes = sorted(dtypes_seen[c])
        is_int_valued = not non_int_float_seen[j] and c not in non_numeric_cols
        column_schema.append({
            "index": j,
            "name": c,
            "pandas_dtypes": raw_dtypes,
            "integer_valued_across_all_rows": bool(is_int_valued),
            "missing_count": int(missing_counts[j]),
            "inf_count": int(inf_counts[j]),
            "is_constant": c in const_set,
            "is_binary_0_1": c in binary_cols,
            "nonzero_count": int(col_nonzero[j]),
            "min": float(col_min[j]) if col_valid[j] > 0 else None,
            "max": float(col_max[j]) if col_valid[j] > 0 else None,
        })

    # Dtypes summary counts
    dtype_summary: Counter[str] = Counter()
    for c in columns:
        dtype_summary[",".join(sorted(dtypes_seen[c]))] += 1

    # Assemble complete summary dict
    summary: dict[str, Any] = {
        "metadata": {
            "dataset_path": str(DATA_PATH),
            "relative_path": "data/cert/dayr4.2.csv",
            "file_size_bytes": file_size_bytes,
            "file_size_mib": round(file_size_bytes / (1024 ** 2), 2),
            "file_size_mb": round(file_size_bytes / (1000 ** 2), 2),
            "chunk_size": CHUNK_SIZE,
            "chunks_processed": chunk_count,
            "scan_duration_seconds": round(scan_elapsed, 2),
            "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        },
        "dimensions": {
            "rows": total_rows,
            "columns": n_cols,
            "non_numeric_columns": sorted(non_numeric_cols),
            "dtype_counts": dict(dtype_summary),
            "binary_0_1_column_count": len(binary_cols),
            "binary_0_1_columns": binary_cols,
            "columns_with_negative_values": cols_with_negatives,
        },
        "column_groups": {k: {"count": len(v), "columns": v} for k, v in col_groups.items()},
        "data_quality": {
            "total_missing_cells": int(missing_counts.sum()),
            "columns_with_missing": [
                {"column": c, "missing": int(missing_counts[j])}
                for j, c in enumerate(columns)
                if missing_counts[j] > 0
            ],
            "total_infinite_cells": int(inf_counts.sum()),
            "columns_with_infinite": [
                {"column": c, "infinite": int(inf_counts[j])}
                for j, c in enumerate(columns)
                if inf_counts[j] > 0
            ],
            "duplicate_full_rows_by_hash": int(dup_row_hash_count),
            "duplicate_user_starttime_keys": int(dup_user_start),
            "duplicate_user_starttime_endtime_keys": int(dup_user_start_end),
            "constant_column_count": len(constant_cols),
            "constant_columns": constant_cols,
            "near_constant_99_9pct_zero_count": len(near_constant_cols),
            "near_constant_99_9pct_zero_columns": near_constant_cols,
            "exact_duplicate_non_constant_column_groups": non_const_dup_col_groups,
            "exact_duplicate_constant_column_group_count": len(exact_dup_col_groups) - len(non_const_dup_col_groups),
        },
        "redundancy_and_correlations": {
            "algebraic_identities": identity_stats,
            "active_non_constant_columns_for_corr": len(active_indices),
            "pairs_abs_corr_ge_0_95": high_corr_count_095,
            "pairs_abs_corr_ge_0_99": high_corr_count_099,
            "top_collinear_pairs_ge_0_99": high_corr_pairs_099,
        },
        "temporal_analysis": {
            "starttime_min_epoch": min_start,
            "starttime_max_epoch": max_start,
            "starttime_min_utc": min_start_iso,
            "starttime_max_utc": max_start_iso,
            "endtime_min_utc": min_end_iso,
            "endtime_max_utc": max_end_iso,
            "total_span_days": round(total_span_days, 2),
            "unique_starttime_values": unique_dates,
            "unique_starttime_hours_utc": unique_start_hours,
            "unique_starttime_minutes_utc": unique_start_minutes,
            "window_duration_seconds_counts": {str(k): int(v) for k, v in duration_counter.most_common()},
            "day_range": [int(days.min()), int(days.max())] if len(days) else [],
            "week_range": [int(weeks.min()), int(weeks.max())] if len(weeks) else [],
            "isweekday_mismatch_vs_utc": int(weekday_mismatch_utc),
            "isweekend_mismatch_vs_utc": int(weekend_mismatch_utc),
            "starttime_decreasing_transitions": int(start_decreasing_transitions),
            "is_globally_sorted_by_starttime": start_decreasing_transitions == 0,
            "monthly_distribution": monthly_dist,
        },
        "user_analysis": {
            **user_stats,
            "static_attribute_stability": static_stability,
        },
        "target_and_imbalance": {
            "candidate_label_columns": candidate_label_cols,
            "normal_rows": int(normal_rows),
            "malicious_rows": int(mal_rows),
            "malicious_pct": round(mal_rows / max(total_rows, 1) * 100.0, 4),
            "imbalance_ratio_normal_to_malicious": round(normal_rows / max(mal_rows, 1), 2),
            "total_unique_malicious_users": int(total_malicious_users),
            "users_with_multiple_malicious_labels": users_with_multiple_mal_labels,
            "label_breakdown": label_summary,
            "label_neg1_vs_3_date_overlap": neg1_vs_3_overlap,
            "threat_intel_http_by_label": {
                k: {str(lbl): vals for lbl, vals in sorted(v.items())}
                for k, v in audit_by_label.items()
            },
        },
        "feature_audits": {
            "rolling_or_lag_column_matches": rolling_hits,
            "bytes_sensitivity_trust_column_matches": bytes_sens_trust_hits,
            "top_30_features_by_abs_binary_target_corr": top_target_corrs[:30],
            "key_feature_stats": key_feature_stats,
        },
        "split_candidates": split_candidates,
        "sample_records": {
            "columns_shown": sample_key_cols,
            "head_5": sample_head,
            "one_sample_per_malicious_label": {str(k): v for k, v in sorted(sample_malicious_by_label.items())},
        },
        "column_schema": column_schema,
    }

    summary = to_native(summary)

    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report_md = build_markdown_report(summary)
    with REPORT_MD_PATH.open("w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"Wrote {SUMMARY_JSON_PATH}")
    print(f"Wrote {REPORT_MD_PATH}")
    return summary


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def build_markdown_report(s: dict[str, Any]) -> str:
    meta = s["metadata"]
    dim = s["dimensions"]
    dq = s["data_quality"]
    red = s["redundancy_and_correlations"]
    tmp = s["temporal_analysis"]
    usr = s["user_analysis"]
    tgt = s["target_and_imbalance"]
    fa = s["feature_audits"]
    sc = s["split_candidates"]

    lines: list[str] = []
    lines.append("# SILENTLEAK — Phase 1 Exploratory Data Analysis Report (`dayr4.2.csv`)")
    lines.append("")
    lines.append(f"**Generated (UTC):** `{meta['generated_at_utc']}`  ")
    lines.append(f"**Source Dataset:** `{meta['relative_path']}` (preserved unchanged; `data/cert/r4.2/` ignored)  ")
    lines.append(f"**Scan Method:** Single-pass chunked read (`chunk_size = {meta['chunk_size']:,}`, {meta['chunks_processed']} chunks, {meta['scan_duration_seconds']:.2f} s)")
    lines.append("")

    # 1. Dataset Overview
    lines.append("## 1. Dataset Dimensions & File Metadata")
    lines.append("")
    lines.append(md_table(
        ["Metric", "Value"],
        [
            ["File Path", f"`{meta['dataset_path']}`"],
            ["File Size", f"{meta['file_size_bytes']:,} bytes ({meta['file_size_mib']} MiB / {meta['file_size_mb']} MB)"],
            ["Rows", f"{dim['rows']:,}"],
            ["Columns", f"{dim['columns']:,}"],
            ["Non-Numeric Columns", len(dim["non_numeric_columns"])],
            ["Observed Pandas Dtype Counts", ", ".join(f"`{k}`: {v}" for k, v in dim["dtype_counts"].items())],
            ["Binary (0/1) Columns", dim["binary_0_1_column_count"]],
            ["Columns With Negative Values", ", ".join(f"`{c}`" for c in dim["columns_with_negative_values"]) or "None"],
        ],
    ))
    lines.append("")

    # 2. Column Groups
    lines.append("## 2. Column Groups & Schema Structure")
    lines.append("")
    lines.append("Every column in `dayr4.2.csv` is numeric. Below is the complete structural breakdown by naming prefix/family (exact full schema with min/max/dtype/missing/constant flags for all columns is stored in `reports/eda_summary.json` under `column_schema`):")
    lines.append("")
    grp_rows = []
    for gname, ginfo in s["column_groups"].items():
        if ginfo["count"] == 0:
            continue
        sample = ", ".join(f"`{c}`" for c in ginfo["columns"][:8])
        if ginfo["count"] > 8:
            sample += f", ... (+{ginfo['count'] - 8} more)"
        grp_rows.append([f"`{gname}`", ginfo["count"], sample])
    lines.append(md_table(["Group", "Count", "Columns (preview)"], grp_rows))
    lines.append("")
    lines.append("### Feature Meanings & Documentation Status")
    lines.append("")
    lines.append("> **Evidence note:** No accompanying README or data dictionary exists inside `data/cert/`. Therefore, meanings below distinguish **directly verified from data** vs **inferred from column naming** vs **undocumented / opaque encodings**.")
    lines.append("")
    lines.append(md_table(
        ["Column(s)", "Evidence Status", "Interpretation / Caveat"],
        [
            ["`starttime`, `endtime`", "Verified in data", "Unix epoch seconds marking daily windows (duration analysis in Section 4)."],
            ["`user`", "Verified in data", f"Integer-encoded user identifier ({usr['unique_users']:,} unique IDs, range {usr['min_user_id']}–{usr['max_user_id']})."],
            ["`day`, `week`", "Verified in data", f"Numeric calendar indices (`day`: {tmp['day_range'][0]}–{tmp['day_range'][1]}, `week`: {tmp['week_range'][0]}–{tmp['week_range'][1]})."],
            ["`isweekday`, `isweekend`", "Verified in data", f"Binary indicators summing to 1. Mismatch vs UTC weekday from `starttime`: {tmp['isweekday_mismatch_vs_utc']} / {tmp['isweekend_mismatch_vs_utc']} rows (`starttime` hours in UTC are {tmp['unique_starttime_hours_utc']}, matching US Eastern midnight with DST transitions of 82,800s / 90,000s)."],
            ["`role`, `b_unit`, `f_unit`, `dept`, `team`", "Undocumented encoding", "Integer-encoded organizational categories without a lookup dictionary in this repo."],
            ["`ITAdmin`", "Inferred from name (binary)", "Binary 0/1 flag; presumably indicates IT Administrator role."],
            ["`O`, `C`, `E`, `A`, `N`", "Inferred from CERT r4.2 convention", "Static per-user numeric scores consistent with Big Five psychometric scores (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism)."],
            ["`n_*` / `workhour*` / `afterhour*`", "Verified algebraically", "Daily event counts split into work-hour and after-hour subsets (exact additive identities checked in Section 6)."],
            ["`*_n-pc0..pc3`", "Undocumented encoding", "Activity counts split across 4 PC categories (`pc0`–`pc3`); exact mapping (e.g., own PC vs shared vs supervisor vs other) is not documented in the CSV."],
            ["`*_n-disk0`, `*_n-disk1`", "Undocumented encoding", "File activity counts split across 2 disk/target codes (`disk0`, `disk1`); exact mapping (e.g., local vs removable USB drive) requires source pipeline confirmation."],
            ["`file_n_otherf`, `compf`, `phof`, `docf`, `txtf`, `exef`", "Inferred from name", "File counts by extension category (other, compressed, photo, document, text, executable). Exact extension lists are not stored in the CSV."],
            ["`file_mean_file_len`, `depth`, `nwords`", "Partially ambiguous", "Mean file string/path or content length, directory depth, and word count. **Not confirmed as file size in bytes** (see Section 8)."],
            ["`email_mean_email_size`", "Inferred from name", "Mean (not total) daily email size; unit is likely bytes per CERT raw schema, but unverified from CSV header alone."],
            ["`email_n-Xemail1`, `email_n-exbccmail1`", "Undocumented encoding", "Counts of emails triggering flag `Xemail1` / `exbccmail1` (likely external recipient and external BCC indicators)."],
            ["`http_n_otherf`, `socnetf`, `cloudf`, `jobf`, `leakf`, `hackf`", "Inferred from name", "HTTP visit counts by URL category (other, social network, cloud storage, job sites, leak/WikiLeaks-style sites, hacking sites). Domain categorization list is not included in the CSV."],
            ["`http_mean_url_len`, `url_depth`, `http_c_len`, `http_c_nwords`", "Inferred from name", "Mean URL length, path depth, HTTP content length, and HTTP content word count (averaged over events, not cumulative bytes)."],
            ["`insider`", "Verified target candidate", "Multi-value integer column (values & counts in Section 3). Meanings of non-zero scenario IDs are **not** embedded in the CSV."],
        ],
    ))
    lines.append("")

    # 3. Target Labels & Imbalance
    lines.append("## 3. Target Labels, Normal vs Malicious Distribution & Class Imbalance")
    lines.append("")
    lines.append(f"**Candidate label columns matched by name:** {', '.join(f'`{c}`' for c in tgt['candidate_label_columns']) or 'None'}")
    lines.append("")
    lines.append(f"- **Normal rows (`insider == 0`):** {tgt['normal_rows']:,} ({100.0 - tgt['malicious_pct']:.4f}%)")
    lines.append(f"- **Malicious rows (`insider != 0`):** {tgt['malicious_rows']:,} ({tgt['malicious_pct']:.4f}%)")
    lines.append(f"- **Imbalance ratio (normal : malicious):** **{tgt['imbalance_ratio_normal_to_malicious']:,.2f} : 1**")
    lines.append(f"- **Unique users with any non-zero `insider` label:** {tgt['total_unique_malicious_users']} (out of {usr['unique_users']:,} users)")
    lines.append(f"- **Users appearing under multiple non-zero labels:** {tgt['users_with_multiple_malicious_labels'] or 'None'}")
    lines.append("")
    lbl_rows = [
        [f"`{r['label']}`", f"{r['rows']:,}", f"{r['pct_of_total']:.5f}%", r["unique_users"], r["first_date_utc"], r["last_date_utc"]]
        for r in tgt["label_breakdown"]
    ]
    lines.append(md_table(["`insider` Value", "Rows", "% of Total", "Unique Users", "First Date (UTC)", "Last Date (UTC)"], lbl_rows))
    lines.append("")
    ov = tgt.get("label_neg1_vs_3_date_overlap") or {}
    if ov:
        lines.append(
            f"> **Notable `insider == -1` finding:** `insider == -1` ({len(ov['users_label_neg1'])} users: `{ov['users_label_neg1']}`) "
            f"shares **{ov['shared_dates']} / {ov['unique_dates_label_3']}** exact dates with `insider == 3` "
            f"({len(ov['users_label_3'])} users: `{ov['users_label_3']}`); `exact_date_set_match = {ov['exact_date_set_match']}`. "
            f"Verify against official CERT r4.2 `answers/` before deciding whether `-1` represents affected/compromised secondary accounts "
            f"(e.g., Scenario 3 supervisor accounts) or an alternate label flag. In evaluation, report metrics both **including** and **excluding** `-1`."
        )
        lines.append("")
    lines.append("> **Important caveat:** The CSV contains only numeric codes for `insider` and no legend. In the external CERT r4.2 literature, scenarios 1/2/3 correspond to distinct insider threat behaviors (e.g., data theft via removable media/WikiLeaks, job-seeking + USB exfiltration to a competitor, IT admin sabotage), **but those text descriptions are NOT present in `dayr4.2.csv` itself** and should be cross-checked against the official CERT r4.2 `answers/` metadata before assigning human-readable scenario names in the dashboard.")
    lines.append("")

    # 4. Temporal & User Structure
    lines.append("## 4. Temporal Information & User Identifiers")
    lines.append("")
    lines.append(md_table(
        ["Property", "Value"],
        [
            ["`starttime` Range (UTC)", f"`{tmp['starttime_min_utc']}` → `{tmp['starttime_max_utc']}`"],
            ["`endtime` Range (UTC)", f"`{tmp['endtime_min_utc']}` → `{tmp['endtime_max_utc']}`"],
            ["Total Span (days)", f"{tmp['total_span_days']:.2f}"],
            ["Unique `starttime` Values", f"{tmp['unique_starttime_values']:,}"],
            ["Unique `starttime` Hours (UTC)", str(tmp["unique_starttime_hours_utc"])],
            ["Unique `starttime` Minutes (UTC)", str(tmp["unique_starttime_minutes_utc"])],
            ["Window Durations (`endtime - starttime`, sec)", str(tmp["window_duration_seconds_counts"])],
            ["Globally Sorted by `starttime`?", f"{tmp['is_globally_sorted_by_starttime']} ({tmp['starttime_decreasing_transitions']} decreasing transitions)"],
            ["`isweekday` / `isweekend` Mismatch vs UTC", f"{tmp['isweekday_mismatch_vs_utc']:,} / {tmp['isweekend_mismatch_vs_utc']:,} rows"],
            ["Unique Users", f"{usr['unique_users']:,} (IDs {usr['min_user_id']}–{usr['max_user_id']})"],
            ["Records per User (min / median / mean / max)", f"{usr['records_per_user_min']} / {usr['records_per_user_median']:.1f} / {usr['records_per_user_mean']:.2f} / {usr['records_per_user_max']}"],
            ["Records per User (p10 / p90)", f"{usr['records_per_user_p10']:.1f} / {usr['records_per_user_p90']:.1f}"],
        ],
    ))
    lines.append("")
    lines.append("### Static User Attribute Stability Check")
    lines.append("")
    stab_rows = [[f"`{k}`", v["users_with_changing_value"]] for k, v in usr["static_attribute_stability"].items()]
    lines.append(md_table(["Attribute", "Users Whose Value Changes Over Time"], stab_rows))
    lines.append("")
    lines.append("### Monthly Distribution of Normal vs Malicious Rows")
    lines.append("")
    m_rows = [
        [
            m["month"],
            f"{m['total_rows']:,}",
            f"{m['normal_rows']:,}",
            f"{m['malicious_rows']:,}",
            f"{m['malicious_pct']:.4f}%",
            ", ".join(f"L{k}:{v}" for k, v in sorted(m["malicious_by_label"].items())) or "—",
        ]
        for m in tmp["monthly_distribution"]
    ]
    lines.append(md_table(["Month (UTC)", "Total", "Normal", "Malicious", "Malicious %", "By Label"], m_rows))
    lines.append("")

    # 5. Data Quality
    lines.append("## 5. Data Quality: Missing, Infinite, Duplicates & Constant Features")
    lines.append("")
    lines.append(md_table(
        ["Check", "Result"],
        [
            ["Total Missing (NaN/null) Cells", f"{dq['total_missing_cells']:,} ({len(dq['columns_with_missing'])} columns)"],
            ["Total Infinite (`+inf`/`-inf`) Cells", f"{dq['total_infinite_cells']:,} ({len(dq['columns_with_infinite'])} columns)"],
            ["Duplicate Full Rows (64-bit hash)", f"{dq['duplicate_full_rows_by_hash']:,}"],
            ["Duplicate `(user, starttime)` Keys", f"{dq['duplicate_user_starttime_keys']:,}"],
            ["Duplicate `(user, starttime, endtime)` Keys", f"{dq['duplicate_user_starttime_endtime_keys']:,}"],
            ["Exact Constant Columns (zero variance)", f"{dq['constant_column_count']} / {dim['columns']}"],
            ["Near-Constant Columns (≥99.9% zeros)", f"{dq['near_constant_99_9pct_zero_count']}"],
            ["Exact Duplicate Non-Constant Column Groups", f"{len(dq['exact_duplicate_non_constant_column_groups'])}"],
            ["Exact Duplicate Constant Column Groups", f"{dq['exact_duplicate_constant_column_group_count']}"],
        ],
    ))
    lines.append("")
    if dq["constant_columns"]:
        lines.append(f"**Constant columns ({len(dq['constant_columns'])}):** " + ", ".join(f"`{c}`" for c in dq["constant_columns"]))
        lines.append("")
    if dq["exact_duplicate_non_constant_column_groups"]:
        lines.append("**Exact duplicate non-constant column groups:**")
        for grp in dq["exact_duplicate_non_constant_column_groups"][:25]:
            lines.append("- " + ", ".join(f"`{c}`" for c in grp))
        if len(dq["exact_duplicate_non_constant_column_groups"]) > 25:
            lines.append(f"- ... (+{len(dq['exact_duplicate_non_constant_column_groups']) - 25} more groups in `eda_summary.json`)")
        lines.append("")
    if dq["near_constant_99_9pct_zero_columns"]:
        lines.append(f"**Near-constant columns (≥99.9% zeros, showing first 20 of {len(dq['near_constant_99_9pct_zero_columns'])}):**")
        nc_rows = [
            [f"`{x['column']}`", f"{x['zero_pct']:.4f}%", x["nonzero_count"], x["min"], x["max"]]
            for x in dq["near_constant_99_9pct_zero_columns"][:20]
        ]
        lines.append(md_table(["Column", "Zero %", "Non-zero Rows", "Min", "Max"], nc_rows))
        lines.append("")

    # 6. Redundancy & Algebraic Identities
    lines.append("## 6. Redundant Features & Algebraic Identities")
    lines.append("")
    lines.append(f"- **Active (non-constant, positive-std) columns evaluated for correlation:** {red['active_non_constant_columns_for_corr']}")
    lines.append(f"- **Pairs with |Pearson r| ≥ 0.95:** {red['pairs_abs_corr_ge_0_95']:,}")
    lines.append(f"- **Pairs with |Pearson r| ≥ 0.99:** {red['pairs_abs_corr_ge_0_99']:,}")
    lines.append("")
    id_rows = [
        [f"`{k}`", v["mismatches"], f"{v['max_diff']:.6g}"]
        for k, v in red["algebraic_identities"].items()
    ]
    lines.append("### Exact Additive Identity Verification")
    lines.append("")
    lines.append(md_table(["Identity Check", "Mismatched Rows", "Max Abs Diff"], id_rows))
    lines.append("")
    lines.append("> **Note:** All `workhour + afterhour` splits, PC splits, file-type splits, and HTTP-type splits sum **exactly** to their parent totals (0 mismatches). Two notable exceptions: `n_allact` exceeds `n_logon + n_usb + n_file + n_email + n_http` on every row (max diff 21 — likely additional event types such as logoff or USB disconnect included in `n_allact` but omitted as standalone count columns; unverified without raw logs), and `n_file` exceeds `file_n-disk0 + file_n-disk1` on 10,055 rows (max diff 6 — indicating an unrepresented disk/target category or unflagged file events).")
    lines.append("")
    if red["top_collinear_pairs_ge_0_99"]:
        lines.append("### Top Collinear Feature Pairs (|r| ≥ 0.99, sample of up to 25)")
        lines.append("")
        cp_rows = [[f"`{p['col_a']}`", f"`{p['col_b']}`", p["pearson_r"]] for p in red["top_collinear_pairs_ge_0_99"][:25]]
        lines.append(md_table(["Column A", "Column B", "Pearson r"], cp_rows))
        lines.append("")

    # 7. Existing Rolling-Window / Aggregated Features & Target Correlation / Leakage
    lines.append("## 7. Rolling-Window Audit & Data Leakage Risks")
    lines.append("")
    lines.append(f"**Columns matching rolling/lag/window/trend/z-score keywords:** {len(fa['rolling_or_lag_column_matches'])}")
    if fa["rolling_or_lag_column_matches"]:
        lines.append("Matches: " + ", ".join(f"`{c}`" for c in fa["rolling_or_lag_column_matches"]))
    else:
        lines.append("None found. All statistical features (`*_mean_*`, `n_*`) are **within-day single-row aggregations only** — there are **no pre-computed multi-day rolling windows, lags, or cumulative features** in `dayr4.2.csv`.")
    lines.append("")
    lines.append("### Potential Data Leakage & Identity-Memorization Risks")
    lines.append("")
    lines.append("1. **Target column (`insider`):** Must be strictly excluded from all model inputs and feature engineering.")
    lines.append("2. **Temporal identifiers (`starttime`, `endtime`, `day`, `week`):** Must be excluded as raw model features because malicious scenarios occur in specific calendar windows; tree-based models would memorize dates instead of learning behavior.")
    lines.append("3. **Static user identifiers & attributes (`user`, `role`, `b_unit`, `f_unit`, `dept`, `team`, `ITAdmin`, `O`, `C`, `E`, `A`, `N`):** With only " + str(tgt["total_unique_malicious_users"]) + " malicious users out of " + str(usr["unique_users"]) + ", static user-level attributes can act as quasi-identifiers enabling **identity memorization** rather than behavioral anomaly detection. Exclude `user` and be cautious (ablate!) before including org/personality columns.")
    lines.append("4. **Future-leakage in baselines & scaling:** Because `dayr4.2.csv` spans a fixed timeline with repeated observations per user, computing user baselines, scalers, PCA, or rolling windows across the full dataset before splitting leaks future information into historical records.")
    lines.append("5. **No directly label-derived feature columns detected**, though domain-tag counts like `http_n_leakf` / `http_n_hackf` show **extreme label exclusivity** (see breakdown below). Run a Phase 2 ablation **with and without** `http_*leakf*` / `http_*hackf*` so you verify true behavioral anomaly detection rather than domain-list shortcut memorization.")
    lines.append("")
    ti = tgt.get("threat_intel_http_by_label") or {}
    if ti:
        lines.append("### Threat-Intel-Like HTTP Category Exclusivity by `insider` Label")
        lines.append("")
        ti_rows = []
        for col_name, lbl_map in ti.items():
            parts = [f"L{k}: {v['nonzero_rows']}/{v['rows']}" for k, v in lbl_map.items() if v["nonzero_rows"] > 0]
            norm_nz = lbl_map.get("0", {}).get("nonzero_rows", 0)
            ti_rows.append([f"`{col_name}`", norm_nz, ", ".join(parts) or "None"])
        lines.append(md_table(["Feature", "Non-zero Normal Rows (`insider=0`)", "Non-zero Rows by Label (`nonzero/total`)"], ti_rows))
        lines.append("")
    lines.append("### Top 20 Features by |Point-Biserial Correlation| with Binary Target (`insider != 0`)")
    lines.append("")
    tc_rows = [
        [
            f"`{r['column']}`",
            r["point_biserial_binary_r"],
            r["pearson_raw_insider_r"],
            f"{r['mean_normal']:.4g}",
            f"{r['mean_malicious']:.4g}",
            f"{r['nonzero_pct_normal']:.2f}%",
            f"{r['nonzero_pct_malicious']:.2f}%",
        ]
        for r in fa["top_30_features_by_abs_binary_target_corr"][:20]
    ]
    lines.append(md_table(["Feature", "Binary r", "Raw `insider` r", "Mean (Normal)", "Mean (Mal.)", "Nonzero % (Normal)", "Nonzero % (Mal.)"], tc_rows))
    lines.append("")

    # 8. Key Feature Stats & Bytes/Sensitivity/Trust Audit
    lines.append("## 8. Bytes Transferred, File Sensitivity & Destination Trust Audit")
    lines.append("")
    lines.append(f"**Columns matching byte/size/len/vol/sens/trust/dest keywords:** {len(fa['bytes_sensitivity_trust_column_matches'])} total columns (mostly `*_len` and `email_*_size`).")
    lines.append("")
    lines.append(md_table(
        ["Requirement", "Present in `dayr4.2.csv`?", "Evidence & Recommended Prototype Handling"],
        [
            ["Actual transferred bytes (HTTP / USB / file copy)", "**NO** (partial proxy only)", "`email_mean_email_size` gives mean daily email size (likely bytes, not total sum). HTTP/file have only `*_mean_file_len`, `*_mean_http_c_len`, `*_mean_url_len`, `*_mean_file_nwords`, and counts — **no exact total bytes moved over USB/HTTP**. **Recommendation:** Add a separately labelled `simulated_transfer_bytes_est` metadata module in Phase 3/4 with explicit `[SIMULATED]` tags."],
            ["File sensitivity / classification labels", "**NO**", "Only coarse file-extension categories exist (`docf`, `txtf`, `compf`, `phof`, `exef`, `otherf`). No confidentiality/PII/IP tier exists. **Recommendation:** Create separately labelled simulated asset sensitivity metadata (`public`, `internal`, `confidential`, `restricted`) mapped deterministically to file-type ratios for exposure estimation demos."],
            ["Destination trust / domain reputation", "**NO**", "HTTP has coarse category counts (`socnetf`, `cloudf`, `jobf`, `leakf`, `hackf`, `otherf`), and email has `email_mean_n_exdes` / `email_n-Xemail1` / `email_n-exbccmail1`. No domain-level reputation or allowlist trust score exists. **Recommendation:** Add separately labelled simulated destination trust metadata derived strictly as a research prototype overlay, never presented as ground truth."],
        ],
    ))
    lines.append("")
    lines.append("### Selected Behavioral Feature Statistics (Normal vs Malicious)")
    lines.append("")
    kf_subset = [
        "n_allact", "n_afterhourallact", "n_logon", "n_afterhourlogon",
        "n_usb", "n_afterhourusb", "usb_mean_usb_dur",
        "n_file", "n_afterhourfile", "file_mean_file_len", "file_mean_file_nwords",
        "file_n-disk0", "file_n-disk1", "file_n_docf", "file_n_compf", "file_n_exef",
        "n_email", "n_afterhouremail", "email_mean_n_atts", "email_mean_n_exdes",
        "email_mean_email_size", "email_n-Xemail1", "email_n-exbccmail1",
        "n_http", "n_afterhourhttp", "http_mean_http_c_len",
        "http_n_cloudf", "http_n_jobf", "http_n_leakf", "http_n_hackf",
    ]
    kf_rows = []
    for kf in kf_subset:
        st = fa["key_feature_stats"].get(kf)
        if not st:
            continue
        kf_rows.append([
            f"`{kf}`",
            f"{st['min']:.4g}",
            f"{st['max']:.4g}",
            f"{st['mean']:.4g}",
            f"{st['mean_normal']:.4g}",
            f"{st['mean_malicious']:.4g}",
            f"{st['nonzero_pct']:.2f}%",
        ])
    lines.append(md_table(["Feature", "Min", "Max", "Overall Mean", "Mean (Normal)", "Mean (Mal.)", "Nonzero %"], kf_rows))
    lines.append("")

    # 9. Feature Mapping to SILENTLEAK Capabilities
    lines.append("## 9. Feature Mapping to SILENTLEAK Capabilities")
    lines.append("")
    lines.append(md_table(
        ["SILENTLEAK Capability", "Primary Available Features", "Notes / Gaps"],
        [
            ["Behavioral anomaly detection", "Daily counts & means across `logon`, `usb`, `file`, `email`, `http` (workhour + afterhour splits), minus constants/duplicates/leakage IDs.", "Prune constant and redundant sum/component duplicates before modeling."],
            ["Unusual file access", "`n_file`, `n_workhourfile`, `n_afterhourfile`, `file_n_docf`, `file_n_txtf`, `file_n_compf`, `file_n_phof`, `file_n_exef`, `file_n-disk0`, `file_n-disk1`, `file_mean_file_len`, `file_mean_file_depth`, `file_mean_file_nwords`.", "No filenames, paths, or sensitivity tiers — only daily aggregates."],
            ["After-hours activity detection", "`n_afterhourallact`, `n_afterhourlogon`, `n_afterhourusb`, `n_afterhourfile`, `n_afterhouremail`, `n_afterhourhttp`, plus derived after-hour ratios (`afterhour / total`).", "Also check `isweekend` interaction (note UTC mismatch caveat in Section 4)."],
            ["External data movement", "`n_usb`, `n_afterhourusb`, `usb_mean_usb_dur`, `email_mean_n_exdes`, `email_n-Xemail1`, `email_n-exbccmail1`, `email_mean_n_atts`, `email_mean_email_size`, `http_n_cloudf`, `http_n_leakf`, `http_n_hackf`, `http_n_socnetf`, `http_n_jobf`.", "No exact transferred bytes for USB/HTTP and no destination domains/trust scores."],
            ["Slow leak detection", "None pre-built — **must be engineered** chronologically per user using strictly causal expanding/rolling windows (7-day, 14-day, 30-day) over `n_usb`, `n_file`, `n_afterhourfile`, `email_mean_n_exdes * n_email`, `http_n_cloudf`, `http_n_leakf`.", "Use `shift(1)` / strictly past-only windows so current day never leaks into its own baseline."],
            ["Individual user baselines", "Grouped strictly by `user`, ordered by `starttime`, using causal expanding/rolling median & MAD (or mean & std) computed from `t < t_current` only.", "Handle cold-start users (<7 active days) via peer-group fallback computed from training period only."],
        ],
    ))
    lines.append("")

    # 10. Sample Records
    lines.append("## 10. Sample Records (Key Columns)")
    lines.append("")
    disp_cols = [c for c in ["starttime", "user", "day", "week", "isweekend", "n_allact", "n_logon", "n_usb", "n_file", "n_email", "n_http", "n_afterhourallact", "http_n_cloudf", "http_n_leakf", "insider"] if c in s["sample_records"]["columns_shown"]]
    h_rows = [[r.get(c) for c in disp_cols] for r in s["sample_records"]["head_5"]]
    lines.append("### First 5 Rows")
    lines.append("")
    lines.append(md_table([f"`{c}`" for c in disp_cols], h_rows))
    lines.append("")
    if s["sample_records"]["one_sample_per_malicious_label"]:
        lines.append("### One Sample Row per Non-Zero `insider` Label")
        lines.append("")
        sm_rows = [[lbl] + [row.get(c) for c in disp_cols] for lbl, row in s["sample_records"]["one_sample_per_malicious_label"].items()]
        lines.append(md_table(["label"] + [f"`{c}`" for c in disp_cols], sm_rows))
        lines.append("")

    # 11. Chronological Split Analysis & Recommendations
    lines.append("## 11. Leakage-Aware Chronological Split Strategy")
    lines.append("")
    lines.append(f"Because `starttime` provides reliable daily Unix timestamps spanning **{tmp['total_span_days']:.1f} days** (`{tmp['starttime_min_utc'][:10]}` to `{tmp['starttime_max_utc'][:10]}`), a **strict chronological split** is feasible and strongly recommended over random or stratified K-fold splitting.")
    lines.append("")
    for sname, sinfo in sc.items():
        lines.append(f"### Candidate: `{sname}`")
        lines.append(f"- Train `< {sinfo['train_end_exclusive_utc']} UTC` | Val `< {sinfo['val_end_exclusive_utc']} UTC` | Test `>= {sinfo['val_end_exclusive_utc']} UTC`")
        lines.append(f"- Unseen users in Val: **{sinfo['unseen_users_in_val']}** | Unseen users in Test: **{sinfo['unseen_users_in_test']}**")
        srows = [
            [
                part,
                f"{p['first_date_utc']} → {p['last_date_utc']}",
                f"{p['rows']:,} ({p['pct_rows']}%)",
                p["unique_users"],
                f"{p['malicious_rows']:,} ({p['malicious_pct']:.4f}%)",
                ", ".join(f"L{k}:{v}" for k, v in sorted(p["counts_by_label"].items()) if k != "0") or "None",
            ]
            for part, p in sinfo["splits"].items()
        ]
        lines.append(md_table(["Split", "Date Range (UTC)", "Rows", "Users", "Malicious Rows", "Malicious By Label"], srows))
        lines.append("")
    lines.append("**Recommended rule for all downstream phases:**")
    lines.append("1. Sort strictly by `['starttime', 'user']`.")
    lines.append("2. Verify from the candidate tables above that **every split has positive coverage across scenarios** (note if any label disappears in a later window — check `counts_by_label` above!).")
    lines.append("3. Fit all scalers, imputers, feature selectors, and anomaly models **on Train only**.")
    lines.append("4. Compute per-user rolling/expanding baselines **strictly causally (`shift(1)`, `t < t_i`)** so future activity never influences earlier scores.")
    lines.append("5. Additionally run a **user-disjoint robustness check** (group split on `user`) if evaluating whether a model generalizes to completely unseen insiders vs detecting new anomalies from known users.")
    lines.append("")

    # 12. Isolation Forest Strategy & Evaluation Metrics
    lines.append("## 12. Recommended Isolation Forest Strategy & Evaluation Metrics")
    lines.append("")
    lines.append("### Training Strategy")
    lines.append("- **Unsupervised training (zero label leakage):** Fit `IsolationForest` on the chronological **Train** period **without using `insider` labels**. Consider both:")
    lines.append("  1. **Contaminated-real baseline:** Fit on all Train rows (realistic unlabeled production setting, since malicious rate is ~" + f"{tgt['malicious_pct']:.3f}%).")
    lines.append("  2. **Clean-normal upper-bound comparison:** Fit on `insider == 0` Train rows only (diagnostic benchmark only, clearly marked).")
    lines.append("- **Feature representation:** Combine (a) pruned daily behavioral counts & after-hour ratios, (b) **strictly causal per-user z-scores / deviations** vs each user's prior baseline, and (c) **causal rolling 7d/14d/30d sums/trends** for slow-leak detection. Drop constant columns, exact duplicate columns, `insider`, raw timestamps, and `user` IDs.")
    lines.append("- **Scaling & skewness:** Log-transform heavy-tailed count/duration features (`np.log1p`) and fit `RobustScaler` on Train only (even though trees are monotonic-invariant, baseline deviations and downstream composite risk scoring benefit enormously).")
    lines.append("- **Hyperparameter tuning on Validation only:** Use `n_estimators` (200–400), `max_samples` (`256`–`1024` or fractional), `max_features` (`0.6`–`1.0`), and calibrate the **decision threshold** on the continuous `decision_function` score using the chronological **Validation** split rather than hard-coding `contamination`.")
    lines.append("- **Explainability:** Because `IsolationForest` outputs a single scalar score, pair it with **causal per-feature z-score contributions** and/or top deviating behavioral channels (file, USB, email, HTTP, after-hours) for explainable risk scoring.")
    lines.append("")
    lines.append("### Recommended Evaluation Metrics (Given Extreme Imbalance)")
    lines.append("Accuracy is meaningless here (predicting all-normal yields " + f"{100.0 - tgt['malicious_pct']:.4f}% accuracy with 0% detection). Report:")
    lines.append("- **PR-AUC (Average Precision):** Primary threshold-independent metric for extreme class imbalance.")
    lines.append("- **Precision, Recall, and F1-score** at calibrated alert thresholds (and report separately for overall binary detection and **per-`insider` scenario**).")
    lines.append("- **False-Positive Rate (FPR) & Alert Volume per Day:** Crucial operationally for SOC fatigue (e.g., Recall @ 1% FPR, Recall @ 0.5% FPR, and Precision@K / Recall@K top-K daily alerts).")
    lines.append("- **User-level & Event-level Detection Latency:** Whether each malicious user is flagged at least once before or during their active scenario window, and how many days after onset.")
    lines.append("")

    # 13. Limitations
    lines.append("## 13. Known Limitations")
    lines.append("")
    lines.append("1. No data dictionary accompanies `dayr4.2.csv`; `pc0..3`, `disk0..1`, `role`/`dept`/`team` integers, `Xemail1`/`exbccmail1`, and numeric `insider` scenario IDs are undocumented inside the CSV.")
    lines.append("2. Actual transferred bytes (HTTP/USB/file), file sensitivity/classification labels, and destination domain trust scores are **absent**.")
    lines.append("3. Pre-aggregated daily granularity obscures intra-day burst sequences and exact event order.")
    lines.append("4. `starttime` falls at `03:00` or `04:00` UTC with 23h/25h days (`82,800`s / `90,000`s) on DST transitions (consistent with a US Eastern midnight boundary), while `isweekday`/`isweekend` have 0 mismatches against UTC weekday.")
    lines.append("5. `data/cert/dayr4.2.csv` is synthetic benchmark data (CERT r4.2); findings should not be generalized directly to real enterprise telemetry without retraining and calibration.")
    lines.append("6. Unrelated `CICIDS2017` network data is **not** merged with CERT users because they come from separate environments and lack shared entity identifiers.")
    lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    run_eda()

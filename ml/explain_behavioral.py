"""
SILENTLEAK - Phase 3: Heuristic Behavioral Explanation Module

Generates human-readable behavioral evidence for flagged user-day records using
current values, strictly past-only personal baselines, and rolling calendar trends.

IMPORTANT HONESTY DISCLOSURE:
These explanations are **heuristic behavioral evidence indicators**, NOT
mathematically exact Isolation Forest tree-path / SHAP feature attributions,
and they do NOT confirm malicious intent or actual data exfiltration.
No transferred bytes, file sensitivity tiers, or destination trust scores are
fabricated.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ATTRIBUTION_METHOD = "heuristic_behavioral_evidence"
EXPLANATION_DISCLAIMER = (
    "Heuristic behavioral evidence derived from observed daily activity, strictly past-only "
    "personal baselines, and rolling calendar trends. NOT mathematically exact Isolation Forest "
    "feature attributions and NOT confirmation of malicious intent or data exfiltration."
)


def _safe_float(row: pd.Series | dict[str, Any], col: str, default: float = 0.0) -> float:
    val = row.get(col, default) if isinstance(row, dict) else (row[col] if col in row.index else default)
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def explain_record(
    row: pd.Series | dict[str, Any],
    top_k: int = 5,
    is_anomaly_alert: bool = False,
) -> dict[str, Any]:
    """
    Generate top_k ranked heuristic behavioral indicators for a single record.

    Evaluates:
    - Unusual USB activity
    - Increased file activity
    - After-hours / weekend activity
    - External email recipient activity
    - Unusual cloud / job website activity
    - Significant deviations from personal historical baselines (z-scores)
    - Increasing activity across rolling windows (7d vs 30d mean)
    """
    evidence: list[dict[str, Any]] = []

    def add_ev(
        indicator: str,
        category: str,
        current_value: float,
        baseline_value: float | None,
        strength: float,
        summary: str,
    ) -> None:
        if strength <= 0.0 or not np.isfinite(strength):
            return
        evidence.append({
            "indicator": indicator,
            "category": category,
            "current_value": round(float(current_value), 3),
            "baseline_value": round(float(baseline_value), 3) if baseline_value is not None else None,
            "deviation_score": round(float(strength), 3),
            "summary": summary,
            "attribution_method": ATTRIBUTION_METHOD,
        })

    # 1. Unusual USB activity
    n_usb = _safe_float(row, "n_usb")
    n_usb_mean = _safe_float(row, "n_usb_hist_mean")
    n_usb_z = _safe_float(row, "n_usb_zscore_hist")
    usb_dur = _safe_float(row, "usb_mean_usb_dur")
    usb_dur_mean = _safe_float(row, "usb_mean_usb_dur_hist_mean")
    usb_dur_z = _safe_float(row, "usb_mean_usb_dur_zscore_hist")
    if n_usb > 0 and n_usb_z >= 1.5:
        add_ev(
            "unusual_usb_count",
            "usb_activity",
            n_usb,
            n_usb_mean,
            n_usb_z,
            f"USB activity count ({n_usb:.0f}) is {n_usb_z:.1f}σ above personal prior mean ({n_usb_mean:.2f}).",
        )
    if usb_dur > 0 and usb_dur_z >= 1.5:
        add_ev(
            "unusual_usb_duration",
            "usb_activity",
            usb_dur,
            usb_dur_mean,
            usb_dur_z,
            f"Mean USB session duration ({usb_dur:.0f}s) is {usb_dur_z:.1f}σ above prior mean ({usb_dur_mean:.0f}s).",
        )
    if _safe_float(row, "usb_dur_invalid_flag") > 0.5:
        add_ev(
            "usb_invalid_duration_sentinel",
            "usb_activity",
            1.0,
            0.0,
            2.0,
            "Unpaired/unknown USB session duration sentinel (-1.0) observed in raw record (replaced by train median).",
        )

    # 2. Increased file activity
    n_file = _safe_float(row, "n_file")
    n_file_mean = _safe_float(row, "n_file_hist_mean")
    n_file_z = _safe_float(row, "n_file_zscore_hist")
    if n_file > 0 and n_file_z >= 1.5:
        add_ev(
            "increased_file_activity",
            "file_activity",
            n_file,
            n_file_mean,
            n_file_z,
            f"File event count ({n_file:.0f}) is {n_file_z:.1f}σ above personal prior mean ({n_file_mean:.2f}).",
        )
    f_doc = _safe_float(row, "file_n_docf")
    f_doc_mean = _safe_float(row, "file_n_docf_hist_mean")
    f_doc_z = _safe_float(row, "file_n_docf_zscore_hist")
    if f_doc > 0 and f_doc_z >= 1.5:
        add_ev(
            "increased_document_file_activity",
            "file_activity",
            f_doc,
            f_doc_mean,
            f_doc_z,
            f"Document file count ({f_doc:.0f}) is {f_doc_z:.1f}σ above prior mean ({f_doc_mean:.2f}); no sensitivity tier available.",
        )
    f_exe = _safe_float(row, "file_n_exef")
    if f_exe > 0:
        add_ev(
            "executable_file_activity",
            "file_activity",
            f_exe,
            0.0,
            1.5 + 0.5 * min(f_exe, 5.0),
            f"Observed {f_exe:.0f} executable file event(s) (rare signal).",
        )
    if _safe_float(row, "usb_file_coactivity") > 0.5 and (n_usb_z >= 1.0 or n_file_z >= 1.0):
        add_ev(
            "usb_file_same_day_coactivity",
            "file_activity",
            n_usb + n_file,
            n_usb_mean + n_file_mean,
            0.6 * (max(n_usb_z, 0.0) + max(n_file_z, 0.0)),
            f"Same-day USB ({n_usb:.0f}) and file ({n_file:.0f}) activity combined.",
        )

    # 3. After-hours & weekend activity
    aft_all = _safe_float(row, "n_afterhourallact")
    aft_all_mean = _safe_float(row, "n_afterhourallact_hist_mean")
    aft_all_z = _safe_float(row, "n_afterhourallact_zscore_hist")
    aft_ratio = _safe_float(row, "afterhour_ratio_allact")
    if aft_all > 0 and aft_all_z >= 1.5:
        add_ev(
            "elevated_after_hours_activity",
            "after_hours_activity",
            aft_all,
            aft_all_mean,
            aft_all_z,
            f"After-hours events ({aft_all:.0f}, {aft_ratio*100:.1f}% of day) are {aft_all_z:.1f}σ above prior mean ({aft_all_mean:.2f}).",
        )
    aft_usb = _safe_float(row, "n_afterhourusb")
    aft_usb_mean = _safe_float(row, "n_afterhourusb_hist_mean")
    aft_usb_z = _safe_float(row, "n_afterhourusb_zscore_hist")
    if aft_usb > 0 and aft_usb_z >= 1.5:
        add_ev(
            "after_hours_usb_activity",
            "after_hours_activity",
            aft_usb,
            aft_usb_mean,
            aft_usb_z,
            f"After-hours USB events ({aft_usb:.0f}) are {aft_usb_z:.1f}σ above prior mean ({aft_usb_mean:.2f}).",
        )
    aft_file = _safe_float(row, "n_afterhourfile")
    aft_file_mean = _safe_float(row, "n_afterhourfile_hist_mean")
    aft_file_z = _safe_float(row, "n_afterhourfile_zscore_hist")
    if aft_file > 0 and aft_file_z >= 1.5:
        add_ev(
            "after_hours_file_activity",
            "after_hours_activity",
            aft_file,
            aft_file_mean,
            aft_file_z,
            f"After-hours file events ({aft_file:.0f}) are {aft_file_z:.1f}σ above prior mean ({aft_file_mean:.2f}).",
        )
    wknd_aft = _safe_float(row, "weekend_afterhour_allact")
    if wknd_aft > 0 and aft_all_z >= 1.0:
        add_ev(
            "weekend_after_hours_activity",
            "after_hours_activity",
            wknd_aft,
            aft_all_mean,
            max(aft_all_z, 1.6),
            f"Weekend after-hours activity ({wknd_aft:.0f} events).",
        )

    # 4. External email recipient activity
    em_ext_share = _safe_float(row, "email_ext_recipient_share")
    em_exdes = _safe_float(row, "email_mean_n_exdes")
    em_att = _safe_float(row, "email_mean_n_atts")
    em_att_mean = _safe_float(row, "email_mean_n_atts_hist_mean")
    em_att_z = _safe_float(row, "email_mean_n_atts_zscore_hist")
    if em_att > 0 and em_att_z >= 1.5:
        add_ev(
            "elevated_email_attachments",
            "external_email",
            em_att,
            em_att_mean,
            em_att_z,
            f"Mean email attachments ({em_att:.2f}) is {em_att_z:.1f}σ above prior mean ({em_att_mean:.2f}).",
        )
    aft_exdes = _safe_float(row, "afterhouremail_mean_n_exdes")
    if aft_exdes > 0 and em_ext_share >= 0.5:
        add_ev(
            "after_hours_external_email",
            "external_email",
            aft_exdes,
            em_exdes,
            1.4 + min(aft_exdes * 0.3, 2.0),
            f"After-hours emails with mean {aft_exdes:.2f} external recipient(s) ({em_ext_share*100:.0f}% external share).",
        )

    # 5. Unusual cloud / job website activity
    cloud = _safe_float(row, "http_n_cloudf")
    cloud_mean = _safe_float(row, "http_n_cloudf_hist_mean")
    cloud_z = _safe_float(row, "http_n_cloudf_zscore_hist")
    if cloud > 0 and cloud_z >= 1.5:
        add_ev(
            "unusual_cloud_web_activity",
            "cloud_and_web",
            cloud,
            cloud_mean,
            cloud_z,
            f"Cloud-category HTTP visits ({cloud:.0f}) are {cloud_z:.1f}σ above prior mean ({cloud_mean:.2f}); no domain trust score available.",
        )
    job = _safe_float(row, "http_n_jobf")
    job_mean = _safe_float(row, "http_n_jobf_hist_mean")
    job_z = _safe_float(row, "http_n_jobf_zscore_hist")
    if job > 0 and job_z >= 1.5:
        add_ev(
            "unusual_job_site_activity",
            "cloud_and_web",
            job,
            job_mean,
            job_z,
            f"Job-site HTTP visits ({job:.0f}) are {job_z:.1f}σ above prior mean ({job_mean:.2f}).",
        )

    # 6. General personal baseline deviations (catch high-volume / logon shifts not already added)
    for col, label in [
        ("n_allact", "overall_activity_deviation"),
        ("n_logon", "logon_count_deviation"),
        ("n_email", "email_count_deviation"),
    ]:
        z = _safe_float(row, f"{col}_zscore_hist")
        if abs(z) >= 2.0:
            cur = _safe_float(row, col)
            mu = _safe_float(row, f"{col}_hist_mean")
            direction = "above" if z > 0 else "below"
            add_ev(
                label,
                "personal_baseline_deviation",
                cur,
                mu,
                abs(z),
                f"{col} ({cur:.1f}) is {abs(z):.1f}σ {direction} personal prior mean ({mu:.2f}).",
            )

    # 7. Rolling-window upward drift (7d mean vs 30d mean — slow-leak signal)
    for col, nice in [
        ("n_usb", "USB count"),
        ("n_afterhourusb", "after-hours USB count"),
        ("n_file", "file event count"),
        ("n_afterhourfile", "after-hours file count"),
        ("n_afterhourallact", "after-hours total events"),
        ("http_n_cloudf", "cloud HTTP visits"),
    ]:
        diff = _safe_float(row, f"{col}_roll_7v30_mean_diff")
        m30 = _safe_float(row, f"{col}_roll_30d_mean")
        m7 = _safe_float(row, f"{col}_roll_7d_mean")
        if diff > 0.0 and m7 >= max(m30 * 1.5, m30 + 0.5):
            rel = (diff / max(m30, 0.25))
            add_ev(
                f"rising_trend_{col}",
                "rolling_trend",
                m7,
                m30,
                min(rel, 10.0),
                f"Prior 7d mean {nice} ({m7:.2f}) increased vs prior 30d mean ({m30:.2f}, +{diff:.2f}/day).",
            )

    # Rank by deviation_score descending and return top_k
    evidence.sort(key=lambda x: x["deviation_score"], reverse=True)
    top = evidence[:top_k]

    if not top:
        if is_anomaly_alert:
            msg = "Anomaly signal exceeded alert threshold without a single dominant univariate threshold breach."
        else:
            msg = "No dominant univariate threshold breach observed; secondary anomaly signal did not trigger an alert."
        top = [{
            "indicator": "multivariate_profile_shift" if is_anomaly_alert else "no_dominant_deviation",
            "category": "general_anomaly" if is_anomaly_alert else "baseline_within_range",
            "current_value": round(_safe_float(row, "n_allact"), 2),
            "baseline_value": round(_safe_float(row, "n_allact_hist_mean"), 2),
            "deviation_score": 0.0,
            "summary": msg,
            "attribution_method": ATTRIBUTION_METHOD,
        }]

    return {
        "attribution_method": ATTRIBUTION_METHOD,
        "disclaimer": EXPLANATION_DISCLAIMER,
        "top_indicators": top,
        "primary_reason": top[0]["summary"],
    }


def explain_flagged_dataframe(
    df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    max_records: int | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """
    Generate heuristic explanations for flagged rows (sorted by anomaly score descending).
    Optionally cap at max_records to keep reports concise and fast.
    """
    s = np.asarray(scores, dtype=np.float64)
    flag_idxs = np.flatnonzero(s >= threshold)
    order = flag_idxs[np.argsort(-s[flag_idxs])]
    if max_records is not None:
        order = order[:max_records]

    results: list[dict[str, Any]] = []
    for idx in order:
        row = df.iloc[int(idx)]
        exp = explain_record(row, top_k=top_k)
        results.append({
            "row_index": int(idx),
            "user": int(row["user"]) if "user" in row.index else None,
            "starttime": int(row["starttime"]) if "starttime" in row.index else None,
            "insider": int(row["insider"]) if "insider" in row.index else None,
            "anomaly_score": round(float(s[int(idx)]), 6),
            **exp,
        })
    return results

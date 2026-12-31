"""
SILENTLEAK - Phase 4: Stateful Per-User Slow Leak Detection Engine

Detects persistent, low-volume, or gradually increasing suspicious behavior
across 7-day, 14-day, and 30-day calendar windows using strictly past-only
personal baselines.

Key guarantees:
- Strictly past-only baselines: current day and future days are NEVER included
  in the user's baseline mean, std, or prior rolling window.
- Distinguishes observed records from missing calendar days.
- Handles cold-start users, missing history, duplicate (user, date) records
  (idempotent), and out-of-order events safely.
- Uses channel-level grouping to avoid double-counting correlated sub-features.
- Consistently high-volume benign users stay low relative to their own baseline.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, insort
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "risk_config.json"

# Six interpretable, distinct signal groups (prevents double-counting sub-variants)
SIGNAL_SPECS: tuple[tuple[str, str], ...] = (
    ("file_activity", "n_file"),
    ("usb_activity", "n_usb"),
    ("external_email", "email_mean_n_atts"),
    ("cloud_web", "http_n_cloudf"),
    ("after_hours", "n_afterhourallact"),
)

# Minimum fallback scale when a user has zero prior std (flat history)
FALLBACK_SCALES: dict[str, float] = {
    "file_activity": 2.0,
    "usb_activity": 1.0,
    "external_email": 0.6,
    "cloud_web": 0.8,
    "after_hours": 4.0,
}


def _to_day_int(value: Any) -> int:
    """Convert date string, Timestamp, or Unix epoch seconds to integer ordinal day."""
    if isinstance(value, (int, np.integer)):
        if int(value) > 100_000_000:  # Unix epoch seconds
            return int(pd.Timestamp(int(value), unit="s", tz="UTC").to_pydatetime().date().toordinal())
        return int(value)
    return int(pd.Timestamp(value).date().toordinal())


def _safe_float(d: dict[str, Any], key: str, default: float = 0.0) -> float:
    val = d.get(key, default)
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


class SlowLeakDetector:
    """Stateful, per-user chronological slow-leak detector."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        sc = cfg["slow_leak"]
        self.windows: tuple[int, ...] = tuple(int(w) for w in sc["windows_days"])
        self.min_history: int = int(sc["min_history_obs"])
        self.z_threshold: float = float(sc["deviation_z_threshold"])
        self.sub_thr_sup_trigger: float = float(sc["sub_threshold_sup_score_trigger"])
        self.alert_threshold: float = float(sc["slow_leak_alert_threshold"])
        self.weights: dict[str, float] = dict(sc["component_weights"])

        # Phase 4B prioritization parameters (preserves original diagnostic slow_leak_score/alert)
        prio = sc.get("prioritization", {})
        self.watchlist_threshold: float = float(prio.get("watchlist_threshold", self.alert_threshold))
        self.actionable_threshold: float = float(prio.get("actionable_threshold", 70.0))
        self.min_obs_days_30d: int = int(prio.get("min_obs_days_30d", 10))
        self.min_elevated_days_7d: int = int(prio.get("min_elevated_days_7d", 2))
        self.min_corroborating_channels: int = int(prio.get("min_corroborating_channels", 2))
        self.min_persistence_score: float = float(prio.get("min_persistence_score", 55.0))

        # Per-user sorted event storage:
        # _user_days[user] = sorted list[int] of ordinal days
        # _user_events[user][day] = dict of extracted channel values + optional supervised score
        self._user_days: dict[str, list[int]] = {}
        self._user_events: dict[str, dict[int, dict[str, float]]] = {}
        self.duplicate_events_ignored: int = 0
        self.out_of_order_events_received: int = 0

    def reset(self) -> None:
        self._user_days.clear()
        self._user_events.clear()
        self.duplicate_events_ignored = 0
        self.out_of_order_events_received = 0

    def _extract_channels(self, event: dict[str, Any]) -> dict[str, float]:
        ch: dict[str, float] = {}
        for name, col in SIGNAL_SPECS:
            ch[name] = _safe_float(event, col, 0.0)
        # Keep optional after-hours sub-channel indicators for human-readable context
        ch["n_afterhourusb"] = _safe_float(event, "n_afterhourusb", 0.0)
        ch["n_afterhourfile"] = _safe_float(event, "n_afterhourfile", 0.0)
        ch["email_ext_recipient_share"] = _safe_float(event, "email_ext_recipient_share", 0.0)
        ch["supervised_threat_score"] = _safe_float(event, "supervised_threat_score", 0.0)
        return ch

    def _score_against_past(
        self,
        user_key: str,
        day_ord: int,
        cur_ch: dict[str, float],
        sup_threshold: float,
    ) -> dict[str, Any]:
        days_list = self._user_days.get(user_key, [])
        ev_map = self._user_events.get(user_key, {})

        # Strictly earlier index (never includes day_ord or future days!)
        prior_end = bisect_left(days_list, day_ord)
        prior_days = days_list[:prior_end]
        n_prior = len(prior_days)
        cold_start = n_prior < self.min_history

        # Build window stats distinguishing observed days vs missing calendar days
        window_stats: dict[str, dict[str, int]] = {}
        for w in self.windows:
            start_idx = bisect_left(prior_days, day_ord - w)
            obs_w = prior_end - start_idx
            window_stats[f"{w}d"] = {
                "window_days": w,
                "observed_days": obs_w,
                "missing_days": max(w - obs_w, 0),
                "elevated_days": 0,
            }

        if cold_start:
            return {
                "user": user_key,
                "day_ordinal": day_ord,
                "cold_start": True,
                "prior_observed_days": n_prior,
                "slow_leak_score": 0.0,
                "slow_leak_alert": False,
                "slow_leak_tier": "none",
                "actionable_slow_leak_alert": False,
                "corroborating_channels_count": 0,
                "prioritization_reasons": ["Insufficient user history (cold-start period)."],
                "persistence_score": 0.0,
                "cumulative_deviation_score": 0.0,
                "trend_score": 0.0,
                "window_stats": window_stats,
                "signals_triggered": [],
                "data_provenance": "heuristic_slow_leak_engine_strictly_past_only",
            }

        # Compute strictly past-only baseline mean & std for each channel
        channel_stats: dict[str, tuple[float, float]] = {}
        cur_z: dict[str, float] = {}
        for name, _ in SIGNAL_SPECS:
            hist_vals = [ev_map[d][name] for d in prior_days]
            mu = float(np.mean(hist_vals))
            sd = float(np.std(hist_vals, ddof=1)) if n_prior >= 2 else 0.0
            safe_sd = sd if sd > 1e-6 else FALLBACK_SCALES[name]
            channel_stats[name] = (mu, safe_sd)
            cur_z[name] = max(-5.0, min(15.0, (cur_ch[name] - mu) / safe_sd))

        # Examine each prior observed day inside the 30-day window (for persistence & cumulative deviation)
        # Note: use the baseline computed from ALL prior_days before day_ord (never current day!)
        # Actually for strict past-day comparison inside the window, compare each prior day against
        # the expanding baseline BEFORE that day when n_before >= min_history, else the initial mean.
        max_w = max(self.windows)
        win30_start = bisect_left(prior_days, day_ord - max_w)
        elevated_days_by_w: dict[int, int] = {w: 0 for w in self.windows}
        cum_pos_dev = 0.0

        # Pre-compute prefix sums over prior_days for exact strictly-prior per-day baselines (O(m))
        pref_sum: dict[str, np.ndarray] = {}
        pref_sq: dict[str, np.ndarray] = {}
        for name, _ in SIGNAL_SPECS:
            arr = np.array([ev_map[d][name] for d in prior_days], dtype=np.float64)
            x0 = arr[0]
            xs = arr - x0
            ps = np.zeros(n_prior + 1, dtype=np.float64)
            psq = np.zeros(n_prior + 1, dtype=np.float64)
            ps[1:] = np.cumsum(xs)
            psq[1:] = np.cumsum(xs * xs)
            pref_sum[name] = (x0, ps)  # type: ignore[assignment]
            pref_sq[name] = psq

        for j in range(win30_start, prior_end):
            dj = prior_days[j]
            ev_j = ev_map[dj]
            day_dev_sum = 0.0
            n_ch_elev = 0

            if j >= self.min_history:
                for name, _ in SIGNAL_SPECS:
                    x0, ps = pref_sum[name]  # type: ignore[misc]
                    psq = pref_sq[name]
                    mu_j = x0 + ps[j] / j
                    var_j = max((psq[j] - (ps[j] * ps[j]) / j) / (j - 1), 0.0)
                    sd_j = math.sqrt(var_j)
                    safe_sd_j = sd_j if sd_j > 1e-6 else FALLBACK_SCALES[name]
                    zj = (ev_j[name] - mu_j) / safe_sd_j
                    if zj >= self.z_threshold:
                        n_ch_elev += 1
                        day_dev_sum += min(zj - self.z_threshold + 0.5, 4.0)

            sup_j = ev_j["supervised_threat_score"]
            sub_thr_hit = (sup_j >= self.sub_thr_sup_trigger) and (sup_j < sup_threshold)
            is_elevated = (n_ch_elev >= 1) or sub_thr_hit
            if is_elevated:
                for w in self.windows:
                    if dj >= day_ord - w:
                        elevated_days_by_w[w] += 1
                cum_pos_dev += day_dev_sum + (1.5 if sub_thr_hit else 0.0)

        for w in self.windows:
            window_stats[f"{w}d"]["elevated_days"] = elevated_days_by_w[w]

        # 1. Persistence score (0-100): weighted share of observed days showing deviations
        p_parts = []
        for w, wt in ((7, 0.45), (14, 0.30), (30, 0.25)):
            obs_w = window_stats[f"{w}d"]["observed_days"]
            if obs_w >= 2:
                frac = elevated_days_by_w[w] / obs_w
                # Dampen small sample noise (requires at least 2 elevated days for strong persistence)
                damp = 1.0 if elevated_days_by_w[w] >= 2 else 0.35
                p_parts.append(wt * min(frac * 1.4, 1.0) * damp * 100.0)
        persistence_score = min(100.0, sum(p_parts))

        # 2. Cumulative deviation score (0-100): caps gentle persistent buildup across 30d window
        # Single isolated day is capped strongly via elevated_days check
        n_elev_30 = elevated_days_by_w[30]
        if n_elev_30 <= 1:
            cum_score = min(20.0, cum_pos_dev * 4.0)
        else:
            cum_score = min(100.0, (cum_pos_dev / 16.0) * 100.0)

        # 3. Trend score (0-100): upward drift comparing recent 7d observed mean vs prior 30d mean
        trend_signals: list[str] = []
        trend_strengths: list[float] = []
        idx_7 = bisect_left(prior_days, day_ord - 7)
        obs_7 = prior_days[idx_7:]
        obs_30 = prior_days[win30_start:]

        if len(obs_7) >= 2 and len(obs_30) >= 5:
            for name, _ in SIGNAL_SPECS:
                m7 = float(np.mean([ev_map[d][name] for d in obs_7]))
                m30 = float(np.mean([ev_map[d][name] for d in obs_30]))
                _, safe_sd = channel_stats[name]
                drift_z = (m7 - m30) / safe_sd
                if drift_z > 0.35 and m7 > m30:
                    trend_strengths.append(min(drift_z / 2.0, 1.0))
                    trend_signals.append(
                        f"Rising 7d vs 30d trend in {name}: prior 7d mean={m7:.2f} vs prior 30d mean={m30:.2f} (+{drift_z:.2f}σ)."
                    )
        trend_score = min(100.0, (sum(trend_strengths) / 2.0) * 100.0) if trend_strengths else 0.0

        # Weighted composite slow-leak score (0-100)
        raw_total = (
            self.weights["persistence"] * persistence_score
            + self.weights["cumulative_deviation"] * cum_score
            + self.weights["trend"] * trend_score
        )
        slow_leak_score = round(max(0.0, min(100.0, raw_total)), 2)

        # Count independent channels showing elevated signal (current z, rising trend, or sub-thr sup)
        signals_triggered: list[str] = []
        corroborating_channels: list[str] = []
        for name, _ in SIGNAL_SPECS:
            mu, _ = channel_stats[name]
            if cur_z[name] >= self.z_threshold:
                signals_triggered.append(
                    f"Current {name}={cur_ch[name]:.2f} vs prior mean={mu:.2f} ({cur_z[name]:.1f}σ)."
                )
                corroborating_channels.append(name)
        for ts_msg in trend_signals:
            signals_triggered.append(ts_msg)
            # Extract channel name from "Rising 7d vs 30d trend in {name}: ..."
            parts = ts_msg.split(" in ")
            if len(parts) > 1:
                ch_n = parts[1].split(":")[0].strip()
                if ch_n not in corroborating_channels:
                    corroborating_channels.append(ch_n)
        if cur_ch["supervised_threat_score"] >= self.sub_thr_sup_trigger:
            corroborating_channels.append("sub_threshold_supervised_signal")

        n_corr = len(corroborating_channels)
        obs_30d = window_stats["30d"]["observed_days"]
        elev_7d = window_stats["7d"]["elevated_days"]

        # Phase 4B prioritization tier (separates low-confidence watchlist from actionable alerts)
        prio_reasons: list[str] = []
        if slow_leak_score < self.watchlist_threshold:
            slow_leak_tier = "none"
            actionable_alert = False
        else:
            checks_ok = True
            if slow_leak_score < self.actionable_threshold:
                checks_ok = False
                prio_reasons.append(f"Score {slow_leak_score:.1f} below actionable threshold {self.actionable_threshold:.1f}.")
            if obs_30d < self.min_obs_days_30d:
                checks_ok = False
                prio_reasons.append(f"30d history coverage ({obs_30d}d) below minimum {self.min_obs_days_30d}d.")
            if elev_7d < self.min_elevated_days_7d:
                checks_ok = False
                prio_reasons.append(f"Elevated days in 7d ({elev_7d}) below minimum {self.min_elevated_days_7d}.")
            if n_corr < self.min_corroborating_channels:
                checks_ok = False
                prio_reasons.append(
                    f"Only {n_corr} independent corroborating channel(s) (< {self.min_corroborating_channels}); held as watchlist."
                )
            if persistence_score < self.min_persistence_score:
                checks_ok = False
                prio_reasons.append(
                    f"Persistence {persistence_score:.1f} below minimum {self.min_persistence_score:.1f}."
                )

            if checks_ok:
                slow_leak_tier = "actionable_alert"
                actionable_alert = True
                prio_reasons.append(
                    f"Actionable persistent slow-leak pattern corroborated across {n_corr} independent signals: "
                    + ", ".join(corroborating_channels) + "."
                )
            else:
                slow_leak_tier = "watchlist_low_confidence"
                actionable_alert = False

        if elevated_days_by_w[30] >= 3:
            signals_triggered.append(
                f"Repeated elevated days: {elevated_days_by_w[7]}/{window_stats['7d']['observed_days']} (7d), "
                f"{elevated_days_by_w[30]}/{window_stats['30d']['observed_days']} (30d)."
            )

        return {
            "user": user_key,
            "day_ordinal": day_ord,
            "cold_start": False,
            "prior_observed_days": n_prior,
            "slow_leak_score": slow_leak_score,
            "slow_leak_alert": slow_leak_score >= self.alert_threshold,
            "slow_leak_tier": slow_leak_tier,
            "actionable_slow_leak_alert": actionable_alert,
            "corroborating_channels_count": n_corr,
            "prioritization_reasons": prio_reasons,
            "persistence_score": round(persistence_score, 2),
            "cumulative_deviation_score": round(cum_score, 2),
            "trend_score": round(trend_score, 2),
            "window_stats": window_stats,
            "signals_triggered": signals_triggered,
            "data_provenance": "heuristic_slow_leak_engine_strictly_past_only",
        }

    def process_event(
        self,
        event: dict[str, Any],
        sup_threshold: float = 0.878471754654931,
    ) -> dict[str, Any]:
        """
        Process a single user-day event. Handles duplicates idempotently and
        out-of-order events safely (score always uses strictly earlier days only).
        """
        user_key = str(event["user"])
        day_ord = _to_day_int(event["starttime"] if "starttime" in event else event["date"])
        cur_ch = self._extract_channels(event)

        days_list = self._user_days.setdefault(user_key, [])
        ev_map = self._user_events.setdefault(user_key, {})

        is_duplicate = day_ord in ev_map
        if is_duplicate:
            self.duplicate_events_ignored += 1
            result = self._score_against_past(user_key, day_ord, ev_map[day_ord], sup_threshold)
            result["duplicate_ignored"] = True
            return result

        if days_list and day_ord < days_list[-1]:
            self.out_of_order_events_received += 1

        result = self._score_against_past(user_key, day_ord, cur_ch, sup_threshold)
        result["duplicate_ignored"] = False

        # Insert into user's sorted state AFTER scoring (current day never in its own baseline!)
        insort(days_list, day_ord)
        ev_map[day_ord] = cur_ch
        return result

    def process_dataframe(
        self,
        df: pd.DataFrame,
        sup_scores: np.ndarray | None = None,
        sup_threshold: float = 0.878471754654931,
    ) -> pd.DataFrame:
        """
        Process a DataFrame chronologically per user and return aligned slow-leak results.
        """
        work = df.copy().reset_index(drop=True)
        if sup_scores is not None:
            work["supervised_threat_score"] = np.asarray(sup_scores, dtype=np.float64)

        work["_orig_idx"] = np.arange(len(work))
        work["_day_ord"] = work["starttime"].map(_to_day_int)
        work = work.sort_values(["user", "_day_ord"], kind="mergesort")

        cols_needed = ["user", "starttime", "_orig_idx", "_day_ord"] + [
            c for _, c in SIGNAL_SPECS if c in work.columns
        ] + [
            c for c in ("n_afterhourusb", "n_afterhourfile", "email_ext_recipient_share", "supervised_threat_score")
            if c in work.columns
        ]

        out_rows: list[dict[str, Any]] = []
        for rec in work[cols_needed].to_dict(orient="records"):
            res = self.process_event(rec, sup_threshold=sup_threshold)
            out_rows.append({
                "_orig_idx": rec["_orig_idx"],
                "slow_leak_score": res["slow_leak_score"],
                "slow_leak_alert": res["slow_leak_alert"],
                "slow_leak_tier": res["slow_leak_tier"],
                "actionable_slow_leak_alert": res["actionable_slow_leak_alert"],
                "corroborating_channels_count": res["corroborating_channels_count"],
                "persistence_score": res["persistence_score"],
                "cumulative_deviation_score": res["cumulative_deviation_score"],
                "trend_score": res["trend_score"],
                "slow_leak_cold_start": res["cold_start"],
                "obs_days_7d": res["window_stats"]["7d"]["observed_days"],
                "elevated_days_7d": res["window_stats"]["7d"]["elevated_days"],
                "obs_days_30d": res["window_stats"]["30d"]["observed_days"],
                "elevated_days_30d": res["window_stats"]["30d"]["elevated_days"],
            })

        return pd.DataFrame(out_rows).sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)

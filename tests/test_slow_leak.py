"""
SILENTLEAK - Phase 4 Automated Tests: Stateful Slow Leak Detection Engine
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.slow_leak import SlowLeakDetector


def _ev(user: str, day_num: int, n_file: float = 2.0, n_usb: float = 0.0,
        email_att: float = 0.2, cloud: float = 0.0, aft: float = 3.0, sup: float = 0.01) -> dict:
    # Base day: 2011-01-01 + day_num
    ts = 1293854400 + day_num * 86400
    return {
        "user": user,
        "starttime": ts,
        "n_file": n_file,
        "n_usb": n_usb,
        "email_mean_n_atts": email_att,
        "http_n_cloudf": cloud,
        "n_afterhourallact": aft,
        "supervised_threat_score": sup,
    }


def test_cold_start_and_missing_calendar_days() -> None:
    det = SlowLeakDetector()
    # First 5 observations must be flagged cold_start=True with score 0
    for d in range(5):
        r = det.process_event(_ev("u1", d))
        assert r["cold_start"] is True
        assert r["slow_leak_score"] == 0.0

    # Jump over 3 missing days (add day 8; prior days are 0..4 => 5 obs in 30d, 4 obs in 7d [1..7])
    r8 = det.process_event(_ev("u1", 8))
    assert r8["cold_start"] is False
    assert r8["window_stats"]["7d"]["observed_days"] == 4
    assert r8["window_stats"]["7d"]["missing_days"] == 3
    assert r8["window_stats"]["30d"]["observed_days"] == 5
    assert r8["window_stats"]["30d"]["missing_days"] == 25


def test_duplicate_events_are_idempotent() -> None:
    det = SlowLeakDetector()
    for d in range(6):
        det.process_event(_ev("u1", d))
    r1 = det.process_event(_ev("u1", 6, n_file=10.0, n_usb=3.0))
    r2 = det.process_event(_ev("u1", 6, n_file=999.0, n_usb=999.0))  # duplicate day
    assert r2["duplicate_ignored"] is True
    assert r2["slow_leak_score"] == r1["slow_leak_score"]
    assert det.duplicate_events_ignored == 1


def test_out_of_order_event_uses_strictly_earlier_history_only() -> None:
    det = SlowLeakDetector()
    # Insert days 0..4, then day 10 (spike!), then insert day 6 out of order
    for d in range(5):
        det.process_event(_ev("u1", d, n_file=2.0))
    det.process_event(_ev("u1", 10, n_file=500.0, n_usb=50.0, cloud=50.0))  # future!
    r6 = det.process_event(_ev("u1", 6, n_file=2.0))
    assert det.out_of_order_events_received == 1
    assert r6["prior_observed_days"] == 5
    # Day 6 must NOT see day 10's massive spike in its score or window
    assert r6["slow_leak_score"] == 0.0
    assert r6["window_stats"]["30d"]["elevated_days"] == 0


def test_gradual_ramp_scores_higher_than_normal_and_benign_high_volume() -> None:
    # 1. Normal steady user
    d_norm = SlowLeakDetector()
    last_norm = None
    for d in range(25):
        last_norm = d_norm.process_event(_ev("norm", d, n_file=2.0 + (d % 2), aft=4.0))

    # 2. Consistently high-volume benign user (should NOT look like a slow leak!)
    d_hv = SlowLeakDetector()
    last_hv = None
    for d in range(25):
        last_hv = d_hv.process_event(_ev("power", d, n_file=30.0 + (d % 3), n_usb=3.0, aft=18.0))

    # 3. Gradual low-volume exfiltration (sub-threshold supervised scores + rising channels)
    d_leak = SlowLeakDetector()
    for d in range(12):
        d_leak.process_event(_ev("leaker", d, n_file=2.0, n_usb=0.0, cloud=0.0, aft=3.0, sup=0.01))
    last_leak = None
    for k in range(13):
        last_leak = d_leak.process_event(_ev(
            "leaker", 12 + k,
            n_file=4.0 + k * 0.9,
            n_usb=1.0 + (k // 4),
            cloud=1.0 + (k // 3),
            aft=7.0 + k * 1.2,
            sup=0.22 + k * 0.02,  # stays BELOW frozen supervised threshold 0.8785!
        ))

    assert last_norm is not None and last_hv is not None and last_leak is not None
    assert last_norm["slow_leak_score"] < 20.0
    assert last_hv["slow_leak_score"] < 20.0
    assert last_leak["slow_leak_score"] > last_norm["slow_leak_score"] + 30.0
    assert last_leak["slow_leak_score"] > last_hv["slow_leak_score"] + 30.0
    assert last_leak["slow_leak_alert"] is True
    assert last_leak["trend_score"] > 0.0
    assert last_leak["persistence_score"] > 0.0

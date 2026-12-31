"""Singleton model and engine registry loaded ONCE at application startup."""

from __future__ import annotations

import json
import math
import threading
from typing import Any

from backend import config
from engine.exposure_estimator import ExposureEstimator
from engine.response_engine import ResponseEngine
from engine.risk_engine import RiskEngine
from engine.slow_leak import SlowLeakDetector
from ml.behavioral_inference import BehavioralInferenceService


class ModelRegistry:
    """Holds loaded ML models, engines, session-isolated slow-leak detectors, and cached metrics."""

    def __init__(self) -> None:
        self.inference: BehavioralInferenceService | None = None
        self.exposure: ExposureEstimator | None = None
        self.risk: RiskEngine | None = None
        self.response: ResponseEngine | None = None
        self.normal_template: dict[str, Any] = {}
        self.metrics_cache: dict[str, Any] = {}
        self._detectors: dict[str, SlowLeakDetector] = {}
        self._lock = threading.Lock()
        self.ready: bool = False
        self.load_error: str | None = None

    def load(self) -> None:
        try:
            self.inference = BehavioralInferenceService()
            self.exposure = ExposureEstimator(config.RISK_CONFIG_PATH)
            self.risk = RiskEngine(config.RISK_CONFIG_PATH)
            self.response = ResponseEngine()

            # Frozen aggregate of normal validation rows, without dataset records.
            template = json.loads((config.CONFIG_DIR / "normal_template.json").read_text(encoding="utf-8"))
            required = set(self.inference.sup_features) | set(self.inference.if_features)
            if not required.issubset(template) or not all(math.isfinite(template[k]) for k in required):
                raise ValueError("Missing or invalid demo template features")
            self.normal_template = template

            # Cache sanitized benchmark metrics (NO internal file paths!)
            self.metrics_cache = self._load_sanitized_metrics()
            self.ready = True
            self.load_error = None
        except Exception as exc:
            self.ready = False
            self.load_error = str(exc)
            raise

    def get_detector(self, session_id: str) -> SlowLeakDetector:
        with self._lock:
            det = self._detectors.get(session_id)
            if det is None:
                det = SlowLeakDetector(config.RISK_CONFIG_PATH)
                self._detectors[session_id] = det
            return det

    def reset_detector(self, session_id: str) -> None:
        with self._lock:
            self._detectors.pop(session_id, None)

    def _load_sanitized_metrics(self) -> dict[str, Any]:
        p3 = json.loads(config.PHASE3_METRICS_PATH.read_text(encoding="utf-8"))
        p3b = json.loads(config.PHASE3B_METRICS_PATH.read_text(encoding="utf-8"))
        p4b = json.loads(config.PHASE4B_METRICS_PATH.read_text(encoding="utf-8"))
        return {
            "primary_model": {
                "model_name": p3b["selected_phase3b"]["label"],
                "deployment_kind": p3b["selected_phase3b"]["kind"],
                "feature_count": self.inference.sup_meta["feature_count"] if self.inference else 179,
                "frozen_threshold": p3b["selected_phase3b"]["threshold"],
                "score_direction": "higher_is_more_suspicious",
                "hybrid_fusion_used_as_primary": False,
                "validation_primary": p3b["selected_validation_primary"],
                "reused_test_benchmark_primary": p3b["selected_reused_test_primary"],
                "reused_test_benchmark_sensitivity_incl_neg1": p3b["selected_reused_test_sensitivity_incl_neg1"],
                "development_cv": p3b["development_cv_summaries"],
            },
            "secondary_anomaly_model": {
                "model_name": p3["selected_model"]["name"],
                "feature_count": p3["selected_model"]["n_features"],
                "frozen_threshold": p3["selected_model"]["frozen_threshold"],
                "validation_primary": p3["validation"]["selected_model_practical"],
                "reused_test_benchmark_primary": p3["test_frozen"]["primary_excluding_neg1"],
            },
            "slow_leak_policies": {
                "validation": p4b["slow_leak_policies_validation"],
                "reused_test_benchmark": p4b["slow_leak_policies_reused_test"],
            },
            "limitations": [
                "The original CERT test.parquet was already inspected in Phase 3; Phase 3B/4B test metrics represent a REUSED BENCHMARK, not a fresh independent final test.",
                "Scores are uncalibrated ranking signals from synthetic CERT r4.2 insider scenarios, NOT calibrated probabilities of data theft.",
                "User-group-disjoint 5-fold CV PR-AUC (0.8182) is lower than chronological validation PR-AUC (0.9510) because some insider=2 users recur across splits.",
                "Contextual metadata (file sensitivity, transfer bytes, destination trust, device trust, and external network alerts) is SIMULATED.",
                "External attacker detection and live network intrusion ML (CICIDS2017) are not yet integrated in this phase.",
            ],
            "prototype_notice": "Local research prototype — unauthenticated by default, simulation-only response actions.",
        }

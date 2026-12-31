"""
SILENTLEAK - Phase 4: Reusable Behavioral Inference Service

Loads the selected Phase 3B standalone HistGradientBoostingClassifier (primary)
and the preserved Phase 3 Isolation Forest (secondary anomaly signal).

Guarantees:
- Exact feature order validation against saved metadata JSON
- Raises ValueError if any required feature is missing or non-finite
  (NEVER silently replaces missing required features with zeros)
- Uses the exact frozen validation-calibrated threshold (0.878471754654931)
- Keeps supervised threat score and Isolation Forest anomaly score separate
- Does NOT describe scores as calibrated probabilities of data theft
- Does NOT use hybrid quantile-clipped fusion as the primary classifier
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.explain_behavioral import explain_record

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_SUP_MODEL = MODELS_DIR / "supervised_behavioral.joblib"
DEFAULT_SUP_META = MODELS_DIR / "supervised_metadata.json"
DEFAULT_IF_MODEL = MODELS_DIR / "isolation_forest.joblib"
DEFAULT_IF_META = MODELS_DIR / "behavioral_model_metadata.json"
DEFAULT_HYBRID_META = MODELS_DIR / "hybrid_metadata.json"


class BehavioralInferenceService:
    """Reusable inference wrapper for Phase 3B supervised + Phase 3 IF models."""

    def __init__(
        self,
        sup_model_path: Path = DEFAULT_SUP_MODEL,
        sup_meta_path: Path = DEFAULT_SUP_META,
        if_model_path: Path = DEFAULT_IF_MODEL,
        if_meta_path: Path = DEFAULT_IF_META,
        hybrid_meta_path: Path = DEFAULT_HYBRID_META,
    ) -> None:
        self.sup_model = joblib.load(sup_model_path)
        self.sup_meta = json.loads(Path(sup_meta_path).read_text(encoding="utf-8"))
        self.if_model = joblib.load(if_model_path)
        self.if_meta = json.loads(Path(if_meta_path).read_text(encoding="utf-8"))
        self.hybrid_meta = json.loads(Path(hybrid_meta_path).read_text(encoding="utf-8"))

        self.sup_features: list[str] = list(self.sup_meta["feature_order"])
        self.if_features: list[str] = list(self.if_meta["feature_order"])
        self.frozen_threshold: float = float(self.hybrid_meta["operating_threshold"])
        self.if_scaler: dict[str, float] = dict(
            self.hybrid_meta["train_only_score_normalizers"]["if_quantile_minmax"]
        )

        # Sanity validation at load time
        if getattr(self.sup_model, "n_features_in_", len(self.sup_features)) != len(self.sup_features):
            raise ValueError("Supervised model feature count mismatch with metadata!")
        if getattr(self.if_model, "n_features_in_", len(self.if_features)) != len(self.if_features):
            raise ValueError("Isolation Forest feature count mismatch with metadata!")

    def _validate_and_extract(self, df: pd.DataFrame, cols: list[str], label: str) -> np.ndarray:
        missing = [c for c in cols if c not in df.columns]
        if missing:
            preview = missing[:10]
            suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
            raise ValueError(
                f"Missing {len(missing)} required feature(s) for {label}: {preview}{suffix}. "
                "Refusing to substitute arbitrary zeros."
            )
        X = df[cols].to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(X).all():
            n_bad = int(np.sum(~np.isfinite(X)))
            raise ValueError(
                f"Found {n_bad} non-finite (NaN/inf) value(s) in required features for {label}."
            )
        return X

    def predict_batch(self, df: pd.DataFrame, include_explanations: bool = False) -> list[dict[str, Any]]:
        """Score a DataFrame of engineered behavioral feature rows."""
        if len(df) == 0:
            return []

        X_sup = self._validate_and_extract(df, self.sup_features, "supervised_behavioral")
        X_if = self._validate_and_extract(df, self.if_features, "isolation_forest")

        sup_scores = self.sup_model.predict_proba(X_sup)[:, 1].astype(np.float64)
        if_raw = (-self.if_model.decision_function(X_if)).astype(np.float64)

        lo, hi = float(self.if_scaler["low"]), float(self.if_scaler["high"])
        denom = (hi - lo) if (hi > lo + 1e-12) else 1.0
        if_norm = np.clip((if_raw - lo) / denom, 0.0, 1.0)

        sup_alerts = sup_scores >= self.frozen_threshold

        results: list[dict[str, Any]] = []
        for i in range(len(df)):
            rec: dict[str, Any] = {
                "supervised_threat_score": float(sup_scores[i]),
                "supervised_alert": bool(sup_alerts[i]),
                "frozen_threshold": self.frozen_threshold,
                "isolation_forest_score": float(if_raw[i]),
                "isolation_forest_norm_score": float(if_norm[i]),
                "score_note": (
                    "Scores are uncalibrated ranking signals from synthetic CERT r4.2 models, "
                    "NOT calibrated probabilities of data theft."
                ),
                "model_provenance": {
                    "primary_classifier": self.sup_meta["selected_supervised_model"]["model_name"],
                    "secondary_anomaly_model": self.if_meta["model_name"],
                    "hybrid_fusion_used_as_primary": False,
                },
            }
            if include_explanations:
                is_anom = bool(sup_alerts[i] or if_norm[i] >= 0.75)
                rec["explanation"] = explain_record(df.iloc[i], top_k=5, is_anomaly_alert=is_anom)
            results.append(rec)
        return results

    def predict_one(self, row: pd.Series | dict[str, Any], include_explanation: bool = True) -> dict[str, Any]:
        """Score a single engineered behavioral record."""
        df = pd.DataFrame([row]) if isinstance(row, dict) else pd.DataFrame([row.to_dict()])
        return self.predict_batch(df, include_explanations=include_explanation)[0]

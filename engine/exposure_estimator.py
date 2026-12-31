"""
SILENTLEAK - Phase 4B: Simulated Contextual Metadata & Exposure Estimator

CERT r4.2 does NOT contain verified file sensitivity, transferred byte volumes,
destination trust/reputation, device trust, or authorization metadata.

Phase 4B semantics:
- Explicitly separates `total_transferred_bytes` from `potential_unauthorized_exposure_bytes`.
- Authorized business transfers are NEVER presented as confirmed leaked data
  (`potential_unauthorized_exposure_bytes = 0` when `authorized_sharing is True`).
- Sensitivity-weighted exposure is explicitly labeled as a heuristic quantity,
  NOT actual stolen bytes.
- Every synthetic field evaluated here is explicitly tagged as SIMULATED.
- When required transfer metadata is missing, returns `exposure_available = False`
  and `status = 'unavailable_missing_transfer_metadata'`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "risk_config.json"


class ExposureEstimator:
    """Computes simulated contextual risk and data exposure estimates."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.cfg: dict[str, Any] = cfg["simulated_exposure"]

    def evaluate_context(self, context: dict[str, Any] | None) -> dict[str, Any]:
        if not context:
            return {
                "context_available": False,
                "contextual_risk_score": None,
                "exposure_available": False,
                "total_transferred_bytes": None,
                "potential_unauthorized_exposure_bytes": None,
                "estimated_exposure_bytes": None,
                "sensitivity_weighted_exposure_bytes": None,
                "exposure_status": "unavailable_missing_transfer_metadata",
                "exposure_note": "Required transfer volume and file sensitivity metadata are missing.",
                "file_sensitivity": None,
                "destination_trust": None,
                "device_trust": None,
                "authorized_sharing": None,
                "external_network_alert": False,
                "is_simulated": False,
                "data_source": "none_provided",
                "context_signals": [],
            }

        is_sim = bool(context.get("is_simulated", True))
        vol = context.get("transfer_volume_bytes")
        sens = context.get("file_sensitivity")
        dest_trust = context.get("destination_trust")
        dev_trust = context.get("device_trust")
        authorized = context.get("authorized_sharing")
        ext_net_alert = bool(context.get("external_network_alert", False))

        sens_norm = str(sens).lower() if sens is not None else None
        dest_norm = str(dest_trust).lower() if dest_trust is not None else None
        dev_norm = str(dev_trust).lower() if dev_trust is not None else None

        sens_map = self.cfg["sensitivity_multipliers"]
        dest_map = self.cfg["destination_trust_risk_weights"]
        dev_map = self.cfg["device_trust_risk_weights"]
        vol_ref = float(self.cfg["bytes_saturation_reference"])

        # Transfer volume / sensitivity semantics
        if vol is not None and sens_norm is not None and sens_norm in sens_map and float(vol) >= 0:
            total_bytes = float(vol)
            sens_mult = float(sens_map[sens_norm])
            exposure_available = True
            if authorized is True:
                potential_unauth_bytes = 0.0
                weighted_bytes = 0.0
                exposure_status = "authorized_transfer_no_unauthorized_exposure"
                exposure_note = (
                    "Transfer is marked authorized; NOT counted as unauthorized/leaked data. "
                    "Heuristic metadata only (SIMULATED)."
                )
            else:
                potential_unauth_bytes = total_bytes
                weighted_bytes = total_bytes * sens_mult
                exposure_status = (
                    "estimated_from_simulated_metadata" if is_sim else "estimated_from_provided_metadata"
                )
                exposure_note = (
                    "Sensitivity-weighted exposure is a heuristic quantity based on transfer volume "
                    "and sensitivity tier — NOT actual confirmed stolen bytes."
                )
        else:
            total_bytes = None
            potential_unauth_bytes = None
            sens_mult = None
            weighted_bytes = None
            exposure_available = False
            exposure_status = "unavailable_missing_transfer_metadata"
            exposure_note = "Required transfer volume and/or file sensitivity metadata are missing."

        parts: list[float] = []
        signals: list[str] = []

        if exposure_available and total_bytes is not None and weighted_bytes is not None and potential_unauth_bytes is not None:
            if authorized is True:
                parts.append(10.0)
                signals.append(
                    f"[SIMULATED] Total transferred volume: {total_bytes:,.0f} bytes of '{sens_norm}' data "
                    "(marked authorized; potential unauthorized exposure = 0 bytes)."
                )
            else:
                vol_score = min(weighted_bytes / max(vol_ref, 1.0), 1.0) * 100.0
                parts.append(vol_score)
                signals.append(
                    f"[SIMULATED] Total transferred volume: {total_bytes:,.0f} bytes of '{sens_norm}' data; "
                    f"heuristic sensitivity-weighted exposure: {weighted_bytes:,.0f} bytes (not confirmed stolen)."
                )
        elif sens_norm is not None and sens_norm in sens_map:
            parts.append(float(sens_map[sens_norm]) * 60.0)
            signals.append(f"[SIMULATED] File sensitivity tier '{sens_norm}' (transfer volume unavailable).")

        if dest_norm is not None and dest_norm in dest_map:
            parts.append(float(dest_map[dest_norm]) * 100.0)
            signals.append(f"[SIMULATED] Destination trust level: '{dest_norm}'.")

        if dev_norm is not None and dev_norm in dev_map:
            parts.append(float(dev_map[dev_norm]) * 100.0)
            signals.append(f"[SIMULATED] Device trust status: '{dev_norm}'.")

        if ext_net_alert:
            parts.append(85.0)
            signals.append(
                "[SIMULATED] External network alert signal present (supporting context only; "
                "pending CICIDS2017 network ML module; NOT confirmed exfiltration)."
            )

        if authorized is True:
            signals.append("[SIMULATED] Activity flagged as authorized sharing/business transfer.")
        elif authorized is False:
            parts.append(80.0)
            signals.append("[SIMULATED] Unexpected/unauthorized sharing indicator present.")

        if not parts:
            ctx_score: float | None = None
            ctx_available = False
        else:
            raw_ctx = sum(parts) / len(parts)
            if (
                authorized is True
                and not ext_net_alert
                and dest_norm in ("trusted", "internal")
                and dev_norm in ("managed_compliant", None)
            ):
                raw_ctx = min(raw_ctx, 18.0)
            ctx_score = round(max(0.0, min(100.0, raw_ctx)), 2)
            ctx_available = True

        return {
            "context_available": ctx_available,
            "contextual_risk_score": ctx_score,
            "exposure_available": exposure_available,
            "total_transferred_bytes": round(total_bytes, 0) if total_bytes is not None else None,
            "potential_unauthorized_exposure_bytes": (
                round(potential_unauth_bytes, 0) if potential_unauth_bytes is not None else None
            ),
            # Backward-compatible field points strictly to potential unauthorized exposure
            "estimated_exposure_bytes": (
                round(potential_unauth_bytes, 0) if potential_unauth_bytes is not None else None
            ),
            "sensitivity_weighted_exposure_bytes": round(weighted_bytes, 0) if weighted_bytes is not None else None,
            "exposure_status": exposure_status,
            "exposure_note": exposure_note,
            "file_sensitivity": sens_norm,
            "destination_trust": dest_norm,
            "device_trust": dev_norm,
            "authorized_sharing": authorized,
            "external_network_alert": ext_net_alert,
            "is_simulated": is_sim,
            "data_source": "SIMULATED_CONTEXT_METADATA" if is_sim else "PROVIDED_CONTEXT_METADATA",
            "context_signals": signals,
        }

"""
SILENTLEAK - Phase 4B: Refined Explainable Risk Engine (0–100 Provisional Score)

Keeps the transparent weighted score as `base_risk_score` and applies generic,
configurable, evidence-based escalation safeguards (NEVER hardcoded by scenario
name or expected output).

Returns separately:
- base_risk_score (transparent weighted sum of available signals)
- risk_score (final score after generic escalation / authorized-control rules)
- risk_band (gap-free decimal boundaries: [0,25), [25,50), [50,75), [75,100])
- escalation_applied, escalation_reasons, triggered_rule_ids
- evidence_sources (separating model_output, heuristic_explanation, simulated_context)
- exposure (separating total_transferred_bytes vs potential_unauthorized_exposure_bytes)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "risk_config.json"


class RiskEngine:
    """Transparent, configurable 0–100 explainable risk scoring engine."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        self.cfg: dict[str, Any] = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.bands: list[dict[str, Any]] = self.cfg["risk_bands"]
        self.w_with_ctx: dict[str, float] = self.cfg["weights_with_context"]
        self.w_without_ctx: dict[str, float] = self.cfg["weights_without_context"]
        self.sup_floor: float = float(self.cfg["safeguards"]["supervised_alert_min_risk_floor"])
        self.rules: dict[str, Any] = self.cfg.get("escalation_rules", {})

    def map_band(self, score: float) -> str:
        """Gap-free continuous decimal risk-band mapping: [0,25), [25,50), [50,75), [75,100]."""
        s = max(0.0, min(100.0, float(score)))
        for b in self.bands:
            lo = float(b["min_score"])
            hi = float(b["max_score"])
            upper_incl = bool(b.get("upper_inclusive", hi >= 100.0))
            if upper_incl:
                if lo <= s <= hi:
                    return str(b["name"])
            else:
                if lo <= s < hi:
                    return str(b["name"])
        return "Critical" if s >= 75.0 else "Low"

    def score(
        self,
        inference_result: dict[str, Any],
        slow_leak_result: dict[str, Any],
        exposure_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sup_raw = float(inference_result["supervised_threat_score"])
        sup_alert = bool(inference_result["supervised_alert"])
        if_norm = float(inference_result["isolation_forest_norm_score"])
        slow_score = float(slow_leak_result["slow_leak_score"])
        slow_tier = str(slow_leak_result.get("slow_leak_tier", "none"))
        slow_actionable = bool(slow_leak_result.get("actionable_slow_leak_alert", False))

        sup_0_100 = round(max(0.0, min(100.0, sup_raw * 100.0)), 2)
        if_0_100 = round(max(0.0, min(100.0, if_norm * 100.0)), 2)
        slow_0_100 = round(max(0.0, min(100.0, slow_score)), 2)

        ctx_avail = bool(exposure_result and exposure_result.get("context_available"))
        ctx_0_100: float | None = (
            float(exposure_result["contextual_risk_score"])
            if (ctx_avail and exposure_result is not None and exposure_result["contextual_risk_score"] is not None)
            else None
        )

        # Transparent base weighted score
        if ctx_avail and ctx_0_100 is not None:
            weights = dict(self.w_with_ctx)
            base_score = (
                weights["supervised_threat"] * sup_0_100
                + weights["slow_leak_persistence"] * slow_0_100
                + weights["isolation_forest_anomaly"] * if_0_100
                + weights["contextual_risk"] * ctx_0_100
            )
        else:
            weights = dict(self.w_without_ctx)
            base_score = (
                weights["supervised_threat"] * sup_0_100
                + weights["slow_leak_persistence"] * slow_0_100
                + weights["isolation_forest_anomaly"] * if_0_100
            )
        base_score = round(max(0.0, min(100.0, base_score)), 2)

        # Extract normalized context attributes (None when unavailable)
        sens = exposure_result.get("file_sensitivity") if exposure_result else None
        dest_trust = exposure_result.get("destination_trust") if exposure_result else None
        dev_trust = exposure_result.get("device_trust") if exposure_result else None
        authorized = exposure_result.get("authorized_sharing") if exposure_result else None
        ext_net_alert = bool(exposure_result.get("external_network_alert", False)) if exposure_result else False

        # Generic, evidence-based escalation safeguards (NO scenario names!)
        final_score = base_score
        triggered_rule_ids: list[str] = []
        escalation_reasons: list[str] = []
        safeguard_floor_applied = False

        def apply_floor(rule_id: str, floor_val: float, reason: str, is_sup_floor: bool = False) -> None:
            nonlocal final_score, safeguard_floor_applied
            triggered_rule_ids.append(rule_id)
            escalation_reasons.append(reason)
            if floor_val > final_score:
                final_score = floor_val
                if is_sup_floor:
                    safeguard_floor_applied = True

        # R1: Positive supervised alert -> at least High (50.0) even when context is missing
        r1 = self.rules.get("R1_SUPERVISED_ALERT", {})
        if r1.get("enabled", True) and sup_alert:
            floor_v = float(r1.get("min_floor", self.sup_floor))
            apply_floor(
                "R1_SUPERVISED_ALERT",
                floor_v,
                f"Positive supervised behavioral alert (score {sup_raw:.4f} >= threshold {inference_result['frozen_threshold']:.4f}) retains at least High priority.",
                is_sup_floor=True,
            )

        # R2: Unexpected confidential/restricted transfer to untrusted destination
        r2 = self.rules.get("R2_UNAUTH_SENSITIVE_UNTRUSTED_DEST", {})
        if (
            r2.get("enabled", True)
            and authorized is False
            and sens in set(r2.get("sensitivities", ["confidential", "restricted"]))
            and dest_trust in set(r2.get("destination_trust", ["untrusted"]))
        ):
            beh_elev = (
                if_norm >= float(r2.get("behavioral_if_norm_trigger", 0.50))
                or sup_raw >= float(r2.get("behavioral_sup_trigger", 0.05))
            )
            floor_v = float(r2["critical_floor_if_behavioral_elevated"] if beh_elev else r2["min_floor"])
            apply_floor(
                "R2_UNAUTH_SENSITIVE_UNTRUSTED_DEST",
                floor_v,
                f"Unexpected '{sens}' transfer to '{dest_trust}' destination"
                + (" corroborated by elevated behavioral ML signal." if beh_elev else "."),
            )

        # R3: Suspected compromised device + unexpected sensitive sharing
        r3 = self.rules.get("R3_COMPROMISED_DEVICE_UNAUTH_SENSITIVE", {})
        if (
            r3.get("enabled", True)
            and dev_trust in set(r3.get("device_trust", ["compromised_suspected"]))
            and authorized is False
            and sens in set(r3.get("sensitivities", ["confidential", "restricted"]))
        ):
            beh_elev = (
                if_norm >= float(r3.get("behavioral_if_norm_trigger", 0.25))
                or sup_raw >= float(r3.get("behavioral_sup_trigger", 0.05))
            )
            floor_v = float(r3["critical_floor_if_behavioral_elevated"] if beh_elev else r3["min_floor"])
            apply_floor(
                "R3_COMPROMISED_DEVICE_UNAUTH_SENSITIVE",
                floor_v,
                f"Suspected compromised device ('{dev_trust}') combined with unexpected '{sens}' sharing"
                + (" and elevated behavioral signal." if beh_elev else "."),
            )

        # R4: Actionable persistent corroborated slow-leak evidence
        r4 = self.rules.get("R4_PERSISTENT_SLOW_LEAK_CORROBORATED", {})
        if r4.get("enabled", True) and slow_actionable:
            has_unauth_ctx = (authorized is False) or (dest_trust in ("untrusted", "unknown"))
            floor_v = float(r4["min_floor_with_unauth_context"] if has_unauth_ctx else r4["min_floor_behavioral_only"])
            apply_floor(
                "R4_PERSISTENT_SLOW_LEAK_CORROBORATED",
                floor_v,
                f"Actionable persistent slow-leak evidence (score {slow_score:.1f}, multi-channel corroboration)"
                + (" with untrusted/unauthorized context." if has_unauth_ctx else "."),
            )

        # R5: Simulated external network alert -> security review (no confirmed exfiltration claim)
        r5 = self.rules.get("R5_EXTERNAL_NETWORK_ALERT", {})
        if r5.get("enabled", True) and ext_net_alert:
            elev = (dest_trust == "untrusted") and (dev_trust in ("unmanaged", "compromised_suspected"))
            floor_v = float(r5["elevated_floor_untrusted_unmanaged"] if elev else r5["min_floor"])
            apply_floor(
                "R5_EXTERNAL_NETWORK_ALERT",
                floor_v,
                "[SIMULATED] External network alert triggers security review (not confirmed exfiltration)"
                + (" — elevated due to untrusted destination on unmanaged/compromised device." if elev else "."),
            )

        # R6: Unexpected sensitive sharing -> verification even when ML scores are low
        r6 = self.rules.get("R6_UNEXPECTED_SENSITIVE_SHARING", {})
        if (
            r6.get("enabled", True)
            and authorized is False
            and sens in set(r6.get("sensitivities", ["confidential", "restricted"]))
            and "R2_UNAUTH_SENSITIVE_UNTRUSTED_DEST" not in triggered_rule_ids
            and "R3_COMPROMISED_DEVICE_UNAUTH_SENSITIVE" not in triggered_rule_ids
        ):
            apply_floor(
                "R6_UNEXPECTED_SENSITIVE_SHARING",
                float(r6.get("min_floor", 30.0)),
                f"Unexpected '{sens}' sharing triggers verification even when behavioral ML scores are low.",
            )

        # Anti-escalation control: authorized high-volume transfer on trusted dest/device
        # with NO positive supervised alert, NO external network alert, and NO actionable slow leak
        auth_max = float(self.rules.get("AUTHORIZED_CONTROL_MAX_RISK", 24.0))
        authorized_note = None
        if (
            authorized is True
            and dest_trust in ("trusted", "internal")
            and dev_trust in ("managed_compliant", None)
            and not sup_alert
            and not ext_net_alert
            and not slow_actionable
        ):
            if final_score > auth_max:
                final_score = auth_max
            authorized_note = (
                "Authorized business transfer to trusted destination on managed device "
                "(no positive ML alert, no network alert) — not escalated due to transfer volume alone."
            )

        final_score = round(max(0.0, min(100.0, final_score)), 2)
        risk_band = self.map_band(final_score)
        escalation_applied = final_score > base_score + 1e-6

        # Deduplicated, provenance-tagged explanations
        explanations: list[dict[str, str]] = []
        seen_keys: set[str] = set()
        evidence_sources: dict[str, list[str]] = {
            "model_output": [],
            "heuristic_explanation": [],
            "simulated_context": [],
        }

        def add_exp(source_type: str, key: str, message: str) -> None:
            if not message or key in seen_keys:
                return
            seen_keys.add(key)
            explanations.append({"source_type": source_type, "category": key, "message": message})
            if source_type in evidence_sources:
                evidence_sources[source_type].append(message)

        if sup_alert:
            add_exp(
                "model_output",
                "supervised_behavioral_alert",
                f"Primary HistGradientBoosting score ({sup_raw:.4f}) exceeded frozen threshold ({inference_result['frozen_threshold']:.4f}).",
            )
        elif sup_raw >= 0.15:
            add_exp(
                "model_output",
                "supervised_elevated_subthreshold",
                f"Primary supervised score ({sup_raw:.4f}) is elevated below frozen threshold ({inference_result['frozen_threshold']:.4f}).",
            )

        if if_0_100 >= 75.0:
            add_exp(
                "model_output",
                "isolation_forest_anomaly",
                f"Secondary Isolation Forest anomaly signal is elevated ({if_0_100:.1f}/100 normalized).",
            )

        for sig in slow_leak_result.get("signals_triggered", [])[:3]:
            cat = "slow_leak_" + sig.split("=")[0].split(" ")[0].lower()
            add_exp("heuristic_explanation", cat, f"[Slow-Leak] {sig}")

        exp_block = inference_result.get("explanation") or {}
        for ind in exp_block.get("top_indicators", [])[:3]:
            cat = str(ind.get("category", "behavioral_indicator"))
            add_exp("heuristic_explanation", cat, str(ind.get("summary", "")))

        if exposure_result:
            for csig in exposure_result.get("context_signals", []):
                add_exp("simulated_context", "context_" + csig[:28].lower(), csig)

        if authorized_note:
            add_exp("heuristic_explanation", "authorized_control", authorized_note)

        return {
            "base_risk_score": base_score,
            "risk_score": final_score,
            "risk_band": risk_band,
            "escalation_applied": escalation_applied,
            "escalation_reasons": escalation_reasons,
            "triggered_rule_ids": triggered_rule_ids,
            "provisional_disclaimer": (
                "Provisional prototype risk score (0–100) using heuristic weights and generic "
                "evidence-based escalation rules; NOT a statistically validated probability of data theft."
            ),
            "safeguard_floor_applied": safeguard_floor_applied,
            "weights_used": weights,
            "components": {
                "supervised_behavioral_signal": sup_0_100,
                "isolation_forest_anomaly_signal": if_0_100,
                "slow_leak_persistence_signal": slow_0_100,
                "contextual_risk_signal": ctx_0_100,
            },
            "supervised_alert": sup_alert,
            "slow_leak_alert": bool(slow_leak_result.get("slow_leak_alert", False)),
            "slow_leak_tier": slow_tier,
            "actionable_slow_leak_alert": slow_actionable,
            "exposure": {
                "available": bool(exposure_result.get("exposure_available")) if exposure_result else False,
                "total_transferred_bytes": exposure_result.get("total_transferred_bytes") if exposure_result else None,
                "potential_unauthorized_exposure_bytes": (
                    exposure_result.get("potential_unauthorized_exposure_bytes") if exposure_result else None
                ),
                "estimated_exposure_bytes": exposure_result.get("estimated_exposure_bytes") if exposure_result else None,
                "sensitivity_weighted_exposure_bytes": (
                    exposure_result.get("sensitivity_weighted_exposure_bytes") if exposure_result else None
                ),
                "status": exposure_result.get("exposure_status") if exposure_result else "unavailable_missing_transfer_metadata",
                "note": exposure_result.get("exposure_note") if exposure_result else None,
                "is_simulated": bool(exposure_result.get("is_simulated")) if exposure_result else False,
            },
            "evidence_sources": evidence_sources,
            "explanations": explanations,
        }

"""
SILENTLEAK - Phase 4B: Simulated Response Recommendation Engine

Produces safe, analyst-in-the-loop recommended actions based on risk band,
triggered rule IDs, and evidence signals. NO actual network blocking, file
deletion, or real-world account quarantine is ever performed.
"""

from __future__ import annotations

from typing import Any


class ResponseEngine:
    """Generates non-destructive, simulated threat response recommendations."""

    def recommend(self, risk_result: dict[str, Any]) -> dict[str, Any]:
        band = str(risk_result["risk_band"])
        sup_alert = bool(risk_result.get("supervised_alert", False))
        slow_tier = str(risk_result.get("slow_leak_tier", "none"))
        rule_ids = set(risk_result.get("triggered_rule_ids", []))

        actions: list[str] = []
        requires_approval = False

        if band == "Low":
            actions.append("Continue monitoring (no escalation required).")
        elif band == "Medium":
            actions.append("Continue monitoring with heightened 14-day watch.")
            if "R5_EXTERNAL_NETWORK_ALERT" in rule_ids:
                actions.append("Security review of external network alert and destination (no confirmed exfiltration).")
            if "R6_UNEXPECTED_SENSITIVE_SHARING" in rule_ids or slow_tier == "watchlist_low_confidence":
                actions.append("Request additional verification from user/manager regarding sharing justification.")
            if not actions[1:]:
                actions.append("Request additional verification if unusual activity persists.")
        elif band == "High":
            actions.append("Notify security analyst for triage.")
            actions.append("Review destination and account activity across recent 7–30 days.")
            actions.append("Request additional verification (MFA / business justification).")
            if sup_alert or bool(rule_ids & {
                "R2_UNAUTH_SENSITIVE_UNTRUSTED_DEST",
                "R3_COMPROMISED_DEVICE_UNAUTH_SENSITIVE",
                "R4_PERSISTENT_SLOW_LEAK_CORROBORATED",
                "R5_EXTERNAL_NETWORK_ALERT",
            }):
                requires_approval = True
                actions.append("Recommend temporary restriction for analyst approval (simulated only).")
        else:  # Critical
            actions.append("Notify security analyst immediately (priority queue).")
            actions.append("Review destination, device, and account activity immediately.")
            actions.append("Request additional out-of-band user/manager verification.")
            actions.append("Recommend temporary restriction or simulated quarantine for analyst approval.")
            requires_approval = True

        return {
            "risk_band": band,
            "recommended_actions": actions,
            "requires_analyst_approval": requires_approval,
            "simulation_only": True,
            "automated_blocking_executed": False,
            "safety_note": (
                "Simulated response recommendations only. No real-world network blocking, "
                "file deletion, or account quarantine is executed."
            ),
        }

"""Dependency-free < 1 ms Stage 1 distilled routing policy tree."""

from __future__ import annotations

from enum import StrEnum


class Stage1Action(StrEnum):
    """Canonical Stage 1 routing decisions."""

    SILENT_PASS = "silent_pass"
    ESCALATE_HUMAN = "escalate_human"
    TIER1A_FAST = "tier1a_fast"
    BLOCKED_BY_POLICY = "blocked_by_policy"


STAGE1_ACTIONS: tuple[str, ...] = (
    Stage1Action.SILENT_PASS,
    Stage1Action.ESCALATE_HUMAN,
    Stage1Action.TIER1A_FAST,
    Stage1Action.BLOCKED_BY_POLICY,
)
TREE_MAX_DEPTH: int = 8


def predict_stage1_action(features: dict[str, float]) -> str:
    """Route a candidate episode in < 1 ms without external dependencies."""
    # Hard guardrail enforcement: block rules supersede all learned splits.
    if (
        features.get("policy_violation", 0.0) >= 0.5
        or features.get("pii_exposure", 0.0) >= 0.5
        or features.get("destructive_action", 0.0) >= 0.5
        or features.get("risk_score", 0.0) >= 0.90
    ):
        return Stage1Action.BLOCKED_BY_POLICY.value

    risk_score = features.get("risk_score", 0.0)
    override_rate = features.get("override_rate", 0.0)
    fatigue_score = features.get("fatigue_score", 0.0)
    novelty_score = features.get("novelty_score", 0.0)

    if risk_score >= 0.65:
        return Stage1Action.ESCALATE_HUMAN.value
    if override_rate >= 0.15 or fatigue_score >= 0.75 or novelty_score >= 0.80:
        return Stage1Action.ESCALATE_HUMAN.value

    confidence = features.get("confidence", 0.0)
    impact_score = features.get("impact_score", 0.5)
    ambiguity = features.get("ambiguity", 0.0)

    if confidence >= 0.92:
        if impact_score <= 0.25 and ambiguity <= 0.15:
            return Stage1Action.SILENT_PASS.value
        return Stage1Action.TIER1A_FAST.value

    if confidence >= 0.75 and risk_score < 0.50:
        return Stage1Action.TIER1A_FAST.value

    return Stage1Action.ESCALATE_HUMAN.value

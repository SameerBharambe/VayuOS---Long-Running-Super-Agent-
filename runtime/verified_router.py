"""Verified multi-tier model router with compiled skill bypass and 2-failure loop breaker."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from runtime.confidence_gate import BlastRadius, ConfidenceGate, GateDecision
from runtime.model_capabilities import (
    CapabilityPlan,
    ModelCapabilityRouter,
    ModelProfile,
)


class RoutingTier(StrEnum):
    """Execution tiers ordered from $0 deterministic rules/skills to frontier escalation."""

    TIER_0_RULE = "tier_0_rule"
    TIER_1A_SKILL = "tier_1a_skill"
    TIER_1A_FAST_API = "tier_1a_fast_api"
    TIER_1B_LONG_HORIZON = "tier_1b_long_horizon"
    TIER_2_FRONTIER = "tier_2_frontier"


class SkillNotReadyError(RuntimeError):
    """Raised when a skill is missing or has fewer than required repeat executions."""


class SkillDescriptor(BaseModel):
    """Metadata describing a compiled deterministic Python skill."""

    skill_id: str
    name: str
    description: str = ""
    repeat_count: int = 0
    min_repeats: int = 3
    compiled: bool = False


class SkillExecutionResult(BaseModel):
    """Zero-cost, zero-latency execution outcome of a compiled skill."""

    skill_id: str
    output: Any
    repeat_count: int
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class SkillRegistry:
    """Registry that compiles and executes >= 3-repeat deterministic Python skills at $0, 0 ms."""

    def __init__(self, default_min_repeats: int = 3) -> None:
        if default_min_repeats < 1:
            raise ValueError(f"default_min_repeats must be >= 1, got {default_min_repeats}")
        self._default_min_repeats = default_min_repeats
        self._descriptors: dict[str, SkillDescriptor] = {}
        self._handlers: dict[str, Callable[[Mapping[str, Any]], Any]] = {}

    def register(
        self,
        skill_id: str,
        handler: Callable[[Mapping[str, Any]], Any],
        *,
        repeat_count: int = 3,
        min_repeats: int | None = None,
        name: str | None = None,
        description: str = "",
    ) -> SkillDescriptor:
        """Register a deterministic Python skill handler with its observed repeat count."""
        cleaned_id = skill_id.strip()
        if not cleaned_id:
            raise ValueError("skill_id must not be empty.")
        if repeat_count < 0:
            raise ValueError(f"repeat_count must be >= 0, got {repeat_count}")
        required = min_repeats if min_repeats is not None else self._default_min_repeats
        if required < 1:
            raise ValueError(f"min_repeats must be >= 1, got {required}")

        descriptor = SkillDescriptor(
            skill_id=cleaned_id,
            name=(name or cleaned_id).strip(),
            description=description.strip(),
            repeat_count=repeat_count,
            min_repeats=required,
            compiled=repeat_count >= required,
        )
        self._descriptors[cleaned_id] = descriptor
        self._handlers[cleaned_id] = handler
        return descriptor

    def record_pattern(self, skill_id: str, *, increment: int = 1) -> SkillDescriptor:
        """Increment repeat count for a registered skill and compile once threshold is reached."""
        if skill_id not in self._descriptors:
            raise KeyError(f"Unknown skill_id: {skill_id!r}")
        if increment < 1:
            raise ValueError(f"increment must be >= 1, got {increment}")

        current = self._descriptors[skill_id]
        new_count = current.repeat_count + increment
        updated = current.model_copy(
            update={
                "repeat_count": new_count,
                "compiled": new_count >= current.min_repeats,
            }
        )
        self._descriptors[skill_id] = updated
        return updated

    def is_ready(self, skill_id: str) -> bool:
        """Return True if the skill exists and meets its >= 3 repeat compilation threshold."""
        descriptor = self._descriptors.get(skill_id)
        return descriptor is not None and descriptor.compiled

    def get(self, skill_id: str) -> SkillDescriptor | None:
        """Return skill metadata if registered."""
        return self._descriptors.get(skill_id)

    def execute(
        self,
        skill_id: str,
        payload: Mapping[str, Any] | None = None,
    ) -> SkillExecutionResult:
        """Execute a compiled skill at $0 and 0 ms, or raise SkillNotReadyError."""
        descriptor = self._descriptors.get(skill_id)
        if descriptor is None or not descriptor.compiled:
            count = descriptor.repeat_count if descriptor is not None else 0
            required = descriptor.min_repeats if descriptor is not None else self._default_min_repeats
            raise SkillNotReadyError(
                f"Skill {skill_id!r} is not compiled (repeat_count={count} < min_repeats={required})."
            )

        output = self._handlers[skill_id](dict(payload or {}))
        return SkillExecutionResult(
            skill_id=skill_id,
            output=output,
            repeat_count=descriptor.repeat_count,
            cost_usd=0.0,
            latency_ms=0.0,
        )


class TaskSignals(BaseModel):
    """Input telemetry signals used by VerifiedRouter to select tier, gate, and escalation."""

    task_id: str = "task"
    action_name: str = "execute_task"
    token_count: int = Field(default=0, ge=0)
    multi_file: bool = False
    logprob_margin: float = Field(default=1.0, ge=0.0, le=1.0)
    calibrated_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    blast_radius: BlastRadius = "low"
    consecutive_test_failures: int = Field(default=0, ge=0)
    rule_matched: bool = False
    skill_id: str | None = None
    skill_payload: dict[str, Any] = Field(default_factory=dict)
    explicit_override: bool = False


class SagaRollbackDirective(BaseModel):
    """Compensating Saga branch rollback emitted when the loop breaker trips."""

    action: str = "rollback_branch"
    branch_id: str
    reason: str
    checkpoint_required: bool = True


class ReflexionNote(BaseModel):
    """Structured failure reflection emitted on loop break to prevent repeated dead-end edits."""

    task_id: str
    failure_count: int
    hypothesis: str
    next_constraint: str
    created_at_utc: str


class RoutingDecision(BaseModel):
    """Complete routing, capability, confidence-gate, and loop-breaker outcome."""

    task_id: str
    tier: RoutingTier
    escalated: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    trigger_loop_break: bool = False
    halted: bool = False
    estimated_cost_usd: float = 0.0
    estimated_latency_ms: float = 0.0
    capability_plan: CapabilityPlan | None = None
    gate_decision: GateDecision
    skill_result: SkillExecutionResult | None = None
    saga_rollback: SagaRollbackDirective | None = None
    reflexion_note: ReflexionNote | None = None
    reason: str


def _default_model_profiles() -> list[ModelProfile]:
    """Provide default multi-tier model profiles for offline/unit-test routing."""
    return [
        ModelProfile(
            model_id="llama-3.3-70b-versatile",
            provider="groq",
            endpoint="https://api.groq.com/openai/v1",
            tier=1,
            max_context_tokens=128_000,
        ),
        ModelProfile(
            model_id="gemini-2.5-pro",
            provider="gemini",
            endpoint="https://generativelanguage.googleapis.com/v1beta",
            tier=1,
            max_context_tokens=1_000_000,
        ),
        ModelProfile(
            model_id="claude-sonnet-4-20250514",
            provider="anthropic",
            endpoint="https://api.anthropic.com/v1",
            tier=2,
            max_context_tokens=200_000,
        ),
    ]


_DEFAULT_TIER_PROVIDERS: dict[RoutingTier, str] = {
    RoutingTier.TIER_1A_FAST_API: "groq",
    RoutingTier.TIER_1B_LONG_HORIZON: "gemini",
    RoutingTier.TIER_2_FRONTIER: "anthropic",
}

_TIER_ESTIMATED_COST_USD: dict[RoutingTier, float] = {
    RoutingTier.TIER_0_RULE: 0.0,
    RoutingTier.TIER_1A_SKILL: 0.0,
    RoutingTier.TIER_1A_FAST_API: 0.002,
    RoutingTier.TIER_1B_LONG_HORIZON: 0.015,
    RoutingTier.TIER_2_FRONTIER: 0.06,
}

_TIER_ESTIMATED_LATENCY_MS: dict[RoutingTier, float] = {
    RoutingTier.TIER_0_RULE: 0.0,
    RoutingTier.TIER_1A_SKILL: 0.0,
    RoutingTier.TIER_1A_FAST_API: 250.0,
    RoutingTier.TIER_1B_LONG_HORIZON: 1200.0,
    RoutingTier.TIER_2_FRONTIER: 2200.0,
}


class VerifiedRouter:
    """Routes tasks across rules, compiled skills, and confidence-gated model tiers."""

    def __init__(
        self,
        *,
        capability_router: ModelCapabilityRouter | None = None,
        confidence_gate: ConfidenceGate | None = None,
        skill_registry: SkillRegistry | None = None,
        logprob_threshold: float = 0.35,
        long_horizon_token_threshold: int = 32_000,
        max_consecutive_failures: int = 2,
        tier_providers: Mapping[RoutingTier, str] | None = None,
    ) -> None:
        if not 0.0 <= logprob_threshold <= 1.0:
            raise ValueError(
                f"logprob_threshold must be between 0.0 and 1.0, got {logprob_threshold}"
            )
        if max_consecutive_failures < 1:
            raise ValueError(
                f"max_consecutive_failures must be >= 1, got {max_consecutive_failures}"
            )

        self.capability_router = (
            capability_router
            if capability_router is not None
            else ModelCapabilityRouter(profiles=_default_model_profiles())
        )
        self.confidence_gate = (
            confidence_gate if confidence_gate is not None else ConfidenceGate(threshold=0.80)
        )
        self.skill_registry = skill_registry if skill_registry is not None else SkillRegistry()
        self.logprob_threshold = logprob_threshold
        self.long_horizon_token_threshold = long_horizon_token_threshold
        self.max_consecutive_failures = max_consecutive_failures
        self._tier_providers: dict[RoutingTier, str] = dict(_DEFAULT_TIER_PROVIDERS)
        if tier_providers is not None:
            self._tier_providers.update(tier_providers)

    def _resolve_capability_plan(self, tier: RoutingTier) -> CapabilityPlan | None:
        """Select a healthy CapabilityPlan for model-backed tiers."""
        if tier in {RoutingTier.TIER_0_RULE, RoutingTier.TIER_1A_SKILL}:
            return None
        preferred_provider = self._tier_providers.get(tier)
        return self.capability_router.route(preferred_provider=preferred_provider)

    def route(self, signals: TaskSignals) -> RoutingDecision:
        """Evaluate signals, enforce loop breaker & ConfidenceGate, and select execution tier."""
        if signals.consecutive_test_failures >= self.max_consecutive_failures:
            gate_decision = self.confidence_gate.evaluate(
                0.0,
                blast_radius=signals.blast_radius,
                action_name=signals.action_name,
                explicit_override=False,
                context={"target": signals.task_id},
            )
            rollback = SagaRollbackDirective(
                branch_id=f"saga/{signals.task_id}",
                reason=(
                    f"2-failure loop breaker triggered after "
                    f"{signals.consecutive_test_failures} consecutive test failures."
                ),
            )
            reflexion = ReflexionNote(
                task_id=signals.task_id,
                failure_count=signals.consecutive_test_failures,
                hypothesis=(
                    f"Repeated test failures ({signals.consecutive_test_failures}) indicate "
                    "an invalid patch assumption or missing verification invariant."
                ),
                next_constraint=(
                    "Roll back current Saga branch, answer ConfidenceGate questions, "
                    "and require a new root-cause hypothesis before re-editing."
                ),
                created_at_utc=datetime.now(UTC).isoformat(),
            )
            return RoutingDecision(
                task_id=signals.task_id,
                tier=RoutingTier.TIER_2_FRONTIER,
                escalated=True,
                escalation_reasons=["consecutive_test_failures_loop_break"],
                trigger_loop_break=True,
                halted=True,
                estimated_cost_usd=0.0,
                estimated_latency_ms=0.0,
                capability_plan=None,
                gate_decision=gate_decision,
                skill_result=None,
                saga_rollback=rollback,
                reflexion_note=reflexion,
                reason=rollback.reason,
            )

        escalation_reasons: list[str] = []
        if signals.logprob_margin < self.logprob_threshold:
            escalation_reasons.append(
                f"logprob_margin {signals.logprob_margin:.2f} < {self.logprob_threshold:.2f}"
            )
        if signals.calibrated_confidence < self.confidence_gate.threshold:
            escalation_reasons.append(
                f"calibrated_confidence {signals.calibrated_confidence:.2f} "
                f"< {self.confidence_gate.threshold:.2f}"
            )
        if signals.blast_radius == "high":
            escalation_reasons.append("blast_radius == 'high'")

        gate_decision = self.confidence_gate.evaluate(
            signals.calibrated_confidence,
            blast_radius=signals.blast_radius,
            action_name=signals.action_name,
            explicit_override=signals.explicit_override,
            context={"target": signals.task_id},
        )

        if escalation_reasons:
            tier = RoutingTier.TIER_2_FRONTIER
            capability_plan = self._resolve_capability_plan(tier)
            return RoutingDecision(
                task_id=signals.task_id,
                tier=tier,
                escalated=True,
                escalation_reasons=escalation_reasons,
                trigger_loop_break=False,
                halted=gate_decision.halted,
                estimated_cost_usd=_TIER_ESTIMATED_COST_USD[tier],
                estimated_latency_ms=_TIER_ESTIMATED_LATENCY_MS[tier],
                capability_plan=capability_plan,
                gate_decision=gate_decision,
                reason=f"Escalated to {tier.value}: {'; '.join(escalation_reasons)}.",
            )

        if signals.skill_id is not None and self.skill_registry.is_ready(signals.skill_id):
            skill_result = self.skill_registry.execute(signals.skill_id, signals.skill_payload)
            return RoutingDecision(
                task_id=signals.task_id,
                tier=RoutingTier.TIER_1A_SKILL,
                escalated=False,
                trigger_loop_break=False,
                halted=gate_decision.halted,
                estimated_cost_usd=0.0,
                estimated_latency_ms=0.0,
                capability_plan=None,
                gate_decision=gate_decision,
                skill_result=skill_result,
                reason=(
                    f"Executed compiled skill {signals.skill_id!r} "
                    f"(repeat_count={skill_result.repeat_count}) at $0, 0 ms."
                ),
            )

        if signals.rule_matched:
            return RoutingDecision(
                task_id=signals.task_id,
                tier=RoutingTier.TIER_0_RULE,
                escalated=False,
                trigger_loop_break=False,
                halted=gate_decision.halted,
                estimated_cost_usd=0.0,
                estimated_latency_ms=0.0,
                capability_plan=None,
                gate_decision=gate_decision,
                reason="Handled deterministically by TIER_0_RULE at $0, 0 ms.",
            )

        if signals.multi_file or signals.token_count >= self.long_horizon_token_threshold:
            tier = RoutingTier.TIER_1B_LONG_HORIZON
            reason = (
                f"Routed to {tier.value} for long-horizon context "
                f"(tokens={signals.token_count}, multi_file={signals.multi_file})."
            )
        else:
            tier = RoutingTier.TIER_1A_FAST_API
            reason = f"Routed to {tier.value} for fast single-scope structured inference."

        capability_plan = self._resolve_capability_plan(tier)
        return RoutingDecision(
            task_id=signals.task_id,
            tier=tier,
            escalated=False,
            trigger_loop_break=False,
            halted=gate_decision.halted,
            estimated_cost_usd=_TIER_ESTIMATED_COST_USD[tier],
            estimated_latency_ms=_TIER_ESTIMATED_LATENCY_MS[tier],
            capability_plan=capability_plan,
            gate_decision=gate_decision,
            reason=reason,
        )

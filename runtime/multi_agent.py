"""Goal-driven multi-agent orchestrator with narrowed identities and hard caps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from runtime.identity import AgentIdentity
from runtime.plugin_registry import PluginExecution, PluginRegistry
from runtime.policy_guard import ExecutionMode, PolicyGuard
from runtime.trace_store import TokenUsage, TraceStep, TraceStore

MAX_DEPTH = 2
MAX_TURNS = 100

OrchestrationStatus = Literal[
    "goal_achieved",
    "abstained",
    "denied",
    "awaiting_approval",
    "budget_exceeded",
    "error",
]


class PrivilegeEscalationDenied(PermissionError):
    """Raised when a sub-agent identity exceeds its parent's scopes or budget."""

    decision: Literal["DENY"] = "DENY"
    risk_id: Literal["ASI03"] = "ASI03"


class SubAgentSpec(BaseModel):
    """One bounded sub-agent delegation executed through the plugin registry."""

    name: str = Field(min_length=1)
    identity: AgentIdentity
    plugin_name: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    approval_granted: bool = False
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0.0)


class GoalSpec(BaseModel):
    """Explicit goal, bounds, and exit criteria for one orchestration run."""

    goal: str = Field(min_length=1)
    max_turns: int = Field(default=4, ge=1, le=MAX_TURNS)
    success_criteria: list[str] = Field(min_length=1)
    allowed_sub_agents: list[str] = Field(default_factory=list)
    execution_mode: ExecutionMode = "APPROVE"

    @field_validator("success_criteria")
    @classmethod
    def _validate_criteria(cls, value: list[str]) -> list[str]:
        cleaned = [criterion.strip() for criterion in value if criterion.strip()]
        if not cleaned:
            raise ValueError("success_criteria must contain at least one non-empty criterion.")
        return cleaned


class OrchestrationResult(BaseModel):
    """Final status, sub-agent executions, and trace steps of one orchestration run."""

    goal: str
    trace_id: str
    status: OrchestrationStatus
    turns: int = 0
    reason: str | None = None
    risk_id: str | None = None
    depth: int = 0
    executions: list[PluginExecution] = Field(default_factory=list)
    steps: list[TraceStep] = Field(default_factory=list)


def verify_narrowed_identity(parent: AgentIdentity, child: AgentIdentity) -> None:
    """Raise PrivilegeEscalationDenied unless the child fits inside the parent."""
    reasons: list[str] = []
    if child.tenant_id != parent.tenant_id:
        reasons.append(
            f"tenant {child.tenant_id!r} differs from parent tenant {parent.tenant_id!r}"
        )
    if "*" not in parent.scopes:
        extra_scopes = [scope for scope in child.scopes if scope not in parent.scopes]
        if extra_scopes:
            reasons.append(f"scopes {extra_scopes} exceed parent scopes {parent.scopes}")
    if child.max_tokens_per_trace > parent.max_tokens_per_trace:
        reasons.append(
            f"max_tokens_per_trace {child.max_tokens_per_trace} exceeds parent "
            f"{parent.max_tokens_per_trace}"
        )
    if child.max_cost_usd_per_trace > parent.max_cost_usd_per_trace:
        reasons.append(
            f"max_cost_usd_per_trace {child.max_cost_usd_per_trace} exceeds parent "
            f"{parent.max_cost_usd_per_trace}"
        )
    if reasons:
        raise PrivilegeEscalationDenied("; ".join(reasons))


def narrow_identity(
    parent: AgentIdentity,
    *,
    agent_id: str,
    scopes: Sequence[str] | None = None,
    max_tokens_per_trace: int | None = None,
    max_cost_usd_per_trace: float | None = None,
) -> AgentIdentity:
    """Build a sub-agent identity that never exceeds the parent's scopes or budget."""
    child = AgentIdentity(
        agent_id=agent_id,
        tenant_id=parent.tenant_id,
        scopes=list(parent.scopes if scopes is None else scopes),
        max_tokens_per_trace=(
            parent.max_tokens_per_trace
            if max_tokens_per_trace is None
            else max_tokens_per_trace
        ),
        max_cost_usd_per_trace=(
            parent.max_cost_usd_per_trace
            if max_cost_usd_per_trace is None
            else max_cost_usd_per_trace
        ),
    )
    verify_narrowed_identity(parent, child)
    return child


def _criteria_met(criteria: Sequence[str], outputs: Mapping[str, Any]) -> bool:
    for criterion in criteria:
        key, separator, expected = criterion.partition("=")
        key = key.strip()
        if not key or key not in outputs:
            return False
        value = outputs[key]
        if not separator:
            if not value:
                return False
            continue
        expected = expected.strip()
        if isinstance(value, bool):
            if str(value).lower() != expected.lower():
                return False
        elif str(value) != expected:
            return False
    return True


class MultiAgentOrchestrator:
    """Delegates bounded sub-agent steps under policy, budget, and trace guardrails."""

    def __init__(
        self,
        *,
        registry: PluginRegistry,
        trace_store: TraceStore,
        policy_guard: PolicyGuard,
        max_depth: int = MAX_DEPTH,
    ) -> None:
        if not 0 <= max_depth <= MAX_DEPTH:
            raise ValueError(f"max_depth must be in [0, {MAX_DEPTH}], got {max_depth}")
        self.registry = registry
        self.trace_store = trace_store
        self.policy_guard = policy_guard
        self.max_depth = max_depth

    def run(
        self,
        goal: GoalSpec,
        *,
        parent: AgentIdentity,
        sub_agents: Sequence[SubAgentSpec],
        trace_id: str | None = None,
        depth: int = 0,
    ) -> OrchestrationResult:
        """Run allowed sub-agents until criteria are met or a guardrail stops the loop."""
        tid = trace_id or uuid4().hex
        executions: list[PluginExecution] = []
        outputs: dict[str, Any] = {}

        def _result(
            status: OrchestrationStatus,
            reason: str | None = None,
            risk_id: str | None = None,
        ) -> OrchestrationResult:
            return OrchestrationResult(
                goal=goal.goal,
                trace_id=tid,
                status=status,
                turns=len(executions),
                reason=reason,
                risk_id=risk_id,
                depth=depth,
                executions=list(executions),
                steps=[execution.step for execution in executions],
            )

        if depth > self.max_depth:
            return _result(
                "denied",
                f"max_depth {self.max_depth} exceeded at depth {depth}",
                risk_id="ASI08",
            )
        names = [spec.name for spec in sub_agents]
        if len(set(names)) != len(names):
            return _result("denied", "duplicate sub-agent names")
        for spec in sub_agents:
            if spec.name not in goal.allowed_sub_agents:
                return _result(
                    "denied",
                    f"sub-agent {spec.name!r} is not allowed by the goal",
                    risk_id="ASI03",
                )
        active = list(sub_agents)
        if not active:
            return _result("denied", "no sub-agents to delegate")
        for spec in active:
            verify_narrowed_identity(parent, spec.identity)

        for index in range(goal.max_turns):
            spec = active[index % len(active)]
            execution = self.registry.execute(
                spec.plugin_name,
                spec.payload,
                trace_store=self.trace_store,
                policy_guard=self.policy_guard,
                trace_id=tid,
                turn=index + 1,
                approval_granted=spec.approval_granted,
                token_usage=spec.token_usage,
                cost_usd=spec.cost_usd,
                tenant_id=parent.tenant_id,
                identity=spec.identity,
                execution_mode=goal.execution_mode,
            )
            executions.append(execution)
            if execution.status != "ok":
                status_by_trace: dict[str, OrchestrationStatus] = {
                    "abstained": "abstained",
                    "denied": "denied",
                    "awaiting_approval": "awaiting_approval",
                    "budget_exceeded": "budget_exceeded",
                    "error": "error",
                    "disabled": "error",
                }
                stopped_status = status_by_trace.get(execution.status, "error")
                stopped_risk = execution.step.risk_id
                if stopped_status == "budget_exceeded":
                    stopped_risk = stopped_risk or "ASI08"
                return _result(
                    stopped_status,
                    execution.error or f"sub-agent {spec.name!r} stopped with {execution.status}",
                    risk_id=stopped_risk,
                )
            step_output = execution.output or {}
            outputs.update(step_output)
            outputs.update(
                {f"{spec.name}.{key}": value for key, value in step_output.items()}
            )
            if _criteria_met(goal.success_criteria, outputs):
                return _result("goal_achieved")
        return _result(
            "budget_exceeded",
            f"max_turns {goal.max_turns} reached before success_criteria were met",
            risk_id="ASI08",
        )

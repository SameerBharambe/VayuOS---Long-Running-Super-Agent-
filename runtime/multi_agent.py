"""Goal-driven multi-agent orchestrator with narrowed identities and hard caps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from runtime.checkpoint_store import CheckpointStore
from runtime.drift_guard import (
    DriftAction,
    DriftGuard,
    DriftType,
    HandoffContract,
    MilestoneTracker,
    build_anchor_block,
)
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
    "drift_stopped",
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
    handoff: HandoffContract | None = None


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
    drift_type: DriftType | None = None
    drift_action: DriftAction | None = None
    stability_score: float | None = None
    milestones: dict[str, bool] = Field(default_factory=dict)
    rollback_count: int = Field(default=0, ge=0)
    rollback_checkpoint_id: str | None = None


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
        checkpoint_store: CheckpointStore | None = None,
        max_rollbacks: int = 1,
        max_stalled_turns: int = 3,
        max_duplicate_calls: int = 2,
    ) -> None:
        if not 0 <= max_depth <= MAX_DEPTH:
            raise ValueError(f"max_depth must be in [0, {MAX_DEPTH}], got {max_depth}")
        if max_rollbacks < 0:
            raise ValueError("max_rollbacks must be >= 0")
        self.registry = registry
        self.trace_store = trace_store
        self.policy_guard = policy_guard
        self.max_depth = max_depth
        self.checkpoint_store = (
            checkpoint_store if checkpoint_store is not None else CheckpointStore.in_memory()
        )
        self.max_rollbacks = max_rollbacks
        self.max_stalled_turns = max_stalled_turns
        self.max_duplicate_calls = max_duplicate_calls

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
        guard = DriftGuard(
            tracker=MilestoneTracker.from_criteria(goal.success_criteria),
            max_rollbacks=self.max_rollbacks,
            max_stalled_turns=self.max_stalled_turns,
            max_duplicate_calls=self.max_duplicate_calls,
        )
        pending_drift_type: DriftType | None = None
        pending_drift_action: DriftAction | None = None
        rollback_count = 0
        rollback_checkpoint_id: str | None = None

        def _stability() -> float:
            return guard.compute_stability_metrics(self.trace_store.steps(tid)).stability_score

        def _result(
            status: OrchestrationStatus,
            reason: str | None = None,
            risk_id: str | None = None,
            *,
            drift_type: DriftType | None = None,
            drift_action: DriftAction | None = None,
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
                drift_type=drift_type,
                drift_action=drift_action,
                stability_score=_stability(),
                milestones=dict(guard.tracker.completed_steps),
                rollback_count=rollback_count,
                rollback_checkpoint_id=rollback_checkpoint_id,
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

        self.checkpoint_store.record(
            thread_id=tid,
            step_index=0,
            stage_name="drift_baseline",
            state={
                "goal": goal.goal,
                "milestones": guard.tracker.snapshot(),
                "outputs": dict(outputs),
                "turn": 0,
                "trace_id": tid,
            },
        )
        contracts: list[HandoffContract] = []

        for index in range(goal.max_turns):
            spec = active[index % len(active)]
            contract = spec.handoff or HandoffContract(
                role=spec.name,
                commitment=spec.plugin_name,
                requested_scopes=list(spec.identity.scopes),
                target_tools=[spec.plugin_name],
            )
            handoff_verdict = guard.validate_handoff(
                contract,
                parent=parent,
                executing_tool=spec.plugin_name,
                previous_contracts=contracts,
            )
            if not handoff_verdict.allowed:
                return _result(
                    "denied",
                    handoff_verdict.reason,
                    risk_id=handoff_verdict.risk_id,
                    drift_type=handoff_verdict.drift_type,
                    drift_action="stop",
                )
            contracts.append(contract)
            role_scope = (
                f"sub_agent={spec.name}; scopes={','.join(spec.identity.scopes)}; "
                f"tool={spec.plugin_name}"
            )
            anchor = build_anchor_block(goal.goal, guard.tracker, role_scope)
            drift_meta: dict[str, Any] = {
                "drift_anchor": anchor,
                "milestones": dict(guard.tracker.completed_steps),
                "stability_score": _stability(),
                "drift_type": pending_drift_type,
                "drift_action": pending_drift_action,
            }
            pending_drift_type = None
            pending_drift_action = None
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
                context_metadata={"drift_anchor": anchor, "role_scope": role_scope},
                drift_meta=drift_meta,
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
            newly_completed = guard.tracker.update_from_outputs(outputs)
            progress_verdict = guard.check_progress(
                execution.step, newly_completed=newly_completed
            )
            if progress_verdict.action == "rollback":
                if guard.rollbacks < guard.max_rollbacks:
                    checkpoint = self.checkpoint_store.latest(tid)
                    restored_state = dict(checkpoint.state) if checkpoint is not None else {}
                    raw_milestones = restored_state.get("milestones")
                    restored_tracker = (
                        MilestoneTracker.from_snapshot(raw_milestones)
                        if isinstance(raw_milestones, Mapping)
                        else MilestoneTracker.from_snapshot(guard.tracker.snapshot())
                    )
                    raw_outputs = restored_state.get("outputs")
                    outputs = dict(raw_outputs) if isinstance(raw_outputs, Mapping) else {}
                    guard.begin_rollback(milestones=restored_tracker)
                    rollback_count = guard.rollbacks
                    rollback_checkpoint_id = (
                        checkpoint.checkpoint_id if checkpoint is not None else None
                    )
                    pending_drift_type = progress_verdict.drift_type
                    pending_drift_action = progress_verdict.action
                    continue
                return _result(
                    "drift_stopped",
                    progress_verdict.reason,
                    risk_id=progress_verdict.risk_id,
                    drift_type=progress_verdict.drift_type,
                    drift_action="stop",
                )
            if newly_completed:
                self.checkpoint_store.record(
                    thread_id=tid,
                    step_index=len(executions),
                    stage_name="drift_progress",
                    state={
                        "goal": goal.goal,
                        "milestones": guard.tracker.snapshot(),
                        "outputs": dict(outputs),
                        "turn": index + 1,
                        "trace_id": tid,
                    },
                )
            if _criteria_met(goal.success_criteria, outputs):
                exit_verdict = guard.validate_exit(
                    status="goal_achieved",
                    goal=goal.goal,
                    trace_store=self.trace_store,
                    trace_id=tid,
                )
                if not exit_verdict.allowed:
                    return _result(
                        "drift_stopped",
                        exit_verdict.reason,
                        risk_id=exit_verdict.risk_id,
                        drift_type=exit_verdict.drift_type,
                        drift_action=exit_verdict.action,
                    )
                return _result("goal_achieved")
        return _result(
            "budget_exceeded",
            f"max_turns {goal.max_turns} reached before success_criteria were met",
            risk_id="ASI08",
        )

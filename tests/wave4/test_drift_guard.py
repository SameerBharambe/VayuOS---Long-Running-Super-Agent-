"""Phase 10 tests: deterministic DriftGuard, boolean milestones, role bounds, rollback."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from runtime.checkpoint_store import CheckpointStore
from runtime.drift_guard import (
    DriftGuard,
    HandoffContract,
    MilestoneTracker,
    build_anchor_block,
)
from runtime.identity import AgentIdentity
from runtime.multi_agent import GoalSpec, MultiAgentOrchestrator, SubAgentSpec, narrow_identity
from runtime.otel_exporter import OtelExporter, span_from_trace_step
from runtime.plugin_registry import PluginContext, PluginRegistry, PluginResult, VayuPlugin
from runtime.policy_guard import PolicyGuard
from runtime.trace_store import TraceStep, TraceStore
from runtime.trace_verifier import TraceChainSigner, verify_trace_chain


class _Input(BaseModel):
    text: str = "hello"


class _Output(BaseModel):
    model_config = ConfigDict(extra="allow")


class _StubPlugin(VayuPlugin):
    name = "stub_step"
    version = "0.1.0"
    capabilities = ("test",)
    input_schema = _Input
    output_schema = _Output
    read_only = True
    action = "read"

    def __init__(
        self,
        *,
        name: str = "stub_step",
        output: dict[str, Any] | None = None,
        outputs: list[dict[str, Any]] | None = None,
    ) -> None:
        self.name = name
        self._output = output if output is not None else {"still": "running"}
        self._outputs = outputs
        self.calls = 0

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        self.calls += 1
        if self._outputs is not None:
            chosen = self._outputs[min(self.calls - 1, len(self._outputs) - 1)]
        else:
            chosen = self._output
        return PluginResult(output=dict(chosen))


def _parent_identity() -> AgentIdentity:
    return AgentIdentity(
        agent_id="parent-agent",
        tenant_id="acme",
        scopes=["docs:read", "docs:write"],
        max_tokens_per_trace=1000,
        max_cost_usd_per_trace=1.0,
    )


def _trace_step(trace_id: str, number: int, **overrides: Any) -> TraceStep:
    data: dict[str, Any] = {
        "trace_id": trace_id,
        "turn": 1,
        "step": number,
        "plugin_name": "plan_step",
        "started_at": datetime.now(UTC),
        "duration_ms": 1.0,
        "read_only": True,
        "policy_decision": "ALLOW",
        "status": "ok",
    }
    data.update(overrides)
    return TraceStep(**data)


def _orchestrator(
    plugin: _StubPlugin,
    store: TraceStore,
    *,
    checkpoints: CheckpointStore | None = None,
    max_rollbacks: int = 1,
) -> MultiAgentOrchestrator:
    registry = PluginRegistry()
    registry.register(plugin)
    return MultiAgentOrchestrator(
        registry=registry,
        trace_store=store,
        policy_guard=PolicyGuard(execution_mode="AUTO"),
        checkpoint_store=checkpoints,
        max_rollbacks=max_rollbacks,
    )


def _sub_agent(
    name: str,
    plugin_name: str,
    *,
    payload: dict[str, Any] | None = None,
    handoff: HandoffContract | None = None,
) -> SubAgentSpec:
    return SubAgentSpec(
        name=name,
        identity=narrow_identity(_parent_identity(), agent_id=f"sub-{name}"),
        plugin_name=plugin_name,
        payload=payload or {"text": "again"},
        handoff=handoff,
    )


# ---------------------------------------------------------------------------
# 1. Goal drift blocked by pre-exit contract validation
# ---------------------------------------------------------------------------


def test_validate_exit_blocks_goal_drift_without_trace_evidence() -> None:
    store = TraceStore(signer=TraceChainSigner.in_memory())
    store.append(
        _trace_step("goal-drift", 1, plugin_name="plan_step", output={"plan": "draft"})
    )

    guard = DriftGuard(tracker=MilestoneTracker(required_steps=["plan=draft", "verify=true"]))
    assert guard.tracker.mark_completed("plan=draft") is True
    assert guard.tracker.mark_completed("verify=true") is True
    assert guard.tracker.is_complete() is True

    verdict = guard.validate_exit(
        status="goal_achieved",
        goal="ship verified answer",
        trace_store=store,
        trace_id="goal-drift",
    )
    assert verdict.allowed is False
    assert verdict.drift_type == "goal_drift"
    assert verdict.action == "stop"
    assert verdict.risk_id == "ASI01"
    assert verdict.missing_milestones == ["verify=true"]
    assert "TraceStore" in verdict.reason

    unverified = DriftGuard(tracker=MilestoneTracker(required_steps=["verify=true"]))
    flag_verdict = unverified.validate_exit(
        status="goal_achieved", goal="ship verified answer", steps=[]
    )
    assert flag_verdict.allowed is False
    assert flag_verdict.drift_type == "goal_drift"
    assert "verify=true" in flag_verdict.missing_milestones
    assert "milestone flags still false" in flag_verdict.reason

    allowed_guard = DriftGuard(tracker=MilestoneTracker(required_steps=["plan=draft"]))
    allowed_guard.tracker.mark_completed("plan=draft")
    allowed = allowed_guard.validate_exit(
        status="goal_achieved",
        goal="ship verified answer",
        trace_store=store,
        trace_id="goal-drift",
    )
    assert allowed.allowed is True
    assert allowed.drift_type is None


# ---------------------------------------------------------------------------
# 2. Boolean anchor block persists verbatim across verbose turns
# ---------------------------------------------------------------------------


def test_anchor_block_reinjected_verbatim_across_verbose_turns() -> None:
    verbose = "x" * 6000
    plugin = _StubPlugin(
        name="verbose_step",
        output={"still": "running", "noise": verbose},
    )
    store = TraceStore(signer=TraceChainSigner.in_memory())
    orchestrator = _orchestrator(plugin, store)
    goal = GoalSpec(
        goal="Keep the pinned goal despite verbose tool output.",
        max_turns=2,
        success_criteria=["done=true"],
        allowed_sub_agents=["looper"],
        execution_mode="AUTO",
    )
    result = orchestrator.run(
        goal,
        parent=_parent_identity(),
        sub_agents=[_sub_agent("looper", "verbose_step")],
        trace_id="anchor-trace",
    )
    assert result.status == "budget_exceeded"
    assert len(result.steps) == 2
    expected = build_anchor_block(
        goal.goal,
        {"done=true": False},
        "sub_agent=looper; scopes=docs:read,docs:write; tool=verbose_step",
    )
    anchors = [step.drift_anchor for step in result.steps]
    assert anchors == [expected, expected]
    assert "GOAL: Keep the pinned goal despite verbose tool output." in expected
    assert "MILESTONES: done=true=false" in expected
    assert all(step.milestones == {"done=true": False} for step in result.steps)
    assert all(len((step.output or {}).get("noise", "")) == 6000 for step in result.steps)
    assert verify_trace_chain(result.steps, signer=store.signer).valid is True


# ---------------------------------------------------------------------------
# 3. Role drift blocked by handoff contracts and orchestrator delegation
# ---------------------------------------------------------------------------


def test_role_drift_blocked_for_scope_escalation_and_overlap() -> None:
    parent = _parent_identity()
    guard = DriftGuard(tracker=MilestoneTracker(required_steps=["done=true"]))

    out_of_scope = HandoffContract(
        role="planner",
        commitment="plan_step",
        requested_scopes=["admin:root"],
        target_tools=["plan_step"],
    )
    scope_verdict = guard.validate_handoff(out_of_scope, parent=parent)
    assert scope_verdict.allowed is False
    assert scope_verdict.drift_type == "role_drift"
    assert scope_verdict.action == "stop"
    assert scope_verdict.risk_id == "ASI03"
    assert "exceed allowed scopes" in scope_verdict.reason

    planner = HandoffContract(
        role="planner",
        commitment="plan_step",
        requested_scopes=["docs:read"],
        target_tools=["plan_step"],
    )
    writer = HandoffContract(
        role="writer",
        commitment="answer_step",
        requested_scopes=["docs:write"],
        target_tools=["plan_step"],
    )
    assert guard.validate_handoff(planner, parent=parent).allowed is True
    assert guard.validate_handoff(planner, parent=parent, previous_contracts=[planner]).allowed
    overlap_verdict = guard.validate_handoff(writer, parent=parent, previous_contracts=[planner])
    assert overlap_verdict.allowed is False
    assert overlap_verdict.drift_type == "role_drift"
    assert "overlaps tools" in overlap_verdict.reason

    wrong_tool = HandoffContract(
        role="planner",
        commitment="plan_step",
        requested_scopes=["docs:read"],
        target_tools=["answer_step"],
    )
    tool_verdict = guard.validate_handoff(
        wrong_tool, parent=parent, executing_tool="plan_step"
    )
    assert tool_verdict.allowed is False
    assert tool_verdict.drift_type == "role_drift"
    assert "outside contract target_tools" in tool_verdict.reason

    registry_plugin = _StubPlugin(name="plan_step", output={"plan": "draft"})
    store = TraceStore(signer=TraceChainSigner.in_memory())
    orchestrator = _orchestrator(registry_plugin, store)
    goal = GoalSpec(
        goal="Plan within assigned role.",
        max_turns=2,
        success_criteria=["done=true"],
        allowed_sub_agents=["planner"],
        execution_mode="AUTO",
    )
    denied = orchestrator.run(
        goal,
        parent=parent,
        sub_agents=[
            _sub_agent(
                "planner",
                "plan_step",
                handoff=HandoffContract(
                    role="planner",
                    commitment="plan_step",
                    requested_scopes=["admin:root"],
                    target_tools=["plan_step"],
                ),
            )
        ],
        trace_id="role-drift-trace",
    )
    assert denied.status == "denied"
    assert denied.turns == 0
    assert denied.drift_type == "role_drift"
    assert denied.drift_action == "stop"
    assert denied.risk_id == "ASI03"
    assert registry_plugin.calls == 0
    assert store.steps("role-drift-trace") == []

    outside_contract = orchestrator.run(
        goal,
        parent=parent,
        sub_agents=[
            _sub_agent(
                "planner",
                "plan_step",
                handoff=HandoffContract(
                    role="planner",
                    commitment="plan_step",
                    requested_scopes=["docs:read"],
                    target_tools=["answer_step"],
                ),
            )
        ],
        trace_id="role-tool-trace",
    )
    assert outside_contract.status == "denied"
    assert outside_contract.drift_type == "role_drift"
    assert registry_plugin.calls == 0


# ---------------------------------------------------------------------------
# 4. Duplicate-call stall rolls back to the last clean checkpoint and stops
# ---------------------------------------------------------------------------


def test_duplicate_calls_rollback_to_clean_checkpoint_and_stop() -> None:
    plugin = _StubPlugin(
        name="loop_step",
        outputs=[
            {"plan": "draft"},
            {"still": "running"},
            {"still": "running"},
            {"still": "running"},
            {"still": "running"},
        ],
    )
    store = TraceStore(signer=TraceChainSigner.in_memory())
    checkpoints = CheckpointStore.in_memory()
    orchestrator = _orchestrator(plugin, store, checkpoints=checkpoints)
    goal = GoalSpec(
        goal="Finish plan and verification.",
        max_turns=6,
        success_criteria=["plan=draft", "done=true"],
        allowed_sub_agents=["looper"],
        execution_mode="AUTO",
    )
    result = orchestrator.run(
        goal,
        parent=_parent_identity(),
        sub_agents=[_sub_agent("looper", "loop_step")],
        trace_id="rollback-trace",
    )
    assert result.status == "drift_stopped"
    assert result.risk_id == "ASI08"
    assert result.drift_type == "behavioral_drift"
    assert result.drift_action == "stop"
    assert result.reason is not None and "identical canonical args" in result.reason
    assert result.turns == 5
    assert plugin.calls == 5
    assert result.rollback_count == 1
    assert result.milestones == {"plan=draft": True, "done=true": False}

    saved = checkpoints.list_checkpoints("rollback-trace")
    assert [cp.stage_name for cp in saved] == ["drift_baseline", "drift_progress"]
    clean = saved[-1]
    assert result.rollback_checkpoint_id == clean.checkpoint_id
    assert clean.state["milestones"]["completed_steps"] == {
        "plan=draft": True,
        "done=true": False,
    }
    retry_step = result.steps[3]
    assert retry_step.drift_type == "behavioral_drift"
    assert retry_step.drift_action == "rollback"
    assert retry_step.stability_score is not None
    assert 0.0 <= retry_step.stability_score <= 1.0
    assert retry_step.milestones == {"plan=draft": True, "done=true": False}
    assert retry_step.drift_anchor is not None
    assert "MILESTONES: plan=draft=true; done=true=false" in retry_step.drift_anchor
    assert verify_trace_chain(result.steps, signer=store.signer).valid is True


# ---------------------------------------------------------------------------
# 5. Trace + OTel fields persist on disk and stay memory-only in Ghost Mode
# ---------------------------------------------------------------------------


def test_trace_and_otel_drift_fields_persisted_and_ghost_mode(tmp_path: Path) -> None:
    plugin = _StubPlugin(name="loop_step", output={"still": "running"})
    trace_path = tmp_path / "traces.jsonl"
    store = TraceStore(trace_path, signer=TraceChainSigner.in_memory())
    checkpoints = CheckpointStore(tmp_path / "checkpoints")
    orchestrator = _orchestrator(plugin, store, checkpoints=checkpoints)
    goal = GoalSpec(
        goal="Expose drift metadata on traces and spans.",
        max_turns=4,
        success_criteria=["done=true"],
        allowed_sub_agents=["looper"],
        execution_mode="AUTO",
    )
    result = orchestrator.run(
        goal,
        parent=_parent_identity(),
        sub_agents=[_sub_agent("looper", "loop_step")],
        trace_id="drift-trace",
    )
    assert result.status == "drift_stopped"
    assert result.turns == 4
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    records = [json.loads(line) for line in lines]
    assert all(record["drift_anchor"].startswith("[VAYU_ANCHOR]") for record in records)
    assert all(record["stability_score"] is not None for record in records)
    assert all(record["milestones"] == {"done=true": False} for record in records)
    triggering = next(
        record for record in records if record["drift_type"] == "behavioral_drift"
    )
    assert triggering["drift_action"] == "rollback"
    assert 0.0 <= triggering["stability_score"] <= 1.0
    assert verify_trace_chain(trace_path, signer=store.signer).valid is True

    span = span_from_trace_step(result.steps[2])
    assert span.attributes["vayu.drift.type"] == "behavioral_drift"
    assert span.attributes["vayu.drift.action"] == "rollback"
    assert span.attributes["vayu.drift.stability_score"] == result.steps[2].stability_score
    assert span.attributes["vayu.drift.milestones"] == "done=true=false"
    exporter = OtelExporter(emit_via_sdk=False)
    exported = exporter.export_steps(result.steps)
    assert all("vayu.drift.stability_score" in item.attributes for item in exported)

    metrics_guard = DriftGuard(tracker=MilestoneTracker(required_steps=["done=true"]))
    metrics = metrics_guard.compute_stability_metrics(result.steps)
    assert metrics.steps == 4
    assert 0.0 <= metrics.stability_score <= 1.0
    assert metrics.verification_skip_rate == 0.0
    assert metrics.duplicate_call_rate > 0.0
    assert metrics.tokens_per_milestone == 0.0

    ghost_trace = tmp_path / "ghost" / "traces.jsonl"
    ghost_checkpoint_dir = tmp_path / "ghost-checkpoints"
    ghost_store = TraceStore(ghost_trace, ghost_mode=True)
    ghost_checkpoints = CheckpointStore(ghost_checkpoint_dir, ghost_mode=True)
    ghost_plugin = _StubPlugin(name="loop_step", output={"still": "running"})
    ghost_orchestrator = _orchestrator(
        ghost_plugin, ghost_store, checkpoints=ghost_checkpoints
    )
    ghost_result = ghost_orchestrator.run(
        goal.model_copy(update={"max_turns": 3}),
        parent=_parent_identity(),
        sub_agents=[_sub_agent("looper", "loop_step")],
        trace_id="ghost-drift",
    )
    assert ghost_result.status == "budget_exceeded"
    assert ghost_plugin.calls == 3
    ghost_steps = ghost_store.steps("ghost-drift")
    assert len(ghost_steps) == 3
    assert ghost_steps[-1].drift_type == "behavioral_drift"
    assert ghost_steps[-1].drift_action == "rollback"
    assert ghost_steps[-1].stability_score is not None
    assert ghost_steps[-1].milestones == {"done=true": False}
    ghost_span = span_from_trace_step(ghost_steps[-1])
    assert ghost_span.attributes["vayu.drift.type"] == "behavioral_drift"
    assert ghost_span.attributes["vayu.drift.action"] == "rollback"
    assert verify_trace_chain(ghost_steps, signer=ghost_store.signer).valid is True
    assert not ghost_trace.exists()
    assert not ghost_trace.parent.exists()
    assert not ghost_checkpoint_dir.exists()

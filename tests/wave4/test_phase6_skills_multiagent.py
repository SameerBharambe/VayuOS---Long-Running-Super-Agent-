"""Phase 6 tests: Markdown skills, multi-agent guardrails, console skills API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, ValidationError

from runtime.identity import AgentIdentity
from runtime.multi_agent import (
    GoalSpec,
    MultiAgentOrchestrator,
    PrivilegeEscalationDenied,
    SubAgentSpec,
    narrow_identity,
    verify_narrowed_identity,
)
from runtime.plugin_registry import PluginContext, PluginRegistry, PluginResult, VayuPlugin
from runtime.policy_guard import PolicyGuard
from runtime.skills_loader import (
    SkillLoadError,
    discover_skills,
    load_skill,
    parse_skill_file,
)
from runtime.trace_store import TraceStore
from runtime.trace_verifier import verify_trace_chain
from ui.agent_console import AgentConsoleState, create_agent_console_router
from ui.ui_server import create_ui_app

REPO_ROOT = Path(__file__).resolve().parents[2]

SKILL_TEXT = """---
name: demo_skill
description: A demo skill for registry attachment.
allowed_plugins: [echo_tool]
read_only: true
---

# Demo Skill

1. Run echo_tool.
"""


class _EchoInput(BaseModel):
    text: str = "hello"


class _EchoOutput(BaseModel):
    model_config = ConfigDict(extra="allow")

    echoed: str = "hello"


class _EchoPlugin(VayuPlugin):
    name = "echo_tool"
    version = "0.1.0"
    capabilities = ("echo",)
    input_schema = _EchoInput
    output_schema = _EchoOutput
    read_only = True
    action = "read"

    def __init__(
        self,
        *,
        name: str = "echo_tool",
        output: dict[str, Any] | None = None,
        status: str = "ok",
    ) -> None:
        self.name = name
        self._output = output if output is not None else {"echoed": "hello"}
        self._status = status
        self.calls = 0

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        self.calls += 1
        status = "abstained" if self._status == "abstained" else "ok"
        return PluginResult(output=dict(self._output), status=status)


def _parent_identity() -> AgentIdentity:
    return AgentIdentity(
        agent_id="parent-agent",
        tenant_id="acme",
        scopes=["docs:read", "docs:write"],
        max_tokens_per_trace=1000,
        max_cost_usd_per_trace=1.0,
    )


# ---------------------------------------------------------------------------
# 1. Skills loader and registry attachment
# ---------------------------------------------------------------------------


def test_skills_loader_discovers_valid_skills_and_blocks_traversal(tmp_path: Path) -> None:
    default_skills = {skill.name: skill for skill in discover_skills()}
    assert {"as_of_audit", "trace_integrity"} <= set(default_skills)
    for skill in default_skills.values():
        assert skill.read_only is True
        assert skill.description
        assert skill.allowed_plugins
        assert skill.instructions
        assert (REPO_ROOT / "skills" / skill.path).is_file()

    root = tmp_path / "skills"
    (root / "demo_skill").mkdir(parents=True)
    (root / "demo_skill" / "SKILL.md").write_text(SKILL_TEXT, encoding="utf-8")
    (root / "broken_skill").mkdir()
    (root / "broken_skill" / "SKILL.md").write_text("no frontmatter here", encoding="utf-8")
    discovered = discover_skills(root)
    assert [skill.name for skill in discovered] == ["demo_skill"]
    loaded = load_skill("demo_skill", root)
    assert loaded.allowed_plugins == ["echo_tool"]
    assert loaded.read_only is True
    assert "Run echo_tool" in loaded.instructions

    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "SKILL.md"
    outside_file.write_text(SKILL_TEXT.replace("demo_skill", "outside"), encoding="utf-8")
    with pytest.raises(SkillLoadError):
        load_skill("../outside", root)
    with pytest.raises(SkillLoadError):
        load_skill(str(outside), root)
    with pytest.raises(SkillLoadError):
        load_skill("missing", root)
    with pytest.raises(SkillLoadError):
        parse_skill_file(outside_file, skills_root=root)
    try:
        (root / "linked").symlink_to(outside, target_is_directory=True)
    except OSError:
        pass
    else:
        with pytest.raises(SkillLoadError):
            load_skill("linked", root)

    registry = PluginRegistry()
    registry.register(_EchoPlugin())
    attached = registry.attach_skill(loaded)
    assert attached.name == "demo_skill"
    assert registry.has_skill("demo_skill") is True
    assert [skill.name for skill in registry.skills()] == ["demo_skill"]
    with pytest.raises(ValueError):
        registry.attach_skill(loaded)
    bad_plugin_skill = loaded.model_copy(
        update={"name": "bad_plugin_skill", "allowed_plugins": ["missing_plugin"]}
    )
    with pytest.raises(ValueError):
        registry.attach_skill(bad_plugin_skill)


# ---------------------------------------------------------------------------
# 2. Goal loop across two sub-agents with hash-chained trace continuity
# ---------------------------------------------------------------------------


def test_multi_agent_goal_achieved_across_two_sub_agents_with_hash_chain() -> None:
    registry = PluginRegistry()
    planner_plugin = _EchoPlugin(
        name="plan_step", output={"plan": "draft"}
    )
    writer_plugin = _EchoPlugin(
        name="answer_step", output={"answer": "done"}
    )
    registry.register(planner_plugin)
    registry.register(writer_plugin)
    store = TraceStore()

    parent = _parent_identity()
    planner_identity = narrow_identity(
        parent,
        agent_id="sub-planner",
        scopes=["docs:read"],
        max_tokens_per_trace=400,
        max_cost_usd_per_trace=0.4,
    )
    writer_identity = narrow_identity(
        parent,
        agent_id="sub-writer",
        scopes=["docs:write"],
        max_tokens_per_trace=350,
        max_cost_usd_per_trace=0.35,
    )
    goal = GoalSpec(
        goal="Draft and finish a grounded answer.",
        max_turns=4,
        success_criteria=["planner.plan=draft", "answer=done"],
        allowed_sub_agents=["planner", "writer"],
        execution_mode="AUTO",
    )
    orchestrator = MultiAgentOrchestrator(
        registry=registry,
        trace_store=store,
        policy_guard=PolicyGuard(execution_mode="AUTO"),
    )
    result = orchestrator.run(
        goal,
        parent=parent,
        sub_agents=[
            SubAgentSpec(
                name="planner",
                identity=planner_identity,
                plugin_name="plan_step",
                payload={"text": "make a plan"},
                cost_usd=0.1,
            ),
            SubAgentSpec(
                name="writer",
                identity=writer_identity,
                plugin_name="answer_step",
                payload={"text": "write the answer"},
                cost_usd=0.2,
            ),
        ],
        trace_id="goal-trace-1",
    )

    assert result.status == "goal_achieved"
    assert result.turns == 2
    assert result.reason is None
    assert result.trace_id == "goal-trace-1"
    assert [step.plugin_name for step in result.steps] == ["plan_step", "answer_step"]
    assert [step.step for step in result.steps] == [1, 2]
    assert [step.agent.agent_id for step in result.steps if step.agent] == [
        "sub-planner",
        "sub-writer",
    ]
    assert result.steps[0].agent is not None
    assert result.steps[0].agent.scopes == ["docs:read"]
    assert result.steps[1].agent is not None
    assert result.steps[1].agent.scopes == ["docs:write"]
    assert all(step.trace_id == "goal-trace-1" for step in result.steps)
    assert all(step.execution_mode == "AUTO" for step in result.steps)
    assert result.steps[0].prev_hash == "GENESIS"
    assert result.steps[1].prev_hash == result.steps[0].entry_hash
    assert result.steps[0].entry_hash != result.steps[1].entry_hash

    report = verify_trace_chain(result.steps, signer=store.signer)
    assert report.valid is True
    assert report.checked_steps == 2
    assert planner_plugin.calls == 1
    assert writer_plugin.calls == 1


# ---------------------------------------------------------------------------
# 3. Escalation rejected with DENY
# ---------------------------------------------------------------------------


def test_sub_agent_scope_or_budget_escalation_is_denied() -> None:
    parent = _parent_identity()

    scope_escalation = AgentIdentity(
        agent_id="sub-escaped",
        tenant_id="acme",
        scopes=["docs:read", "admin:root"],
        max_tokens_per_trace=500,
        max_cost_usd_per_trace=0.5,
    )
    with pytest.raises(PrivilegeEscalationDenied) as scope_exc:
        verify_narrowed_identity(parent, scope_escalation)
    assert scope_exc.value.decision == "DENY"
    assert "admin:root" in str(scope_exc.value)

    token_escalation = AgentIdentity(
        agent_id="sub-token",
        tenant_id="acme",
        scopes=["docs:read"],
        max_tokens_per_trace=1001,
        max_cost_usd_per_trace=0.5,
    )
    with pytest.raises(PrivilegeEscalationDenied) as token_exc:
        verify_narrowed_identity(parent, token_escalation)
    assert token_exc.value.decision == "DENY"

    cost_escalation = AgentIdentity(
        agent_id="sub-cost",
        tenant_id="acme",
        scopes=["docs:read"],
        max_tokens_per_trace=500,
        max_cost_usd_per_trace=1.01,
    )
    with pytest.raises(PrivilegeEscalationDenied) as cost_exc:
        verify_narrowed_identity(parent, cost_escalation)
    assert cost_exc.value.decision == "DENY"

    tenant_escalation = AgentIdentity(
        agent_id="sub-tenant",
        tenant_id="other-tenant",
        scopes=["docs:read"],
        max_tokens_per_trace=500,
        max_cost_usd_per_trace=0.5,
    )
    with pytest.raises(PrivilegeEscalationDenied):
        verify_narrowed_identity(parent, tenant_escalation)

    with pytest.raises(PrivilegeEscalationDenied):
        narrow_identity(parent, agent_id="sub-escape", scopes=["admin:root"])

    registry = PluginRegistry()
    registry.register(_EchoPlugin())
    store = TraceStore()
    orchestrator = MultiAgentOrchestrator(
        registry=registry, trace_store=store, policy_guard=PolicyGuard()
    )
    goal = GoalSpec(
        goal="Attempt escalation",
        max_turns=2,
        success_criteria=["echoed=hello"],
        allowed_sub_agents=["escaped"],
    )
    with pytest.raises(PrivilegeEscalationDenied) as run_exc:
        orchestrator.run(
            goal,
            parent=parent,
            sub_agents=[
                SubAgentSpec(
                    name="escaped",
                    identity=scope_escalation,
                    plugin_name="echo_tool",
                    payload={"text": "hi"},
                )
            ],
            trace_id="escalation-trace",
        )
    assert run_exc.value.decision == "DENY"
    assert store.steps("escalation-trace") == []

    not_allowed = GoalSpec(
        goal="Use a sub-agent that is not allowed",
        max_turns=2,
        success_criteria=["echoed=hello"],
        allowed_sub_agents=["other"],
    )
    denied = orchestrator.run(
        not_allowed,
        parent=parent,
        sub_agents=[
            SubAgentSpec(
                name="rogue",
                identity=narrow_identity(parent, agent_id="sub-rogue"),
                plugin_name="echo_tool",
                payload={"text": "hi"},
            )
        ],
    )
    assert denied.status == "denied"
    assert denied.turns == 0


# ---------------------------------------------------------------------------
# 4. max_turns and max_depth hard caps
# ---------------------------------------------------------------------------


def test_max_turns_and_max_depth_caps_stop_runaway_loops() -> None:
    registry = PluginRegistry()
    loop_plugin = _EchoPlugin(name="loop_step", output={"still": "running"})
    registry.register(loop_plugin)
    store = TraceStore()
    parent = _parent_identity()
    orchestrator = MultiAgentOrchestrator(
        registry=registry, trace_store=store, policy_guard=PolicyGuard()
    )
    goal = GoalSpec(
        goal="Loop forever",
        max_turns=3,
        success_criteria=["done=true"],
        allowed_sub_agents=["looper"],
    )
    result = orchestrator.run(
        goal,
        parent=parent,
        sub_agents=[
            SubAgentSpec(
                name="looper",
                identity=narrow_identity(parent, agent_id="sub-looper"),
                plugin_name="loop_step",
                payload={"text": "again"},
            )
        ],
        trace_id="loop-trace",
    )
    assert result.status == "budget_exceeded"
    assert result.turns == 3
    assert len(result.steps) == 3
    assert loop_plugin.calls == 3
    assert result.reason is not None and "max_turns 3" in result.reason
    report = verify_trace_chain(result.steps, signer=store.signer)
    assert report.valid is True
    assert report.checked_steps == 3

    with pytest.raises(ValidationError):
        GoalSpec(
            goal="Too many turns",
            max_turns=101,
            success_criteria=["x"],
            allowed_sub_agents=["looper"],
        )
    with pytest.raises(ValidationError):
        GoalSpec(
            goal="Zero turns",
            max_turns=0,
            success_criteria=["x"],
            allowed_sub_agents=["looper"],
        )
    with pytest.raises(ValueError):
        MultiAgentOrchestrator(
            registry=registry,
            trace_store=store,
            policy_guard=PolicyGuard(),
            max_depth=3,
        )

    deep = orchestrator.run(
        goal,
        parent=parent,
        sub_agents=[
            SubAgentSpec(
                name="looper",
                identity=narrow_identity(parent, agent_id="sub-looper"),
                plugin_name="loop_step",
                payload={"text": "again"},
            )
        ],
        depth=3,
    )
    assert deep.status == "denied"
    assert deep.turns == 0
    assert deep.reason is not None and "max_depth 2" in deep.reason

    at_cap = orchestrator.run(
        goal.model_copy(update={"max_turns": 1}),
        parent=parent,
        sub_agents=[
            SubAgentSpec(
                name="looper",
                identity=narrow_identity(parent, agent_id="sub-looper"),
                plugin_name="loop_step",
                payload={"text": "again"},
            )
        ],
        depth=2,
    )
    assert at_cap.status == "budget_exceeded"
    assert at_cap.turns == 1


# ---------------------------------------------------------------------------
# 5. Console skills exposure and all console API routes return valid JSON
# ---------------------------------------------------------------------------


def test_console_skills_and_every_console_route_returns_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VAYUOS_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    monkeypatch.setenv("VAYUOS_SIGNING_KEY_PATH", str(tmp_path / "keys" / "key.json"))
    app = create_ui_app()
    client = TestClient(app)
    router = create_agent_console_router(AgentConsoleState())
    templates = {route.path for route in router.routes if route.path.startswith("/agent-console")}
    hit: set[str] = set()

    def _call(method: str, template: str, path: str, **kwargs: Any) -> dict[str, Any]:
        response = client.request(method, path, **kwargs)
        assert response.status_code == 200, (method, path, response.text)
        assert response.headers["content-type"].startswith("application/json")
        body = response.json()
        assert isinstance(body, dict)
        hit.add(template)
        return body

    state = _call("GET", "/agent-console/state", "/agent-console/state")
    skills = {skill["name"]: skill for skill in state["skills"]}
    assert {"as_of_audit", "trace_integrity"} <= set(skills)
    assert skills["as_of_audit"]["attached"] is False
    assert skills["as_of_audit"]["read_only"] is True
    assert skills["as_of_audit"]["description"]
    assert "as_of_retrieval" in skills["as_of_audit"]["allowed_plugins"]

    run = _call("POST", "/agent-console/demo/run", "/agent-console/demo/run", json={})
    trace = run["traces"][0]
    trace_id = trace["trace_id"]
    assert trace["step_count"] == 4

    verified = _call(
        "POST",
        "/agent-console/traces/{trace_id}/verify",
        f"/agent-console/traces/{trace_id}/verify",
    )
    assert verified["valid"] is True
    assert verified["checked_steps"] == 4

    paused = _call("POST", "/agent-console/demo/approval", "/agent-console/demo/approval", json={})
    pending = [entry for entry in paused["approvals"] if entry["status"] == "PENDING"]
    assert pending
    entry = pending[0]
    decided = _call(
        "POST",
        "/agent-console/approvals/decide",
        "/agent-console/approvals/decide",
        json={
            "trace_id": entry["trace_id"],
            "step": entry["step"],
            "approved": True,
            "decided_by": "phase6-test",
        },
    )
    assert decided["approval"]["status"] == "APPROVED"

    toggled = _call(
        "POST",
        "/agent-console/plugins/{plugin_name}/toggle",
        "/agent-console/plugins/as_of_retrieval/toggle",
        json={"enabled": True},
    )
    assert "plugins" in toggled
    router = _call(
        "POST",
        "/agent-console/router/local-only",
        "/agent-console/router/local-only",
        json={"local_only": True},
    )
    assert router["local_only"] is True
    mode = _call(
        "POST",
        "/agent-console/execution-mode",
        "/agent-console/execution-mode",
        json={"mode": "APPROVE"},
    )
    assert mode["execution_mode"] == "APPROVE"
    ghost = _call(
        "POST",
        "/agent-console/ghost-mode",
        "/agent-console/ghost-mode",
        json={"ghost_mode": False},
    )
    assert ghost["ghost_mode"] is False

    checkpoints = _call("GET", "/agent-console/checkpoints", "/agent-console/checkpoints")
    saved = checkpoints["checkpoints"]
    assert len(saved) == 4
    checkpoint = next(cp for cp in saved if cp["stage_name"] == "memory_reflect")
    replay = _call(
        "POST",
        "/agent-console/checkpoints/replay",
        "/agent-console/checkpoints/replay",
        json={
            "thread_id": checkpoint["thread_id"],
            "checkpoint_id": checkpoint["checkpoint_id"],
            "action": "replay",
            "approval_granted": True,
        },
    )
    assert replay["result"]["status"] == "ok"

    attached = _call(
        "POST",
        "/agent-console/skills/attach",
        "/agent-console/skills/attach",
        json={"name": "as_of_audit"},
    )
    assert {skill["name"]: skill for skill in attached["skills"]}["as_of_audit"]["attached"] is True
    assert client.post(
        "/agent-console/skills/attach", json={"name": "../outside"}
    ).status_code == 404

    purged = _call(
        "POST",
        "/agent-console/ghost/purge",
        "/agent-console/ghost/purge",
        json={"trace_id": trace_id},
    )
    assert purged["purged"] is True

    assert templates <= hit
    assert templates == hit

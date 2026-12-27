"""Phase 5 tests: signed trace chains, Ghost Mode, execution modes, checkpoints."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from memory.quarantine_manager import QuarantineManager
from memory.temporal_store import GraphitiTemporalStore, SupermemoryStore
from runtime.approval_queue import ApprovalQueue
from runtime.builtin_plugins import build_default_registry
from runtime.checkpoint_store import CheckpointStore
from runtime.identity import AgentIdentity
from runtime.otel_exporter import span_from_trace_step
from runtime.plugin_registry import (
    PluginContext,
    PluginRegistry,
    PluginResult,
    VayuPlugin,
)
from runtime.policy_guard import PolicyGuard, SandboxConfig
from runtime.trace_store import TraceStep, TraceStore
from runtime.trace_verifier import TraceChainSigner, verify_trace_chain
from runtime.trace_verifier import main as verifier_main
from ui.agent_console import AgentConsoleState, create_agent_console_router

SEED_NOTE = "Hybrid retrieval uses BM25 with reciprocal rank fusion and Graphiti as_of edges."


def _identity() -> AgentIdentity:
    return AgentIdentity(
        agent_id="phase5-agent",
        tenant_id="acme",
        scopes=["*"],
        max_tokens_per_trace=20_000,
        max_cost_usd_per_trace=2.0,
    )


def _seeded_registry() -> tuple[PluginRegistry, ApprovalQueue]:
    supermemory = SupermemoryStore()
    supermemory.add_memory("acme", SEED_NOTE, kind="note")
    registry = build_default_registry(
        supermemory=supermemory,
        graphiti=GraphitiTemporalStore(),
        quarantine_manager=QuarantineManager(),
    )
    queue = ApprovalQueue()
    registry.approval_queue = queue
    return registry, queue


def _step(trace_id: str, number: int, **overrides: Any) -> TraceStep:
    data: dict[str, Any] = {
        "trace_id": trace_id,
        "turn": 1,
        "step": number,
        "plugin_name": "as_of_retrieval",
        "started_at": datetime.now(UTC),
        "duration_ms": 1.0,
        "read_only": True,
        "policy_decision": "ALLOW",
        "status": "ok",
    }
    data.update(overrides)
    return TraceStep(**data)


def _signed_store(tmp_path: Path, signer: TraceChainSigner | None = None) -> TraceStore:
    chosen = signer if signer is not None else TraceChainSigner.in_memory()
    return TraceStore(tmp_path / "traces.jsonl", signer=chosen)


class _DraftInput(BaseModel):
    text: str = "draft"


class _DraftOutput(BaseModel):
    saved: bool = True


class _DraftPlugin(VayuPlugin):
    name = "draft_tool"
    version = "0.1.0"
    capabilities = ("draft",)
    input_schema = _DraftInput
    output_schema = _DraftOutput
    read_only = False
    action = "memory_draft"

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        return PluginResult(output={"saved": True})


class _DangerPlugin(_DraftPlugin):
    name = "danger_tool"
    action = "db_mutation"


def _write_registry() -> tuple[PluginRegistry, ApprovalQueue, TraceStore]:
    registry = PluginRegistry()
    registry.register(_DraftPlugin())
    registry.register(_DangerPlugin())
    queue = ApprovalQueue()
    registry.approval_queue = queue
    return registry, queue, TraceStore(signer=TraceChainSigner.in_memory())


# ---------------------------------------------------------------------------
# 1. Signed trace chain + verify CLI
# ---------------------------------------------------------------------------


def test_valid_trace_chain_verifies_with_ed25519(tmp_path: Path) -> None:
    store = _signed_store(tmp_path)
    for number in (1, 2, 3, 4):
        store.append(_step("trace-ok", number, output={"n": number}))
    steps = store.steps("trace-ok")
    assert steps[0].prev_hash == "GENESIS"
    assert steps[1].prev_hash == steps[0].entry_hash
    assert all(step.signature_algorithm == "ed25519" for step in steps)
    assert all(step.signature for step in steps)

    report = verify_trace_chain(tmp_path / "traces.jsonl", signer=store.signer)
    assert report.valid is True
    assert report.algorithm == "ed25519"
    assert report.checked_steps == 4
    assert report.broken_at_step is None
    assert report.reason is None


def test_modified_payload_fails_at_exact_step(tmp_path: Path) -> None:
    store = _signed_store(tmp_path)
    for number in (1, 2, 3, 4):
        store.append(_step("trace-mod", number))
    steps = store.steps("trace-mod")
    steps[1].output = {"injected": True}
    report = verify_trace_chain(steps, signer=store.signer)
    assert report.valid is False
    assert report.broken_at_step == 2
    assert report.checked_steps == 2
    assert report.reason is not None and "entry_hash" in report.reason


def test_deleted_step_fails_at_exact_step(tmp_path: Path) -> None:
    store = _signed_store(tmp_path)
    for number in (1, 2, 3, 4):
        store.append(_step("trace-del", number))
    steps = store.steps("trace-del")
    del steps[1]
    report = verify_trace_chain(steps, signer=store.signer)
    assert report.valid is False
    assert report.broken_at_step == 2
    assert report.reason is not None and "reordered" in report.reason


def test_reordered_steps_fail_at_exact_step(tmp_path: Path) -> None:
    store = _signed_store(tmp_path)
    for number in (1, 2, 3, 4):
        store.append(_step("trace-reorder", number))
    steps = store.steps("trace-reorder")
    steps[1], steps[2] = steps[2], steps[1]
    report = verify_trace_chain(steps, signer=store.signer)
    assert report.valid is False
    assert report.broken_at_step == 2


def test_invalid_signature_fails_at_exact_step(tmp_path: Path) -> None:
    store = _signed_store(tmp_path)
    for number in (1, 2, 3, 4):
        store.append(_step("trace-sig", number))
    steps = store.steps("trace-sig")
    steps[2].signature = "00" * 32
    report = verify_trace_chain(steps, signer=store.signer)
    assert report.valid is False
    assert report.broken_at_step == 3
    assert report.reason is not None and "signature" in report.reason


def test_device_key_created_with_0600_and_cli_json_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key_path = tmp_path / "keys" / "signing_key.json"
    monkeypatch.setenv("VAYUOS_SIGNING_KEY_PATH", str(key_path))
    trace_path = tmp_path / "traces.jsonl"
    store = TraceStore(trace_path)
    for number in (1, 2, 3):
        store.append(_step("trace-cli", number, output={"n": number}))
    assert key_path.is_file()
    if os.name == "posix":
        assert key_path.stat().st_mode & 0o777 == 0o600

    assert verifier_main([str(trace_path), "--json"]) == 0
    valid_report = json.loads(capsys.readouterr().out)
    assert valid_report == {
        "valid": True,
        "algorithm": "ed25519",
        "checked_steps": 3,
        "broken_at_step": None,
        "reason": None,
    }

    lines = trace_path.read_text(encoding="utf-8").splitlines()
    tampered_line = json.loads(lines[1])
    tampered_line["output"] = {"n": 999}
    tampered_path = tmp_path / "tampered.jsonl"
    tampered_path.write_text(
        "\n".join([lines[0], json.dumps(tampered_line), lines[2]]) + "\n",
        encoding="utf-8",
    )
    assert verifier_main([str(tampered_path), "--json"]) == 1
    bad_report = json.loads(capsys.readouterr().out)
    assert bad_report["valid"] is False
    assert bad_report["broken_at_step"] == 2
    assert bad_report["checked_steps"] == 2
    assert bad_report["algorithm"] == "ed25519"


# ---------------------------------------------------------------------------
# 2. Ghost Mode: zero disk writes and purge
# ---------------------------------------------------------------------------


def test_ghost_mode_writes_zero_files_and_purges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VAYUOS_SIGNING_KEY_PATH", str(tmp_path / "keys" / "key.json"))
    monkeypatch.setenv("VAYUOS_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    trace_path = tmp_path / "traces" / "ghost.jsonl"
    checkpoint_dir = tmp_path / "checkpoints"
    registry, _queue = _seeded_registry()
    store = TraceStore(trace_path, ghost_mode=True)
    checkpoints = CheckpointStore(checkpoint_dir, ghost_mode=True)
    guard = PolicyGuard(execution_mode="APPROVE")
    from runtime.memory_loop import MemoryLoop

    loop = MemoryLoop(
        registry=registry,
        trace_store=store,
        policy_guard=guard,
        checkpoint_store=checkpoints,
        ghost_mode=True,
    )
    result = loop.run(
        query="BM25 RRF Graphiti",
        trace_id="ghost-1",
        approval_granted=True,
        identity=_identity(),
    )
    assert result.ghost_mode is True
    assert result.status == "ok"
    assert len(result.steps) == 4
    assert len(result.checkpoint_ids) == 4
    assert not trace_path.exists()
    assert not trace_path.parent.exists()
    assert not checkpoint_dir.exists()
    assert not (tmp_path / "keys").exists()

    report = verify_trace_chain(store.steps("ghost-1"), signer=store.signer)
    assert report.valid is True
    assert report.checked_steps == 4
    assert checkpoints.list_checkpoints("ghost-1")

    assert loop.purge_ghost_session("ghost-1") is True
    assert store.steps("ghost-1") == []
    assert "ghost-1" not in store.trace_ids()
    assert checkpoints.list_checkpoints("ghost-1") == []
    assert loop.purge_ghost_session("ghost-1") is False


def test_console_ghost_mode_skips_otel_and_purges_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VAYUOS_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    monkeypatch.setenv("VAYUOS_SIGNING_KEY_PATH", str(tmp_path / "keys" / "key.json"))
    state = AgentConsoleState(ghost_mode=True)
    state.otel_exporter.emit_via_sdk = True
    state._base_emit_via_sdk = True
    state.set_ghost_mode(True)
    assert state.otel_exporter.emit_via_sdk is False

    state.record_demo_results()
    snapshot = state.snapshot()
    assert snapshot["ghost_mode"] is True
    assert snapshot["otel"]["enabled"] is False
    assert len(snapshot["traces"]) >= 1
    assert snapshot["checkpoints"]
    trace_id = snapshot["traces"][0]["trace_id"]
    assert not (tmp_path / "checkpoints").exists()
    assert not (tmp_path / "keys").exists()

    verified = state.verify_trace(trace_id)
    assert verified.valid is True
    assert verified.checked_steps == 4

    assert state.purge_ghost_session(trace_id) is True
    after = state.snapshot()
    assert all(trace["trace_id"] != trace_id for trace in after["traces"])
    assert after["checkpoints"] == []
    assert state.otel_exporter.spans == []
    assert all(entry["trace_id"] != trace_id for entry in after["approvals"])

    state.set_ghost_mode(False)
    assert state.otel_exporter.emit_via_sdk is True


# ---------------------------------------------------------------------------
# 3. PLAN / APPROVE / AUTO execution modes
# ---------------------------------------------------------------------------


def _execute_write(
    mode: str, *, auto_plugins: set[str] | None = None, plugin: str = "draft_tool"
) -> tuple[Any, ApprovalQueue, TraceStore]:
    registry, queue, store = _write_registry()
    guard = PolicyGuard(
        SandboxConfig(auto_approved_plugins=auto_plugins or set()),
        execution_mode=mode,  # type: ignore[arg-type]
    )
    execution = registry.execute(
        plugin,
        {"text": "hello"},
        trace_store=store,
        policy_guard=guard,
        trace_id=f"mode-{mode}-{plugin}",
        execution_mode=mode,  # type: ignore[arg-type]
    )
    return execution, queue, store


def test_plan_mode_denies_every_write() -> None:
    execution, queue, _store = _execute_write("PLAN")
    assert execution.status == "denied"
    assert execution.policy_decision == "DENY"
    assert execution.step.execution_mode == "PLAN"
    assert queue.list_all() == []


def test_approve_mode_pauses_writes_in_approval_queue() -> None:
    execution, queue, _store = _execute_write("APPROVE")
    assert execution.status == "awaiting_approval"
    assert execution.policy_decision == "AWAIT_APPROVAL"
    assert execution.step.execution_mode == "APPROVE"
    pending = queue.pending()
    assert len(pending) == 1
    assert pending[0].plugin_name == "draft_tool"


def test_auto_mode_allows_only_allowlisted_low_risk_writes() -> None:
    allowed, allowed_queue, allowed_store = _execute_write(
        "AUTO", auto_plugins={"draft_tool"}
    )
    assert allowed.status == "ok"
    assert allowed.policy_decision == "ALLOW"
    assert allowed.step.execution_mode == "AUTO"
    assert allowed_queue.list_all() == []

    not_listed, not_listed_queue, _ = _execute_write("AUTO")
    assert not_listed.status == "awaiting_approval"
    assert len(not_listed_queue.pending()) == 1

    destructive, destructive_queue, _ = _execute_write(
        "AUTO", auto_plugins={"draft_tool", "danger_tool"}, plugin="danger_tool"
    )
    assert destructive.status == "awaiting_approval"
    assert len(destructive_queue.pending()) == 1

    span = span_from_trace_step(allowed_store.steps("mode-AUTO-draft_tool")[0])
    assert span.attributes["vayu.execution_mode"] == "AUTO"


def test_memory_loop_plan_blocks_maintain_and_records_mode(tmp_path: Path) -> None:
    registry, _queue = _seeded_registry()
    loop_store_path = tmp_path / "loop.jsonl"
    disk_store = TraceStore(loop_store_path, signer=TraceChainSigner.in_memory())
    from runtime.memory_loop import MemoryLoop

    loop = MemoryLoop(
        registry=registry,
        trace_store=disk_store,
        policy_guard=PolicyGuard(execution_mode="PLAN"),
        checkpoint_store=CheckpointStore(tmp_path / "checkpoints"),
        execution_mode="PLAN",
    )
    result = loop.run(
        query="BM25 RRF Graphiti", trace_id="plan-loop", identity=_identity()
    )
    assert result.status == "denied"
    assert result.persisted is False
    assert [step.plugin_name for step in result.steps] == [
        "as_of_retrieval",
        "memory_act",
        "memory_reflect",
        "memory_maintain",
    ]
    assert all(step.execution_mode == "PLAN" for step in result.steps)
    assert result.steps[-1].policy_decision == "DENY"


# ---------------------------------------------------------------------------
# 4. Durable checkpoints, resume, and replay
# ---------------------------------------------------------------------------


def test_checkpoint_resume_and_replay_skip_completed_stages(tmp_path: Path) -> None:
    registry, queue = _seeded_registry()
    store = TraceStore(tmp_path / "traces.jsonl", signer=TraceChainSigner.in_memory())
    cp_store = CheckpointStore(tmp_path / "checkpoints")
    from runtime.memory_loop import MemoryLoop

    guard = PolicyGuard(execution_mode="PLAN")
    loop = MemoryLoop(
        registry=registry,
        trace_store=store,
        policy_guard=guard,
        checkpoint_store=cp_store,
        execution_mode="PLAN",
    )
    first = loop.run(
        query="BM25 RRF Graphiti", trace_id="cp-trace", identity=_identity()
    )
    assert first.status == "denied"
    assert len(first.checkpoint_ids) == 4

    listed = cp_store.list_checkpoints("cp-trace")
    assert [cp.stage_name for cp in listed] == [
        "as_of_retrieval",
        "memory_act",
        "memory_reflect",
        "memory_maintain",
    ]
    assert [cp.step_index for cp in listed] == [1, 2, 3, 4]
    assert listed[0].parent_checkpoint_id is None
    assert listed[1].parent_checkpoint_id == listed[0].checkpoint_id
    assert cp_store.latest("cp-trace") is not None
    assert cp_store.latest("cp-trace").checkpoint_id == listed[-1].checkpoint_id  # type: ignore[union-attr]
    assert (tmp_path / "checkpoints").is_dir()

    act_checkpoint = listed[1]
    guard.execution_mode = "APPROVE"
    loop.execution_mode = "APPROVE"
    resumed = loop.resume("cp-trace", act_checkpoint.checkpoint_id, approval_granted=True)
    assert resumed.status == "ok"
    assert resumed.persisted is True
    assert resumed.trace_id == "cp-trace"
    assert resumed.answer
    assert [execution.plugin_name for execution in resumed.executions] == [
        "memory_reflect",
        "memory_maintain",
    ]
    assert [step.step for step in resumed.steps] == [5, 6]
    assert [step.plugin_name for step in resumed.trace.steps] == [
        "as_of_retrieval",
        "memory_act",
        "memory_reflect",
        "memory_maintain",
        "memory_reflect",
        "memory_maintain",
    ]
    assert queue.list_all() == []

    reflect_checkpoint = listed[2]
    replayed = loop.replay_from("cp-trace", reflect_checkpoint.checkpoint_id, approval_granted=True)
    assert replayed.trace_id.startswith("cp-trace-replay-")
    assert replayed.trace_id != "cp-trace"
    assert replayed.status == "ok"
    assert [execution.plugin_name for execution in replayed.executions] == [
        "memory_reflect",
        "memory_maintain",
    ]
    assert [step.step for step in replayed.steps] == [1, 2]
    assert len(cp_store.list_checkpoints("cp-trace")) == 8

    report = verify_trace_chain(store.steps("cp-trace"), signer=store.signer)
    assert report.valid is True
    assert report.checked_steps == 6


def test_checkpoint_store_memory_only_never_touches_disk(tmp_path: Path) -> None:
    memory_store = CheckpointStore.in_memory()
    assert memory_store.is_memory_only is True
    saved = memory_store.record(
        thread_id="t1", step_index=1, stage_name="as_of_retrieval", state={"a": 1}
    )
    assert memory_store.get_checkpoint("t1", saved.checkpoint_id) is not None
    assert memory_store.latest("t1") is not None
    assert memory_store.list_checkpoints("t1")[0].state == {"a": 1}
    ghost_store = CheckpointStore(tmp_path / "ghost-checkpoints", ghost_mode=True)
    assert ghost_store.is_memory_only is True
    assert not (tmp_path / "ghost-checkpoints").exists()
    assert memory_store.purge_thread("t1") is True
    assert memory_store.latest("t1") is None


# ---------------------------------------------------------------------------
# 5. Console endpoints: execution mode, ghost mode, verify, checkpoints
# ---------------------------------------------------------------------------


def test_console_phase5_endpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VAYUOS_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    monkeypatch.setenv("VAYUOS_SIGNING_KEY_PATH", str(tmp_path / "keys" / "key.json"))
    state = AgentConsoleState()
    app = FastAPI()
    app.include_router(create_agent_console_router(state))
    client = TestClient(app)

    assert client.post("/agent-console/execution-mode", json={"mode": "PLAN"}).status_code == 200
    snapshot = client.post("/agent-console/execution-mode", json={"mode": "AUTO"}).json()
    assert snapshot["execution_mode"] == "AUTO"
    assert snapshot["execution_modes"] == ["PLAN", "APPROVE", "AUTO"]
    assert client.post("/agent-console/execution-mode", json={"mode": "APPROVE"}).status_code == 200

    ghost = client.post("/agent-console/ghost-mode", json={"ghost_mode": True}).json()
    assert ghost["ghost_mode"] is True
    run = client.post("/agent-console/demo/run").json()
    trace_id = run["traces"][0]["trace_id"]
    verify = client.post(f"/agent-console/traces/{trace_id}/verify").json()
    assert verify["valid"] is True
    assert verify["algorithm"] == "ed25519"
    assert verify["checked_steps"] == 4
    assert verify["broken_at_step"] is None

    checkpoints = client.get("/agent-console/checkpoints").json()["checkpoints"]
    assert len(checkpoints) == 4
    replay_cp = next(cp for cp in checkpoints if cp["stage_name"] == "memory_reflect")
    replay = client.post(
        "/agent-console/checkpoints/replay",
        json={
            "thread_id": replay_cp["thread_id"],
            "checkpoint_id": replay_cp["checkpoint_id"],
            "action": "replay",
            "approval_granted": True,
        },
    )
    assert replay.status_code == 200
    body = replay.json()
    assert body["result"]["trace_id"].startswith(f"{trace_id}-replay-")
    assert body["result"]["status"] == "ok"

    assert client.post("/agent-console/traces/missing/verify").status_code == 404
    purged = client.post("/agent-console/ghost/purge", json={"trace_id": trace_id}).json()
    assert purged["purged"] is True
    assert all(trace["trace_id"] != trace_id for trace in purged["traces"])
    assert not (tmp_path / "checkpoints").exists()

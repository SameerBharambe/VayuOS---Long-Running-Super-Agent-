"""Wave 3 Track 3A tests for SagaCompensator, HandoffManager, and DurableWorkflowRunner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ontology.policy_engine import PolicyEngine, ReversibilityClass, issue_approval_token
from runtime.confidence_gate import ConfidenceGate
from runtime.handoff_manager import (
    ComputeTarget,
    HandoffIntegrityError,
    HandoffManager,
    HandoffSplitBrainError,
)
from runtime.idempotency_guard import IdempotencyGuard
from runtime.saga_compensator import (
    CompensationStatus,
    ExecutedStep,
    SagaCompensator,
)
from runtime.temporal_workflows import (
    DurableWorkflowRunner,
    FileCheckpointStore,
    InMemoryCheckpointStore,
    VerifiableAgentWorkflow,
    WorkflowStatus,
    WorkflowStep,
)


def test_saga_compensator_reverse_order_and_skips_irreversible() -> None:
    """SagaCompensator rolls back in strict reverse order and skips irreversible_draft_first."""
    rollback_order: list[tuple[str, dict[str, Any], Any]] = []
    compensator = SagaCompensator()

    def undo_branch(args: dict[str, Any], result: Any) -> dict[str, Any]:
        rollback_order.append(("undo_branch", args, result))
        return {"deleted_branch": result["branch"]}

    def undo_draft(args: dict[str, Any], result: Any) -> dict[str, Any]:
        rollback_order.append(("undo_draft", args, result))
        return {"undone": True}

    def undo_sandbox(args: dict[str, Any], result: Any) -> dict[str, Any]:
        rollback_order.append(("undo_sandbox", args, result))
        return {"destroyed_vm": result["vm_id"]}

    compensator.register("undo_branch", undo_branch)
    compensator.register("undo_draft", undo_draft)
    compensator.register("undo_sandbox", undo_sandbox)

    executed_steps = [
        ExecutedStep(
            step_id="step-1",
            tool_name="create_sandbox",
            reversibility=ReversibilityClass.COMPENSABLE,
            compensate_tool="undo_sandbox",
            args={"image": "ubuntu-24"},
            result={"vm_id": "vm-001"},
        ),
        ExecutedStep.model_validate(
            {
                "step_id": "step-2",
                "tool_name": "dispatch_webhook",
                "reversibility": "irreversible_draft_first",
                "compensate_tool": "undo_draft",
                "args": {"target": "ops"},
                "result": {"sent": True},
            }
        ),
        ExecutedStep(
            step_id="step-3",
            tool_name="create_branch",
            reversibility=ReversibilityClass.COMPENSABLE,
            compensate_tool="undo_branch",
            args={"name": "feat/wave3"},
            result={"branch": "feat/wave3"},
        ),
    ]

    saga_result = compensator.compensate(
        executed_steps,
        failure_reason="Step 4 deployment failed",
    )

    assert saga_result.success is True
    assert saga_result.failure_reason == "Step 4 deployment failed"
    assert saga_result.compensated_step_ids == ["step-3", "step-1"]
    assert saga_result.skipped_step_ids == ["step-2"]
    assert saga_result.failed_step_ids == []
    assert [record.step_id for record in saga_result.records] == [
        "step-3",
        "step-2",
        "step-1",
    ]
    assert [record.status for record in saga_result.records] == [
        CompensationStatus.COMPENSATED,
        CompensationStatus.SKIPPED_IRREVERSIBLE,
        CompensationStatus.COMPENSATED,
    ]
    assert [entry[0] for entry in rollback_order] == ["undo_branch", "undo_sandbox"]
    assert rollback_order[0][2] == {"branch": "feat/wave3"}
    assert rollback_order[1][2] == {"vm_id": "vm-001"}


def test_saga_compensator_continues_on_compensation_failure() -> None:
    """A failing compensator records FAILED status but still rolls back earlier steps."""
    called: list[str] = []
    compensator = SagaCompensator()

    def undo_first(step: ExecutedStep) -> str:
        called.append(step.step_id)
        return "ok"

    def broken_undo(args: dict[str, Any], result: Any) -> None:
        called.append("step-2")
        raise RuntimeError("cleanup API timeout")

    compensator.register("undo_first", undo_first)
    compensator.register("broken_undo", broken_undo)

    steps = [
        ExecutedStep(
            step_id="step-1",
            tool_name="alloc",
            reversibility=ReversibilityClass.COMPENSABLE,
            compensate_tool="undo_first",
        ),
        ExecutedStep(
            step_id="step-2",
            tool_name="provision",
            reversibility=ReversibilityClass.COMPENSABLE,
            compensate_tool="broken_undo",
        ),
    ]

    result = compensator.compensate(steps)

    assert result.success is False
    assert called == ["step-2", "step-1"]
    assert result.failed_step_ids == ["step-2"]
    assert result.compensated_step_ids == ["step-1"]
    assert result.records[0].status == CompensationStatus.FAILED
    assert result.records[0].error == "cleanup API timeout"
    assert result.records[1].status == CompensationStatus.COMPENSATED


def test_handoff_manager_laptop_daytona_skypilot_and_split_brain() -> None:
    """HandoffManager transfers state Laptop <-> Daytona <-> SkyPilot and blocks stale tokens."""
    laptop_mgr = HandoffManager()
    daytona_mgr = HandoffManager()
    skypilot_mgr = HandoffManager()

    snap1 = laptop_mgr.package_handoff(
        session_id="sess-42",
        mcp_session_id="mcp-abc",
        source_target=ComputeTarget.LAPTOP,
        dest_target=ComputeTarget.DAYTONA_VM,
        git_diff="diff --git a/app.py b/app.py\n+print('hello')\n",
        untracked_files={"notes.txt": "checkpoint 1"},
    )
    assert snap1.fencing_token == 1
    assert snap1.verify_integrity() is True

    accepted_daytona = daytona_mgr.accept_handoff(snap1)
    assert accepted_daytona.dest_target == ComputeTarget.DAYTONA_VM
    assert daytona_mgr.get_active_target("sess-42") == ComputeTarget.DAYTONA_VM
    assert daytona_mgr.get_accepted_token("sess-42") == 1

    # Replaying the exact same snapshot on Daytona violates strict monotonicity.
    with pytest.raises(HandoffSplitBrainError):
        daytona_mgr.accept_handoff(snap1)

    snap2 = daytona_mgr.package_handoff(
        session_id="sess-42",
        mcp_session_id="mcp-abc",
        source_target=ComputeTarget.DAYTONA_VM,
        dest_target=ComputeTarget.SKYPILOT_GPU,
        git_diff="diff --git a/train.py b/train.py\n+epochs=10\n",
        untracked_files={"weights.meta": "v2"},
    )
    assert snap2.fencing_token == 2

    accepted_sky = skypilot_mgr.accept_handoff(snap2)
    assert accepted_sky.dest_target == ComputeTarget.SKYPILOT_GPU
    assert skypilot_mgr.get_active_target("sess-42") == ComputeTarget.SKYPILOT_GPU

    # Stale Laptop snapshot (token=1) cannot split-brain SkyPilot (token=2).
    with pytest.raises(HandoffSplitBrainError):
        skypilot_mgr.accept_handoff(snap1)

    # Attempting to package a new handoff with a stale explicit fencing token is rejected.
    with pytest.raises(HandoffSplitBrainError):
        daytona_mgr.package_handoff(
            session_id="sess-42",
            mcp_session_id="mcp-abc",
            source_target=ComputeTarget.DAYTONA_VM,
            dest_target=ComputeTarget.LAPTOP,
            fencing_token=2,
        )

    # Round-trip back from SkyPilot GPU to Laptop with token=3 succeeds.
    snap3 = skypilot_mgr.package_handoff(
        session_id="sess-42",
        mcp_session_id="mcp-abc",
        source_target=ComputeTarget.SKYPILOT_GPU,
        dest_target=ComputeTarget.LAPTOP,
        git_diff="",
        untracked_files={"metrics.json": '{"loss": 0.02}'},
    )
    assert snap3.fencing_token == 3
    accepted_back = laptop_mgr.accept_handoff(snap3)
    assert accepted_back.dest_target == ComputeTarget.LAPTOP
    assert laptop_mgr.get_accepted_token("sess-42") == 3

    # Tampering with snapshot payload invalidates snapshot_sha256.
    tampered = snap3.model_copy(update={"git_diff": "malicious diff"})
    with pytest.raises(HandoffIntegrityError):
        laptop_mgr.accept_handoff(tampered)


def test_durable_workflow_runner_end_to_end_and_file_checkpoints(tmp_path: Path) -> None:
    """DurableWorkflowRunner executes steps end-to-end and persists checkpoints to disk."""
    store = FileCheckpointStore(tmp_path / "checkpoints")
    policy = PolicyEngine(
        {
            "environment": "dev",
            "tools": {
                "fetch_spec": {"reversibility": "REVERSIBLE", "is_write": False},
                "create_workspace": {"reversibility": "COMPENSABLE", "is_write": True},
                "run_tests": {"reversibility": "COMPENSABLE", "is_write": True},
            },
        }
    )
    runner = DurableWorkflowRunner(
        policy_engine=policy,
        confidence_gate=ConfidenceGate(threshold=0.80),
        idempotency_guard=IdempotencyGuard(),
        checkpoint_store=store,
    )

    execution_counts: dict[str, int] = {}

    def fetch_spec(args: dict[str, Any]) -> dict[str, Any]:
        execution_counts["fetch_spec"] = execution_counts.get("fetch_spec", 0) + 1
        return {"spec": args["doc"]}

    def create_workspace(args: dict[str, Any]) -> dict[str, Any]:
        execution_counts["create_workspace"] = execution_counts.get("create_workspace", 0) + 1
        return {"ws_id": f"ws-{args['name']}"}

    def run_tests(args: dict[str, Any]) -> dict[str, Any]:
        execution_counts["run_tests"] = execution_counts.get("run_tests", 0) + 1
        return {"passed": True}

    runner.register_tool("fetch_spec", fetch_spec, compensate_tool="noop_fetch", compensator=lambda: None)
    runner.register_tool(
        "create_workspace",
        create_workspace,
        compensate_tool="delete_workspace",
        compensator=lambda args, res: {"deleted": res["ws_id"]},
    )
    runner.register_tool(
        "run_tests",
        run_tests,
        compensate_tool="cleanup_tests",
        compensator=lambda args, res: {"cleaned": True},
    )

    workflow = VerifiableAgentWorkflow(
        workflow_id="wf-e2e-1",
        tenant_id="tenant-a",
        session_id="sess-a",
        steps=[
            WorkflowStep(
                step_id="s1",
                tool_name="fetch_spec",
                args={"doc": "v7.md"},
                reversibility=ReversibilityClass.REVERSIBLE,
                compensate_tool="noop_fetch",
                calibrated_confidence=0.95,
            ),
            WorkflowStep(
                step_id="s2",
                tool_name="create_workspace",
                args={"name": "alpha"},
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="delete_workspace",
                calibrated_confidence=0.90,
            ),
            WorkflowStep(
                step_id="s3",
                tool_name="run_tests",
                args={"suite": "unit"},
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="cleanup_tests",
                calibrated_confidence=0.92,
            ),
        ],
    )

    state = runner.run(workflow)
    assert state.status == WorkflowStatus.COMPLETED
    assert state.current_step_index == 3
    assert [step.step_id for step in state.completed_steps] == ["s1", "s2", "s3"]
    assert state.step_results["s2"] == {"ws_id": "ws-alpha"}

    persisted = store.load("wf-e2e-1")
    assert persisted is not None
    assert persisted.status == WorkflowStatus.COMPLETED
    assert len(persisted.completed_steps) == 3

    # Resuming an already completed workflow returns the persisted checkpoint without re-running.
    resumed = runner.run(workflow, resume=True)
    assert resumed.status == WorkflowStatus.COMPLETED
    assert execution_counts == {"fetch_spec": 1, "create_workspace": 1, "run_tests": 1}


def test_durable_workflow_runner_triggers_reverse_saga_on_step_4_failure() -> None:
    """Mid-flight failure at step 4 triggers reverse Saga compensation and durable checkpointing."""
    store = InMemoryCheckpointStore()
    policy = PolicyEngine(
        {
            "environment": "dev",
            "tools": {
                "provision_vm": {"reversibility": "COMPENSABLE", "is_write": True},
                "send_notice": {
                    "reversibility": "IRREVERSIBLE_DRAFT_FIRST",
                    "is_write": True,
                },
                "open_pr": {"reversibility": "COMPENSABLE", "is_write": True},
                "deploy_release": {"reversibility": "COMPENSABLE", "is_write": True},
            },
        },
        secret_key="test-secret-key",
        require_staged_draft=False,
    )
    runner = DurableWorkflowRunner(
        policy_engine=policy,
        checkpoint_store=store,
    )

    compensation_log: list[str] = []

    runner.register_tool(
        "provision_vm",
        lambda args: {"vm_id": "vm-99"},
        compensate_tool="destroy_vm",
        compensator=lambda args, res: compensation_log.append(f"destroy:{res['vm_id']}"),
    )
    runner.register_tool(
        "send_notice",
        lambda args: {"message_id": "msg-1"},
    )
    runner.register_tool(
        "open_pr",
        lambda args: {"pr_number": 77},
        compensate_tool="close_pr",
        compensator=lambda args, res: compensation_log.append(f"close:{res['pr_number']}"),
    )

    def failing_deploy(args: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("canary healthcheck failed")

    runner.register_tool(
        "deploy_release",
        failing_deploy,
        compensate_tool="rollback_release",
        compensator=lambda args, res: compensation_log.append("rollback_release"),
    )

    notice_args = {"channel": "#ops", "msg": "starting rollout"}
    notice_token = issue_approval_token(
        tenant_id="tenant-x",
        session_id="sess-x",
        tool_name="send_notice",
        args=notice_args,
        secret_key="test-secret-key",
    )

    workflow = VerifiableAgentWorkflow(
        workflow_id="wf-saga-fail-4",
        tenant_id="tenant-x",
        session_id="sess-x",
        steps=[
            WorkflowStep(
                step_id="step-1",
                tool_name="provision_vm",
                args={"size": "gpu-small"},
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="destroy_vm",
            ),
            WorkflowStep(
                step_id="step-2",
                tool_name="send_notice",
                args=notice_args,
                reversibility=ReversibilityClass.IRREVERSIBLE_DRAFT_FIRST,
                approval_token=notice_token,
            ),
            WorkflowStep(
                step_id="step-3",
                tool_name="open_pr",
                args={"branch": "release-v7"},
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="close_pr",
            ),
            WorkflowStep(
                step_id="step-4",
                tool_name="deploy_release",
                args={"tag": "v7.0.0"},
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="rollback_release",
            ),
        ],
    )

    state = runner.run(workflow)

    assert state.status == WorkflowStatus.COMPENSATED
    assert state.current_step_index == 3
    assert state.error is not None
    assert "canary healthcheck failed" in state.error
    assert state.compensation_result is not None
    assert state.compensation_result.success is True
    assert state.compensation_result.compensated_step_ids == ["step-3", "step-1"]
    assert state.compensation_result.skipped_step_ids == ["step-2"]
    assert compensation_log == ["close:77", "destroy:vm-99"]

    persisted = store.load("wf-saga-fail-4")
    assert persisted is not None
    assert persisted.status == WorkflowStatus.COMPENSATED
    assert persisted.compensation_result is not None
    assert persisted.compensation_result.compensated_step_ids == ["step-3", "step-1"]
    assert len(store.get_history("wf-saga-fail-4")) >= 4


def test_durable_workflow_runner_gates_halt_and_resume() -> None:
    """ConfidenceGate and 2-phase PolicyEngine halts persist checkpoints and resume cleanly."""
    store = InMemoryCheckpointStore()
    secret = "workflow-hmac-secret"
    policy = PolicyEngine(
        {
            "environment": "dev",
            "tools": {
                "prepare_data": {"reversibility": "COMPENSABLE", "is_write": True},
                "wire_transfer": {
                    "reversibility": "IRREVERSIBLE_DRAFT_FIRST",
                    "is_write": True,
                },
            },
        },
        secret_key=secret,
        require_staged_draft=True,
    )
    runner = DurableWorkflowRunner(
        policy_engine=policy,
        confidence_gate=ConfidenceGate(threshold=0.80),
        checkpoint_store=store,
    )

    calls: list[str] = []

    def prepare_data(args: dict[str, Any]) -> dict[str, Any]:
        calls.append("prepare_data")
        return {"batch": args["batch"]}

    def wire_transfer(args: dict[str, Any]) -> dict[str, Any]:
        calls.append("wire_transfer")
        return {"tx": "tx-500"}

    runner.register_tool(
        "prepare_data",
        prepare_data,
        compensate_tool="discard_data",
        compensator=lambda args, res: None,
    )
    runner.register_tool("wire_transfer", wire_transfer)

    transfer_args = {"account": "acct-9", "amount": 250}
    workflow = VerifiableAgentWorkflow(
        workflow_id="wf-halt-resume",
        tenant_id="tenant-h",
        session_id="sess-h",
        steps=[
            WorkflowStep(
                step_id="step-1",
                tool_name="prepare_data",
                args={"batch": "b1"},
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="discard_data",
                calibrated_confidence=0.95,
            ),
            WorkflowStep(
                step_id="step-2",
                tool_name="wire_transfer",
                args=transfer_args,
                reversibility=ReversibilityClass.IRREVERSIBLE_DRAFT_FIRST,
                calibrated_confidence=0.55,
                blast_radius="high",
            ),
        ],
    )

    # First run completes step-1 and halts at step-2 due to low confidence + high blast radius.
    halted_confidence = runner.run(workflow)
    assert halted_confidence.status == WorkflowStatus.HALTED_CONFIDENCE
    assert halted_confidence.halted_step_id == "step-2"
    assert len(halted_confidence.clarification_questions) >= 2
    assert calls == ["prepare_data"]

    # Resume with explicit override + sufficient confidence: now stages draft and awaits approval.
    awaiting_approval = runner.resume(
        workflow,
        step_updates={
            "step-2": {
                "calibrated_confidence": 0.92,
                "explicit_override": True,
            }
        },
    )
    assert awaiting_approval.status == WorkflowStatus.AWAITING_APPROVAL
    assert awaiting_approval.staged_draft_id is not None
    assert calls == ["prepare_data"]

    # Resume with signed ApprovalToken bound to exact arguments completes step-2 without re-running step-1.
    token = issue_approval_token(
        tenant_id="tenant-h",
        session_id="sess-h",
        tool_name="wire_transfer",
        args=transfer_args,
        secret_key=secret,
    )
    completed = runner.resume(
        workflow,
        step_updates={
            "step-2": {
                "calibrated_confidence": 0.92,
                "explicit_override": True,
                "approval_token": token,
                "draft_id": awaiting_approval.staged_draft_id,
            }
        },
    )
    assert completed.status == WorkflowStatus.COMPLETED
    assert calls == ["prepare_data", "wire_transfer"]
    assert completed.step_results["step-2"] == {"tx": "tx-500"}


def test_durable_workflow_runner_policy_block_triggers_compensation() -> None:
    """A hard PolicyEngine BLOCK mid-flight triggers reverse Saga compensation."""
    policy = PolicyEngine(
        {
            "environment": "prod",
            "block_prod_writes": True,
            "tools": {
                "stage_artifact": {
                    "reversibility": "COMPENSABLE",
                    "is_write": False,
                },
                "mutate_prod_db": {
                    "reversibility": "COMPENSABLE",
                    "is_write": True,
                },
            },
        }
    )
    runner = DurableWorkflowRunner(policy_engine=policy)
    compensated: list[str] = []

    runner.register_tool(
        "stage_artifact",
        lambda args: {"artifact_id": "art-1"},
        compensate_tool="delete_artifact",
        compensator=lambda args, res: compensated.append(res["artifact_id"]),
    )
    runner.register_tool(
        "mutate_prod_db",
        lambda args: {"mutated": True},
        compensate_tool="revert_prod_db",
        compensator=lambda args, res: compensated.append("reverted"),
    )

    workflow = VerifiableAgentWorkflow(
        workflow_id="wf-policy-block",
        environment="prod",
        steps=[
            WorkflowStep(
                step_id="step-1",
                tool_name="stage_artifact",
                args={"artifact": "build.tar"},
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="delete_artifact",
            ),
            WorkflowStep(
                step_id="step-2",
                tool_name="mutate_prod_db",
                args={"sql": "UPDATE users SET active=1"},
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="revert_prod_db",
            ),
        ],
    )

    state = runner.run(workflow)
    assert state.status == WorkflowStatus.COMPENSATED
    assert state.error is not None
    assert "Policy blocked" in state.error
    assert compensated == ["art-1"]

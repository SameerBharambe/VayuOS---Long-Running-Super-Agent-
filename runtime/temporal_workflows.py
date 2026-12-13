"""Typed Temporal-compatible durable workflow contracts and Saga-backed runner."""

from __future__ import annotations

import copy
import os
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator, model_validator

from ontology.policy_engine import (
    ApprovalToken,
    EnforcementMode,
    PolicyEngine,
    ReversibilityClass,
)
from ontology.taint_tracker import ProvenanceEnvelope
from runtime.confidence_gate import BlastRadius, ClarificationRequest, ConfidenceGate
from runtime.idempotency_guard import IdempotencyGuard
from runtime.saga_compensator import (
    CompensationCallable,
    ExecutedStep,
    SagaCompensator,
    SagaResult,
)

ToolHandler = Callable[[dict[str, Any]], Any]


class WorkflowStatus(StrEnum):
    """Lifecycle states for a durable verifiable workflow execution."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    HALTED_CONFIDENCE = "HALTED_CONFIDENCE"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    COMPENSATED = "COMPENSATED"
    FAILED = "FAILED"


def _normalize_reversibility(value: ReversibilityClass | str) -> ReversibilityClass:
    if isinstance(value, ReversibilityClass):
        return value
    normalized = str(value).strip().upper()
    try:
        return ReversibilityClass(normalized)
    except ValueError as exc:
        raise ValueError(f"Unsupported reversibility class: {value!r}") from exc


class WorkflowStep(BaseModel):
    """Typed step contract executed inside a VerifiableAgentWorkflow."""

    step_id: str
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    reversibility: ReversibilityClass = ReversibilityClass.COMPENSABLE
    compensate_tool: str | None = None
    usd_amount: float = 0.0
    calibrated_confidence: float = 1.0
    blast_radius: BlastRadius = "low"
    explicit_override: bool = False
    environment: str | None = None
    approval_token: ApprovalToken | None = None
    draft_id: str | None = None
    idempotency_ttl_seconds: float | None = None
    taint_envelope: ProvenanceEnvelope | None = None
    auto_executed_classes: list[ReversibilityClass] | None = None

    @field_validator("step_id", "tool_name")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier must not be empty")
        return cleaned

    @field_validator("reversibility", mode="before")
    @classmethod
    def _validate_reversibility(cls, value: ReversibilityClass | str) -> ReversibilityClass:
        return _normalize_reversibility(value)

    @field_validator("calibrated_confidence")
    @classmethod
    def _validate_confidence(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"calibrated_confidence must be in [0.0, 1.0], got {value}")
        return value


class WorkflowExecutionState(BaseModel):
    """Durable checkpointable execution state for a VerifiableAgentWorkflow."""

    workflow_id: str
    workflow_type: str = "VerifiableAgentWorkflow"
    tenant_id: str = "default"
    session_id: str = "default"
    status: WorkflowStatus = WorkflowStatus.PENDING
    current_step_index: int = 0
    completed_steps: list[ExecutedStep] = Field(default_factory=list)
    step_results: dict[str, Any] = Field(default_factory=dict)
    compensation_result: SagaResult | None = None
    halted_step_id: str | None = None
    halted_reason: str | None = None
    clarification_questions: list[ClarificationRequest] = Field(default_factory=list)
    staged_draft_id: str | None = None
    error: str | None = None
    fencing_token: int = 1
    checkpoint_history: list[dict[str, Any]] = Field(default_factory=list)
    updated_at: float = Field(default_factory=time.time)


@runtime_checkable
class CheckpointStore(Protocol):
    """Durable checkpoint persistence backend contract."""

    def save(self, state: WorkflowExecutionState) -> None:
        """Persist the latest workflow execution state checkpoint."""
        ...

    def load(self, workflow_id: str) -> WorkflowExecutionState | None:
        """Load the latest checkpointed state for workflow_id, or None if absent."""
        ...

    def list_workflows(self) -> list[str]:
        """Return all persisted workflow IDs."""
        ...


class InMemoryCheckpointStore:
    """Thread-safe in-memory durable checkpoint store retaining snapshot history."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[str, WorkflowExecutionState] = {}
        self._history: dict[str, list[WorkflowExecutionState]] = {}

    def save(self, state: WorkflowExecutionState) -> None:
        """Persist a deep-copied checkpoint snapshot in memory."""
        snapshot = WorkflowExecutionState.model_validate_json(state.model_dump_json())
        with self._lock:
            self._states[state.workflow_id] = snapshot
            self._history.setdefault(state.workflow_id, []).append(
                snapshot.model_copy(deep=True)
            )

    def load(self, workflow_id: str) -> WorkflowExecutionState | None:
        """Return a deep copy of the latest persisted state for workflow_id."""
        with self._lock:
            state = self._states.get(workflow_id)
            return state.model_copy(deep=True) if state is not None else None

    def get_history(self, workflow_id: str) -> list[WorkflowExecutionState]:
        """Return all saved checkpoint snapshots for workflow_id in chronological order."""
        with self._lock:
            return [s.model_copy(deep=True) for s in self._history.get(workflow_id, ())]

    def list_workflows(self) -> list[str]:
        """Return all persisted workflow IDs."""
        with self._lock:
            return list(self._states.keys())


class FileCheckpointStore:
    """JSON file-backed checkpoint store using atomic write-and-replace persistence."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path_for(self, workflow_id: str) -> Path:
        safe_id = workflow_id.replace("/", "_").replace("\\", "_")
        return self.directory / f"{safe_id}.json"

    def save(self, state: WorkflowExecutionState) -> None:
        """Atomically persist workflow state as JSON on disk."""
        target = self._path_for(state.workflow_id)
        payload = state.model_dump_json(indent=2)
        with self._lock:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{target.stem}_",
                suffix=".tmp",
                dir=str(self.directory),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                os.replace(tmp_name, target)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise

    def load(self, workflow_id: str) -> WorkflowExecutionState | None:
        """Load and validate workflow state JSON from disk, or return None if missing."""
        target = self._path_for(workflow_id)
        with self._lock:
            if not target.exists():
                return None
            raw = target.read_text(encoding="utf-8")
        return WorkflowExecutionState.model_validate_json(raw)

    def list_workflows(self) -> list[str]:
        """Return workflow IDs corresponding to persisted JSON checkpoint files."""
        with self._lock:
            return sorted(path.stem for path in self.directory.glob("*.json"))


class VerifiableAgentWorkflow(BaseModel):
    """Temporal-compatible declarative contract for verifiable multi-step agent execution."""

    workflow_id: str
    steps: list[WorkflowStep] = Field(default_factory=list)
    tenant_id: str = "default"
    session_id: str = "default"
    workflow_type: str = "VerifiableAgentWorkflow"
    task_queue: str = "verifiable-agent-task-queue"
    environment: str | None = None
    fencing_token: int = 1

    @field_validator("workflow_id", "tenant_id", "session_id", "workflow_type", "task_queue")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Workflow metadata field must not be empty")
        return cleaned

    @model_validator(mode="after")
    def _validate_unique_step_ids(self) -> VerifiableAgentWorkflow:
        seen: set[str] = set()
        for step in self.steps:
            if step.step_id in seen:
                raise ValueError(f"Duplicate step_id '{step.step_id}' in workflow '{self.workflow_id}'")
            seen.add(step.step_id)
        return self

    def add_step(self, step: WorkflowStep) -> None:
        """Append a WorkflowStep while preserving step_id uniqueness."""
        if any(existing.step_id == step.step_id for existing in self.steps):
            raise ValueError(f"Duplicate step_id '{step.step_id}' in workflow '{self.workflow_id}'")
        self.steps.append(step)

    def get_step(self, step_id: str) -> WorkflowStep | None:
        """Return the WorkflowStep matching step_id, or None."""
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def to_temporal_payload(self) -> dict[str, Any]:
        """Serialize the workflow definition into a Temporal-compatible JSON dictionary."""
        return self.model_dump(mode="json")


class DurableWorkflowRunner:
    """Executes VerifiableAgentWorkflow with gates, policy, idempotency, checkpoints, and Sagas."""

    def __init__(
        self,
        *,
        policy_engine: PolicyEngine | None = None,
        confidence_gate: ConfidenceGate | None = None,
        idempotency_guard: IdempotencyGuard | None = None,
        saga_compensator: SagaCompensator | None = None,
        checkpoint_store: CheckpointStore | None = None,
        tool_handlers: Mapping[str, ToolHandler] | None = None,
    ) -> None:
        self.policy_engine: PolicyEngine = (
            policy_engine if policy_engine is not None else PolicyEngine({"environment": "dev"})
        )
        self.confidence_gate: ConfidenceGate = (
            confidence_gate if confidence_gate is not None else ConfidenceGate()
        )
        self.idempotency_guard: IdempotencyGuard = (
            idempotency_guard if idempotency_guard is not None else IdempotencyGuard()
        )
        self.saga_compensator: SagaCompensator = (
            saga_compensator if saga_compensator is not None else SagaCompensator()
        )
        self.checkpoint_store: CheckpointStore = (
            checkpoint_store if checkpoint_store is not None else InMemoryCheckpointStore()
        )
        self._tool_handlers: dict[str, ToolHandler] = {}
        if tool_handlers is not None:
            for name, handler in tool_handlers.items():
                self.register_tool(name, handler)

    def register_tool(
        self,
        tool_name: str,
        handler: ToolHandler,
        *,
        compensate_tool: str | None = None,
        compensator: CompensationCallable | None = None,
    ) -> None:
        """Register a forward tool handler and optionally its compensation callable."""
        clean_name = tool_name.strip()
        if not clean_name:
            raise ValueError("tool_name must not be empty")
        if not callable(handler):
            raise TypeError(f"Handler for {clean_name!r} must be callable")
        self._tool_handlers[clean_name] = handler
        if compensator is not None:
            comp_name = compensate_tool or f"compensate_{clean_name}"
            self.saga_compensator.register(comp_name, compensator)

    def register_compensator(self, compensate_tool: str, fn: CompensationCallable) -> None:
        """Register a rollback callable with the underlying SagaCompensator."""
        self.saga_compensator.register(compensate_tool, fn)

    def get_checkpoint(self, workflow_id: str) -> WorkflowExecutionState | None:
        """Load the latest persisted WorkflowExecutionState for workflow_id."""
        return self.checkpoint_store.load(workflow_id)

    def _persist_checkpoint(
        self,
        state: WorkflowExecutionState,
        *,
        event: str,
        step_id: str | None = None,
    ) -> None:
        state.updated_at = time.time()
        state.checkpoint_history.append(
            {
                "event": event,
                "step_id": step_id,
                "status": state.status.value,
                "current_step_index": state.current_step_index,
                "completed_count": len(state.completed_steps),
                "timestamp": state.updated_at,
            }
        )
        self.checkpoint_store.save(state)

    def _trigger_compensation(
        self,
        state: WorkflowExecutionState,
        *,
        failed_step: WorkflowStep,
        reason: str,
    ) -> WorkflowExecutionState:
        state.error = reason
        saga_result = self.saga_compensator.compensate(
            state.completed_steps,
            failure_reason=reason,
        )
        state.compensation_result = saga_result
        state.status = (
            WorkflowStatus.COMPENSATED if saga_result.success else WorkflowStatus.FAILED
        )
        self._persist_checkpoint(
            state,
            event="saga_compensated" if saga_result.success else "saga_compensation_failed",
            step_id=failed_step.step_id,
        )
        return state

    def run(
        self,
        workflow: VerifiableAgentWorkflow,
        *,
        resume: bool = False,
    ) -> WorkflowExecutionState:
        """Execute workflow steps durably, triggering reverse Saga compensation on failure."""
        state: WorkflowExecutionState | None = None
        if resume:
            loaded = self.checkpoint_store.load(workflow.workflow_id)
            if loaded is not None:
                if loaded.status == WorkflowStatus.COMPLETED:
                    return loaded
                if loaded.status in {WorkflowStatus.COMPENSATED, WorkflowStatus.FAILED}:
                    return loaded
                state = loaded
                state.status = WorkflowStatus.RUNNING
                state.halted_reason = None
                state.halted_step_id = None
                state.clarification_questions = []

        if state is None:
            state = WorkflowExecutionState(
                workflow_id=workflow.workflow_id,
                workflow_type=workflow.workflow_type,
                tenant_id=workflow.tenant_id,
                session_id=workflow.session_id,
                status=WorkflowStatus.RUNNING,
                fencing_token=workflow.fencing_token,
            )

        self._persist_checkpoint(state, event="workflow_started")

        while state.current_step_index < len(workflow.steps):
            step = workflow.steps[state.current_step_index]
            step_env = step.environment or workflow.environment

            gate_decision = self.confidence_gate.evaluate(
                calibrated_confidence=step.calibrated_confidence,
                blast_radius=step.blast_radius,
                action_name=step.tool_name,
                explicit_override=step.explicit_override,
                context={"target": step.step_id},
            )
            if not gate_decision.allowed:
                state.status = WorkflowStatus.HALTED_CONFIDENCE
                state.halted_step_id = step.step_id
                state.halted_reason = gate_decision.reason
                state.clarification_questions = list(gate_decision.questions)
                self._persist_checkpoint(
                    state,
                    event="halted_confidence",
                    step_id=step.step_id,
                )
                return state

            phase: Literal["auto", "stage_draft", "signed_commit"]
            if step.approval_token is not None:
                phase = "signed_commit"
            elif step.reversibility == ReversibilityClass.IRREVERSIBLE_DRAFT_FIRST:
                phase = "stage_draft"
            else:
                phase = "auto"

            args_or_envelope: dict[str, Any] | ProvenanceEnvelope = (
                step.taint_envelope if step.taint_envelope is not None else step.args
            )
            policy_decision = self.policy_engine.evaluate(
                tool_name=step.tool_name,
                args=args_or_envelope,
                usd_amount=step.usd_amount,
                auto_executed_classes=step.auto_executed_classes,
                approval_token=step.approval_token,
                tenant_id=workflow.tenant_id,
                session_id=workflow.session_id,
                environment=step_env,
                phase=phase,
                draft_id=step.draft_id or state.staged_draft_id,
            )

            if not policy_decision.allowed:
                if policy_decision.mode == EnforcementMode.HUMAN_REQUIRED:
                    state.status = WorkflowStatus.AWAITING_APPROVAL
                    state.halted_step_id = step.step_id
                    state.halted_reason = policy_decision.reason
                    if policy_decision.draft_id is not None:
                        state.staged_draft_id = policy_decision.draft_id
                    self._persist_checkpoint(
                        state,
                        event="awaiting_approval",
                        step_id=step.step_id,
                    )
                    return state

                return self._trigger_compensation(
                    state,
                    failed_step=step,
                    reason=f"Policy blocked step '{step.step_id}' ({step.tool_name}): {policy_decision.reason}",
                )

            handler = self._tool_handlers.get(step.tool_name)
            if handler is None:
                return self._trigger_compensation(
                    state,
                    failed_step=step,
                    reason=f"No tool handler registered for '{step.tool_name}' at step '{step.step_id}'",
                )

            action_key = f"{workflow.workflow_id}:{step.step_id}:{step.tool_name}"
            payload_copy = copy.deepcopy(step.args)

            def _invoke_step(
                fn: ToolHandler = handler,
                call_args: dict[str, Any] = payload_copy,
            ) -> Any:
                return fn(call_args)

            try:
                result: Any = self.idempotency_guard.execute_once(
                    tenant_id=workflow.tenant_id,
                    action_name=action_key,
                    payload=payload_copy,
                    fn=_invoke_step,
                    ttl_seconds=step.idempotency_ttl_seconds,
                    release_on_error=True,
                )
            except Exception as exc:
                return self._trigger_compensation(
                    state,
                    failed_step=step,
                    reason=(
                        f"Step '{step.step_id}' ({step.tool_name}) failed: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                )

            executed = ExecutedStep(
                step_id=step.step_id,
                tool_name=step.tool_name,
                reversibility=step.reversibility,
                compensate_tool=step.compensate_tool,
                args=copy.deepcopy(step.args),
                result=copy.deepcopy(result),
            )
            state.completed_steps.append(executed)
            state.step_results[step.step_id] = result
            state.current_step_index += 1
            state.staged_draft_id = None
            self._persist_checkpoint(
                state,
                event="step_completed",
                step_id=step.step_id,
            )

        state.status = WorkflowStatus.COMPLETED
        self._persist_checkpoint(state, event="workflow_completed")
        return state

    def resume(
        self,
        workflow: VerifiableAgentWorkflow,
        *,
        step_updates: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> WorkflowExecutionState:
        """Resume a halted workflow from its durable checkpoint with optional step overrides."""
        if step_updates:
            updated_steps: list[WorkflowStep] = []
            for step in workflow.steps:
                patch = step_updates.get(step.step_id)
                if patch:
                    updated_steps.append(step.model_copy(update=dict(patch)))
                else:
                    updated_steps.append(step)
            workflow = workflow.model_copy(update={"steps": updated_steps})
        return self.run(workflow, resume=True)

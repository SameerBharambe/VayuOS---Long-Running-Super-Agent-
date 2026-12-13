"""Reverse-order Saga compensation engine for durable multi-step rollbacks."""

from __future__ import annotations

import copy
import inspect
import threading
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ontology.policy_engine import ReversibilityClass

CompensationCallable = Callable[..., Any]


class CompensationStatus(StrEnum):
    """Audit outcome for an individual step during Saga compensation."""

    COMPENSATED = "COMPENSATED"
    SKIPPED_IRREVERSIBLE = "SKIPPED_IRREVERSIBLE"
    FAILED = "FAILED"


def _normalize_reversibility(value: ReversibilityClass | str) -> ReversibilityClass:
    """Normalize string or enum reversibility tags into ReversibilityClass."""
    if isinstance(value, ReversibilityClass):
        return value
    normalized = str(value).strip().upper()
    try:
        return ReversibilityClass(normalized)
    except ValueError as exc:
        raise ValueError(f"Unsupported reversibility class: {value!r}") from exc


class ExecutedStep(BaseModel):
    """Record of a completed workflow step eligible for Saga evaluation."""

    step_id: str
    tool_name: str
    reversibility: ReversibilityClass = ReversibilityClass.COMPENSABLE
    compensate_tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any = None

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


class CompensationRecord(BaseModel):
    """Per-step audit entry emitted when executing Saga rollbacks."""

    step_id: str
    tool_name: str
    reversibility: ReversibilityClass
    compensate_tool: str | None = None
    status: CompensationStatus
    output: Any = None
    error: str | None = None
    detail: str = ""


class SagaResult(BaseModel):
    """Aggregated outcome of reverse-order Saga compensation."""

    success: bool
    records: list[CompensationRecord] = Field(default_factory=list)
    compensated_step_ids: list[str] = Field(default_factory=list)
    skipped_step_ids: list[str] = Field(default_factory=list)
    failed_step_ids: list[str] = Field(default_factory=list)
    failure_reason: str | None = None


def _invoke_compensator(fn: CompensationCallable, step: ExecutedStep) -> Any:
    """Invoke a registered compensation callable using its declared parameter signature."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

    args_copy = copy.deepcopy(step.args)
    result_copy = copy.deepcopy(step.result)

    if len(positional) == 0 and not has_varargs:
        if has_varkw:
            return fn(
                step_id=step.step_id,
                tool_name=step.tool_name,
                args=args_copy,
                result=result_copy,
            )
        candidates: dict[str, Any] = {
            "step": step,
            "step_id": step.step_id,
            "tool_name": step.tool_name,
            "args": args_copy,
            "result": result_copy,
        }
        kw_only = {
            p.name: candidates[p.name]
            for p in params
            if p.kind == inspect.Parameter.KEYWORD_ONLY and p.name in candidates
        }
        return fn(**kw_only)

    if len(positional) == 1 and not has_varargs:
        param_name = positional[0].name
        if param_name == "args":
            return fn(args_copy)
        if param_name == "result":
            return fn(result_copy)
        return fn(step)

    if len(positional) == 2 or has_varargs:
        return fn(args_copy, result_copy)

    if len(positional) >= 3:
        return fn(step.step_id, args_copy, result_copy)

    return fn(args_copy, result_copy)


class SagaCompensator:
    """Registers compensation tools and rolls back executed steps in strict reverse order."""

    def __init__(self, compensators: Mapping[str, CompensationCallable] | None = None) -> None:
        self._lock = threading.Lock()
        self._registry: dict[str, CompensationCallable] = {}
        self._steps: list[ExecutedStep] = []
        if compensators is not None:
            for name, fn in compensators.items():
                self.register(name, fn)

    def register(self, compensate_tool: str, fn: CompensationCallable) -> None:
        """Register a callable for the named compensation tool."""
        tool_key = compensate_tool.strip()
        if not tool_key:
            raise ValueError("compensate_tool name must not be empty")
        if not callable(fn):
            raise TypeError(f"Compensator for {tool_key!r} must be callable")
        with self._lock:
            self._registry[tool_key] = fn

    def register_compensator(self, compensate_tool: str, fn: CompensationCallable) -> None:
        """Alias for register() to support explicit compensator registration calls."""
        self.register(compensate_tool, fn)

    def is_registered(self, compensate_tool: str) -> bool:
        """Return True if a compensation callable is registered for compensate_tool."""
        with self._lock:
            return compensate_tool in self._registry

    def record_step(self, step: ExecutedStep) -> None:
        """Append an ExecutedStep to the compensator's internal execution log."""
        with self._lock:
            self._steps.append(step.model_copy(deep=True))

    @property
    def recorded_steps(self) -> list[ExecutedStep]:
        """Return a shallow copy of recorded executed steps in forward order."""
        with self._lock:
            return [step.model_copy(deep=True) for step in self._steps]

    def clear_steps(self) -> None:
        """Clear internally recorded executed steps."""
        with self._lock:
            self._steps.clear()

    def compensate(
        self,
        executed_steps: Sequence[ExecutedStep] | None = None,
        *,
        failure_reason: str | None = None,
    ) -> SagaResult:
        """Execute compensation in strict reverse order, skipping irreversible steps safely."""
        with self._lock:
            steps_snapshot = (
                [s.model_copy(deep=True) for s in executed_steps]
                if executed_steps is not None
                else [s.model_copy(deep=True) for s in self._steps]
            )
            registry_snapshot = dict(self._registry)

        records: list[CompensationRecord] = []
        compensated_ids: list[str] = []
        skipped_ids: list[str] = []
        failed_ids: list[str] = []

        for step in reversed(steps_snapshot):
            if step.reversibility == ReversibilityClass.IRREVERSIBLE_DRAFT_FIRST:
                records.append(
                    CompensationRecord(
                        step_id=step.step_id,
                        tool_name=step.tool_name,
                        reversibility=step.reversibility,
                        compensate_tool=step.compensate_tool,
                        status=CompensationStatus.SKIPPED_IRREVERSIBLE,
                        detail=(
                            f"Skipped irreversible_draft_first step '{step.step_id}' "
                            f"({step.tool_name}) during Saga rollback."
                        ),
                    )
                )
                skipped_ids.append(step.step_id)
                continue

            if not step.compensate_tool:
                records.append(
                    CompensationRecord(
                        step_id=step.step_id,
                        tool_name=step.tool_name,
                        reversibility=step.reversibility,
                        compensate_tool=None,
                        status=CompensationStatus.FAILED,
                        error=f"No compensate_tool configured for step '{step.step_id}'",
                        detail=f"Missing compensate_tool for {step.reversibility.value} step.",
                    )
                )
                failed_ids.append(step.step_id)
                continue

            fn = registry_snapshot.get(step.compensate_tool)
            if fn is None:
                records.append(
                    CompensationRecord(
                        step_id=step.step_id,
                        tool_name=step.tool_name,
                        reversibility=step.reversibility,
                        compensate_tool=step.compensate_tool,
                        status=CompensationStatus.FAILED,
                        error=f"Unregistered compensate_tool '{step.compensate_tool}'",
                        detail=f"Compensator '{step.compensate_tool}' not found in registry.",
                    )
                )
                failed_ids.append(step.step_id)
                continue

            try:
                output = _invoke_compensator(fn, step)
            except Exception as exc:
                records.append(
                    CompensationRecord(
                        step_id=step.step_id,
                        tool_name=step.tool_name,
                        reversibility=step.reversibility,
                        compensate_tool=step.compensate_tool,
                        status=CompensationStatus.FAILED,
                        error=str(exc),
                        detail=(
                            f"Compensation '{step.compensate_tool}' raised "
                            f"{type(exc).__name__}: {exc}"
                        ),
                    )
                )
                failed_ids.append(step.step_id)
                continue

            records.append(
                CompensationRecord(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    reversibility=step.reversibility,
                    compensate_tool=step.compensate_tool,
                    status=CompensationStatus.COMPENSATED,
                    output=output,
                    detail=f"Compensated step '{step.step_id}' via '{step.compensate_tool}'.",
                )
            )
            compensated_ids.append(step.step_id)

        return SagaResult(
            success=len(failed_ids) == 0,
            records=records,
            compensated_step_ids=compensated_ids,
            skipped_step_ids=skipped_ids,
            failed_step_ids=failed_ids,
            failure_reason=failure_reason,
        )

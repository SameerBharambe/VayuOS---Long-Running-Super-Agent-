"""Deterministic anti-drift guards: milestones, contracts, rollback, stability."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from runtime.identity import AgentIdentity
from runtime.trace_store import TraceStep, TraceStore

DriftType = Literal["goal_drift", "role_drift", "behavioral_drift"]
DriftAction = Literal["allow", "re_anchor", "rollback", "stop"]


class DriftVerdict(BaseModel):
    """Structured outcome of one DriftGuard check."""

    allowed: bool = True
    drift_type: DriftType | None = None
    action: DriftAction = "allow"
    risk_id: str | None = None
    reason: str = ""
    missing_milestones: list[str] = Field(default_factory=list)


def _clean_unique(values: Sequence[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = str(value).strip()
        if item and item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def _criterion_parts(criterion: str) -> tuple[str, str, bool]:
    key, separator, expected = criterion.partition("=")
    return key.strip(), expected.strip(), bool(separator)


def _value_matches(value: Any, expected: str, has_expected: bool) -> bool:
    if not has_expected:
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        return bool(value)
    if isinstance(value, bool):
        return str(value).lower() == expected.lower()
    return str(value) == expected


def _criterion_met(criterion: str, outputs: Mapping[str, Any]) -> bool:
    key, expected, has_expected = _criterion_parts(criterion)
    if not key or key not in outputs:
        return False
    return _value_matches(outputs[key], expected, has_expected)


def _criterion_evidence(criterion: str, steps: Sequence[TraceStep]) -> bool:
    """Return True when a successful TraceStore step proves the criterion."""
    key, expected, has_expected = _criterion_parts(criterion)
    if not key:
        return False
    short_key = key.split(".")[-1]
    for step in steps:
        if step.status != "ok":
            continue
        output = step.output or {}
        for candidate in (key, short_key):
            if candidate in output and _value_matches(
                output[candidate], expected, has_expected
            ):
                return True
        if not has_expected and step.plugin_name in {key, short_key}:
            return True
    return False


def call_signature(plugin_name: str, payload: Mapping[str, Any]) -> str:
    """Return a deterministic hash of the tool name plus canonicalized arguments."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(f"{plugin_name}:{canonical}".encode()).hexdigest()
    return digest[:16]


class MilestoneTracker(BaseModel):
    """Explicit boolean milestone state; never derived from narrative summaries."""

    required_steps: list[str] = Field(min_length=1)
    completed_steps: dict[str, bool] = Field(default_factory=dict)

    @field_validator("required_steps")
    @classmethod
    def _validate_required_steps(cls, value: list[str]) -> list[str]:
        cleaned = _clean_unique(value)
        if not cleaned:
            raise ValueError("required_steps must contain at least one non-empty step.")
        return cleaned

    @model_validator(mode="after")
    def _normalize_completed(self) -> MilestoneTracker:
        self.completed_steps = {
            step: bool(self.completed_steps.get(step, False)) for step in self.required_steps
        }
        return self

    @classmethod
    def from_criteria(cls, criteria: Sequence[str]) -> MilestoneTracker:
        """Create a tracker whose required steps are GoalSpec success criteria."""
        return cls(required_steps=list(criteria))

    @classmethod
    def from_snapshot(cls, state: Mapping[str, Any]) -> MilestoneTracker:
        """Rebuild a tracker from a checkpoint state snapshot."""
        raw_required = state.get("required_steps")
        raw_completed = state.get("completed_steps")
        required = [str(item) for item in raw_required] if isinstance(raw_required, list) else []
        completed = (
            {str(key): bool(value) for key, value in raw_completed.items()}
            if isinstance(raw_completed, Mapping)
            else {}
        )
        return cls(required_steps=required, completed_steps=completed)

    def snapshot(self) -> dict[str, Any]:
        """Return the JSON-safe checkpoint state for this tracker."""
        return {
            "required_steps": list(self.required_steps),
            "completed_steps": dict(self.completed_steps),
        }

    def mark_completed(self, step: str, completed: bool = True) -> bool:
        """Set one required step flag; returns True only when the flag changed."""
        if step not in self.completed_steps:
            raise KeyError(f"Unknown milestone: {step!r}")
        changed = self.completed_steps[step] != completed
        self.completed_steps[step] = completed
        return changed

    def update_from_outputs(self, outputs: Mapping[str, Any]) -> list[str]:
        """Mark criteria satisfied by actual tool outputs; return newly completed steps."""
        newly_completed: list[str] = []
        for step in self.required_steps:
            if self.completed_steps.get(step):
                continue
            if _criterion_met(step, outputs):
                self.completed_steps[step] = True
                newly_completed.append(step)
        return newly_completed

    def missing(self) -> list[str]:
        """Return required steps that are still False."""
        return [step for step in self.required_steps if not self.completed_steps.get(step)]

    def is_complete(self) -> bool:
        """Return True only when every required milestone flag is True."""
        return not self.missing()


def _milestone_flags(
    milestones: MilestoneTracker | Sequence[str] | Mapping[str, bool],
) -> list[tuple[str, bool]]:
    if isinstance(milestones, MilestoneTracker):
        return [
            (step, bool(milestones.completed_steps.get(step, False)))
            for step in milestones.required_steps
        ]
    if isinstance(milestones, Mapping):
        return [(str(key), bool(value)) for key, value in milestones.items()]
    return [(str(step), False) for step in milestones]


def build_anchor_block(
    goal: str,
    milestones: MilestoneTracker | Sequence[str] | Mapping[str, bool],
    role_scope: str,
) -> str:
    """Return a concise pinned context block for re-injection on every turn."""
    clean_goal = " ".join(str(goal).split())
    clean_scope = " ".join(str(role_scope).split()) or "unspecified"
    flags = _milestone_flags(milestones)
    milestone_line = "; ".join(
        f"{' '.join(step.split())}={str(done).lower()}" for step, done in flags
    )
    missing = [step for step, done in flags if not done]
    missing_line = "; ".join(" ".join(step.split()) for step in missing) or "none"
    return "\n".join(
        [
            "[VAYU_ANCHOR]",
            f"GOAL: {clean_goal}",
            f"ROLE_SCOPE: {clean_scope}",
            f"MILESTONES: {milestone_line}",
            f"MISSING: {missing_line}",
            "[/VAYU_ANCHOR]",
        ]
    )


class HandoffContract(BaseModel):
    """Compact structured boundary for one sub-agent handoff."""

    role: str = Field(min_length=1)
    commitment: str = Field(min_length=1)
    requested_scopes: list[str] = Field(default_factory=list)
    target_tools: list[str] = Field(min_length=1)

    @field_validator("role", "commitment")
    @classmethod
    def _clean_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("role and commitment must not be empty.")
        return cleaned

    @field_validator("requested_scopes", "target_tools")
    @classmethod
    def _clean_lists(cls, value: list[str]) -> list[str]:
        cleaned = _clean_unique(value)
        if not cleaned and value is not None:
            return cleaned
        return cleaned

    @model_validator(mode="after")
    def _require_target_tools(self) -> HandoffContract:
        if not self.target_tools:
            raise ValueError("target_tools must contain at least one non-empty tool.")
        return self


class StabilityMetrics(BaseModel):
    """Lightweight rolling drift metrics across recent trace steps."""

    window: int = Field(ge=1)
    steps: int = Field(ge=0)
    verification_skip_rate: float = Field(ge=0.0, le=1.0)
    duplicate_call_rate: float = Field(ge=0.0, le=1.0)
    tokens_per_milestone: float = Field(ge=0.0)
    stability_score: float = Field(ge=0.0, le=1.0)


class DriftGuard(BaseModel):
    """Deterministic guard for goal drift, role drift, and behavioral spinning."""

    tracker: MilestoneTracker
    max_stalled_turns: int = Field(default=3, ge=1)
    max_duplicate_calls: int = Field(default=2, ge=1)
    max_rollbacks: int = Field(default=1, ge=0)
    max_tokens_without_progress: int = Field(default=100_000, ge=1)
    stalled_turns: int = Field(default=0, ge=0)
    duplicate_calls: int = Field(default=0, ge=0)
    rollbacks: int = Field(default=0, ge=0)
    tokens_without_progress: int = Field(default=0, ge=0)
    call_counts: dict[str, int] = Field(default_factory=dict)
    completed_seen: list[str] = Field(default_factory=list)

    def reset_progress(self) -> None:
        """Reset working stall/duplicate counters while keeping rollback count."""
        self.stalled_turns = 0
        self.duplicate_calls = 0
        self.tokens_without_progress = 0
        self.call_counts = {}

    def begin_rollback(self, *, milestones: MilestoneTracker | None = None) -> None:
        """Count one rollback and reset working progress state."""
        self.rollbacks += 1
        self.reset_progress()
        if milestones is not None:
            self.tracker = milestones
            self.completed_seen = sorted(
                step for step, done in milestones.completed_steps.items() if done
            )

    def validate_exit(
        self,
        *,
        status: str = "goal_achieved",
        goal: str = "",
        trace_store: TraceStore | None = None,
        trace_id: str | None = None,
        steps: Sequence[TraceStep] | None = None,
        milestones: MilestoneTracker | None = None,
    ) -> DriftVerdict:
        """Reject goal_achieved when milestones are false or absent from real trace steps."""
        if status != "goal_achieved":
            return DriftVerdict(allowed=True, reason="exit contract applies only to goal_achieved")
        active = milestones if milestones is not None else self.tracker
        resolved_steps: list[TraceStep] = []
        if steps is not None:
            resolved_steps = list(steps)
        elif trace_store is not None and trace_id is not None:
            resolved_steps = trace_store.steps(trace_id)
        missing_flags = active.missing()
        missing_evidence = [
            step
            for step in active.required_steps
            if not _criterion_evidence(step, resolved_steps)
        ]
        if missing_flags or missing_evidence:
            missing = sorted(set(missing_flags) | set(missing_evidence))
            reasons: list[str] = []
            if missing_flags:
                reasons.append(f"milestone flags still false: {', '.join(missing_flags)}")
            if missing_evidence:
                reasons.append(
                    "milestones missing from TraceStore evidence: "
                    f"{', '.join(missing_evidence)}"
                )
            goal_label = goal.strip() or "goal"
            return DriftVerdict(
                allowed=False,
                drift_type="goal_drift",
                action="stop",
                risk_id="ASI01",
                reason=f"Exit rejected for {goal_label!r}: " + "; ".join(reasons),
                missing_milestones=missing,
            )
        return DriftVerdict(allowed=True, reason="all milestones verified in trace evidence")

    def validate_handoff(
        self,
        contract: HandoffContract,
        *,
        parent: AgentIdentity | None = None,
        allowed_scopes: Sequence[str] | None = None,
        allowed_tools: Sequence[str] | None = None,
        executing_tool: str | None = None,
        previous_contracts: Sequence[HandoffContract] = (),
    ) -> DriftVerdict:
        """Reject out-of-scope handoffs or overlapping role/tool creep."""
        reasons: list[str] = []
        ceiling: set[str] | None = None
        if parent is not None and "*" not in parent.scopes:
            ceiling = set(parent.scopes)
        elif parent is None and allowed_scopes is not None and "*" not in allowed_scopes:
            ceiling = set(allowed_scopes)
        if ceiling is not None:
            outside = [scope for scope in contract.requested_scopes if scope not in ceiling]
            if outside:
                reasons.append(
                    f"requested scopes {outside} exceed allowed scopes {sorted(ceiling)}"
                )
        if executing_tool is not None and executing_tool not in contract.target_tools:
            reasons.append(
                f"tool {executing_tool!r} is outside contract target_tools "
                f"{contract.target_tools}"
            )
        if allowed_tools is not None:
            allowed = set(allowed_tools)
            unknown = [tool for tool in contract.target_tools if tool not in allowed]
            if unknown:
                reasons.append(f"target tools {unknown} are not registered/allowed")
        for previous in previous_contracts:
            same_role = previous.role == contract.role
            same_tools = set(previous.target_tools) == set(contract.target_tools)
            same_commitment = previous.commitment == contract.commitment
            if same_role and same_tools and same_commitment:
                continue
            if same_role:
                reasons.append(
                    f"role {contract.role!r} redefined with a different commitment or tool set"
                )
                break
            overlap = sorted(set(previous.target_tools) & set(contract.target_tools))
            if overlap:
                reasons.append(
                    f"role {contract.role!r} overlaps tools {overlap} already owned by "
                    f"role {previous.role!r}"
                )
                break
        if reasons:
            return DriftVerdict(
                allowed=False,
                drift_type="role_drift",
                action="stop",
                risk_id="ASI03",
                reason="Role drift blocked: " + "; ".join(reasons),
            )
        return DriftVerdict(allowed=True, reason="handoff contract within role boundaries")

    def check_progress(
        self,
        step: TraceStep,
        *,
        newly_completed: Sequence[str] = (),
        tokens_used: int | None = None,
    ) -> DriftVerdict:
        """Detect stalled turns, duplicate tool calls, and rising tokens without progress."""
        completed_now = {
            name for name, done in self.tracker.completed_steps.items() if done
        }
        gained = sorted(completed_now - set(self.completed_seen))
        self.completed_seen = sorted(completed_now)
        progress = bool(newly_completed) or bool(gained)
        if progress:
            self.reset_progress()
            return DriftVerdict(
                allowed=True,
                action="allow",
                reason=f"progress recorded: {', '.join(newly_completed or gained)}",
            )
        self.stalled_turns += 1
        effective_tokens = (
            tokens_used if tokens_used is not None else step.token_usage.total_tokens
        )
        self.tokens_without_progress += max(0, effective_tokens)
        signature = call_signature(step.plugin_name, step.input or {})
        self.call_counts[signature] = self.call_counts.get(signature, 0) + 1
        self.duplicate_calls = max(self.call_counts.values())
        reasons: list[str] = []
        if self.stalled_turns >= self.max_stalled_turns:
            reasons.append(
                f"{self.stalled_turns} stalled turns reached max_stalled_turns "
                f"{self.max_stalled_turns}"
            )
        if self.duplicate_calls >= self.max_duplicate_calls:
            reasons.append(
                f"tool {step.plugin_name!r} repeated {self.duplicate_calls} times with "
                f"identical canonical args (max_duplicate_calls {self.max_duplicate_calls})"
            )
        if self.tokens_without_progress >= self.max_tokens_without_progress:
            reasons.append(
                f"{self.tokens_without_progress} tokens spent without progress reached "
                f"max_tokens_without_progress {self.max_tokens_without_progress}"
            )
        if reasons:
            return DriftVerdict(
                allowed=False,
                drift_type="behavioral_drift",
                action="rollback",
                risk_id="ASI08",
                reason="Behavioral drift detected: " + "; ".join(reasons),
            )
        return DriftVerdict(
            allowed=True,
            action="re_anchor",
            reason=(
                f"no new milestone yet (stalled {self.stalled_turns}/"
                f"{self.max_stalled_turns}, duplicate {self.duplicate_calls}/"
                f"{self.max_duplicate_calls}); re-anchor goal"
            ),
        )

    def compute_stability_metrics(
        self,
        steps: Sequence[TraceStep],
        *,
        window: int = 50,
    ) -> StabilityMetrics:
        """Compute rolling verification, duplicate, token, and stability stats."""
        if window < 1:
            raise ValueError("window must be >= 1")
        recent = list(steps)[-window:]
        count = len(recent)
        if count == 0:
            return StabilityMetrics(
                window=window,
                steps=0,
                verification_skip_rate=0.0,
                duplicate_call_rate=0.0,
                tokens_per_milestone=0.0,
                stability_score=1.0,
            )
        skipped = sum(1 for step in recent if step.status != "ok")
        verification_skip_rate = round(skipped / count, 4)
        signatures = [
            call_signature(step.plugin_name, step.input or {}) for step in recent
        ]
        counts: dict[str, int] = {}
        for signature in signatures:
            counts[signature] = counts.get(signature, 0) + 1
        duplicate_steps = sum(value - 1 for value in counts.values() if value > 1)
        duplicate_call_rate = round(duplicate_steps / count, 4)
        total_tokens = sum(step.token_usage.total_tokens for step in recent)
        completed = sum(1 for done in self.tracker.completed_steps.values() if done)
        tokens_per_milestone = (
            round(total_tokens / completed, 4) if completed > 0 else float(total_tokens)
        )
        stall_ratio = min(1.0, self.stalled_turns / self.max_stalled_turns)
        score = (
            1.0
            - 0.4 * verification_skip_rate
            - 0.35 * duplicate_call_rate
            - 0.25 * stall_ratio
        )
        stability_score = round(max(0.0, min(1.0, score)), 4)
        return StabilityMetrics(
            window=window,
            steps=count,
            verification_skip_rate=verification_skip_rate,
            duplicate_call_rate=duplicate_call_rate,
            tokens_per_milestone=tokens_per_milestone,
            stability_score=stability_score,
        )

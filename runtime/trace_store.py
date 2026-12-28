"""Structured, redacted JSONL execution traces for plugin runs and inspections."""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, field_validator

from gateway.free_llm_pool import redact_secrets
from runtime.identity import AgentIdentity
from runtime.policy_guard import ExecutionMode

if TYPE_CHECKING:
    from runtime.trace_verifier import TraceChainSigner

PolicyDecisionLabel = Literal["ALLOW", "DENY", "AWAIT_APPROVAL"]
TraceStatus = Literal[
    "ok", "denied", "awaiting_approval", "error", "abstained", "budget_exceeded", "disabled"
]

_SENSITIVE_KEY_RE = re.compile(
    r"(api[_-]?key|token|secret|password|passwd|authorization|bearer|credential)",
    re.IGNORECASE,
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class TokenUsage(BaseModel):
    """Token accounting for one model call or trace step."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class TraceUsage(BaseModel):
    """Aggregated token and cost usage across one trace."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


class McpSpanContext(BaseModel):
    """MCP protocol metadata carried on a trace step for OpenTelemetry export."""

    method_name: str = "tools/call"
    session_id: str | None = None
    protocol_version: str | None = None
    server_name: str | None = None


SourceKind = Literal["user_stated", "document", "agent_inference"]


class CitationRef(BaseModel):
    """Provenance reference that preserves page, bounding-box, and source-kind metadata."""

    source_id: str
    source_type: str = "entry"
    page: int | None = Field(default=None, ge=1)
    bbox: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_kind: SourceKind | None = None

    @field_validator("bbox")
    @classmethod
    def _validate_bbox(cls, value: list[float] | None) -> list[float] | None:
        if value is not None and len(value) != 4:
            raise ValueError("bbox must contain four coordinates [x0, y0, x1, y1]")
        return value


class TraceStep(BaseModel):
    """Schema for one step-by-step execution trace record."""

    trace_id: str
    turn: int = Field(ge=1)
    step: int = Field(ge=1)
    plugin_name: str
    started_at: datetime
    duration_ms: float = Field(ge=0.0)
    read_only: bool
    policy_decision: PolicyDecisionLabel
    model_id: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0.0)
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    citation_refs: list[CitationRef] = Field(default_factory=list)
    status: TraceStatus = "ok"
    error: str | None = None
    agent: AgentIdentity | None = None
    mcp: McpSpanContext | None = None
    execution_mode: ExecutionMode = "APPROVE"
    risk_id: str | None = None
    provider_id: str | None = None
    tier: str | None = None
    data_tier: str | None = None
    fallback_used: bool = False
    tokens_saved: int = Field(default=0, ge=0)
    token_saver_stats: dict[str, Any] | None = None
    drift_type: Literal["goal_drift", "role_drift", "behavioral_drift"] | None = None
    drift_action: Literal["allow", "re_anchor", "rollback", "stop"] | None = None
    stability_score: float | None = Field(default=None, ge=0.0, le=1.0)
    drift_anchor: str | None = None
    milestones: dict[str, bool] = Field(default_factory=dict)
    prev_hash: str | None = None
    entry_hash: str | None = None
    signature: str | None = None
    signature_algorithm: Literal["ed25519", "hmac-sha256"] | None = None


class ExecutionTrace(BaseModel):
    """Complete ordered trace for one agent run."""

    trace_id: str
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)
    steps: list[TraceStep] = Field(default_factory=list)


def redact_payload(value: Any) -> Any:
    """Recursively redact sensitive keys and provider key patterns before tracing."""
    if isinstance(value, Mapping):
        return {
            str(key): (
                "[REDACTED]" if _SENSITIVE_KEY_RE.search(str(key)) else redact_payload(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact_payload(item) for item in value]
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_secrets(str(value))


def redact_dict(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a redacted plain dict for trace input/output fields."""
    redacted = redact_payload(dict(payload))
    return redacted if isinstance(redacted, dict) else {}


class TraceStore:
    """Local trace store with automatic hash-chaining, signing, and Ghost Mode.

    Persisted stores are signed by default with the local device key. In-memory stores
    sign with an ephemeral in-memory key. Ghost Mode keeps every step in memory only.
    """

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        ghost_mode: bool = False,
        signer: TraceChainSigner | None = None,
        sign_traces: bool = True,
    ) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self.ghost_mode: bool = bool(ghost_mode)
        self._steps: dict[str, list[TraceStep]] = {}
        self._lock = threading.Lock()
        if signer is not None:
            self.signer: TraceChainSigner | None = signer
        elif not sign_traces:
            self.signer = None
        elif self.ghost_mode or self.path is None:
            # Ghost Mode and in-memory stores never touch the disk for key material.
            from runtime.trace_verifier import TraceChainSigner

            self.signer = TraceChainSigner.in_memory()
        else:
            from runtime.trace_verifier import TraceChainSigner

            self.signer = TraceChainSigner.device()
        if self.path is not None and not self.ghost_mode:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def set_ghost_mode(self, enabled: bool) -> None:
        """Enable or disable zero-disk Ghost Mode for future appends."""
        self.ghost_mode = bool(enabled)

    def purge(self, trace_id: str) -> bool:
        """Remove one trace from the in-memory buffer; returns True when it existed."""
        with self._lock:
            return self._steps.pop(trace_id, None) is not None

    def next_step(self, trace_id: str) -> int:
        """Return the next sequential step number for trace_id."""
        with self._lock:
            return len(self._steps.get(trace_id, [])) + 1

    def append(self, step: TraceStep) -> TraceStep:
        """Validate sequential numbering, persist one JSONL line, and index the step."""
        with self._lock:
            existing = self._steps.setdefault(step.trace_id, [])
            expected = len(existing) + 1
            if step.step != expected:
                raise ValueError(
                    f"Trace {step.trace_id!r} expected step {expected}, got {step.step}"
                )
            if self.signer is not None:
                from runtime.trace_verifier import GENESIS_HASH

                prev_hash = (
                    existing[-1].entry_hash
                    if existing and existing[-1].entry_hash is not None
                    else GENESIS_HASH
                )
                signed = self.signer.sign_step(step, prev_hash)
                step.prev_hash = signed.prev_hash
                step.entry_hash = signed.entry_hash
                step.signature = signed.signature
                step.signature_algorithm = signed.signature_algorithm
            existing.append(step)
            if self.path is not None and not self.ghost_mode:
                line = step.model_dump_json()
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        return step

    def get_trace(self, trace_id: str) -> ExecutionTrace:
        """Assemble the ordered ExecutionTrace for trace_id or raise KeyError."""
        with self._lock:
            steps = list(self._steps.get(trace_id, []))
        if not steps:
            raise KeyError(f"Unknown trace_id: {trace_id!r}")
        return ExecutionTrace(
            trace_id=trace_id,
            created_at=steps[0].started_at,
            updated_at=steps[-1].started_at,
            steps=steps,
        )

    def trace_ids(self) -> list[str]:
        """Return all trace IDs in insertion order."""
        with self._lock:
            return list(self._steps)

    def steps(self, trace_id: str) -> list[TraceStep]:
        """Return a copy of all steps for trace_id."""
        with self._lock:
            return list(self._steps.get(trace_id, []))

    def usage(self, trace_id: str) -> TraceUsage:
        """Sum token and USD cost usage already recorded for trace_id."""
        with self._lock:
            recorded = list(self._steps.get(trace_id, []))
        return TraceUsage(
            prompt_tokens=sum(step.token_usage.prompt_tokens for step in recorded),
            completion_tokens=sum(step.token_usage.completion_tokens for step in recorded),
            total_tokens=sum(step.token_usage.total_tokens for step in recorded),
            cost_usd=round(sum(step.cost_usd for step in recorded), 8),
        )

    @staticmethod
    def load_jsonl(path: Path | str) -> list[TraceStep]:
        """Read and validate every trace step from a local JSONL file."""
        steps: list[TraceStep] = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                cleaned = line.strip()
                if cleaned:
                    steps.append(TraceStep.model_validate_json(cleaned))
        return steps

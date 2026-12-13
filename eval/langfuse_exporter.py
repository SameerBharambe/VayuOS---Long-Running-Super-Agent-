"""OpenTelemetry / Langfuse observability, Day-1 propensity logging, and outcome billing export."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

REDACTED_KEYS: frozenset[str] = frozenset(
    {
        "card_number",
        "cvv",
        "passport",
        "api_key",
        "secret",
        "token",
        "password",
    }
)

REDACTED_PLACEHOLDER = "[REDACTED]"

# Non-secret LLM telemetry counters that contain the substring "token"
_SAFE_TOKEN_TELEMETRY_KEYS: frozenset[str] = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "token_count",
        "token_usage",
        "max_tokens",
        "tokens",
    }
)

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_INLINE_SECRET_KV_RE = re.compile(
    r"(?i)\b(card_number|cvv|passport|api_key|secret|token|password)\b\s*[:=]\s*([^\s,;\"'\}]+)"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
_INFISICAL_TOKEN_RE = re.compile(
    r"\bst\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}(?:\.[A-Za-z0-9_-]+)?\b"
)
_API_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk|pk|rk)_(?:live|test|prod)_[A-Za-z0-9]{10,}\b|\bsk-[A-Za-z0-9]{16,}\b"
)
_PAN_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9])(?:\d[ -]?){13,19}(?![A-Za-z0-9])")


class SpanStatus(StrEnum):
    """OpenTelemetry-compatible span status codes."""

    OK = "ok"
    ERROR = "error"
    UNSET = "unset"


class OverrideOutcome(StrEnum):
    """Human intervention outcome categories for audit and OPE tracking."""

    APPROVED = "approved"
    MODIFIED = "modified"
    REJECTED = "rejected"
    OPTED_OUT = "opted_out"


def _normalize_key(key: str) -> str:
    """Normalize camelCase and kebab-case keys to lowercase snake_case."""
    snake = _CAMEL_BOUNDARY_RE.sub("_", key.strip())
    return snake.replace("-", "_").lower()


def _luhn_valid(digits: str) -> bool:
    """Return True when a digit string passes the Luhn check."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for index, ch in enumerate(reverse_digits):
        num = int(ch)
        if index % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _scrub_pan_match(match: re.Match[str]) -> str:
    """Scrub a candidate card number when it matches a valid PAN format."""
    raw = match.group(0)
    digits = re.sub(r"[ -]", "", raw)
    if len(digits) == 16 or _luhn_valid(digits):
        return REDACTED_PLACEHOLDER
    return raw


def is_sensitive_key(key: str) -> bool:
    """Return True if a mapping key matches any protected secret or PII category."""
    normalized = _normalize_key(key)
    if normalized in _SAFE_TOKEN_TELEMETRY_KEYS:
        return False
    if normalized in REDACTED_KEYS:
        return True

    for redacted_key in REDACTED_KEYS:
        if redacted_key == "token":
            if (
                normalized == "token"
                or normalized.endswith("_token")
                or normalized.startswith("token_")
            ):
                return True
        elif redacted_key in normalized:
            return True
    return False


def scrub_text(text: str, *, replacement: str = REDACTED_PLACEHOLDER) -> str:
    """Scrub raw Infisical tokens, API keys, inline key-value secrets, and card PANs."""
    cleaned = _INFISICAL_TOKEN_RE.sub(replacement, text)
    cleaned = _API_KEY_PREFIX_RE.sub(replacement, cleaned)
    cleaned = _BEARER_RE.sub(f"Bearer {replacement}", cleaned)
    cleaned = _PAN_CANDIDATE_RE.sub(_scrub_pan_match, cleaned)
    cleaned = _INLINE_SECRET_KV_RE.sub(lambda m: f"{m.group(1)}={replacement}", cleaned)
    return cleaned


def scrub_value(value: Any, *, replacement: str = REDACTED_PLACEHOLDER) -> Any:
    """Recursively scrub sensitive keys and secret patterns from arbitrary JSON-like values."""
    if isinstance(value, Mapping):
        return scrub_dict(value, replacement=replacement)
    if isinstance(value, list | tuple):
        return [scrub_value(item, replacement=replacement) for item in value]
    if isinstance(value, str):
        return scrub_text(value, replacement=replacement)
    return value


def scrub_dict(
    payload: Mapping[str, Any],
    *,
    replacement: str = REDACTED_PLACEHOLDER,
) -> dict[str, Any]:
    """Return a deep-scrubbed copy of a mapping with all sensitive keys redacted."""
    sanitized: dict[str, Any] = {}
    for raw_key, val in payload.items():
        key_str = str(raw_key)
        if is_sensitive_key(key_str):
            sanitized[key_str] = replacement
        else:
            sanitized[key_str] = scrub_value(val, replacement=replacement)
    return sanitized


def _to_unix_nanos(dt: datetime) -> int:
    """Convert a datetime to UTC integer nanoseconds since epoch."""
    aware = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return int(aware.timestamp() * 1_000_000_000)


class TraceSpan(BaseModel):
    """Scrubbed OpenTelemetry / Langfuse execution span."""

    trace_id: str = Field(..., min_length=1)
    span_id: str = Field(default_factory=lambda: uuid4().hex[:16])
    parent_span_id: str | None = None
    name: str = Field(..., min_length=1)
    episode_id: str | None = None
    tenant_id: str | None = None
    service_name: str = "verifiable-agent-os"
    status: SpanStatus = SpanStatus.OK
    start_time: datetime = Field(default_factory=lambda: datetime.now(UTC))
    end_time: datetime | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _scrub_sensitive_fields(self) -> TraceSpan:
        """Guarantee no raw secrets or virtual card numbers persist on the span."""
        self.name = scrub_text(self.name)
        self.attributes = scrub_dict(self.attributes)
        self.events = [
            scrub_dict(event) if isinstance(event, Mapping) else {"value": scrub_value(event)}
            for event in self.events
        ]
        return self

    def to_otel_dict(self) -> dict[str, Any]:
        """Serialize the span to an OpenTelemetry-compliant dictionary."""
        end_dt = self.end_time or self.start_time
        merged_attrs = dict(self.attributes)
        if self.episode_id is not None:
            merged_attrs.setdefault("agent.episode_id", self.episode_id)
        if self.tenant_id is not None:
            merged_attrs.setdefault("agent.tenant_id", self.tenant_id)
        merged_attrs.setdefault("service.name", self.service_name)

        return {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "parentSpanId": self.parent_span_id,
            "name": self.name,
            "startTimeUnixNano": _to_unix_nanos(self.start_time),
            "endTimeUnixNano": _to_unix_nanos(end_dt),
            "status": {"code": self.status.value.upper()},
            "attributes": scrub_dict(merged_attrs),
            "events": [scrub_dict(event) for event in self.events],
        }


class PropensityLogRecord(BaseModel):
    """Day-1 pi_0 propensity log record for off-policy evaluation (OPE)."""

    episode_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    domain: str = Field(..., min_length=1)
    slice_name: str = Field(..., min_length=1)
    action: str = Field(..., min_length=1)
    propensity: float = Field(..., gt=0.0, le=1.0)
    resolved: bool
    human_pings: int = Field(default=0, ge=0)
    human_overrode_or_opted_out: bool = False
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    usd_cost: float = Field(default=0.0, ge=0.0)
    policy_id: str = "pi_0"
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("propensity")
    @classmethod
    def _validate_finite_propensity(cls, value: float) -> float:
        """Ensure propensity is finite and strictly inside (0, 1]."""
        if not math.isfinite(value) or value <= 0.0 or value > 1.0:
            raise ValueError("propensity must be finite and in (0, 1]")
        return value

    @field_validator("usd_cost")
    @classmethod
    def _validate_finite_cost(cls, value: float) -> float:
        """Ensure usd_cost is finite and non-negative."""
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("usd_cost must be finite and >= 0.0")
        return value

    @model_validator(mode="after")
    def _scrub_tool_trace(self) -> PropensityLogRecord:
        """Scrub all tool trace entries so raw secrets never enter OPE logs."""
        self.action = scrub_text(self.action)
        self.tool_trace = [scrub_dict(entry) for entry in self.tool_trace]
        return self


class OverrideRecord(BaseModel):
    """Human override or opt-out capture record."""

    override_id: str = Field(default_factory=lambda: uuid4().hex)
    episode_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    actor_id: str = Field(..., min_length=1)
    domain: str = Field(..., min_length=1)
    original_action: str = Field(..., min_length=1)
    override_action: str | None = None
    outcome: OverrideOutcome = OverrideOutcome.REJECTED
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _scrub_override_fields(self) -> OverrideRecord:
        """Scrub textual reason and metadata fields on override records."""
        self.original_action = scrub_text(self.original_action)
        if self.override_action is not None:
            self.override_action = scrub_text(self.override_action)
        self.reason = scrub_text(self.reason)
        self.metadata = scrub_dict(self.metadata)
        return self


class OutcomeBillingSummary(BaseModel):
    """Aggregated outcome-based billing summary for a tenant/domain slice."""

    tenant_id: str
    domain: str | None = None
    total_episodes: int = Field(..., ge=0)
    resolved_episodes: int = Field(..., ge=0)
    autonomous_resolved_episodes: int = Field(..., ge=0)
    human_override_count: int = Field(..., ge=0)
    total_human_pings: int = Field(..., ge=0)
    resolution_rate: float = Field(..., ge=0.0, le=1.0)
    total_usd_cost: float = Field(..., ge=0.0)
    mean_usd_cost_per_episode: float = Field(..., ge=0.0)
    mean_usd_cost_per_resolved: float = Field(..., ge=0.0)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LangfuseExporter:
    """Exporter for scrubbed OTel spans, Day-1 pi_0 propensity logs, overrides, and billing summaries."""

    def __init__(
        self,
        *,
        service_name: str = "verifiable-agent-os",
        export_dir: Path | str | None = None,
        langfuse_host: str | None = None,
        public_key: str | None = None,
        secret_key: str | None = None,
    ) -> None:
        self.service_name = service_name
        self.export_dir = Path(export_dir) if export_dir is not None else None
        self.langfuse_host = langfuse_host
        self._public_key = public_key
        self._secret_key = secret_key

        self.spans: list[TraceSpan] = []
        self.otel_payloads: list[dict[str, Any]] = []
        self.propensity_logs: list[PropensityLogRecord] = []
        self.overrides: list[OverrideRecord] = []

        if self.export_dir is not None:
            self.export_dir.mkdir(parents=True, exist_ok=True)

    def _append_jsonl(self, filename: str, payload: Mapping[str, Any]) -> None:
        """Append a JSON line to export_dir when disk persistence is enabled."""
        if self.export_dir is None:
            return
        target = self.export_dir / filename
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=str) + "\n")

    def export_span(self, span: TraceSpan) -> dict[str, Any]:
        """Scrub, buffer, and export a TraceSpan as an OpenTelemetry dictionary."""
        clean_span = TraceSpan.model_validate(span.model_dump())
        otel_dict = clean_span.to_otel_dict()
        self.spans.append(clean_span)
        self.otel_payloads.append(otel_dict)
        self._append_jsonl("spans.jsonl", otel_dict)
        return otel_dict

    def export_otel_batch(self, spans: Sequence[TraceSpan]) -> dict[str, Any]:
        """Export a sequence of spans wrapped in an OTLP resourceSpans envelope."""
        exported = [self.export_span(span) for span in spans]
        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": self.service_name}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "eval.langfuse_exporter"},
                            "spans": exported,
                        }
                    ],
                }
            ]
        }

    def log_propensity(self, record: PropensityLogRecord) -> PropensityLogRecord:
        """Validate, scrub, and record a Day-1 pi_0 propensity log entry."""
        clean_record = PropensityLogRecord.model_validate(record.model_dump())
        self.propensity_logs.append(clean_record)
        self._append_jsonl("propensity_logs.jsonl", clean_record.model_dump(mode="json"))
        return clean_record

    def record_override(self, override: OverrideRecord) -> OverrideRecord:
        """Scrub and record a human override or opt-out event."""
        clean_override = OverrideRecord.model_validate(override.model_dump())
        self.overrides.append(clean_override)
        self._append_jsonl("overrides.jsonl", clean_override.model_dump(mode="json"))
        return clean_override

    def summarize_outcome_billing(
        self,
        tenant_id: str,
        *,
        domain: str | None = None,
    ) -> OutcomeBillingSummary:
        """Compute an outcome-billing summary for a specific tenant (and optional domain)."""
        matching_logs = [
            rec
            for rec in self.propensity_logs
            if rec.tenant_id == tenant_id and (domain is None or rec.domain == domain)
        ]
        matching_overrides = [
            ov
            for ov in self.overrides
            if ov.tenant_id == tenant_id and (domain is None or ov.domain == domain)
        ]

        total_episodes = len(matching_logs)
        resolved_episodes = sum(1 for rec in matching_logs if rec.resolved)
        autonomous_resolved = sum(
            1
            for rec in matching_logs
            if rec.resolved and not rec.human_overrode_or_opted_out and rec.human_pings == 0
        )
        total_human_pings = sum(rec.human_pings for rec in matching_logs)
        override_episodes = {
            rec.episode_id for rec in matching_logs if rec.human_overrode_or_opted_out
        } | {ov.episode_id for ov in matching_overrides}
        total_cost = round(sum(rec.usd_cost for rec in matching_logs), 6)

        resolution_rate = round(resolved_episodes / total_episodes, 6) if total_episodes else 0.0
        mean_per_episode = round(total_cost / total_episodes, 6) if total_episodes else 0.0
        mean_per_resolved = round(total_cost / resolved_episodes, 6) if resolved_episodes else 0.0

        return OutcomeBillingSummary(
            tenant_id=tenant_id,
            domain=domain,
            total_episodes=total_episodes,
            resolved_episodes=resolved_episodes,
            autonomous_resolved_episodes=autonomous_resolved,
            human_override_count=len(override_episodes),
            total_human_pings=total_human_pings,
            resolution_rate=resolution_rate,
            total_usd_cost=total_cost,
            mean_usd_cost_per_episode=mean_per_episode,
            mean_usd_cost_per_resolved=mean_per_resolved,
        )

    def export_outcome_billing_summary(
        self,
        *,
        tenant_id: str | None = None,
        domain: str | None = None,
    ) -> dict[str, Any]:
        """Export outcome-based billing summaries across matching tenants."""
        if tenant_id is not None:
            tenant_ids = [tenant_id]
        else:
            seen_tenants = {rec.tenant_id for rec in self.propensity_logs} | {
                ov.tenant_id for ov in self.overrides
            }
            tenant_ids = sorted(seen_tenants)

        summaries = [
            self.summarize_outcome_billing(tid, domain=domain) for tid in tenant_ids
        ]
        payload: dict[str, Any] = {
            "service_name": self.service_name,
            "domain_filter": domain,
            "total_episodes": sum(s.total_episodes for s in summaries),
            "total_resolved": sum(s.resolved_episodes for s in summaries),
            "total_autonomous_resolved": sum(s.autonomous_resolved_episodes for s in summaries),
            "total_usd_cost": round(sum(s.total_usd_cost for s in summaries), 6),
            "summaries": [s.model_dump(mode="json") for s in summaries],
            "generated_at": datetime.now(UTC).isoformat(),
        }

        if self.export_dir is not None:
            summary_path = self.export_dir / "billing_summary.json"
            summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return payload


__all__ = [
    "REDACTED_KEYS",
    "REDACTED_PLACEHOLDER",
    "LangfuseExporter",
    "OutcomeBillingSummary",
    "OverrideOutcome",
    "OverrideRecord",
    "PropensityLogRecord",
    "SpanStatus",
    "TraceSpan",
    "is_sensitive_key",
    "scrub_dict",
    "scrub_text",
    "scrub_value",
]

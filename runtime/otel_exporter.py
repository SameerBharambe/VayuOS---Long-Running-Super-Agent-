"""OpenTelemetry GenAI + MCP span export for local TraceStore steps."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from gateway.free_llm_pool import redact_secrets
from runtime.trace_store import ExecutionTrace, TraceStep

OtelAttributeValue = str | int | float | bool
_ERROR_STATUSES: frozenset[str] = frozenset({"error", "denied", "budget_exceeded", "disabled"})


class OtelSpanData(BaseModel):
    """Lightweight OpenTelemetry-compatible span record built from one trace step."""

    name: str = "execute_tool"
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    start_time_unix_nano: int
    end_time_unix_nano: int
    attributes: dict[str, OtelAttributeValue] = Field(default_factory=dict)
    status: Literal["OK", "ERROR"] = "OK"
    service_name: str = "vayuos"


def otel_trace_id(trace_id: str) -> str:
    """Derive a deterministic 32-hex OpenTelemetry trace id from a VayuOS trace id."""
    return hashlib.sha256(trace_id.encode("utf-8")).hexdigest()[:32]


def otel_span_id(trace_id: str, step: int) -> str:
    """Derive a deterministic 16-hex OpenTelemetry span id for one step."""
    return hashlib.sha256(f"{trace_id}:{step}".encode()).hexdigest()[:16]


def _sanitize_attr(value: Any) -> OtelAttributeValue:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    return redact_secrets(str(value))


def span_from_trace_step(step: TraceStep, *, service_name: str = "vayuos") -> OtelSpanData:
    """Convert one trace step into an `execute_tool` span with GenAI and MCP attributes."""
    start_ns = int(step.started_at.timestamp() * 1_000_000_000)
    end_ns = start_ns + int(step.duration_ms * 1_000_000)
    raw_attributes: dict[str, Any] = {
        "vayu.trace_id": step.trace_id,
        "vayu.turn": step.turn,
        "vayu.step": step.step,
        "vayu.plugin.name": step.plugin_name,
        "vayu.plugin.read_only": step.read_only,
        "vayu.policy.decision": step.policy_decision,
        "vayu.tool.status": step.status,
        "vayu.duration_ms": step.duration_ms,
        "vayu.citation.count": len(step.citation_refs),
        "vayu.cost_usd": step.cost_usd,
        "gen_ai.usage.input_tokens": step.token_usage.prompt_tokens,
        "gen_ai.usage.output_tokens": step.token_usage.completion_tokens,
        "gen_ai.usage.total_tokens": step.token_usage.total_tokens,
    }
    if step.model_id:
        raw_attributes["gen_ai.request.model"] = step.model_id
    if step.agent is not None:
        raw_attributes["vayu.agent_id"] = step.agent.agent_id
        raw_attributes["vayu.tenant_id"] = step.agent.tenant_id
        raw_attributes["vayu.agent.scopes"] = ",".join(step.agent.scopes)
    if step.mcp is not None:
        raw_attributes["mcp.method.name"] = step.mcp.method_name
        if step.mcp.session_id:
            raw_attributes["mcp.session.id"] = step.mcp.session_id
        if step.mcp.protocol_version:
            raw_attributes["mcp.protocol.version"] = step.mcp.protocol_version
        if step.mcp.server_name:
            raw_attributes["mcp.server.name"] = step.mcp.server_name
    if step.error:
        raw_attributes["vayu.error"] = step.error[:300]

    attributes = {key: _sanitize_attr(value) for key, value in raw_attributes.items()}
    is_error = step.policy_decision == "DENY" or step.status in _ERROR_STATUSES
    return OtelSpanData(
        name="execute_tool",
        trace_id=otel_trace_id(step.trace_id),
        span_id=otel_span_id(step.trace_id, step.step),
        parent_span_id=None,
        start_time_unix_nano=start_ns,
        end_time_unix_nano=end_ns,
        attributes=attributes,
        status="ERROR" if is_error else "OK",
        service_name=service_name,
    )


class OtelExporter:
    """Built-in span exporter with optional zero-crash OpenTelemetry SDK forwarding."""

    def __init__(
        self,
        *,
        service_name: str = "vayuos",
        spans: list[OtelSpanData] | None = None,
        emit_via_sdk: bool = False,
    ) -> None:
        self.service_name = service_name
        self.spans: list[OtelSpanData] = spans if spans is not None else []
        self.emit_via_sdk = emit_via_sdk

    def export_step(self, step: TraceStep) -> OtelSpanData:
        """Mirror one trace step as a span, redacting secrets before export."""
        span = span_from_trace_step(step, service_name=self.service_name)
        self.spans.append(span)
        if self.emit_via_sdk:
            self._try_emit_via_sdk(span)
        return span

    def export_trace(self, trace: ExecutionTrace) -> list[OtelSpanData]:
        """Export every step of an ExecutionTrace in order."""
        return [self.export_step(step) for step in trace.steps]

    def export_steps(self, steps: Sequence[TraceStep]) -> list[OtelSpanData]:
        """Export a sequence of trace steps in order."""
        return [self.export_step(step) for step in steps]

    def to_otlp_dict(self) -> dict[str, Any]:
        """Return an OTLP-JSON-like resourceSpans payload for local collectors."""
        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {
                                "key": "service.name",
                                "value": {"stringValue": self.service_name},
                            }
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "vayuos.otel_exporter"},
                            "spans": [
                                {
                                    "traceId": span.trace_id,
                                    "spanId": span.span_id,
                                    "name": span.name,
                                    "startTimeUnixNano": str(span.start_time_unix_nano),
                                    "endTimeUnixNano": str(span.end_time_unix_nano),
                                    "attributes": [
                                        {
                                            "key": key,
                                            "value": (
                                                {"boolValue": value}
                                                if isinstance(value, bool)
                                                else {"intValue": value}
                                                if isinstance(value, int)
                                                else {"doubleValue": value}
                                                if isinstance(value, float)
                                                else {"stringValue": value}
                                            ),
                                        }
                                        for key, value in span.attributes.items()
                                    ],
                                    "status": {"code": 1 if span.status == "OK" else 2},
                                }
                                for span in self.spans
                            ],
                        }
                    ],
                }
            ]
        }

    @staticmethod
    def _try_emit_via_sdk(span: OtelSpanData) -> None:
        """Forward a span to opentelemetry-sdk when installed; never raise."""
        try:
            from opentelemetry import trace as otel_trace

            tracer = otel_trace.get_tracer("vayuos.otel_exporter")
            otel_span = tracer.start_span(
                span.name,
                start_time=span.start_time_unix_nano,
                attributes=dict(span.attributes),
            )
            otel_span.end(end_time=span.end_time_unix_nano)
        except Exception:  # noqa: BLE001
            return

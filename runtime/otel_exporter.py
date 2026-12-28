"""OpenTelemetry GenAI + MCP span export for local TraceStore steps.

Spans are always available through the built-in `OtelSpanData` model and OTLP-JSON
dict. When `VAYUOS_OTEL_SDK_EXPORT=1` (or `emit_via_sdk=True`) and the optional
`opentelemetry-sdk` + OTLP HTTP exporter are installed, spans are also sent to
`OTEL_EXPORTER_OTLP_ENDPOINT` (default: self-hosted Phoenix at
`http://127.0.0.1:6006/v1/traces`). Without the SDK, export never raises.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import threading
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from gateway.free_llm_pool import redact_secrets
from runtime.trace_store import ExecutionTrace, TraceStep

OtelAttributeValue = str | int | float | bool
DEFAULT_OTEL_ENDPOINT = "http://127.0.0.1:6006/v1/traces"
TRUTHY_FLAGS: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_ERROR_STATUSES: frozenset[str] = frozenset({"error", "denied", "budget_exceeded", "disabled"})

_SDK_LOCK = threading.Lock()
_SDK_TRACER: Any | None = None
_SDK_PROVIDER: Any | None = None
_SDK_TRACER_KEY: tuple[str, str] | None = None
_SDK_STATUS: dict[str, Any] = {
    "installed": False,
    "initialized": False,
    "error": None,
    "endpoint": None,
}


def otel_sdk_enabled_from_env(env: Mapping[str, str] | None = None) -> bool:
    """Return True when VayuOS OTel SDK export is enabled and not disabled by OTEL_SDK_DISABLED."""
    source = os.environ if env is None else env
    if source.get("OTEL_SDK_DISABLED", "").strip().lower() in TRUTHY_FLAGS:
        return False
    return source.get("VAYUOS_OTEL_SDK_EXPORT", "").strip().lower() in TRUTHY_FLAGS


def otel_endpoint_from_env(env: Mapping[str, str] | None = None) -> str:
    """Return the OTLP/HTTP traces endpoint, defaulting to local Phoenix."""
    source = os.environ if env is None else env
    return source.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip() or DEFAULT_OTEL_ENDPOINT


def otel_service_name_from_env(env: Mapping[str, str] | None = None) -> str:
    """Return the OTel service name from `OTEL_SERVICE_NAME` or `vayuos`."""
    source = os.environ if env is None else env
    return source.get("OTEL_SERVICE_NAME", "").strip() or "vayuos"


def _sdk_packages_installed() -> bool:
    """Return True when the optional OTel SDK and OTLP/HTTP exporter can be imported."""
    try:
        return (
            importlib.util.find_spec("opentelemetry.sdk.trace") is not None
            and importlib.util.find_spec(
                "opentelemetry.exporter.otlp.proto.http.trace_exporter"
            )
            is not None
        )
    except (ImportError, ValueError):
        return False


def reset_otel_sdk_state() -> None:
    """Clear cached SDK exporter state (used by tests and after endpoint changes)."""
    global _SDK_TRACER, _SDK_PROVIDER, _SDK_TRACER_KEY
    with _SDK_LOCK:
        _SDK_TRACER = None
        _SDK_PROVIDER = None
        _SDK_TRACER_KEY = None
        _SDK_STATUS.update(installed=False, initialized=False, error=None, endpoint=None)


def _get_sdk_tracer(service_name: str, endpoint: str) -> Any | None:
    """Build and cache a real OTel SDK tracer that posts spans to `endpoint`."""
    global _SDK_TRACER, _SDK_PROVIDER, _SDK_TRACER_KEY
    key = (service_name, endpoint)
    with _SDK_LOCK:
        if _SDK_TRACER is not None and _SDK_TRACER_KEY == key:
            return _SDK_TRACER
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        except Exception as exc:  # noqa: BLE001
            _SDK_TRACER = None
            _SDK_PROVIDER = None
            _SDK_TRACER_KEY = None
            _SDK_STATUS.update(
                installed=False,
                initialized=False,
                error=(
                    "opentelemetry-sdk not installed; install the optional 'otel' extra "
                    f"({type(exc).__name__})"
                ),
                endpoint=endpoint,
            )
            return None
        try:
            provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
            provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
            tracer: Any = provider.get_tracer("vayuos.otel_exporter", "1.0.0")
        except Exception as exc:  # noqa: BLE001
            _SDK_TRACER = None
            _SDK_PROVIDER = None
            _SDK_TRACER_KEY = None
            _SDK_STATUS.update(
                installed=True,
                initialized=False,
                error=f"OTel SDK setup failed: {type(exc).__name__}",
                endpoint=endpoint,
            )
            return None
        _SDK_TRACER = tracer
        _SDK_PROVIDER = provider
        _SDK_TRACER_KEY = key
        _SDK_STATUS.update(
            installed=True,
            initialized=True,
            error=None,
            endpoint=endpoint,
        )
        return tracer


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
        "vayu.execution_mode": step.execution_mode,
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
    if step.risk_id:
        raw_attributes["vayu.security.risk_id"] = step.risk_id
    if (
        step.provider_id
        or step.tier
        or step.data_tier
        or step.fallback_used
        or step.tokens_saved
    ):
        if step.provider_id:
            raw_attributes["vayu.router.provider_id"] = step.provider_id
        if step.tier:
            raw_attributes["vayu.router.tier"] = step.tier
        if step.data_tier:
            raw_attributes["vayu.router.data_tier"] = step.data_tier
        raw_attributes["vayu.router.fallback_used"] = step.fallback_used
        raw_attributes["vayu.router.tokens_saved"] = step.tokens_saved
    if step.drift_type:
        raw_attributes["vayu.drift.type"] = step.drift_type
    if step.drift_action:
        raw_attributes["vayu.drift.action"] = step.drift_action
    if step.stability_score is not None:
        raw_attributes["vayu.drift.stability_score"] = step.stability_score
    if step.milestones:
        raw_attributes["vayu.drift.milestones"] = ",".join(
            f"{name}={str(done).lower()}" for name, done in sorted(step.milestones.items())
        )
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
    """Built-in span exporter with env-wired, zero-crash OpenTelemetry SDK forwarding."""

    def __init__(
        self,
        *,
        service_name: str | None = None,
        spans: list[OtelSpanData] | None = None,
        emit_via_sdk: bool | None = None,
        otlp_endpoint: str | None = None,
    ) -> None:
        self.service_name = service_name or otel_service_name_from_env()
        self.spans: list[OtelSpanData] = spans if spans is not None else []
        self.emit_via_sdk = (
            otel_sdk_enabled_from_env() if emit_via_sdk is None else emit_via_sdk
        )
        self.otlp_endpoint = otlp_endpoint or otel_endpoint_from_env()
        self.sdk_exported = 0
        self.last_export_error: str | None = None
        if self.emit_via_sdk:
            # Validate/install SDK exporter eagerly so status is accurate before first span.
            _get_sdk_tracer(self.service_name, self.otlp_endpoint)

    def sdk_status(self) -> dict[str, Any]:
        """Return client-safe SDK export status (no secrets, never raises)."""
        with _SDK_LOCK:
            info = dict(_SDK_STATUS)
        return {
            "enabled": self.emit_via_sdk,
            "endpoint": self.otlp_endpoint,
            "sdk_installed": (
                bool(info["installed"]) if self.emit_via_sdk else _sdk_packages_installed()
            ),
            "initialized": bool(info["initialized"]),
            "exported_spans": self.sdk_exported,
            "error": self.last_export_error or info["error"],
        }

    def export_step(self, step: TraceStep) -> OtelSpanData:
        """Mirror one trace step as a span, redacting secrets before export."""
        span = span_from_trace_step(step, service_name=self.service_name)
        self.spans.append(span)
        if self.emit_via_sdk and self._emit_via_sdk(span):
            self.sdk_exported += 1
        return span

    def export_trace(self, trace: ExecutionTrace) -> list[OtelSpanData]:
        """Export every step of an ExecutionTrace in order."""
        return [self.export_step(step) for step in trace.steps]

    def export_steps(self, steps: Sequence[TraceStep]) -> list[OtelSpanData]:
        """Export a sequence of trace steps in order."""
        return [self.export_step(step) for step in steps]

    def purge_trace(self, trace_id: str) -> int:
        """Drop in-memory spans for one trace id (used when purging a ghost session)."""
        before = len(self.spans)
        self.spans = [
            span for span in self.spans if span.attributes.get("vayu.trace_id") != trace_id
        ]
        return before - len(self.spans)

    def _emit_via_sdk(self, span: OtelSpanData) -> bool:
        """Send one span through the OTel SDK OTLP/HTTP exporter; never raise."""
        tracer = _get_sdk_tracer(self.service_name, self.otlp_endpoint)
        if tracer is None:
            with _SDK_LOCK:
                self.last_export_error = str(_SDK_STATUS.get("error") or "OTel SDK unavailable")
            return False
        try:
            from opentelemetry.trace import Status, StatusCode

            otel_span = tracer.start_span(
                name=span.name,
                start_time=span.start_time_unix_nano,
                attributes=dict(span.attributes),
            )
            otel_span.set_status(
                Status(StatusCode.ERROR if span.status == "ERROR" else StatusCode.OK)
            )
            otel_span.end(end_time=span.end_time_unix_nano)
        except Exception as exc:  # noqa: BLE001
            self.last_export_error = f"OTel span export failed: {type(exc).__name__}"
            return False
        self.last_export_error = None
        return True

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

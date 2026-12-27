"""Phase 2 tests: identity, resilience, budgets, MCP, OTel, Skyvern, UI, golden eval."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from eval.agent_golden_eval import GOLDEN_CASE_COUNT, MIN_CATEGORY_PASS_RATE, run_golden_eval
from runtime.approval_queue import ApprovalQueue
from runtime.builtin_plugins import BrowserAutomationPlugin
from runtime.identity import AgentIdentity
from runtime.mcp_adapter import McpProtocolError, McpToolSpec, register_mcp_server
from runtime.model_router import ProviderConfig
from runtime.otel_exporter import OtelExporter, span_from_trace_step
from runtime.plugin_registry import (
    PluginContext,
    PluginNotFoundError,
    PluginRegistry,
    PluginResult,
    VayuPlugin,
)
from runtime.policy_guard import PolicyGuard, SandboxConfig
from runtime.resilience import BreakerState, CircuitBreaker
from runtime.trace_store import (
    CitationRef,
    McpSpanContext,
    TokenUsage,
    TraceStep,
    TraceStore,
)
from ui.ui_server import create_ui_app

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = REPO_ROOT / "ui"


class _EchoInput(BaseModel):
    text: str = "hello"
    api_key: str | None = None


class _EchoOutput(BaseModel):
    echoed: str
    api_key: str | None = None


class _EchoPlugin(VayuPlugin):
    name = "echo_tool"
    version = "0.1.0"
    capabilities = ("echo",)
    input_schema = _EchoInput
    output_schema = _EchoOutput
    read_only = True
    action = "read"

    def __init__(self, *, read_only: bool = True, action: str = "read") -> None:
        self.read_only = read_only
        self.action = action
        self.calls = 0

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        self.calls += 1
        echo = payload if isinstance(payload, _EchoInput) else _EchoInput.model_validate(payload)
        return PluginResult(output={"echoed": echo.text, "api_key": echo.api_key})


class _SlowPlugin(VayuPlugin):
    name = "slow_tool"
    version = "0.1.0"
    capabilities = ("slow",)
    input_schema = _EchoInput
    output_schema = _EchoOutput
    read_only = True
    action = "read"

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        import time

        time.sleep(0.4)
        return PluginResult(output={"echoed": "late"})


# ---------------------------------------------------------------------------
# Golden evaluation harness
# ---------------------------------------------------------------------------


def test_golden_eval_runs_25_cases_and_meets_all_thresholds() -> None:
    report = run_golden_eval()
    assert GOLDEN_CASE_COUNT == 25
    assert report.total_cases == 25
    assert report.passed_cases == 25, [r.model_dump() for r in report.results if not r.passed]
    assert report.overall_pass_rate >= 1.0
    assert report.meets_thresholds is True
    assert len(report.categories) == 5
    for score in report.categories:
        assert score.total >= 4
        assert score.pass_rate >= MIN_CATEGORY_PASS_RATE[score.category]
    assert report.thresholds["overall"] == 1.0


# ---------------------------------------------------------------------------
# Identity, budgets, circuit breaker, timeout, disable/unregister
# ---------------------------------------------------------------------------


def test_agent_identity_propagates_to_policy_and_trace() -> None:
    registry = PluginRegistry()
    plugin = _EchoPlugin()
    registry.register(plugin)
    store = TraceStore()
    guard = PolicyGuard(SandboxConfig(tool_scopes={"echo_tool": "docs:read"}))

    no_scope = AgentIdentity(
        agent_id="agent-1",
        tenant_id="tenant-a",
        scopes=["docs:write"],
        max_tokens_per_trace=1000,
        max_cost_usd_per_trace=0.5,
    )
    denied = registry.execute(
        "echo_tool",
        {"text": "secret", "api_key": "raw-secret-value"},
        trace_store=store,
        policy_guard=guard,
        trace_id="identity-1",
        identity=no_scope,
    )
    assert denied.status == "denied"
    assert denied.policy_decision == "DENY"
    assert "scope" in (denied.error or "")
    assert denied.step.agent == no_scope
    assert denied.step.agent is not None and denied.step.agent.tenant_id == "tenant-a"
    assert denied.step.input["api_key"] == "[REDACTED]"
    assert "raw-secret-value" not in json.dumps(denied.step.input)

    with_scope = no_scope.model_copy(update={"scopes": ["docs:read"]})
    allowed = registry.execute(
        "echo_tool",
        {"text": "ok"},
        trace_store=store,
        policy_guard=guard,
        trace_id="identity-2",
        identity=with_scope,
    )
    assert allowed.status == "ok"
    assert allowed.step.agent is not None
    assert allowed.step.agent.agent_id == "agent-1"
    assert allowed.step.agent.scopes == ["docs:read"]
    assert allowed.step.output == {"echoed": "ok", "api_key": "[REDACTED]"}


def test_registry_budget_stops_before_plugin_execution() -> None:
    registry = PluginRegistry()
    plugin = _EchoPlugin()
    registry.register(plugin)
    store = TraceStore()
    guard = PolicyGuard(SandboxConfig())
    identity = AgentIdentity(
        agent_id="budget-agent",
        tenant_id="acme",
        scopes=["*"],
        max_tokens_per_trace=10,
        max_cost_usd_per_trace=0.01,
    )
    result = registry.execute(
        "echo_tool",
        {"text": "x"},
        trace_store=store,
        policy_guard=guard,
        trace_id="budget-1",
        identity=identity,
        token_usage=TokenUsage(prompt_tokens=6, completion_tokens=6, total_tokens=12),
    )
    assert result.status == "budget_exceeded"
    assert result.policy_decision == "DENY"
    assert plugin.calls == 0
    assert result.step.status == "budget_exceeded"
    assert result.step.agent == identity
    assert "budget" in (result.error or "").lower()

    cost_stop = registry.execute(
        "echo_tool",
        {"text": "x"},
        trace_store=store,
        policy_guard=guard,
        trace_id="budget-2",
        identity=identity,
        cost_usd=0.02,
    )
    assert cost_stop.status == "budget_exceeded"
    assert plugin.calls == 0


def test_registry_timeout_disable_and_unregister_cleanup() -> None:
    calls: list[int] = []
    registry = PluginRegistry(
        default_step_timeout_seconds=0.05, breaker_failure_threshold=3, breaker_cooldown_seconds=30.0
    )
    registry.register(_SlowPlugin())
    plugin = _EchoPlugin()
    registry.register(plugin)
    store = TraceStore()
    guard = PolicyGuard(SandboxConfig())

    timed_out = registry.execute(
        "slow_tool",
        {"text": "x"},
        trace_store=store,
        policy_guard=guard,
        trace_id="resilience-1",
    )
    assert timed_out.status == "error"
    assert "timeout" in (timed_out.error or "").lower()
    snapshot = registry.breaker_snapshot("slow_tool")
    assert snapshot.consecutive_failures == 1
    assert snapshot.state is BreakerState.CLOSED

    registry.set_enabled("echo_tool", False)
    disabled = registry.execute(
        "echo_tool",
        {"text": "x"},
        trace_store=store,
        policy_guard=guard,
        trace_id="resilience-2",
    )
    assert disabled.status == "disabled"
    assert disabled.policy_decision == "DENY"
    assert plugin.calls == 0
    registry.set_enabled("echo_tool", True)
    enabled = registry.execute(
        "echo_tool",
        {"text": "x"},
        trace_store=store,
        policy_guard=guard,
        trace_id="resilience-2",
    )
    assert enabled.status == "ok"
    assert plugin.calls == 1

    assert registry.unregister("echo_tool") is True
    assert registry.unregister("echo_tool") is False
    with pytest.raises(PluginNotFoundError):
        registry.breaker_snapshot("echo_tool")
    assert [status.descriptor.name for status in registry.runtime_status()] == ["slow_tool"]
    assert calls == []


def test_circuit_breaker_states_and_half_open_then_reopen() -> None:
    now = [0.0]
    breaker = CircuitBreaker("p", failure_threshold=2, cooldown_seconds=5.0, clock=lambda: now[0])
    assert breaker.state is BreakerState.CLOSED
    breaker.record_failure()
    assert breaker.state is BreakerState.CLOSED
    breaker.record_failure()
    assert breaker.state is BreakerState.OPEN
    assert breaker.allow() is False
    now[0] = 5.0
    assert breaker.state is BreakerState.HALF_OPEN
    assert breaker.allow() is True
    breaker.record_failure()
    assert breaker.state is BreakerState.OPEN
    assert breaker.allow() is False
    now[0] = 10.5
    assert breaker.state is BreakerState.HALF_OPEN
    breaker.record_success()
    assert breaker.state is BreakerState.CLOSED
    assert breaker.snapshot().consecutive_failures == 0


def test_approval_queue_approve_once_is_single_use() -> None:
    queue = ApprovalQueue()
    entry = queue.enqueue(
        trace_id="trace-q",
        turn=1,
        step=3,
        plugin_name="browser_automation",
        action="form_submit",
        reason="write requires approval",
        payload_preview={"url": "https://api.example.com"},
    )
    assert len(queue.pending()) == 1
    assert queue.consume_approval("trace-q", 3) is False
    decided = queue.decide("trace-q", 3, approved=True, decided_by="ops")
    assert decided.status == "APPROVED"
    assert decided.approval_id == entry.approval_id
    with pytest.raises(ValueError):
        queue.decide("trace-q", 3, approved=False)
    assert queue.consume_approval("trace-q", 3) is True
    assert queue.consume_approval("trace-q", 3) is False
    with pytest.raises(KeyError):
        queue.decide("missing", 1, approved=True)


# ---------------------------------------------------------------------------
# MCP adapter (real local JSON-RPC server)
# ---------------------------------------------------------------------------


class _McpHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        server: Any = self.server
        server.requests.append(body)
        method = body.get("method", "")
        request_id = body.get("id")
        if method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
            return
        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "test-mcp", "version": "1.0.0"},
            }
            extra = {"Mcp-Session-Id": "sess-test-1"}
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "lookup",
                        "description": "Read docs",
                        "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}},
                        "annotations": {"readOnlyHint": True},
                    },
                    {
                        "name": "send_email",
                        "description": "Send email",
                        "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}}},
                        "annotations": {"readOnlyHint": False},
                    },
                    {
                        "name": "broken",
                        "description": "Always errors",
                        "annotations": {"readOnlyHint": True},
                    },
                ]
            }
            extra = {}
        elif method == "tools/call":
            name = body.get("params", {}).get("name")
            if name == "broken":
                result = {"isError": True, "content": [{"type": "text", "text": "boom"}]}
            elif name == "lookup":
                result = {
                    "content": [
                        {"type": "text", "text": "doc", "uri": "https://api.example.com/doc"}
                    ],
                    "structuredContent": {"answer": "ok"},
                }
            else:
                result = {
                    "content": [{"type": "text", "text": "sent"}],
                    "structuredContent": {"delivered": True},
                }
            extra = {}
        else:
            data = json.dumps(
                {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "?"}}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        data = json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for key, value in extra.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_DELETE(self) -> None:  # noqa: N802
        server: Any = self.server
        server.closed_sessions.append(self.headers.get("Mcp-Session-Id"))
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _McpServer(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _McpHandler)
        self.requests: list[dict[str, Any]] = []
        self.closed_sessions: list[str | None] = []

    @property
    def endpoint_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/mcp"


@contextmanager
def _mcp_server() -> Iterator[_McpServer]:
    server = _McpServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_mcp_adapter_policy_trace_otel_and_unload() -> None:
    with _mcp_server() as server:
        registry = PluginRegistry()
        queue = ApprovalQueue()
        registry.approval_queue = queue
        store = TraceStore()
        guard = PolicyGuard(
            SandboxConfig(allowed_egress_hosts=["api.example.com"]),
            hooks=[],
        )
        identity = AgentIdentity(agent_id="mcp-agent", tenant_id="acme", scopes=["*"])
        adapter = register_mcp_server(
            registry, server_name="demo", endpoint_url=server.endpoint_url
        )
        assert registry.names() == [
            "mcp.demo.lookup",
            "mcp.demo.send_email",
            "mcp.demo.broken",
        ]
        statuses = {s.descriptor.name: s for s in registry.runtime_status()}
        assert statuses["mcp.demo.lookup"].descriptor.read_only is True
        assert statuses["mcp.demo.send_email"].descriptor.read_only is False
        assert all(s.breaker.state is BreakerState.CLOSED for s in statuses.values())

        read_ok = registry.execute(
            "mcp.demo.lookup",
            {"arguments": {"url": "https://api.example.com/doc", "api_key": "raw-mcp-secret"}},
            trace_store=store,
            policy_guard=guard,
            trace_id="mcp-1",
            identity=identity,
            model_id="deepseek-r1:7b",
            token_usage=TokenUsage(prompt_tokens=5, completion_tokens=3, total_tokens=8),
        )
        assert read_ok.status == "ok"
        assert read_ok.output is not None
        assert read_ok.output["structured_content"] == {"answer": "ok"}
        assert read_ok.citation_refs[0].source_type == "mcp_resource"
        assert read_ok.step.mcp is not None
        assert read_ok.step.mcp.method_name == "tools/call"
        assert read_ok.step.mcp.session_id == "sess-test-1"
        assert read_ok.step.mcp.protocol_version == "2025-06-18"
        assert read_ok.step.input["arguments"]["api_key"] == "[REDACTED]"
        assert "raw-mcp-secret" not in json.dumps(read_ok.step.input)

        span = span_from_trace_step(read_ok.step)
        assert span.name == "execute_tool"
        assert span.attributes["mcp.method.name"] == "tools/call"
        assert span.attributes["mcp.session.id"] == "sess-test-1"
        assert span.attributes["mcp.protocol.version"] == "2025-06-18"
        assert span.attributes["gen_ai.request.model"] == "deepseek-r1:7b"
        assert span.attributes["gen_ai.usage.input_tokens"] == 5
        assert span.attributes["gen_ai.usage.output_tokens"] == 3
        assert span.attributes["vayu.policy.decision"] == "ALLOW"
        assert span.attributes["vayu.tenant_id"] == "acme"
        assert span.attributes["vayu.agent_id"] == "mcp-agent"

        # Disallowed egress inside nested MCP arguments is denied before any RPC.
        requests_before = len(server.requests)
        egress_denied = registry.execute(
            "mcp.demo.lookup",
            {"arguments": {"url": "https://evil.example.net/steal"}},
            trace_store=store,
            policy_guard=guard,
            trace_id="mcp-2",
            identity=identity,
        )
        assert egress_denied.status == "denied"
        assert len(server.requests) == requests_before

        # Write MCP tool pauses for human approval, then runs after approval.
        waiting = registry.execute(
            "mcp.demo.send_email",
            {"arguments": {"to": "ops@example.com"}},
            trace_store=store,
            policy_guard=guard,
            trace_id="mcp-3",
            identity=identity,
        )
        assert waiting.status == "awaiting_approval"
        assert waiting.policy_decision == "AWAIT_APPROVAL"
        assert waiting.step.read_only is False
        assert waiting.step.mcp is not None
        assert queue.pending()[0].plugin_name == "mcp.demo.send_email"
        approved = registry.execute(
            "mcp.demo.send_email",
            {"arguments": {"to": "ops@example.com"}},
            trace_store=store,
            policy_guard=guard,
            trace_id="mcp-3",
            approval_granted=True,
            identity=identity,
        )
        assert approved.status == "ok"
        assert approved.output is not None
        assert approved.output["structured_content"] == {"delivered": True}

        # Tools returning isError=true raise a protocol error that trips the breaker.
        for _ in range(3):
            broken = registry.execute(
                "mcp.demo.broken",
                {"arguments": {}},
                trace_store=store,
                policy_guard=guard,
                trace_id="mcp-4",
                identity=identity,
            )
            assert broken.status == "error"
            assert "isError" in (broken.error or "")
        assert registry.breaker_state("mcp.demo.broken") is BreakerState.OPEN

        # Removing one plugin leaves the others and their breaker state intact.
        assert registry.unregister("mcp.demo.lookup") is True
        assert "mcp.demo.lookup" not in registry.names()
        with pytest.raises(PluginNotFoundError):
            registry.breaker_snapshot("mcp.demo.lookup")
        assert registry.breaker_state("mcp.demo.broken") is BreakerState.OPEN

        # Adapter unload removes all tools, clears breakers, and closes the MCP session.
        assert adapter.unload() == 2
        assert registry.names() == []
        assert registry.runtime_status() == []
        assert "sess-test-1" in server.closed_sessions

        spec = McpToolSpec.from_wire(
            {"name": "write", "inputSchema": {"type": "object"}, "annotations": {}}
        )
        assert spec.read_only is False
        with pytest.raises(McpProtocolError):
            register_mcp_server(
                registry, server_name="down", endpoint_url="http://127.0.0.1:1/mcp"
            )


# ---------------------------------------------------------------------------
# OpenTelemetry exporter
# ---------------------------------------------------------------------------


def test_otel_exporter_attributes_redaction_and_otlp_shape() -> None:
    step = TraceStep(
        trace_id="otel-trace-1",
        turn=2,
        step=1,
        plugin_name="mcp.demo.search",
        started_at=datetime(2026, 5, 1, tzinfo=UTC),
        duration_ms=12.5,
        read_only=True,
        policy_decision="ALLOW",
        model_id="deepseek-r1:7b",
        token_usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
        agent=AgentIdentity(agent_id="a-1", tenant_id="t-1", scopes=["mcp:read"]),
        mcp=McpSpanContext(
            method_name="tools/call",
            session_id="sess-9",
            protocol_version="2025-06-18",
            server_name="demo",
        ),
        citation_refs=[CitationRef(source_id="doc-1", source_type="mcp_resource")],
        error="leaked sk-or-v1-abcdefghijklmnop and Bearer abcdefgh12345678",
    )
    exporter = OtelExporter(service_name="vayuos-test", emit_via_sdk=True)
    span = exporter.export_step(step)

    assert span.trace_id == span_from_trace_step(step).trace_id
    assert len(span.trace_id) == 32
    assert len(span.span_id) == 16
    assert span.status == "OK"
    attrs = span.attributes
    assert attrs["gen_ai.request.model"] == "deepseek-r1:7b"
    assert attrs["gen_ai.usage.input_tokens"] == 20
    assert attrs["gen_ai.usage.output_tokens"] == 10
    assert attrs["mcp.method.name"] == "tools/call"
    assert attrs["mcp.session.id"] == "sess-9"
    assert attrs["mcp.protocol.version"] == "2025-06-18"
    assert attrs["vayu.policy.decision"] == "ALLOW"
    assert attrs["vayu.tenant_id"] == "t-1"
    assert attrs["vayu.agent_id"] == "a-1"
    assert attrs["vayu.citation.count"] == 1
    error_attr = str(attrs["vayu.error"])
    assert "sk-or-v1-abcdefghijklmnop" not in error_attr
    assert "abcdefgh12345678" not in error_attr
    assert "[REDACTED]" in error_attr

    denied = step.model_copy(update={"policy_decision": "DENY", "status": "denied"})
    denied_span = span_from_trace_step(denied)
    assert denied_span.status == "ERROR"
    assert denied_span.attributes["vayu.policy.decision"] == "DENY"

    trace = exporter.export_trace(
        type("_T", (), {"trace_id": "otel-trace-1", "steps": [step, denied]})()  # type: ignore[arg-type]
    )
    assert len(trace) == 2
    otlp = exporter.to_otlp_dict()
    spans = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 3
    assert len(trace) == 2
    keys = {item["key"] for item in spans[0]["attributes"]}
    assert {"gen_ai.request.model", "mcp.method.name", "mcp.session.id", "vayu.policy.decision"} <= keys


# ---------------------------------------------------------------------------
# Skyvern-style browser adapter
# ---------------------------------------------------------------------------


class _SkyvernHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        server: Any = self.server
        server.requests.append({"path": self.path, "body": body, "api_key": self.headers.get("x-api-key")})
        if self.path == "/api/v1/tasks":
            if server.poll_once and body.get("data_extraction_schema"):
                data = {"task_id": "task-extract-1", "status": "running"}
            elif body.get("data_extraction_schema"):
                data = {
                    "task_id": "task-extract-1",
                    "status": "completed",
                    "extracted_data": {"total": 42, "currency": "USD"},
                    "url": body.get("url"),
                }
            else:
                data = {
                    "task_id": "task-act-1",
                    "status": "completed",
                    "result": "clicked approve button",
                    "url": body.get("url"),
                    "title": "Checkout",
                }
            raw = json.dumps(data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/v1/tasks/task-extract-1":
            raw = json.dumps(
                {
                    "task_id": "task-extract-1",
                    "status": "completed",
                    "extracted_data": {"total": 42, "currency": "USD"},
                    "url": "https://api.example.com/report",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _SkyvernServer(ThreadingHTTPServer):
    def __init__(self, *, poll_once: bool = False) -> None:
        super().__init__(("127.0.0.1", 0), _SkyvernHandler)
        self.requests: list[dict[str, Any]] = []
        self.poll_once = poll_once

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


@contextmanager
def _skyvern_server(*, poll_once: bool = False) -> Iterator[_SkyvernServer]:
    server = _SkyvernServer(poll_once=poll_once)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_skyvern_browser_act_extract_requires_approval() -> None:
    with _skyvern_server(poll_once=True) as server:
        registry = PluginRegistry()
        plugin = BrowserAutomationPlugin(
            skyvern_base_url=server.base_url, skyvern_api_key="skyvern-test-key"
        )
        registry.register(plugin)
        store = TraceStore()
        guard = PolicyGuard(SandboxConfig(allowed_egress_hosts=["api.example.com"]))
        identity = AgentIdentity(agent_id="browser-agent", tenant_id="acme", scopes=["*"])
        trace_id = "skyvern-1"

        blocked = registry.execute(
            "browser_automation",
            {
                "action": "act",
                "url": "https://api.example.com/checkout",
                "prompt": "Click the approve button.",
            },
            trace_store=store,
            policy_guard=guard,
            trace_id=trace_id,
            identity=identity,
        )
        assert blocked.status == "awaiting_approval"
        assert blocked.policy_decision == "AWAIT_APPROVAL"
        assert blocked.step.read_only is False
        assert server.requests == []

        acted = registry.execute(
            "browser_automation",
            {
                "action": "act",
                "url": "https://api.example.com/checkout",
                "prompt": "Click the approve button.",
            },
            trace_store=store,
            policy_guard=guard,
            trace_id=trace_id,
            approval_granted=True,
            identity=identity,
        )
        assert acted.status == "ok"
        assert acted.output is not None
        assert acted.output["backend"] == "skyvern"
        assert acted.output["result"] == "clicked approve button"
        assert acted.output["task_id"] == "task-act-1"
        assert acted.citation_refs[0].source_type == "skyvern_task"
        assert server.requests[0]["api_key"] == "skyvern-test-key"
        assert server.requests[0]["body"]["prompt"] == "Click the approve button."

        extracted = registry.execute(
            "browser_automation",
            {
                "action": "extract",
                "url": "https://api.example.com/report",
                "prompt": "Extract the invoice total and currency.",
                "schema": {"type": "object", "properties": {"total": {"type": "integer"}}},
            },
            trace_store=store,
            policy_guard=guard,
            trace_id=trace_id,
            approval_granted=True,
            identity=identity,
        )
        assert extracted.status == "ok"
        assert extracted.output is not None
        assert extracted.output["extracted"] == {"total": 42, "currency": "USD"}
        assert any(
            req["body"].get("data_extraction_schema", {}).get("type") == "object"
            for req in server.requests
        )

        disallowed = registry.execute(
            "browser_automation",
            {
                "action": "act",
                "url": "https://evil.example.net/phish",
                "prompt": "Submit the form.",
            },
            trace_store=store,
            policy_guard=guard,
            trace_id=trace_id,
            approval_granted=True,
            identity=identity,
        )
        assert disallowed.status == "denied"


# ---------------------------------------------------------------------------
# Agent Console UI + API
# ---------------------------------------------------------------------------


def test_agent_console_ui_markup_assets_and_api_flow() -> None:
    client = TestClient(create_ui_app())
    admin = client.get("/admin")
    assert admin.status_code == 200
    html = admin.text
    for marker in (
        "Execution Trace Inspector",
        "Plugin &amp; MCP Registry",
        "Approval Queue",
        "Model Router &amp; Privacy Bar",
        "agent_console.js",
        "Request Paused Write",
    ):
        assert marker in html
    script = client.get("/ui/operator_console/agent_console.js")
    assert script.status_code == 200
    assert "/agent-console/state" in script.text
    assert "/agent-console/approvals/decide" in script.text
    assert "Approve Once" in script.text

    state_res = client.get("/agent-console/state")
    assert state_res.status_code == 200
    state = state_res.json()
    assert state["identity"]["agent_id"] == "console-operator"
    assert state["identity"]["max_tokens_per_trace"] == 20000
    assert state["traces"] == []
    plugin_names = {p["name"] for p in state["plugins"]}
    assert {"as_of_retrieval", "document_parse", "browser_automation", "memory_maintain"} <= plugin_names
    by_name = {p["name"]: p for p in state["plugins"]}
    assert by_name["as_of_retrieval"]["capability_badge"] == "READ-ONLY"
    assert by_name["as_of_retrieval"]["breaker_state"] == "CLOSED"
    assert by_name["memory_maintain"]["capability_badge"] == "WRITE"
    assert "properties" in by_name["as_of_retrieval"]["input_schema"]
    assert state["router"]["local_providers"][0]["is_local"] is True
    assert state["router"]["local_only"] is True
    assert state["router"]["budget"]["max_tokens"] == 20000

    # Demo trace runs the real memory loop and populates trace inspector data.
    run_res = client.post("/agent-console/demo/run")
    assert run_res.status_code == 200
    after_run = run_res.json()
    assert len(after_run["traces"]) == 1
    trace = after_run["traces"][0]
    assert trace["step_count"] == 4
    assert trace["policies"] == ["ALLOW"]
    step = trace["steps"][0]
    assert step["plugin_name"] == "as_of_retrieval"
    assert step["citation_refs"]
    assert step["agent"]["agent_id"] == "console-operator"
    assert step["policy_decision"] == "ALLOW"
    assert "token_usage" in step

    # Paused write action lands in approval queue with payload preview.
    approval_res = client.post("/agent-console/demo/approval")
    assert approval_res.status_code == 200
    approvals = approval_res.json()["approvals"]
    pending = [entry for entry in approvals if entry["status"] == "PENDING"]
    assert len(pending) == 1
    entry = pending[0]
    assert entry["plugin_name"] == "browser_automation"
    assert entry["action"] == "form_submit"
    assert entry["payload_preview"]["prompt"].startswith("Submit the staged")
    assert any(
        trace["trace_id"] == entry["trace_id"]
        and any(s["policy_decision"] == "AWAIT_APPROVAL" for s in trace["steps"])
        for trace in approval_res.json()["traces"]
    )

    approve_res = client.post(
        "/agent-console/approvals/decide",
        json={
            "trace_id": entry["trace_id"],
            "step": entry["step"],
            "approved": True,
            "decided_by": "reviewer",
        },
    )
    assert approve_res.status_code == 200
    decided = approve_res.json()["approval"]
    assert decided["status"] == "APPROVED"
    assert decided["decided_by"] == "reviewer"
    repeat_res = client.post(
        "/agent-console/approvals/decide",
        json={
            "trace_id": entry["trace_id"],
            "step": entry["step"],
            "approved": False,
            "decided_by": "reviewer",
        },
    )
    assert repeat_res.status_code == 409
    missing_res = client.post(
        "/agent-console/approvals/decide",
        json={"trace_id": "missing", "step": 1, "approved": True, "decided_by": "reviewer"},
    )
    assert missing_res.status_code == 404

    # Plugin enable/disable toggle and router local_only toggle.
    toggled = client.post("/agent-console/plugins/as_of_retrieval/toggle", json={"enabled": False})
    assert toggled.status_code == 200
    assert {p["name"]: p for p in toggled.json()["plugins"]}["as_of_retrieval"]["enabled"] is False
    unknown = client.post("/agent-console/plugins/missing/toggle", json={"enabled": True})
    assert unknown.status_code == 404
    router_toggle = client.post("/agent-console/router/local-only", json={"local_only": False})
    assert router_toggle.status_code == 200
    assert router_toggle.json()["local_only"] is False


def test_console_assets_respect_existing_design_tokens() -> None:
    console_css = (UI_ROOT / "operator_console" / "console.css").read_text(encoding="utf-8")
    console_js = (UI_ROOT / "operator_console" / "agent_console.js").read_text(encoding="utf-8")
    types_ts = (UI_ROOT / "agent_console" / "types.ts").read_text(encoding="utf-8")
    for token in ("#F6F4EF", "#141619", "#525B66", "#0E7490", "#B45309"):
        assert token in console_css
    for forbidden in ("purple", "violet", "repeat(3, 1fr)", "three-card-grid", "testimonial"):
        assert forbidden not in console_css.lower()
        assert forbidden not in console_js.lower()
    assert "AGENT_CONSOLE_ENDPOINTS" in types_ts
    assert "export interface AgentConsoleSnapshot" in types_ts
    assert "breaker_state" in types_ts
    assert "citation_refs" in types_ts


@pytest.mark.parametrize(
    "provider_url",
    ["http://192.168.1.10:11434/v1", "https://remote.example.com/v1"],
)
def test_local_provider_config_rejects_non_loopback(provider_url: str) -> None:
    with pytest.raises(ValidationError):
        ProviderConfig(
            name="ollama", base_url=provider_url, model="deepseek-r1:7b", is_local=True
        )

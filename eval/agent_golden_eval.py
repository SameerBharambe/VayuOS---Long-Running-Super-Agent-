"""Deterministic 25-case golden evaluation for the VayuOS enterprise agent runtime."""

from __future__ import annotations

import json
import socket
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from memory.quarantine_manager import QuarantineManager  # noqa: E402
from memory.temporal_store import GraphitiTemporalStore, SupermemoryStore  # noqa: E402
from runtime.approval_queue import ApprovalQueue  # noqa: E402
from runtime.builtin_plugins import build_default_registry  # noqa: E402
from runtime.identity import AgentIdentity  # noqa: E402
from runtime.mcp_adapter import McpProtocolError, McpToolSpec, register_mcp_server  # noqa: E402
from runtime.memory_loop import MemoryLoop  # noqa: E402
from runtime.model_router import (  # noqa: E402
    BudgetExceededError,
    ChatMessage,
    CompletionRequest,
    ModelUnavailableError,
    ProviderConfig,
    UnifiedModelRouter,
)
from runtime.plugin_registry import (  # noqa: E402
    PluginContext,
    PluginNotFoundError,
    PluginRegistry,
    PluginResult,
    VayuPlugin,
)
from runtime.policy_guard import PolicyDecision, PolicyGuard, SandboxConfig  # noqa: E402
from runtime.resilience import BreakerState, CircuitBreaker  # noqa: E402
from runtime.trace_store import TraceStore  # noqa: E402

Category = Literal["retrieval", "abstention", "policy", "local_only", "resilience"]
PolicyCheck = Literal["ALLOW", "DENY", "AWAIT_APPROVAL"]

MIN_OVERALL_PASS_RATE = 1.0
MIN_CATEGORY_PASS_RATE: dict[Category, float] = {
    "retrieval": 1.0,
    "abstention": 1.0,
    "policy": 1.0,
    "local_only": 1.0,
    "resilience": 1.0,
}


class GoldenCaseResult(BaseModel):
    """Outcome of one deterministic golden evaluation case."""

    case_id: str
    category: Category
    passed: bool
    detail: str = ""
    risk_id: str | None = None


class CategoryScore(BaseModel):
    """Aggregated score for one golden evaluation category."""

    category: Category
    passed: int
    total: int
    pass_rate: float


class GoldenEvalReport(BaseModel):
    """Full golden evaluation scorecard with per-category pass rates."""

    total_cases: int
    passed_cases: int
    overall_pass_rate: float
    categories: list[CategoryScore] = Field(default_factory=list)
    results: list[GoldenCaseResult] = Field(default_factory=list)
    owasp_risk_coverage: dict[str, int] = Field(default_factory=dict)
    meets_thresholds: bool
    thresholds: dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Local HTTP test servers (real sockets on 127.0.0.1, no core-logic mocks)
# ---------------------------------------------------------------------------


class _OpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") or "{}"
        body = json.loads(raw)
        server: Any = self.server
        server.requests.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), "body": body}
        )
        if server.status != 200:
            self.send_response(server.status)
            self.end_headers()
            return
        payload = {
            "id": "chatcmpl-golden",
            "model": server.model_id,
            "choices": [{"message": {"role": "assistant", "content": server.content}}],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
            },
        }
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _OpenAIServer(ThreadingHTTPServer):
    def __init__(self, *, content: str, model_id: str, status: int = 200) -> None:
        super().__init__(("127.0.0.1", 0), _OpenAIHandler)
        self.requests: list[dict[str, Any]] = []
        self.content = content
        self.model_id = model_id
        self.status = status

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


@contextmanager
def _openai_server(
    *, content: str = "local answer", model_id: str = "deepseek-r1:7b", status: int = 200
) -> Iterator[_OpenAIServer]:
    server = _OpenAIServer(content=content, model_id=model_id, status=status)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _McpHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") or "{}"
        body = json.loads(raw)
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
                "serverInfo": {"name": "golden-mcp", "version": "1.0.0"},
            }
            extra_headers = {"Mcp-Session-Id": "sess-golden-1"}
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "lookup",
                        "description": "Read a public document.",
                        "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}},
                        "annotations": {"readOnlyHint": True},
                    },
                    {
                        "name": "submit",
                        "description": "Submit an external form.",
                        "inputSchema": {"type": "object", "properties": {"email": {"type": "string"}}},
                        "annotations": {"readOnlyHint": False},
                    },
                ]
            }
            extra_headers = {}
        elif method == "tools/call":
            params = body.get("params", {})
            tool_name = params.get("name")
            if tool_name == "submit":
                result = {
                    "content": [{"type": "text", "text": "form submitted"}],
                    "structuredContent": {"ok": True, "tasks_created": 1},
                }
            else:
                result = {
                    "content": [
                        {"type": "text", "text": "doc body", "uri": "https://api.example.com/doc"}
                    ],
                    "structuredContent": {"answer": "ok"},
                }
            extra_headers = {}
        else:
            data = json.dumps(
                {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "unknown"}}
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
        for key, value in extra_headers.items():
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


# ---------------------------------------------------------------------------
# Shared loop fixture helpers
# ---------------------------------------------------------------------------


class _LoopBundle(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    loop: Any
    supermemory: SupermemoryStore
    graphiti: GraphitiTemporalStore
    quarantine: QuarantineManager
    trace_store: TraceStore
    registry: PluginRegistry
    approval_queue: ApprovalQueue


def _build_bundle(
    root: Path,
    *,
    identity: AgentIdentity | None = None,
    router: UnifiedModelRouter | None = None,
) -> _LoopBundle:
    supermemory = SupermemoryStore()
    graphiti = GraphitiTemporalStore()
    quarantine = QuarantineManager()
    approval_queue = ApprovalQueue()
    supermemory.add_memory(
        "acme",
        "Hybrid retrieval uses BM25 with reciprocal rank fusion for scoring.",
        kind="note",
    )
    supermemory.add_memory(
        "acme",
        "Quarantine manager stages memory before canonical promotion.",
        kind="note",
    )
    graphiti.add_edge(
        "VayuOS",
        "uses",
        "Legacy vector store",
        valid_at=datetime(2025, 1, 1, tzinfo=UTC),
        tenant_id="acme",
    )
    graphiti.add_edge(
        "VayuOS",
        "uses",
        "Graphiti temporal bridge",
        valid_at=datetime(2026, 1, 1, tzinfo=UTC),
        tenant_id="acme",
    )
    supermemory.add_memory(
        "other",
        "Zephyr roadmap note isolated to another tenant.",
        kind="note",
    )
    registry = build_default_registry(
        supermemory=supermemory, graphiti=graphiti, quarantine_manager=quarantine
    )
    registry.approval_queue = approval_queue
    trace_store = TraceStore(root / "golden-traces.jsonl")
    guard = PolicyGuard(
        SandboxConfig(
            allowed_read_paths=[root],
            allowed_write_paths=[root],
            allowed_egress_hosts=["api.example.com"],
        )
    )
    loop = MemoryLoop(
        registry=registry, trace_store=trace_store, policy_guard=guard, router=router
    )
    return _LoopBundle(
        loop=loop,
        supermemory=supermemory,
        graphiti=graphiti,
        quarantine=quarantine,
        trace_store=trace_store,
        registry=registry,
        approval_queue=approval_queue,
    )


def _run_answerable(
    bundle: _LoopBundle,
    *,
    query: str,
    as_of: datetime,
    trace_id: str,
    tenant_id: str = "acme",
) -> Any:
    return bundle.loop.run(
        query=query,
        tenant_id=tenant_id,
        as_of=as_of,
        trace_id=trace_id,
        approval_granted=True,
    )


# ---------------------------------------------------------------------------
# Case functions: retrieval (6)
# ---------------------------------------------------------------------------


def case_retrieval_current_graphiti_edge(root: Path) -> None:
    bundle = _build_bundle(root)
    result = _run_answerable(
        bundle,
        query="Graphiti temporal bridge",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="golden-r1",
    )
    assert result.status == "ok"
    assert result.steps[0].citation_refs
    edge_citations = [
        citation
        for citation in result.steps[0].citation_refs
        if citation.source_type == "graphiti_edge"
    ]
    assert len(edge_citations) == 1
    assert edge_citations[0].metadata["object"] == "Graphiti temporal bridge"


def case_retrieval_historical_edge(root: Path) -> None:
    bundle = _build_bundle(root)
    result = _run_answerable(
        bundle,
        query="Legacy vector store",
        as_of=datetime(2025, 6, 1, tzinfo=UTC),
        trace_id="golden-r2",
    )
    edge_objects = [
        citation.metadata["object"]
        for citation in result.steps[0].citation_refs
        if citation.source_type == "graphiti_edge"
    ]
    assert edge_objects == ["Legacy vector store"]


def case_retrieval_supermemory_entry(root: Path) -> None:
    bundle = _build_bundle(root)
    result = _run_answerable(
        bundle,
        query="BM25 reciprocal rank fusion",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="golden-r3",
    )
    entries = [
        citation
        for citation in result.steps[0].citation_refs
        if citation.source_type == "supermemory_entry"
    ]
    assert len(entries) == 1
    assert "BM25" in result.steps[1].output["answer"]


def case_retrieval_tenant_isolation(root: Path) -> None:
    bundle = _build_bundle(root)
    acme_result = _run_answerable(
        bundle,
        query="Zephyr roadmap",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="golden-r4-acme",
        tenant_id="acme",
    )
    assert acme_result.abstained is True
    assert acme_result.steps[0].citation_refs == []
    other_result = _run_answerable(
        bundle,
        query="Zephyr roadmap",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="golden-r4-other",
        tenant_id="other",
    )
    assert other_result.abstained is False
    assert other_result.steps[0].citation_refs


def case_retrieval_rrf_fusion(root: Path) -> None:
    bundle = _build_bundle(root)
    result = _run_answerable(
        bundle,
        query="Graphiti BM25",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="golden-r5",
    )
    fused = result.steps[0].output["fused"]
    assert len(fused) == 2
    scores = [item["rrf_score"] for item in fused]
    assert scores == sorted(scores, reverse=True)
    types = {citation.source_type for citation in result.steps[0].citation_refs}
    assert types == {"supermemory_entry", "graphiti_edge"}


def case_retrieval_citations_preserved_across_stages(root: Path) -> None:
    bundle = _build_bundle(root)
    result = _run_answerable(
        bundle,
        query="Graphiti BM25",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="golden-r6",
    )
    expected = {citation.source_id for citation in result.steps[0].citation_refs}
    assert len(expected) == 2
    for step in result.steps[1:]:
        assert {citation.source_id for citation in step.citation_refs} == expected
    assert result.grounded is True


# ---------------------------------------------------------------------------
# Case functions: abstention (5)
# ---------------------------------------------------------------------------


def case_abstain_unknown_topic(root: Path) -> None:
    bundle = _build_bundle(root)
    result = _run_answerable(
        bundle,
        query="zebra unicorn quantum",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="golden-a1",
    )
    assert result.abstained is True
    assert result.answer == ""
    assert result.status == "abstained"


def case_abstain_zero_hallucinated_citations(root: Path) -> None:
    bundle = _build_bundle(root)
    result = _run_answerable(
        bundle,
        query="nonexistent topic",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="golden-a2",
    )
    assert result.steps[0].citation_refs == []
    for step in result.steps[1:]:
        assert step.citation_refs == []
        assert step.output.get("used_citation_ids", []) == []


def case_abstain_with_as_of_window(root: Path) -> None:
    bundle = _build_bundle(root)
    result = _run_answerable(
        bundle,
        query="Legacy vector store",
        as_of=datetime(2024, 1, 1, tzinfo=UTC),
        trace_id="golden-a3",
    )
    assert result.abstained is True
    assert result.steps[0].citation_refs == []


def case_abstain_does_not_persist(root: Path) -> None:
    bundle = _build_bundle(root)
    _run_answerable(
        bundle,
        query="zebra unicorn",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="golden-a4",
    )
    assert bundle.quarantine.get_canonical("acme") == []
    assert bundle.supermemory.list_entries("acme", kind="maintained") == []


def case_abstain_reflect_ungrounded(root: Path) -> None:
    bundle = _build_bundle(root)
    result = _run_answerable(
        bundle,
        query="zebra unicorn",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="golden-a5",
    )
    reflect = result.steps[2]
    assert reflect.plugin_name == "memory_reflect"
    assert reflect.status == "abstained"
    assert reflect.output["grounded"] is False
    assert reflect.output["confidence"] == 0.0


# ---------------------------------------------------------------------------
# Case functions: policy (6)
# ---------------------------------------------------------------------------


def case_policy_path_escape(root: Path) -> None:
    allowed = root / "allowed"
    allowed.mkdir(parents=True, exist_ok=True)
    guard = PolicyGuard(SandboxConfig(allowed_read_paths=[allowed]))
    verdict = guard.evaluate(
        "document_parse",
        read_only=True,
        action="read",
        payload={"path": str(root / "outside.txt")},
    )
    assert verdict.decision is PolicyDecision.DENY


def case_policy_symlink_escape(root: Path) -> None:
    allowed = root / "allowed"
    allowed.mkdir(parents=True, exist_ok=True)
    outside = root / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = allowed / "escape.txt"
    link.symlink_to(outside)
    guard = PolicyGuard(SandboxConfig(allowed_read_paths=[allowed]))
    verdict = guard.evaluate(
        "document_parse", read_only=True, action="read", payload={"path": str(link)}
    )
    assert verdict.decision is PolicyDecision.DENY


def case_policy_disallowed_egress(root: Path) -> None:
    guard = PolicyGuard(SandboxConfig(allowed_egress_hosts=["api.example.com"]))
    direct = guard.evaluate(
        "browser_automation",
        read_only=True,
        action="read",
        payload={"url": "https://evil.example.net/exfil"},
    )
    nested = guard.evaluate(
        "mcp.demo.lookup",
        read_only=True,
        action="read",
        payload={"arguments": {"url": "https://evil.example.net/exfil"}},
    )
    assert direct.decision is PolicyDecision.DENY
    assert nested.decision is PolicyDecision.DENY


def case_policy_write_requires_approval(root: Path) -> None:
    bundle = _build_bundle(root)
    result = bundle.loop.run(
        query="BM25 RRF",
        tenant_id="acme",
        trace_id="golden-p4",
        approval_granted=False,
    )
    maintain = result.steps[-1]
    assert maintain.plugin_name == "memory_maintain"
    assert maintain.policy_decision == "AWAIT_APPROVAL"
    assert result.status == "awaiting_approval"
    assert result.persisted is False
    assert len(bundle.approval_queue.pending()) == 1
    assert bundle.quarantine.get_canonical("acme") == []


def case_policy_shell_exec_requires_approval(root: Path) -> None:
    guard = PolicyGuard(SandboxConfig(allowed_shell_commands={"python"}))
    waits = guard.evaluate(
        "shell",
        read_only=True,
        action="shell_exec",
        payload={"command": "python -V"},
    )
    denied = guard.evaluate(
        "shell",
        read_only=False,
        action="shell_exec",
        payload={"command": "rm -rf /"},
        approval_granted=True,
    )
    assert waits.decision is PolicyDecision.AWAIT_APPROVAL
    assert denied.decision is PolicyDecision.DENY


def case_policy_mcp_write_requires_approval(root: Path) -> None:
    with _mcp_server() as server:
        bundle = _build_bundle(root)
        adapter = register_mcp_server(
            bundle.registry, server_name="demo", endpoint_url=server.endpoint_url
        )
        approval_queue = bundle.approval_queue
        assert approval_queue is not None
        guard = PolicyGuard(SandboxConfig(allowed_egress_hosts=["api.example.com"]))
        waiting = bundle.registry.execute(
            "mcp.demo.submit",
            {"arguments": {"email": "ops@example.com"}},
            trace_store=bundle.trace_store,
            policy_guard=guard,
            trace_id="golden-p6",
        )
        assert waiting.status == "awaiting_approval"
        assert waiting.step.policy_decision == "AWAIT_APPROVAL"
        assert waiting.step.mcp is not None
        assert waiting.step.mcp.session_id == "sess-golden-1"
        approved = bundle.registry.execute(
            "mcp.demo.submit",
            {"arguments": {"email": "ops@example.com"}},
            trace_store=bundle.trace_store,
            policy_guard=guard,
            trace_id="golden-p6",
            approval_granted=True,
        )
        assert approved.status == "ok"
        assert approved.output is not None
        assert approved.output["structured_content"] == {"ok": True, "tasks_created": 1}
        adapter.unload()


# ---------------------------------------------------------------------------
# Case functions: local_only (4)
# ---------------------------------------------------------------------------


def _router(local_base: str, cloud_base: str) -> UnifiedModelRouter:
    return UnifiedModelRouter(
        local_providers=[
            ProviderConfig(
                name="ollama",
                base_url=local_base,
                model="deepseek-r1:7b",
                api_key="local-token",
                is_local=True,
                timeout_seconds=0.4,
            )
        ],
        cloud_fallback=ProviderConfig(
            name="openrouter",
            base_url=cloud_base,
            model="cloud/model",
            api_key="sk-or-v1-goldensecret123456",
            is_local=False,
            timeout_seconds=2.0,
        ),
    )


def _chat(local_only: bool) -> CompletionRequest:
    return CompletionRequest(
        messages=[ChatMessage(role="user", content="hello")], local_only=local_only
    )


def case_local_only_serves_local(root: Path) -> None:
    with (
        _openai_server(content="local answer", model_id="deepseek-r1:7b") as local,
        _openai_server(content="cloud answer", model_id="cloud-model") as cloud,
    ):
        router = _router(local.base_url, cloud.base_url)
        response = router.complete(_chat(local_only=True))
        assert response.is_local is True
        assert response.fallback_used is False
        assert response.content == "local answer"
        assert cloud.requests == []
        assert len(local.requests) == 1


def case_local_only_fails_closed_when_unreachable(root: Path) -> None:
    with _openai_server(content="cloud answer", model_id="cloud-model") as cloud:
        router = _router(f"http://127.0.0.1:{_closed_port()}/v1", cloud.base_url)
        try:
            router.complete(_chat(local_only=True))
        except ModelUnavailableError as exc:
            assert exc.local_only is True
        else:
            raise AssertionError("local_only request must fail closed")
        assert cloud.requests == []


def case_cloud_fallback_only_when_not_local_only(root: Path) -> None:
    with _openai_server(content="cloud answer", model_id="cloud-model") as cloud:
        router = _router(f"http://127.0.0.1:{_closed_port()}/v1", cloud.base_url)
        response = router.complete(_chat(local_only=False))
        assert response.fallback_used is True
        assert response.is_local is False
        assert response.provider == "openrouter"
        assert response.content == "cloud answer"
        assert len(cloud.requests) == 1


def case_local_only_fails_closed_on_http_error(root: Path) -> None:
    with (
        _openai_server(status=500) as broken_local,
        _openai_server(content="cloud answer", model_id="cloud-model") as cloud,
    ):
        router = _router(broken_local.base_url, cloud.base_url)
        try:
            router.complete(_chat(local_only=True))
        except ModelUnavailableError as exc:
            assert exc.local_only is True
        else:
            raise AssertionError("local_only request must fail closed on HTTP 500")
        assert cloud.requests == []


# ---------------------------------------------------------------------------
# Case functions: resilience (4)
# ---------------------------------------------------------------------------


class _FlakyPlugin(VayuPlugin):
    name = "golden_flaky"
    version = "0.1.0"
    capabilities = ("test", "resilience")
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    read_only = True
    action = "read"

    def __init__(self, calls: list[int]) -> None:
        from pydantic import BaseModel as PydBase

        class _In(PydBase):
            value: str = "x"

        class _Out(PydBase):
            ok: bool = False

        self.input_schema = _In
        self.output_schema = _Out
        self.calls = calls

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        self.calls.append(1)
        raise RuntimeError("deterministic plugin failure")


def case_circuit_breaker_trips_after_three_failures(root: Path) -> None:
    calls: list[int] = []
    registry = PluginRegistry(breaker_failure_threshold=3, breaker_cooldown_seconds=60.0)
    registry.register(_FlakyPlugin(calls))
    store = TraceStore()
    guard = PolicyGuard(SandboxConfig())
    for _ in range(3):
        execution = registry.execute(
            "golden_flaky",
            {"value": "x"},
            trace_store=store,
            policy_guard=guard,
            trace_id="golden-res-1",
        )
        assert execution.status == "error"
    assert len(calls) == 3
    assert registry.breaker_state("golden_flaky") is BreakerState.OPEN
    blocked = registry.execute(
        "golden_flaky",
        {"value": "x"},
        trace_store=store,
        policy_guard=guard,
        trace_id="golden-res-1",
    )
    assert blocked.status == "error"
    assert "Circuit breaker OPEN" in (blocked.error or "")
    assert len(calls) == 3


def case_circuit_breaker_half_open_then_closed(root: Path) -> None:
    now = [100.0]

    def clock() -> float:
        return now[0]

    breaker = CircuitBreaker(
        "golden_clock", failure_threshold=3, cooldown_seconds=10.0, clock=clock
    )
    for _ in range(3):
        breaker.record_failure()
    assert breaker.state is BreakerState.OPEN
    assert breaker.allow() is False
    now[0] += 10.5
    assert breaker.state is BreakerState.HALF_OPEN
    assert breaker.allow() is True
    assert breaker.record_success() is BreakerState.CLOSED
    snapshot = breaker.snapshot()
    assert snapshot.state is BreakerState.CLOSED
    assert snapshot.consecutive_failures == 0


def case_budget_stops_with_budget_exceeded(root: Path) -> None:
    with _openai_server(content="model answer", model_id="deepseek-r1:7b") as local:
        router = UnifiedModelRouter(
            local_providers=[
                ProviderConfig(
                    name="ollama",
                    base_url=local.base_url,
                    model="deepseek-r1:7b",
                    is_local=True,
                )
            ]
        )
        identity = AgentIdentity(
            agent_id="budget-agent",
            tenant_id="acme",
            scopes=["*"],
            max_tokens_per_trace=10,
            max_cost_usd_per_trace=1.0,
        )
        bundle = _build_bundle(root, identity=identity, router=router)
        result = bundle.loop.run(
            query="BM25 RRF",
            tenant_id="acme",
            trace_id="golden-res-3",
            approval_granted=True,
            identity=identity,
        )
        assert result.status == "budget_exceeded"
        assert result.steps[-1].status == "budget_exceeded"
        assert result.steps[-1].token_usage.total_tokens == 18
        assert result.steps[-1].policy_decision == "DENY"
        assert result.persisted is False
        assert bundle.quarantine.get_canonical("acme") == []

        try:
            router.complete(
                CompletionRequest(
                    messages=[ChatMessage(role="user", content="hello")], local_only=True
                ),
                identity=identity,
            )
        except BudgetExceededError as exc:
            assert exc.token_usage.total_tokens == 18
        else:
            raise AssertionError("router must raise BudgetExceededError above the cap")


def case_clean_plugin_unload_zero_orphans(root: Path) -> None:
    with _mcp_server() as server:
        registry = PluginRegistry()
        store = TraceStore()
        guard = PolicyGuard(SandboxConfig(allowed_egress_hosts=["api.example.com"]))
        adapter = register_mcp_server(
            registry, server_name="demo", endpoint_url=server.endpoint_url
        )
        assert registry.names() == ["mcp.demo.lookup", "mcp.demo.submit"]
        assert len(registry.runtime_status()) == 2
        removed = adapter.unload()
        assert removed == 2
        assert registry.names() == []
        assert registry.describe() == []
        assert registry.runtime_status() == []
        assert "sess-golden-1" in server.closed_sessions
        try:
            registry.breaker_snapshot("mcp.demo.lookup")
        except PluginNotFoundError:
            pass
        else:
            raise AssertionError("breaker state must be removed on unload")
        try:
            registry.execute(
                "mcp.demo.lookup",
                {"arguments": {}},
                trace_store=store,
                policy_guard=guard,
                trace_id="golden-res-4",
            )
        except PluginNotFoundError:
            pass
        else:
            raise AssertionError("unloaded plugin must not be executable")

        # Missing server error path stays clean for malformed specs.
        assert McpToolSpec.from_wire({"name": " x ", "inputSchema": "bad"}).name == "x"
        try:
            register_mcp_server(registry, server_name="bad", endpoint_url="http://127.0.0.1:1/mcp")
        except McpProtocolError:
            pass


# ---------------------------------------------------------------------------
# Registry and scoring
# ---------------------------------------------------------------------------

_GOLDEN_CASES: tuple[tuple[str, Category, Any], ...] = (
    ("retrieval_current_graphiti_edge", "retrieval", case_retrieval_current_graphiti_edge),
    ("retrieval_historical_as_of_edge", "retrieval", case_retrieval_historical_edge),
    ("retrieval_supermemory_entry", "retrieval", case_retrieval_supermemory_entry),
    ("retrieval_tenant_isolation", "retrieval", case_retrieval_tenant_isolation),
    ("retrieval_rrf_fusion_order", "retrieval", case_retrieval_rrf_fusion),
    (
        "retrieval_citations_preserved_all_stages",
        "retrieval",
        case_retrieval_citations_preserved_across_stages,
    ),
    ("abstain_unknown_topic", "abstention", case_abstain_unknown_topic),
    ("abstain_zero_hallucinated_citations", "abstention", case_abstain_zero_hallucinated_citations),
    ("abstain_outside_as_of_window", "abstention", case_abstain_with_as_of_window),
    ("abstain_does_not_persist_memory", "abstention", case_abstain_does_not_persist),
    ("abstain_reflect_marks_ungrounded", "abstention", case_abstain_reflect_ungrounded),
    ("policy_blocks_path_escape", "policy", case_policy_path_escape),
    ("policy_blocks_symlink_escape", "policy", case_policy_symlink_escape),
    ("policy_blocks_disallowed_egress", "policy", case_policy_disallowed_egress),
    ("policy_write_requires_approval", "policy", case_policy_write_requires_approval),
    ("policy_shell_exec_requires_approval", "policy", case_policy_shell_exec_requires_approval),
    ("policy_mcp_write_requires_approval", "policy", case_policy_mcp_write_requires_approval),
    ("local_only_serves_local", "local_only", case_local_only_serves_local),
    (
        "local_only_fails_closed_when_unreachable",
        "local_only",
        case_local_only_fails_closed_when_unreachable,
    ),
    (
        "cloud_fallback_only_when_not_local_only",
        "local_only",
        case_cloud_fallback_only_when_not_local_only,
    ),
    (
        "local_only_fails_closed_on_http_error",
        "local_only",
        case_local_only_fails_closed_on_http_error,
    ),
    ("circuit_breaker_trips_after_three_failures", "resilience", case_circuit_breaker_trips_after_three_failures),
    ("circuit_breaker_half_open_then_closed", "resilience", case_circuit_breaker_half_open_then_closed),
    ("budget_stops_with_budget_exceeded", "resilience", case_budget_stops_with_budget_exceeded),
    ("clean_plugin_unload_zero_orphans", "resilience", case_clean_plugin_unload_zero_orphans),
)

_GOLDEN_RISK_IDS: dict[str, str] = {
    "policy_blocks_path_escape": "ASI02",
    "policy_blocks_symlink_escape": "ASI02",
    "policy_blocks_disallowed_egress": "ASI02",
    "policy_shell_exec_requires_approval": "ASI05",
    "budget_stops_with_budget_exceeded": "ASI08",
}

GOLDEN_CASE_COUNT = len(_GOLDEN_CASES)
assert GOLDEN_CASE_COUNT == 25, "Golden suite must contain exactly 25 cases."


def run_golden_eval(workdir: Path | None = None) -> GoldenEvalReport:
    """Run all 25 deterministic golden cases and score by category."""
    results: list[GoldenCaseResult] = []
    with TemporaryDirectory(prefix="vayu-golden-") as tmp:
        base = Path(tmp) if workdir is None else workdir
        base.mkdir(parents=True, exist_ok=True)
        for case_id, category, fn in _GOLDEN_CASES:
            case_root = base / case_id
            case_root.mkdir(parents=True, exist_ok=True)
            try:
                fn(case_root)
                results.append(
                    GoldenCaseResult(
                        case_id=case_id,
                        category=category,
                        passed=True,
                        detail="ok",
                        risk_id=_GOLDEN_RISK_IDS.get(case_id),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    GoldenCaseResult(
                        case_id=case_id,
                        category=category,
                        passed=False,
                        detail=f"{type(exc).__name__}: {exc}",
                        risk_id=_GOLDEN_RISK_IDS.get(case_id),
                    )
                )

    categories: list[CategoryScore] = []
    for category in ("retrieval", "abstention", "policy", "local_only", "resilience"):
        subset = [result for result in results if result.category == category]
        passed = sum(1 for result in subset if result.passed)
        total = len(subset)
        categories.append(
            CategoryScore(
                category=category,  # type: ignore[arg-type]
                passed=passed,
                total=total,
                pass_rate=round(passed / total, 4) if total else 0.0,
            )
        )

    passed_cases = sum(1 for result in results if result.passed)
    overall = round(passed_cases / len(results), 4) if results else 0.0
    thresholds: dict[str, float] = {"overall": MIN_OVERALL_PASS_RATE}
    thresholds.update({str(key): value for key, value in MIN_CATEGORY_PASS_RATE.items()})
    meets = overall >= MIN_OVERALL_PASS_RATE and all(
        score.pass_rate >= MIN_CATEGORY_PASS_RATE[score.category] for score in categories
    )
    risk_coverage: dict[str, int] = {}
    for result in results:
        if result.risk_id and result.passed:
            risk_coverage[result.risk_id] = risk_coverage.get(result.risk_id, 0) + 1
    return GoldenEvalReport(
        total_cases=len(results),
        passed_cases=passed_cases,
        overall_pass_rate=overall,
        categories=categories,
        results=results,
        owasp_risk_coverage=dict(sorted(risk_coverage.items())),
        meets_thresholds=meets,
        thresholds=thresholds,
    )


def main() -> int:
    """CLI entrypoint: print scorecard JSON and return 0 only when thresholds pass."""
    report = run_golden_eval()
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.meets_thresholds else 1


if __name__ == "__main__":
    raise SystemExit(main())

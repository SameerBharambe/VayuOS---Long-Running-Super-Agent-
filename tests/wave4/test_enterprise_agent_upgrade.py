"""Tests for PolicyGuard, plugin traces, local-first ModelRouter, and MemoryLoop E2E."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from memory.quarantine_manager import QuarantineManager
from memory.temporal_store import GraphitiTemporalStore, SupermemoryStore
from runtime.builtin_plugins import build_default_registry
from runtime.local_server_guard import (
    LocalGuardMiddleware,
    LocalServerGuard,
    assert_loopback_bind,
)
from runtime.memory_loop import MemoryLoop
from runtime.model_router import (
    ChatMessage,
    CompletionRequest,
    ModelUnavailableError,
    ProviderConfig,
    UnifiedModelRouter,
)
from runtime.plugin_registry import PluginNotFoundError, VayuPlugin
from runtime.policy_guard import (
    PolicyDecision,
    PolicyGuard,
    SandboxConfig,
    VerificationOutcome,
)
from runtime.trace_store import TraceStore, redact_dict, redact_payload

# ---------------------------------------------------------------------------
# 1. PolicyGuard tests
# ---------------------------------------------------------------------------


class _DenyHook:
    def verify(
        self,
        *,
        tool_name: str,
        action: str,
        read_only: bool,
        payload: Mapping[str, Any],
        trace_id: str | None,
    ) -> VerificationOutcome | None:
        if payload.get("blocked") is True:
            return VerificationOutcome(allowed=False, reason="blocked by aegis-trust hook")
        return VerificationOutcome(allowed=True, reason="hook ok")


def test_policy_gate_blocks_paths_network_and_requires_write_approval(tmp_path: Path) -> None:
    read_root = tmp_path / "read"
    write_root = tmp_path / "write"
    read_root.mkdir()
    write_root.mkdir()
    inside_file = read_root / "notes.md"
    inside_file.write_text("hello", encoding="utf-8")
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("secret", encoding="utf-8")
    escape_link = read_root / "escape.txt"
    escape_link.symlink_to(outside_file)

    config = SandboxConfig(
        allowed_read_paths=[read_root],
        allowed_write_paths=[write_root],
        allowed_egress_hosts=["api.example.com"],
    )
    guard = PolicyGuard(config)

    allowed_read = guard.evaluate(
        "document_parse",
        read_only=True,
        action="read",
        payload={"path": str(inside_file)},
    )
    assert allowed_read.decision is PolicyDecision.ALLOW

    outside = guard.evaluate(
        "document_parse",
        read_only=True,
        action="read",
        payload={"path": str(outside_file)},
    )
    assert outside.decision is PolicyDecision.DENY
    assert "allowlist" in outside.reason

    symlink_escape = guard.evaluate(
        "document_parse",
        read_only=True,
        action="read",
        payload={"path": str(escape_link)},
    )
    assert symlink_escape.decision is PolicyDecision.DENY

    write_outside_root = guard.evaluate(
        "memory_maintain",
        read_only=False,
        action="db_mutation",
        payload={"path": str(inside_file)},
        approval_granted=True,
    )
    assert write_outside_root.decision is PolicyDecision.DENY

    write_await = guard.evaluate(
        "memory_maintain",
        read_only=False,
        action="db_mutation",
        payload={"path": str(write_root / "out.json")},
    )
    assert write_await.decision is PolicyDecision.AWAIT_APPROVAL

    write_approved = guard.evaluate(
        "memory_maintain",
        read_only=False,
        action="db_mutation",
        payload={"path": str(write_root / "out.json")},
        approval_granted=True,
    )
    assert write_approved.decision is PolicyDecision.ALLOW

    allowed_net = guard.evaluate(
        "web_read",
        read_only=True,
        action="read",
        payload={"url": "https://api.example.com/v1/items"},
    )
    assert allowed_net.decision is PolicyDecision.ALLOW

    blocked_net = guard.evaluate(
        "web_read",
        read_only=True,
        action="read",
        payload={"url": "https://evil.example.net/exfil"},
    )
    assert blocked_net.decision is PolicyDecision.DENY

    shell_await = guard.evaluate(
        "shell",
        read_only=True,
        action="shell_exec",
        payload={"command": "rm -rf /tmp/x"},
    )
    assert shell_await.decision is PolicyDecision.AWAIT_APPROVAL

    restricted_shell = PolicyGuard(
        SandboxConfig(
            allowed_shell_commands={"python"},
            allowed_egress_hosts=["api.example.com"],
        )
    )
    shell_denied = restricted_shell.evaluate(
        "shell",
        read_only=False,
        action="shell_exec",
        payload={"command": "rm -rf /"},
        approval_granted=True,
    )
    assert shell_denied.decision is PolicyDecision.DENY

    form_await = guard.evaluate(
        "browser_automation",
        read_only=True,
        action="form_submit",
        payload={"url": "https://api.example.com/form"},
    )
    assert form_await.decision is PolicyDecision.AWAIT_APPROVAL

    # Empty allowlists fail closed.
    locked_guard = PolicyGuard(SandboxConfig())
    locked_read = locked_guard.evaluate(
        "document_parse", read_only=True, action="read", payload={"path": str(inside_file)}
    )
    assert locked_read.decision is PolicyDecision.DENY
    locked_net = locked_guard.evaluate(
        "web_read", read_only=True, action="read", payload={"url": "https://api.example.com"}
    )
    assert locked_net.decision is PolicyDecision.DENY


def test_policy_guard_tool_override_and_verification_hook(tmp_path: Path) -> None:
    guard = PolicyGuard(
        SandboxConfig(tool_read_only_overrides={"memory_act": False}),
        hooks=[_DenyHook()],
    )
    overridden = guard.evaluate(
        "memory_act", read_only=True, action="act", payload={"query": "x"}
    )
    assert overridden.decision is PolicyDecision.AWAIT_APPROVAL
    assert overridden.read_only is False

    hook_denied = guard.evaluate(
        "memory_act",
        read_only=True,
        action="act",
        payload={"query": "x", "blocked": True},
        approval_granted=True,
    )
    assert hook_denied.decision is PolicyDecision.DENY
    assert "aegis-trust" in hook_denied.reason


# ---------------------------------------------------------------------------
# 2. UnifiedModelRouter tests (real local HTTP servers, no core-logic mocks)
# ---------------------------------------------------------------------------


class _OpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") or "{}"
        body = json.loads(raw)
        server: Any = self.server
        server.requests.append(
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "body": body,
            }
        )
        if server.status != 200:
            self.send_response(server.status)
            self.end_headers()
            return
        payload = {
            "id": "chatcmpl-test",
            "model": server.model_id,
            "choices": [{"message": {"role": "assistant", "content": server.content}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _FakeOpenAIServer(ThreadingHTTPServer):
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
def _running_server(
    *, content: str = "local answer", model_id: str = "local-model", status: int = 200
) -> Iterator[_FakeOpenAIServer]:
    server = _FakeOpenAIServer(content=content, model_id=model_id, status=status)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _closed_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _request(local_only: bool) -> CompletionRequest:
    return CompletionRequest(
        messages=[ChatMessage(role="user", content="hello")], local_only=local_only
    )


def test_model_router_prefers_local_and_fails_closed_for_local_only() -> None:
    with _running_server(content="cloud answer", model_id="cloud-model") as cloud:
        cloud_fallback = ProviderConfig(
            name="openrouter",
            base_url=cloud.base_url,
            model="cloud/model",
            api_key="sk-or-v1-cloudsecret123456",
            is_local=False,
        )

        # Local provider is down: local_only must fail closed and never touch cloud.
        closed_port = _closed_local_port()
        router_down = UnifiedModelRouter(
            local_providers=[
                ProviderConfig(
                    name="ollama",
                    base_url=f"http://127.0.0.1:{closed_port}/v1",
                    model="deepseek-r1:7b",
                    api_key="local-token",
                    is_local=True,
                    timeout_seconds=0.5,
                )
            ],
            cloud_fallback=cloud_fallback,
        )
        with pytest.raises(ModelUnavailableError) as exc_info:
            router_down.complete(_request(local_only=True))
        assert exc_info.value.local_only is True
        assert "fail" not in str(exc_info.value).lower() or "failed closed" in str(exc_info.value)
        assert cloud.requests == []

        # Without local_only, the configured cloud fallback serves the request.
        fallback_resp = router_down.complete(_request(local_only=False))
        assert fallback_resp.fallback_used is True
        assert fallback_resp.is_local is False
        assert fallback_resp.provider == "openrouter"
        assert fallback_resp.content == "cloud answer"
        assert len(cloud.requests) == 1
        assert cloud.requests[0]["auth"] == "Bearer sk-or-v1-cloudsecret123456"
        assert cloud.requests[0]["body"]["model"] == "cloud/model"

    # Local provider is up: local_only is served locally and cloud is never called.
    with (
        _running_server(content="local answer", model_id="deepseek-r1:7b") as local,
        _running_server(content="cloud answer", model_id="cloud-model") as cloud,
    ):
        router = UnifiedModelRouter(
            local_providers=[
                ProviderConfig(
                    name="ollama",
                    base_url=local.base_url,
                    model="deepseek-r1:7b",
                    api_key="local-shared-secret",
                    is_local=True,
                )
            ],
            cloud_fallback=ProviderConfig(
                name="openrouter",
                base_url=cloud.base_url,
                model="cloud/model",
                api_key="sk-or-v1-cloudsecret123456",
                is_local=False,
            ),
        )
        local_resp = router.complete(_request(local_only=True))
        assert local_resp.is_local is True
        assert local_resp.fallback_used is False
        assert local_resp.provider == "ollama"
        assert local_resp.model_id == "deepseek-r1:7b"
        assert local_resp.content == "local answer"
        assert local_resp.request_local_only is True
        assert local_resp.token_usage.total_tokens == 18
        assert len(local.requests) == 1
        assert local.requests[0]["auth"] == "Bearer local-shared-secret"
        assert cloud.requests == []


def test_model_router_local_http_error_fails_closed_and_config_hardening() -> None:
    with (
        _running_server(status=500) as broken_local,
        _running_server(content="cloud answer", model_id="cloud-model") as cloud,
    ):
        router = UnifiedModelRouter(
            local_providers=[
                ProviderConfig(
                    name="ollama",
                    base_url=broken_local.base_url,
                    model="deepseek-r1:7b",
                    is_local=True,
                )
            ],
            cloud_fallback=ProviderConfig(
                name="openrouter",
                base_url=cloud.base_url,
                model="cloud/model",
                api_key="sk-or-v1-cloudsecret123456",
                is_local=False,
            ),
        )
        with pytest.raises(ModelUnavailableError):
            router.complete(_request(local_only=True))
        assert cloud.requests == []

    with pytest.raises(ValidationError):
        ProviderConfig(
            name="ollama",
            base_url="http://192.168.1.50:11434/v1",
            model="deepseek-r1:7b",
            is_local=True,
        )

    env_router = UnifiedModelRouter.from_env({})
    assert env_router.candidates(local_only=True)[0].base_url == "http://127.0.0.1:11434/v1"
    assert env_router.candidates(local_only=False)[0].name == "ollama"
    env_with_cloud = UnifiedModelRouter.from_env(
        {
            "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
            "OPENROUTER_API_KEY": "sk-or-v1-testkey123456",
            "OPENROUTER_MODEL": "qwen/qwen3-coder:free",
        }
    )
    assert len(env_with_cloud.candidates(local_only=True)) == 1
    assert len(env_with_cloud.candidates(local_only=False)) == 2


# ---------------------------------------------------------------------------
# 3. Host-header / bearer-token check for local inference servers
# ---------------------------------------------------------------------------


def test_local_server_guard_rejects_bad_host_and_auth() -> None:
    token = "vayu-local-shared-token-0123456789"
    guard = LocalServerGuard(bearer_token=token)

    async def inner(scope: Any, receive: Any, send: Any) -> None:
        body = b'{"ok":true}'
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    client = TestClient(LocalGuardMiddleware(inner, guard=guard), base_url="http://127.0.0.1:11434")

    good = client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})
    assert good.status_code == 200
    assert good.json() == {"ok": True}

    localhost = TestClient(
        LocalGuardMiddleware(inner, guard=guard), base_url="http://localhost:11434"
    )
    assert localhost.get("/v1/models", headers={"Authorization": f"Bearer {token}"}).status_code == 200

    missing_auth = client.get("/v1/models")
    assert missing_auth.status_code == 401

    wrong_auth = client.get("/v1/models", headers={"Authorization": "Bearer wrong-token-value"})
    assert wrong_auth.status_code == 401

    rebinding = client.get(
        "/v1/models",
        headers={
            "Authorization": f"Bearer {token}",
            "Host": "attacker.example.com",
        },
    )
    assert rebinding.status_code == 403

    spoofed = client.get(
        "/v1/models",
        headers={
            "Authorization": f"Bearer {token}",
            "Host": "127.0.0.1.attacker.example.com",
        },
    )
    assert spoofed.status_code == 403

    assert assert_loopback_bind("127.0.0.1") == "127.0.0.1"
    with pytest.raises(ValueError):
        assert_loopback_bind("0.0.0.0")
    with pytest.raises(ValidationError):
        LocalServerGuard(bearer_token=token, bind_host="0.0.0.0")
    with pytest.raises(ValidationError):
        LocalServerGuard(bearer_token="short")


# ---------------------------------------------------------------------------
# 4. Plugin registry, redaction, and four-stage MemoryLoop E2E
# ---------------------------------------------------------------------------


def test_trace_redaction_scrubs_keys_and_provider_tokens() -> None:
    payload = {
        "api_key": "plain-secret-value",
        "Authorization": "Bearer abcdefgh12345678",
        "note": "leaked sk-or-v1-abcdefghijklmnop and gsk_abcdefghijklmnop",
        "nested": [{"password": "hunter2", "value": "ok"}],
    }
    redacted = redact_dict(payload)
    dumped = json.dumps(redact_payload(payload))
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["Authorization"] == "[REDACTED]"
    assert redacted["nested"][0]["password"] == "[REDACTED]"
    assert redacted["nested"][0]["value"] == "ok"
    assert "sk-or-v1-abcdefghijklmnop" not in dumped
    assert "gsk_abcdefghijklmnop" not in dumped
    assert "abcdefgh12345678" not in dumped


def test_plugin_registry_contract_schema_and_policy_wrapped_trace(tmp_path: Path) -> None:
    supermemory = SupermemoryStore()
    supermemory.add_memory("acme", "BM25 RRF hybrid retrieval note", kind="note")
    registry = build_default_registry(supermemory=supermemory)
    descriptors = {d.name: d for d in registry.describe()}
    assert set(descriptors) == {
        "as_of_retrieval",
        "document_parse",
        "browser_automation",
        "memory_act",
        "memory_reflect",
        "memory_maintain",
    }
    assert descriptors["as_of_retrieval"].read_only is True
    assert descriptors["memory_maintain"].read_only is False
    assert "properties" in descriptors["as_of_retrieval"].input_schema
    assert "properties" in descriptors["as_of_retrieval"].output_schema

    with pytest.raises(PluginNotFoundError):
        registry.get("missing_plugin")

    class _DuplicateInput(BaseModel):
        query: str

    class _DuplicateOutput(BaseModel):
        ok: bool

    class _DuplicatePlugin(VayuPlugin):
        name = "as_of_retrieval"
        version = "0.0.1"
        capabilities = ("retrieval",)
        input_schema = _DuplicateInput
        output_schema = _DuplicateOutput

        def execute(self, ctx: Any, payload: Any) -> Any:
            raise NotImplementedError

    with pytest.raises(ValueError, match="already registered"):
        registry.register(_DuplicatePlugin())

    trace_path = tmp_path / "traces.jsonl"
    store = TraceStore(trace_path)
    guard = PolicyGuard(
        SandboxConfig(
            allowed_read_paths=[tmp_path],
            allowed_write_paths=[tmp_path],
            allowed_egress_hosts=["api.example.com"],
        )
    )

    # Invalid input is rejected with an error trace step and no plugin execution.
    invalid = registry.execute(
        "as_of_retrieval",
        {"query": ""},
        trace_store=store,
        policy_guard=guard,
        trace_id="trace-validate",
    )
    assert invalid.status == "error"
    assert "Input schema validation failed" in (invalid.error or "")

    # Secrets inside payloads are redacted in the emitted trace input.
    secret_exec = registry.execute(
        "as_of_retrieval",
        {
            "query": "BM25 sk-or-v1-abcdefghijklmnop",
            "tenant_id": "acme",
            "api_key": "raw-secret-key",
        },
        trace_store=store,
        policy_guard=guard,
        trace_id="trace-secret",
    )
    assert secret_exec.status == "ok"
    secret_input = json.dumps(secret_exec.step.input)
    assert "raw-secret-key" not in secret_input
    assert "sk-or-v1-abcdefghijklmnop" not in secret_input
    assert secret_exec.step.input["api_key"] == "[REDACTED]"

    # Disallowed network egress is denied before execution and traced as DENY.
    browser = registry.execute(
        "browser_automation",
        {"url": "https://evil.example.net/form", "action": "form_submit"},
        trace_store=store,
        policy_guard=guard,
        trace_id="trace-denied",
    )
    assert browser.status == "denied"
    assert browser.policy_decision == "DENY"
    assert browser.step.policy_decision == "DENY"

    # Allowed URL but write-capable browser plugin pauses for human approval.
    browser_wait = registry.execute(
        "browser_automation",
        {"url": "https://api.example.com/form", "action": "form_submit"},
        trace_store=store,
        policy_guard=guard,
        trace_id="trace-approval",
    )
    assert browser_wait.status == "awaiting_approval"
    assert browser_wait.policy_decision == "AWAIT_APPROVAL"
    assert browser_wait.step.policy_decision == "AWAIT_APPROVAL"


def test_document_parse_preserves_page_and_bbox_provenance(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    doc = docs / "policy.md"
    doc.write_text("# Policy\nFirst line\nSecond line\fPage two text\n", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("secret", encoding="utf-8")

    supermemory = SupermemoryStore()
    registry = build_default_registry(supermemory=supermemory)
    store = TraceStore(tmp_path / "doc-trace.jsonl")
    guard = PolicyGuard(SandboxConfig(allowed_read_paths=[docs]))

    parsed = registry.execute(
        "document_parse",
        {"path": str(doc)},
        trace_store=store,
        policy_guard=guard,
        trace_id="trace-doc",
    )
    assert parsed.status == "ok"
    assert parsed.output is not None
    blocks = parsed.output["blocks"]
    assert [block["page"] for block in blocks] == [1, 1, 1, 2]
    assert len(parsed.citation_refs) == 4
    for block, citation in zip(blocks, parsed.citation_refs, strict=True):
        assert citation.source_type == "docling_block"
        assert citation.page == block["page"]
        assert citation.bbox == block["bbox"]
        assert len(citation.bbox) == 4
        assert citation.source_id.startswith(f"{parsed.output['doc_id']}:p")

    blocked = registry.execute(
        "document_parse",
        {"path": str(outside)},
        trace_store=store,
        policy_guard=guard,
        trace_id="trace-doc-denied",
    )
    assert blocked.status == "denied"
    assert blocked.policy_decision == "DENY"


def _loop_fixture(
    tmp_path: Path,
) -> tuple[MemoryLoop, SupermemoryStore, GraphitiTemporalStore, QuarantineManager, TraceStore]:
    supermemory = SupermemoryStore()
    graphiti = GraphitiTemporalStore()
    quarantine = QuarantineManager()
    supermemory.add_memory(
        "acme",
        "Hybrid RAG uses BM25 with reciprocal rank fusion for retrieval.",
        kind="note",
    )
    supermemory.add_memory("other", "Other tenant keeps BM25 RRF Graphiti notes.", kind="note")
    graphiti.add_edge(
        "VayuOS",
        "uses",
        "Graphiti temporal bridge for as_of queries",
        valid_at=datetime(2026, 1, 1, tzinfo=UTC),
        tenant_id="acme",
    )
    registry = build_default_registry(
        supermemory=supermemory, graphiti=graphiti, quarantine_manager=quarantine
    )
    trace_store = TraceStore(tmp_path / "traces" / "memory-loop.jsonl")
    guard = PolicyGuard(
        SandboxConfig(
            allowed_read_paths=[tmp_path],
            allowed_write_paths=[tmp_path],
        )
    )
    loop = MemoryLoop(registry=registry, trace_store=trace_store, policy_guard=guard)
    return loop, supermemory, graphiti, quarantine, trace_store


def test_e2e_memory_loop_emits_complete_schema_valid_trace(tmp_path: Path) -> None:
    loop, supermemory, _graphiti, quarantine, trace_store = _loop_fixture(tmp_path)
    result = loop.run(
        query="BM25 RRF Graphiti",
        tenant_id="acme",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="trace-e2e-1234",
        approval_granted=True,
    )

    assert [step.plugin_name for step in result.steps] == [
        "as_of_retrieval",
        "memory_act",
        "memory_reflect",
        "memory_maintain",
    ]
    assert [step.step for step in result.steps] == [1, 2, 3, 4]
    assert [step.turn for step in result.steps] == [1, 1, 1, 1]
    assert all(step.policy_decision == "ALLOW" for step in result.steps)
    assert [step.status for step in result.steps] == ["ok", "ok", "ok", "ok"]
    assert [step.read_only for step in result.steps] == [True, True, True, False]

    assert result.abstained is False
    assert result.grounded is True
    assert result.persisted is True
    assert result.answer.startswith("Grounded answer from 2 source(s)")

    # Citation provenance is intact across every stage, and tenant isolation holds.
    retrieve_citations = result.steps[0].citation_refs
    source_types = {citation.source_type for citation in retrieve_citations}
    assert source_types == {"supermemory_entry", "graphiti_edge"}
    assert all(
        citation.metadata.get("container_tag") != "other" for citation in retrieve_citations
    )
    expected_ids = {citation.source_id for citation in retrieve_citations}
    for step in result.steps[1:]:
        assert {citation.source_id for citation in step.citation_refs} == expected_ids
    assert result.steps[1].output is not None
    assert result.steps[1].output["used_citation_ids"] == [
        citation.source_id for citation in retrieve_citations
    ][:3]

    # Persisted through quarantine promotion into canonical memory.
    maintained = supermemory.search("rrf retrieval", container_tags="acme", kind="maintained")
    assert len(maintained) == 1
    assert maintained[0].metadata["trace_id"] == "trace-e2e-1234"
    assert len(quarantine.get_canonical("acme")) == 1
    assert len(quarantine.get_staging("acme")) == 0

    # The JSONL file round-trips through the trace schema with every required key.
    loaded = TraceStore.load_jsonl(trace_store.path or tmp_path / "missing.jsonl")
    assert len(loaded) == 4
    required_keys = {
        "trace_id",
        "turn",
        "step",
        "plugin_name",
        "started_at",
        "duration_ms",
        "read_only",
        "policy_decision",
        "model_id",
        "token_usage",
        "input",
        "output",
        "citation_refs",
    }
    for loaded_step in loaded:
        dumped = loaded_step.model_dump(mode="json")
        assert required_keys <= set(dumped)
        assert dumped["trace_id"] == "trace-e2e-1234"
        assert loaded_step.started_at.tzinfo is not None

    trace = result.trace
    assert trace.trace_id == "trace-e2e-1234"
    assert len(trace.steps) == 4
    assert trace_store.get_trace("trace-e2e-1234").model_dump(mode="json") == trace.model_dump(
        mode="json"
    )


def test_memory_loop_abstains_without_evidence_and_gates_maintain_write(tmp_path: Path) -> None:
    loop, supermemory, _graphiti, quarantine, _store = _loop_fixture(tmp_path)

    absten_result = loop.run(
        query="zebra unicorn quantum",
        tenant_id="acme",
        trace_id="trace-abstain",
        approval_granted=True,
    )
    assert absten_result.abstained is True
    assert absten_result.grounded is False
    assert absten_result.persisted is False
    assert absten_result.answer == ""
    assert [step.status for step in absten_result.steps] == [
        "ok",
        "abstained",
        "abstained",
        "abstained",
    ]
    assert quarantine.get_canonical("acme") == []
    assert supermemory.list_entries("acme", kind="maintained") == []

    unapproved = loop.run(
        query="BM25 RRF Graphiti",
        tenant_id="acme",
        as_of=datetime(2026, 6, 1, tzinfo=UTC),
        trace_id="trace-await",
        approval_granted=False,
    )
    assert unapproved.persisted is False
    maintain_step = unapproved.steps[-1]
    assert maintain_step.plugin_name == "memory_maintain"
    assert maintain_step.policy_decision == "AWAIT_APPROVAL"
    assert maintain_step.status == "awaiting_approval"
    assert quarantine.get_canonical("acme") == []
    assert supermemory.list_entries("acme", kind="maintained") == []

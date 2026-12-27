"""Phase 3 tests: local-first OpenAI serving, privacy contract, guard, release artifacts."""

from __future__ import annotations

import json
import re
import socket
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gateway.main import create_os_app
from runtime.identity import AgentIdentity
from runtime.model_router import (
    ChatMessage,
    CompletionRequest,
    ModelUnavailableError,
    ProviderConfig,
    UnifiedModelRouter,
)
from runtime.otel_exporter import OtelExporter, reset_otel_sdk_state
from runtime.trace_store import (
    McpSpanContext,
    TokenUsage,
    TraceStep,
    TraceStore,
)
from serving.local_openai import create_local_serving_router
from ui.agent_console import AgentConsoleState
from ui.ui_server import create_ui_app

REPO_ROOT = Path(__file__).resolve().parents[2]


class _OpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        server: Any = self.server
        server.requests.append(
            {
                "path": self.path,
                "body": body,
                "authorization": self.headers.get("Authorization"),
            }
        )
        payload = {
            "id": f"chatcmpl-{server.name}-{len(server.requests)}",
            "object": "chat.completion",
            "model": body.get("model") or server.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": server.content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12},
        }
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _OpenAIServer(ThreadingHTTPServer):
    def __init__(self, *, name: str, content: str, model: str) -> None:
        super().__init__(("127.0.0.1", 0), _OpenAIHandler)
        self.name = name
        self.content = content
        self.model = model
        self.requests: list[dict[str, Any]] = []

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"

    @property
    def hits(self) -> int:
        return len(self.requests)


@contextmanager
def _openai_server(*, name: str, content: str, model: str) -> Iterator[_OpenAIServer]:
    server = _OpenAIServer(name=name, content=content, model=model)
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
        port = int(sock.getsockname()[1])
    return port


def _chat(content: str = "hello", *, local_only: bool | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 32,
    }
    if local_only is not None:
        body["local_only"] = local_only
    return body


# ---------------------------------------------------------------------------
# Router privacy contract: local_first and local_only fail-closed
# ---------------------------------------------------------------------------


def test_local_only_fails_closed_and_never_calls_cloud() -> None:
    with _openai_server(name="cloud", content="cloud reply", model="cloud-model") as cloud:
        cloud_key = "sk-or-v1-testkeyvalue123456"
        closed_port = _closed_port()
        router = UnifiedModelRouter(
            local_providers=[
                ProviderConfig(
                    name="ollama",
                    base_url=f"http://127.0.0.1:{closed_port}/v1",
                    model="deepseek-r1:7b",
                    is_local=True,
                )
            ],
            cloud_fallback=ProviderConfig(
                name="openrouter",
                base_url=cloud.base_url,
                model="cloud-model",
                api_key=cloud_key,
                is_local=False,
            ),
        )
        messages = [ChatMessage(role="user", content="summarize the invoice")]

        with pytest.raises(ModelUnavailableError) as excinfo:
            router.complete(
                CompletionRequest(messages=messages, local_only=True),
                identity=AgentIdentity(agent_id="a", tenant_id="t", scopes=["*"]),
            )
        assert excinfo.value.local_only is True
        assert "local_only" in str(excinfo.value)
        assert cloud.hits == 0
        assert cloud_key not in str(excinfo.value)

        # Without local_only, the configured cloud fallback is allowed and governed.
        fallback = router.complete(CompletionRequest(messages=messages, local_only=False))
        assert fallback.provider == "openrouter"
        assert fallback.is_local is False
        assert fallback.fallback_used is True
        assert fallback.request_local_only is False
        assert cloud.hits == 1


def test_local_provider_is_preferred_even_when_cloud_is_configured() -> None:
    with (
        _openai_server(name="local", content="local reply", model="deepseek-r1:7b") as local,
        _openai_server(name="cloud", content="cloud reply", model="cloud-model") as cloud,
    ):
        router = UnifiedModelRouter(
            local_providers=[
                ProviderConfig(
                    name="ollama",
                    base_url=local.base_url,
                    model="deepseek-r1:7b",
                    is_local=True,
                )
            ],
            cloud_fallback=ProviderConfig(
                name="openrouter",
                base_url=cloud.base_url,
                model="cloud-model",
                api_key="sk-or-v1-cloudkey1234567890",
                is_local=False,
            ),
        )
        for local_only in (True, False):
            response = router.complete(
                CompletionRequest(
                    messages=[ChatMessage(role="user", content="hi")], local_only=local_only
                )
            )
            assert response.provider == "ollama"
            assert response.is_local is True
            assert response.fallback_used is False
            assert response.content == "local reply"
        assert local.hits == 2
        assert cloud.hits == 0


# ---------------------------------------------------------------------------
# OpenAI-compatible serving route: schema, local_only, budgets, redaction
# ---------------------------------------------------------------------------


def test_serving_endpoint_local_first_schema_trace_redaction_and_otel(
    tmp_path: Path,
) -> None:
    trace_path = tmp_path / "traces.jsonl"
    with (
        _openai_server(name="local", content="local answer", model="deepseek-r1:7b") as local,
        _openai_server(name="cloud", content="cloud answer", model="cloud-model") as cloud,
    ):
        router = UnifiedModelRouter(
            local_providers=[
                ProviderConfig(
                    name="ollama", base_url=local.base_url, model="deepseek-r1:7b", is_local=True
                )
            ],
            cloud_fallback=ProviderConfig(
                name="openrouter",
                base_url=cloud.base_url,
                model="cloud-model",
                api_key="sk-or-v1-cloudsecret123456",
                is_local=False,
            ),
        )
        store = TraceStore(trace_path)
        identity = AgentIdentity(
            agent_id="serving-agent",
            tenant_id="local",
            scopes=["model:invoke"],
            max_tokens_per_trace=1000,
            max_cost_usd_per_trace=1.0,
        )
        app = FastAPI()
        app.include_router(
            create_local_serving_router(
                router=router,
                trace_store=store,
                identity=identity,
                local_only_default=lambda: True,
            )
        )
        client = TestClient(app)

        models = client.get("/v1/models")
        assert models.status_code == 200
        models_body = models.json()
        assert models_body["object"] == "list"
        assert models_body["local_only"] is True
        assert [card["id"] for card in models_body["data"]] == ["deepseek-r1:7b"]
        assert models_body["data"][0]["is_local"] is True

        secret_message = (
            "Please summarize this: Authorization: Bearer sk-or-v1-abcdefghijklmnop "
            "and api_key=sk-or-v1-zzzzzzzzzzzzzzzz"
        )
        response = client.post("/v1/chat/completions", json=_chat(secret_message))
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "chat.completion"
        assert body["id"].startswith("chatcmpl-")
        assert body["model"] == "deepseek-r1:7b"
        assert body["choices"][0]["message"] == {"role": "assistant", "content": "local answer"}
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["usage"] == {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12}
        meta = body["vayu"]
        assert meta["provider"] == "ollama"
        assert meta["is_local"] is True
        assert meta["fallback_used"] is False
        assert meta["request_local_only"] is True
        assert meta["cost_usd"] == 0.0
        assert meta["trace_id"].startswith("serve-")
        assert cloud.hits == 0
        assert local.requests[0]["path"] == "/v1/chat/completions"
        assert "request_local_only" in body["vayu"]

        # Streaming is rejected explicitly instead of silently ignored.
        stream_response = client.post(
            "/v1/chat/completions",
            json={**_chat("hi"), "stream": True},
        )
        assert stream_response.status_code == 400

        # JSONL trace is written, valid, and contains zero raw secrets.
        jsonl_text = trace_path.read_text(encoding="utf-8")
        assert "sk-or-v1-abcdefghijklmnop" not in jsonl_text
        assert "sk-or-v1-zzzzzzzzzzzzzzzz" not in jsonl_text
        assert "[REDACTED]" in jsonl_text
        steps = TraceStore.load_jsonl(trace_path)
        assert len(steps) == 1
        step = steps[0]
        assert step.plugin_name == "model_router.complete"
        assert step.policy_decision == "ALLOW"
        assert step.status == "ok"
        assert step.agent == identity
        assert step.model_id == "deepseek-r1:7b"
        assert step.token_usage.total_tokens == 12
        assert "[REDACTED]" in json.dumps(step.input)

        # OTel export of the same step also contains zero raw secrets.
        exporter = OtelExporter(service_name="vayuos-test")
        exporter.export_steps(steps)
        otlp_text = json.dumps(exporter.to_otlp_dict())
        assert "sk-or-v1-abcdefghijklmnop" not in otlp_text
        assert "sk-or-v1-zzzzzzzzzzzzzzzz" not in otlp_text
        span = exporter.spans[0]
        assert span.attributes["gen_ai.request.model"] == "deepseek-r1:7b"
        assert span.attributes["gen_ai.usage.input_tokens"] == 7
        assert span.attributes["gen_ai.usage.output_tokens"] == 5
        assert span.attributes["vayu.agent_id"] == "serving-agent"
        assert span.attributes["vayu.tenant_id"] == "local"
        assert span.attributes["vayu.policy.decision"] == "ALLOW"


def test_serving_endpoint_local_only_fail_closed_and_budget_exceeded(
    tmp_path: Path,
) -> None:
    with _openai_server(name="cloud", content="cloud answer", model="cloud-model") as cloud:
        closed_port = _closed_port()
        router = UnifiedModelRouter(
            local_providers=[
                ProviderConfig(
                    name="ollama",
                    base_url=f"http://127.0.0.1:{closed_port}/v1",
                    model="deepseek-r1:7b",
                    is_local=True,
                )
            ],
            cloud_fallback=ProviderConfig(
                name="openrouter",
                base_url=cloud.base_url,
                model="cloud-model",
                api_key="sk-or-v1-cloudsecret123456",
                is_local=False,
            ),
        )
        store = TraceStore(tmp_path / "failclosed.jsonl")
        app = FastAPI()
        app.include_router(
            create_local_serving_router(
                router=router,
                trace_store=store,
                local_only_default=lambda: True,
            )
        )
        client = TestClient(app)

        fail_closed = client.post("/v1/chat/completions", json=_chat("private data"))
        assert fail_closed.status_code == 503
        detail = fail_closed.json()["detail"]
        assert detail["status"] == "local_only_unavailable"
        assert detail["local_only"] is True
        assert cloud.hits == 0
        assert "sk-or-v1-cloudsecret123456" not in fail_closed.text
        failed_step = TraceStore.load_jsonl(tmp_path / "failclosed.jsonl")[-1]
        assert failed_step.policy_decision == "DENY"
        assert failed_step.status == "error"
        assert failed_step.model_id is None

        # Client can opt out of local_only for this request only.
        allowed = client.post("/v1/chat/completions", json=_chat("public data", local_only=False))
        assert allowed.status_code == 200
        assert allowed.json()["vayu"]["fallback_used"] is True
        assert allowed.json()["vayu"]["request_local_only"] is False
        assert cloud.hits == 1

    # Budget stop happens before and after the model call.
    with _openai_server(name="local", content="answer", model="deepseek-r1:7b") as local:
        budget_router = UnifiedModelRouter(
            local_providers=[
                ProviderConfig(
                    name="ollama", base_url=local.base_url, model="deepseek-r1:7b", is_local=True
                )
            ]
        )
        tight_identity = AgentIdentity(
            agent_id="tight-agent",
            tenant_id="local",
            scopes=["model:invoke"],
            max_tokens_per_trace=5,
            max_cost_usd_per_trace=1.0,
        )
        budget_store = TraceStore(tmp_path / "budget.jsonl")
        budget_app = FastAPI()
        budget_app.include_router(
            create_local_serving_router(
                router=budget_router,
                trace_store=budget_store,
                identity=tight_identity,
                local_only_default=lambda: True,
            )
        )
        budget_client = TestClient(budget_app)
        over_budget = budget_client.post("/v1/chat/completions", json=_chat("hi"))
        assert over_budget.status_code == 402
        assert over_budget.json()["detail"]["status"] == "budget_exceeded"
        assert local.hits == 1
        budget_step = TraceStore.load_jsonl(tmp_path / "budget.jsonl")[-1]
        assert budget_step.status == "budget_exceeded"
        assert budget_step.policy_decision == "DENY"
        assert budget_step.agent == tight_identity


# ---------------------------------------------------------------------------
# Loopback + bearer token + Host header enforcement
# ---------------------------------------------------------------------------


def test_local_server_guard_protects_ui_and_os_apps(monkeypatch: pytest.MonkeyPatch) -> None:
    token = "smoke-test-token-0123456789"
    monkeypatch.setenv("VAYUOS_LOCAL_SERVER_TOKEN", token)
    auth = {"Authorization": f"Bearer {token}"}

    ui_client = TestClient(create_ui_app(), base_url="http://127.0.0.1:8080")
    assert ui_client.get("/admin").status_code == 401
    assert ui_client.get("/admin", headers={"Authorization": "Bearer wrong-token"}).status_code == 401
    assert ui_client.get("/agent-console/state").status_code == 401
    assert ui_client.get("/v1/models").status_code == 401

    admin = ui_client.get("/admin", headers=auth)
    assert admin.status_code == 200
    admin_html = admin.text
    assets = sorted(set(re.findall(r'(?:src|href)="(/ui/[^"]+)"', admin_html)))
    assert "/ui/operator_console/console.css" in assets
    assert "/ui/operator_console/console.js" in assets
    assert "/ui/operator_console/agent_console.js" in assets
    for asset in assets:
        asset_resp = ui_client.get(asset, headers=auth)
        assert asset_resp.status_code == 200, asset
        assert len(asset_resp.content) > 100, asset

    state = ui_client.get("/agent-console/state", headers=auth)
    assert state.status_code == 200
    state_body = state.json()
    assert {"identity", "traces", "plugins", "approvals", "router", "otel"} <= set(state_body)
    assert state_body["router"]["local_only"] is True

    models = ui_client.get("/v1/models", headers=auth)
    assert models.status_code == 200
    assert models.json()["object"] == "list"

    # Foreign Host header is rejected even with a valid bearer token.
    foreign_host = ui_client.get("/admin", headers={**auth, "Host": "evil.example.com"})
    assert foreign_host.status_code == 403
    assert ui_client.get("/admin", headers={"Host": "evil.example.com"}).status_code == 403

    os_client = TestClient(
        create_os_app(signing_secret="phase3-unified-secret-key-32bytes"),
        base_url="http://127.0.0.1:8080",
    )
    health = os_client.get("/healthz")
    assert health.status_code == 200
    health_body = health.json()
    assert health_body["status"] == "ok"
    assert health_body["release"] == "v1.0-rc1"
    assert health_body["local_server_token_required"] is True
    assert os_client.get("/healthz", headers={"Host": "evil.example.com"}).status_code == 403
    assert os_client.get("/agent-console/state").status_code == 401
    assert os_client.get("/v1/models").status_code == 401
    assert os_client.get("/agent-console/state", headers=auth).status_code == 200
    assert os_client.get("/v1/models", headers=auth).status_code == 200


# ---------------------------------------------------------------------------
# Release artifacts: Dockerfile, compose profiles, CI gates, README, program.md
# ---------------------------------------------------------------------------


def test_production_artifacts_and_release_docs_are_consistent() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    vayuos = services["vayuos"]
    assert "profiles" not in vayuos
    assert vayuos["network_mode"] == "host"
    assert "healthcheck" in vayuos
    assert any("vayuos_data" in volume for volume in vayuos["volumes"])
    env = vayuos["environment"]
    assert env["VAYUOS_BIND_HOST"] == "127.0.0.1"
    assert env["VAYUOS_LOCAL_ONLY"]
    # Secrets are injected from .env, never baked in as literals.
    assert env["VAYUOS_LOCAL_SERVER_TOKEN"] == "${VAYUOS_LOCAL_SERVER_TOKEN:-}"
    assert env["VAYUOS_CLOUD_API_KEY"] == "${VAYUOS_CLOUD_API_KEY:-}"
    assert services["ollama"]["profiles"] == ["local-llm"]
    assert services["ollama"]["network_mode"] == "host"
    assert services["ollama"]["environment"]["OLLAMA_HOST"] == "127.0.0.1:11434"
    assert services["phoenix"]["profiles"] == ["observability"]
    assert services["phoenix"]["network_mode"] == "host"
    assert services["phoenix"]["environment"]["PHOENIX_HOST"] == "127.0.0.1"
    assert {"vayuos_data", "ollama_models", "phoenix_data"} <= set(compose["volumes"])

    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER vayuos" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "--host\", \"127.0.0.1\"" in dockerfile
    assert "0.0.0.0" not in dockerfile
    assert "API_KEY=" not in dockerfile
    assert "VOLUME [\"/data\"]" in dockerfile
    # pip install . needs license metadata files inside the image context.
    assert "COPY --chown=vayuos:vayuos LICENSE THIRD_PARTY_NOTICES.md ./" in dockerfile
    assert "INSTALL_OTEL" in dockerfile
    assert "vayuos:vayuos/vendor" in dockerfile or "COPY --chown=vayuos:vayuos vendor ./vendor" in dockerfile
    assert vayuos["build"]["args"]["INSTALL_OTEL"] == "${VAYUOS_INSTALL_OTEL:-0}"
    assert env["OTEL_SERVICE_NAME"] == "${OTEL_SERVICE_NAME:-vayuos}"
    for required in ("LICENSE", "THIRD_PARTY_NOTICES.md", "vendor/ecc/NOTICE.md"):
        assert (REPO_ROOT / required).is_file()

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for gate in (
        'PATH="$PWD/.venv/bin:$PATH" pytest -q',
        'PATH="$PWD/.venv/bin:$PATH" ruff check .',
        "mypy domain_pack compliance billing ontology ingest gateway ui bridge runtime memory serving eval",
        "npx tsc --noEmit",
        "node --test tests/ts/swarm_runner.test.mjs",
        'PATH="$PWD/.venv/bin:$PATH" python eval/agent_golden_eval.py',
        "docker compose -f docker-compose.yml config --quiet",
        "docker compose -f infra/docker-compose.yml config --quiet",
    ):
        assert gate in ci_text, gate

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for marker in (
        "v1.0-rc1",
        "Verified vs. Optional",
        "Standards & Ecosystem Comparison",
        "OpenAI Agents SDK",
        "Google ADK",
        "NVIDIA NemoClaw",
        "DeepSeek Harness",
        "karpathy/autoresearch",
        "Mem0",
        "Zep/Graphiti",
        "AgentIdentity",
        "CircuitBreaker",
        "UnifiedModelRouter",
        "docker compose --profile local-llm up -d",
        "docker compose --profile observability up -d",
        "eval/agent_golden_eval.py",
        "/v1/chat/completions",
        "/admin?token=",
        "VAYUOS_OTEL_SDK_EXPORT=1",
        "VAYUOS_INSTALL_OTEL=1",
    ):
        assert marker in readme, marker
    assert "```mermaid" in readme

    program = (REPO_ROOT / "program.md").read_text(encoding="utf-8")
    assert "results.tsv" in program
    assert "karpathy/autoresearch" in program
    ledger = (REPO_ROOT / "results.tsv").read_text(encoding="utf-8").splitlines()
    assert ledger[0].split("\t")[:3] == ["cycle", "commit", "decision"]
    assert len(ledger) >= 2


# ---------------------------------------------------------------------------
# Browser sign-in with VAYUOS_LOCAL_SERVER_TOKEN set
# ---------------------------------------------------------------------------


def test_browser_signin_cookie_unlocks_admin_and_agent_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = "browser-signin-token-0123456789"
    monkeypatch.setenv("VAYUOS_LOCAL_SERVER_TOKEN", token)
    app = create_ui_app()
    client = TestClient(app, base_url="http://127.0.0.1:8080")

    assert client.get("/admin").status_code == 401
    bad = client.get("/admin?token=wrong-token-0123456789", follow_redirects=False)
    assert bad.status_code == 401
    # Host check runs before the token exchange (DNS rebinding protection).
    foreign = client.get(
        f"/admin?token={token}",
        headers={"Host": "evil.example.com"},
        follow_redirects=False,
    )
    assert foreign.status_code == 403

    signin = client.get(f"/admin?token={token}", follow_redirects=False)
    assert signin.status_code == 303
    assert signin.headers["location"] == "/admin"
    set_cookie = signin.headers["set-cookie"]
    assert "vayuos_local_session=" in set_cookie
    lower_cookie = set_cookie.lower()
    assert "httponly" in lower_cookie
    assert "samesite=strict" in lower_cookie
    assert token not in set_cookie

    # The browser now works with the HttpOnly cookie and no Authorization header.
    admin = client.get("/admin")
    assert admin.status_code == 200
    assert "Agent Console" in admin.text
    state = client.get("/agent-console/state")
    assert state.status_code == 200
    run = client.post("/agent-console/demo/run")
    assert run.status_code == 200
    assert len(run.json()["traces"]) >= 1
    pause = client.post("/agent-console/demo/approval")
    assert pause.status_code == 200
    pending = [entry for entry in pause.json()["approvals"] if entry["status"] == "PENDING"]
    assert len(pending) == 1

    # Other query parameters survive the redirect, and the token is removed.
    kept = client.get(f"/admin?token={token}&view=traces", follow_redirects=False)
    assert kept.status_code == 303
    assert kept.headers["location"] == "/admin?view=traces"

    # Forged cookies are rejected.
    other = TestClient(app, base_url="http://127.0.0.1:8080")
    other.cookies.set("vayuos_local_session", "forged-session-value")
    assert other.get("/admin").status_code == 401

    # Bearer token still works for API clients without any cookie.
    api = TestClient(app, base_url="http://127.0.0.1:8080")
    assert api.get("/admin", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert api.get("/agent-console/state").status_code == 401


# ---------------------------------------------------------------------------
# OpenTelemetry env wiring: real OTLP/HTTP export + zero crash without SDK
# ---------------------------------------------------------------------------


class _OtlpCollectorHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        server: Any = self.server
        server.requests.append(
            {
                "path": self.path,
                "content_type": self.headers.get("Content-Type"),
                "body": self.rfile.read(length),
            }
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _OtlpCollector(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _OtlpCollectorHandler)
        self.requests: list[dict[str, Any]] = []

    @property
    def endpoint_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1/traces"


@contextmanager
def _otlp_collector() -> Iterator[_OtlpCollector]:
    server = _OtlpCollector()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _wire_step(secret: str = "sk-or-v1-supersecret1234567890") -> TraceStep:
    return TraceStep(
        trace_id="otel-wire-1",
        turn=1,
        step=1,
        plugin_name="mcp.demo.search",
        started_at=datetime(2026, 5, 1, tzinfo=UTC),
        duration_ms=5.0,
        read_only=True,
        policy_decision="ALLOW",
        model_id="deepseek-r1:7b",
        token_usage=TokenUsage(prompt_tokens=11, completion_tokens=7, total_tokens=18),
        agent=AgentIdentity(agent_id="otel-agent", tenant_id="acme", scopes=["mcp:read"]),
        mcp=McpSpanContext(
            method_name="tools/call",
            session_id="sess-otel-1",
            protocol_version="2025-06-18",
            server_name="demo",
        ),
        error=f"provider echoed {secret}",
    )


def test_otel_env_wiring_without_sdk_never_crashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VAYUOS_OTEL_SDK_EXPORT", "1")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:6006/v1/traces")
    for module in (
        "opentelemetry.sdk.trace",
        "opentelemetry.sdk.resources",
        "opentelemetry.sdk.trace.export",
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
    ):
        monkeypatch.setitem(sys.modules, module, None)
    reset_otel_sdk_state()
    try:
        exporter = OtelExporter()
        assert exporter.emit_via_sdk is True
        assert exporter.otlp_endpoint == "http://127.0.0.1:6006/v1/traces"
        span = exporter.export_step(_wire_step())
        assert span.name == "execute_tool"
        assert span.attributes["gen_ai.request.model"] == "deepseek-r1:7b"
        assert "sk-or-v1-supersecret1234567890" not in json.dumps(span.model_dump(mode="json"))
        status = exporter.sdk_status()
        assert status["enabled"] is True
        assert status["sdk_installed"] is False
        assert status["initialized"] is False
        assert status["exported_spans"] == 0
        assert "not installed" in str(status["error"])

        # Standard OTEL_SDK_DISABLED turns export off even when the VayuOS flag is set.
        monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
        assert OtelExporter().emit_via_sdk is False
    finally:
        reset_otel_sdk_state()


def test_otel_spans_export_to_http_collector_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("opentelemetry.sdk.trace")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (  # type: ignore[import-untyped]
        ExportTraceServiceRequest,
    )

    with (
        _otlp_collector() as collector,
        _openai_server(name="local", content="ok", model="deepseek-r1:7b") as local,
    ):
        monkeypatch.setenv("VAYUOS_OTEL_SDK_EXPORT", "1")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", collector.endpoint_url)
        monkeypatch.setenv("OTEL_SERVICE_NAME", "vayuos-smoke")
        reset_otel_sdk_state()
        try:
            exporter = OtelExporter()
            assert exporter.service_name == "vayuos-smoke"
            exporter.export_step(_wire_step())
            status = exporter.sdk_status()
            assert status["enabled"] is True
            assert status["sdk_installed"] is True
            assert status["initialized"] is True
            assert status["exported_spans"] == 1
            assert exporter.last_export_error is None
            assert collector.requests[0]["path"] == "/v1/traces"

            # Agent Console demo traces export automatically through the same env wiring.
            console = AgentConsoleState()
            console.record_demo_results()
            console_otel = console.snapshot()["otel"]
            assert console_otel["service_name"] == "vayuos-smoke"
            assert console_otel["enabled"] is True
            assert console_otel["sdk_installed"] is True
            assert console_otel["exported_spans"] >= 1
            assert console_otel["endpoint"] == collector.endpoint_url

            # The OpenAI-compatible serving route exports through the shared exporter too.
            serving_router = UnifiedModelRouter(
                local_providers=[
                    ProviderConfig(
                        name="ollama",
                        base_url=local.base_url,
                        model="deepseek-r1:7b",
                        is_local=True,
                    )
                ]
            )
            serving_app = FastAPI()
            serving_app.include_router(
                create_local_serving_router(
                    router=serving_router,
                    trace_store=TraceStore(),
                    identity=AgentIdentity(agent_id="a", tenant_id="t", scopes=["*"]),
                    local_only_default=lambda: True,
                    otel_exporter=console.otel_exporter,
                )
            )
            served = TestClient(serving_app).post(
                "/v1/chat/completions", json=_chat("hi", local_only=True)
            )
            assert served.status_code == 200
            assert console.otel_exporter.sdk_exported >= console_otel["exported_spans"] + 1

            bodies = [request["body"] for request in collector.requests]
            assert len(bodies) >= 2
            joined = b"".join(bodies)
            assert b"sk-or-v1-supersecret1234567890" not in joined

            decoded = ExportTraceServiceRequest()
            decoded.ParseFromString(bodies[0])
            resource_attrs = {
                attr.key: attr.value.string_value
                for resource_span in decoded.resource_spans
                for attr in resource_span.resource.attributes
            }
            assert resource_attrs.get("service.name") == "vayuos-smoke"
            attrs = {
                attr.key: attr.value
                for resource_span in decoded.resource_spans
                for scope_span in resource_span.scope_spans
                for span in scope_span.spans
                for attr in span.attributes
            }
            for key in (
                "gen_ai.request.model",
                "gen_ai.usage.input_tokens",
                "gen_ai.usage.output_tokens",
                "mcp.method.name",
                "mcp.session.id",
                "mcp.protocol.version",
                "vayu.policy.decision",
                "vayu.tenant_id",
                "vayu.agent_id",
            ):
                assert key in attrs, key
            error_value = attrs["vayu.error"]
            assert "sk-or-v1-supersecret1234567890" not in error_value.string_value
            assert "[REDACTED]" in error_value.string_value
        finally:
            reset_otel_sdk_state()

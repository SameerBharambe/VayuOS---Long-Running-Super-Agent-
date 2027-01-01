"""Phase 8: multi-provider router, data-tier guardrails, and RTK-style token saver."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from runtime.model_router import (
    ChatMessage,
    CompletionRequest,
    ModelUnavailableError,
    ProviderSpec,
    UnifiedModelRouter,
)
from runtime.policy_guard import PolicyDecision, PolicyGuard, evaluate_data_tier_egress
from runtime.token_saver import compress_tool_output
from runtime.trace_store import TraceStore
from serving.local_openai import create_local_serving_router


class _OpenAIMockHandler(BaseHTTPRequestHandler):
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
        model = body.get("model") or server.model_id
        payload = {
            "id": "chatcmpl-mock",
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": server.content}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14},
        }
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _MockOpenAIServer(ThreadingHTTPServer):
    def __init__(self, *, content: str = "mock answer", model_id: str = "mock-model", status: int = 200) -> None:
        super().__init__(("127.0.0.1", 0), _OpenAIMockHandler)
        self.requests: list[dict[str, Any]] = []
        self.content = content
        self.model_id = model_id
        self.status = status

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"

    @property
    def hits(self) -> int:
        return len(self.requests)


@contextmanager
def _running_server(
    *, content: str = "mock answer", model_id: str = "mock-model", status: int = 200
) -> Iterator[_MockOpenAIServer]:
    server = _MockOpenAIServer(content=content, model_id=model_id, status=status)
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


def _msgs(content: str = "hello") -> list[dict[str, str]]:
    return [{"role": "user", "content": content}]


def test_429_failover_trips_primary_breaker_and_counts_rate_limit() -> None:
    now = [100.0]

    def clock() -> float:
        return now[0]

    with (
        _running_server(status=429, model_id="primary-model") as primary,
        _running_server(content="backup answer", model_id="backup-model") as secondary,
    ):
        router = UnifiedModelRouter(
            providers=[
                ProviderSpec(
                    provider_id="ollama",
                    base_url=primary.base_url,
                    data_tier="local",
                    priority=0,
                    models={"heavy": "primary-model", "balanced": "primary-model", "fast": "primary-model"},
                ),
                ProviderSpec(
                    provider_id="lmstudio",
                    base_url=secondary.base_url,
                    data_tier="local",
                    priority=5,
                    models={"heavy": "backup-model", "balanced": "backup-model", "fast": "backup-model"},
                ),
            ],
            clock=clock,
            breaker_cooldown_seconds=30.0,
        )

        first = router.route(_msgs(), local_only=True)
        assert first.provider_id == "lmstudio"
        assert first.model_id == "backup-model"
        assert first.content == "backup answer"
        assert first.fallback_used is True
        assert first.data_tier == "local"
        assert first.tier == "balanced"
        assert primary.hits == 1
        assert secondary.hits == 1

        pool = {entry["provider_id"]: entry for entry in router.provider_pool()}
        assert pool["ollama"]["breaker_state"] == "OPEN"
        assert pool["ollama"]["rate_limit_429_count"] == 1
        assert pool["lmstudio"]["breaker_state"] == "CLOSED"

        # While the breaker is OPEN, the primary provider is skipped entirely.
        second = router.route(_msgs(), local_only=True)
        assert second.provider_id == "lmstudio"
        assert primary.hits == 1
        assert secondary.hits == 2
        assert router.token_saver_summary()["requests"] == 2

        # After the cooldown, the breaker moves to HALF_OPEN for a probe request.
        now[0] += 31.0
        pool_after = {entry["provider_id"]: entry for entry in router.provider_pool()}
        assert pool_after["ollama"]["breaker_state"] == "HALF_OPEN"


def test_local_only_refuses_local_proxy_and_cloud_when_ollama_fails() -> None:
    with (
        _running_server(status=503) as ollama,
        _running_server(content="proxy answer", model_id="proxy-model") as proxy,
        _running_server(content="cloud answer", model_id="cloud-model") as cloud,
    ):
        router = UnifiedModelRouter(
            providers=[
                ProviderSpec(
                    provider_id="ollama",
                    base_url=ollama.base_url,
                    data_tier="local",
                    priority=0,
                    models={"balanced": "deepseek-r1:7b"},
                ),
                ProviderSpec(
                    provider_id="local_proxy",
                    base_url=proxy.base_url,
                    data_tier="local_proxy",
                    priority=10,
                    models={"balanced": "proxy-model"},
                ),
                ProviderSpec(
                    provider_id="cloud_free",
                    base_url=cloud.base_url,
                    api_key="sk-or-v1-cloudkey1234567890",
                    data_tier="free_cloud_no_train",
                    priority=20,
                    models={"balanced": "cloud-model"},
                ),
            ]
        )
        assert [p.provider_id for p in router.candidates(local_only=True)] == ["ollama"]

        with pytest.raises(ModelUnavailableError) as exc_info:
            router.route(_msgs(), local_only=True)
        assert exc_info.value.local_only is True
        assert ollama.hits == 1
        assert proxy.hits == 0
        assert cloud.hits == 0
        denied_tiers = {
            verdict.risk_id for verdict in router.last_egress_denials
        }
        assert denied_tiers == {"DATA_TIER"}

        # Without local_only, the local proxy bridge can serve; cloud stays untouched.
        fallback = router.route(_msgs(), local_only=False)
        assert fallback.provider_id == "local_proxy"
        assert fallback.data_tier == "local_proxy"
        assert fallback.fallback_used is True
        assert proxy.hits == 1
        assert cloud.hits == 0


def test_confidential_or_sensitive_session_denies_free_cloud_logged_provider() -> None:
    with (
        _running_server(status=503) as ollama,
        _running_server(content="logged answer", model_id="logged-model") as logged,
    ):
        router = UnifiedModelRouter(
            providers=[
                ProviderSpec(
                    provider_id="ollama",
                    base_url=ollama.base_url,
                    data_tier="local",
                    priority=0,
                    models={"balanced": "deepseek-r1:7b"},
                ),
                ProviderSpec(
                    provider_id="gemini_logged",
                    base_url=logged.base_url,
                    api_key="sk-or-v1-loggedkey1234567890",
                    data_tier="free_cloud_logged",
                    priority=20,
                    models={"balanced": "logged-model"},
                ),
            ]
        )

        with pytest.raises(ModelUnavailableError) as confidential_error:
            router.route(
                _msgs("quarterly payroll forecast"),
                local_only=False,
                allow_logged_free_tier=True,
                confidential=True,
            )
        assert logged.hits == 0
        assert confidential_error.value.risk_id == "DATA_TIER"
        assert len(confidential_error.value.denials) == 1
        assert len(router.last_egress_denials) == 1
        denial = router.last_egress_denials[0]
        assert denial.decision is PolicyDecision.DENY
        assert denial.risk_id == "DATA_TIER"
        assert "free_cloud_logged" in denial.reason

        guard_verdict = PolicyGuard().evaluate_model_egress(
            data_tier="free_cloud_logged",
            local_only=False,
            allow_logged_free_tier=True,
            confidential=True,
            is_loopback=True,
        )
        assert guard_verdict.decision is PolicyDecision.DENY
        assert guard_verdict.risk_id == "DATA_TIER"

        # A secret or private path in the prompt blocks logged free tiers even without the flag.
        sensitive_prompt = (
            "Deploy api_key=sk-or-v1-abcdefghijklmnopqrstuvwx and read /home/alice/.ssh/id_rsa"
        )
        with pytest.raises(ModelUnavailableError):
            router.route(
                _msgs(sensitive_prompt),
                local_only=False,
                allow_logged_free_tier=True,
                confidential=False,
            )
        assert logged.hits == 0
        assert router.last_egress_denials[0].risk_id == "DATA_TIER"

        # The allow flag is a hard gate: clean public prompt still needs the toggle.
        with pytest.raises(ModelUnavailableError):
            router.route(
                _msgs("public release notes"),
                local_only=False,
                allow_logged_free_tier=False,
                confidential=False,
            )
        assert logged.hits == 0
        assert router.last_egress_denials[0].risk_id == "DATA_TIER"

        allowed = router.route(
            _msgs("public release notes"),
            local_only=False,
            allow_logged_free_tier=True,
            confidential=False,
        )
        assert allowed.provider_id == "gemini_logged"
        assert allowed.data_tier == "free_cloud_logged"
        assert allowed.fallback_used is True
        assert allowed.content == "logged answer"
        assert logged.hits == 1

        egress = evaluate_data_tier_egress(
            data_tier="local_proxy", local_only=True, is_loopback=True
        )
        assert egress.decision is PolicyDecision.DENY
        assert egress.risk_id == "DATA_TIER"


def test_outbound_secrets_redacted_before_non_local_provider() -> None:
    with (
        _running_server(status=503) as ollama,
        _running_server(content="cloud answer", model_id="cloud-model") as cloud,
    ):
        router = UnifiedModelRouter(
            providers=[
                ProviderSpec(
                    provider_id="ollama",
                    base_url=ollama.base_url,
                    data_tier="local",
                    priority=0,
                    models={"balanced": "deepseek-r1:7b"},
                ),
                ProviderSpec(
                    provider_id="cloud_free",
                    base_url=cloud.base_url,
                    api_key="sk-or-v1-routerkey1234567890",
                    data_tier="free_cloud_no_train",
                    priority=20,
                    models={"balanced": "cloud-model"},
                ),
            ]
        )
        secret_prompt = (
            "Summarize this incident note. "
            "api_key=super_secret_value_12345 "
            "ghp_abcdefghijklmnopqrstuvwxyz0123456789 "
            "Authorization: Bearer sk-or-v1-abcdefghijklmnopqrstuvwx "
            "keep this public line"
        )
        response = router.complete(
            CompletionRequest(
                messages=[ChatMessage(role="user", content=secret_prompt)],
                local_only=False,
                token_saver=False,
            )
        )
        assert response.provider_id == "cloud_free"
        assert cloud.hits == 1
        sent = cloud.requests[0]["body"]["messages"][0]["content"]
        assert "super_secret_value_12345" not in sent
        assert "ghp_" not in sent
        assert "sk-or-v1-abcdefghijklmnopqrstuvwx" not in sent
        assert "secret-jwt" not in sent
        assert "keep this public line" in sent
        assert "[REDACTED]" in sent


def test_token_saver_compresses_verbose_tool_output_and_can_be_bypassed() -> None:
    verbose = (
        "HEAD-MARKER\n"
        + "\n".join(["\x1b[32mINFO\x1b[0m repeated log line"] * 400)
        + "\n"
        + "\n".join(f"unique line {i}" for i in range(300))
        + "\nTAIL-MARKER"
    )

    compressed, stats = compress_tool_output(verbose, max_chars=1200)
    assert stats.original_chars == len(verbose)
    assert stats.compressed_chars == len(compressed)
    assert stats.saved_pct > 50.0
    assert len(compressed) <= 1200
    assert "\x1b[" not in compressed
    assert "[x400]" in compressed
    assert "HEAD-MARKER" in compressed
    assert "TAIL-MARKER" in compressed
    assert "[truncated" in compressed
    assert "lines]" in compressed

    # A single oversized line keeps both head and tail inside max_chars.
    one_line = "HEAD" + ("A" * 4990) + "TAIL"
    trimmed_line, line_stats = compress_tool_output(one_line, max_chars=4000)
    assert len(trimmed_line) <= 4000
    assert trimmed_line.startswith("HEAD")
    assert trimmed_line.endswith("TAIL")
    assert "[truncated" in trimmed_line
    assert line_stats.saved_pct > 0.0
    tiny, _ = compress_tool_output("x" * 100, max_chars=10)
    assert len(tiny) <= 10

    tool_msg = {"role": "tool", "content": verbose, "tool_call_id": "call_1"}
    with _running_server(content="local answer", model_id="deepseek-r1:7b") as local:
        router = UnifiedModelRouter(
            providers=[
                ProviderSpec(
                    provider_id="ollama",
                    base_url=local.base_url,
                    data_tier="local",
                    models={"balanced": "deepseek-r1:7b"},
                )
            ]
        )
        # Normal user/system prompts are never compressed.
        long_prompt = "User prompt line. " * 300
        normal = router.route(_msgs(long_prompt), local_only=True, token_saver=True)
        assert normal.tokens_saved == 0
        assert normal.token_saver_stats is None
        assert local.requests[0]["body"]["messages"][0]["content"] == long_prompt

        saved = router.route([tool_msg], local_only=True, token_saver=True)
        assert saved.tokens_saved > 0
        assert saved.token_saver_stats is not None
        assert saved.token_saver_stats["saved_pct"] > 50.0
        sent_saved = local.requests[1]["body"]["messages"][0]["content"]
        assert len(sent_saved) < len(verbose)
        assert "HEAD-MARKER" in sent_saved
        assert "TAIL-MARKER" in sent_saved
        assert local.requests[1]["body"]["messages"][0]["tool_call_id"] == "call_1"
        summary = router.token_saver_summary()
        assert summary["requests"] == 2
        assert summary["saved_chars"] > 0
        assert summary["tokens_saved"] == saved.tokens_saved

        bypassed = router.route([tool_msg], local_only=True, token_saver=False)
        assert bypassed.tokens_saved == 0
        assert bypassed.token_saver_stats is None
        assert local.requests[2]["body"]["messages"][0]["content"] == verbose


def test_model_tier_routing_selects_configured_model_per_tier() -> None:
    with _running_server(content="tier answer") as local:
        router = UnifiedModelRouter(
            providers=[
                ProviderSpec(
                    provider_id="ollama",
                    base_url=local.base_url,
                    data_tier="local",
                    models={
                        "heavy": "heavy-model",
                        "balanced": "balanced-model",
                        "fast": "fast-model",
                    },
                )
            ]
        )
        for tier, expected_model in (
            ("heavy", "heavy-model"),
            ("balanced", "balanced-model"),
            ("fast", "fast-model"),
        ):
            response = router.route(_msgs("hello"), tier=tier, local_only=True)
            assert response.tier == tier
            assert response.model_id == expected_model
            assert local.requests[-1]["body"]["model"] == expected_model
            assert router.tier_map()[tier]["ollama"] == expected_model


def test_env_catalog_data_tiers_priority_and_loopback_guard() -> None:
    env = {
        "GROQ_API_KEY": "gsk_testkey1234567890",
        "GEMINI_API_KEY": "AIzaTestKey1234567890abcd",
        "OPENROUTER_API_KEY": "sk-or-v1-testkey123456",
        "VAYUOS_LOCAL_ROUTER_URL": "http://127.0.0.1:20128/v1",
        "VAYUOS_LOCAL_ROUTER_MODEL_HEAVY": "claude-opus",
        "VAYUOS_PAID_BASE_URL": "https://paid.example.com/v1",
        "VAYUOS_PAID_API_KEY": "sk-paidkey1234567890",
        "VAYUOS_PAID_PROVIDER": "paid_direct",
    }
    router = UnifiedModelRouter.from_env(env)
    pool = {entry["provider_id"]: entry for entry in router.describe()["providers"]}
    assert pool["ollama"]["data_tier"] == "local"
    assert pool["ollama"]["configured"] is True
    assert pool["lmstudio"]["configured"] is False
    assert pool["local_proxy"]["data_tier"] == "local_proxy"
    assert pool["local_proxy"]["configured"] is True
    assert pool["groq"]["data_tier"] == "free_cloud_no_train"
    assert pool["gemini"]["data_tier"] == "free_cloud_logged"
    assert pool["openrouter"]["data_tier"] == "free_cloud_no_train"
    assert pool["paid_direct"]["data_tier"] == "paid_zero_train"

    local_only_ids = [p.provider_id for p in router.candidates(local_only=True)]
    assert local_only_ids == ["ollama"]

    default_ids = [
        p.provider_id
        for p in router.candidates(local_only=False, allow_logged_free_tier=False)
    ]
    assert default_ids == ["ollama", "local_proxy", "groq", "openrouter", "paid_direct"]
    assert "gemini" not in default_ids

    logged_ids = [
        p.provider_id
        for p in router.candidates(local_only=False, allow_logged_free_tier=True)
    ]
    assert "gemini" in logged_ids
    confidential_ids = [
        p.provider_id
        for p in router.candidates(
            local_only=False, allow_logged_free_tier=True, confidential=True
        )
    ]
    assert "gemini" not in confidential_ids

    description = router.describe()
    assert description["tiers"]["heavy"]["local_proxy"] == "claude-opus"
    description_text = json.dumps(description)
    for secret in env.values():
        if secret.startswith(("gsk_", "AIza", "sk-")):
            assert secret not in description_text

    with pytest.raises(ValidationError):
        ProviderSpec(
            provider_id="bad_local",
            base_url=f"http://192.168.1.10:{_closed_port()}/v1",
            data_tier="local",
            models={"balanced": "x"},
        )
    with pytest.raises(ValidationError):
        ProviderSpec(
            provider_id="bad_proxy",
            base_url="http://10.0.0.5:20128/v1",
            data_tier="local_proxy",
            models={"balanced": "x"},
        )
    with pytest.raises(ValidationError):
        UnifiedModelRouter.from_env({"VAYUOS_LOCAL_ROUTER_URL": "http://10.0.0.5:20128/v1"})


def test_duplicate_provider_ids_are_rejected_and_catalog_deduplicates() -> None:
    env = {
        "VAYUOS_CLOUD_PROVIDER": "groq",
        "VAYUOS_CLOUD_BASE_URL": "https://api.groq.com/openai/v1",
        "VAYUOS_CLOUD_API_KEY": "gsk_testkey1234567890",
        "GROQ_API_KEY": "gsk_testkey1234567890",
    }
    router = UnifiedModelRouter.from_env(env)
    ids = [entry["provider_id"] for entry in router.provider_pool()]
    assert len(ids) == len(set(ids))
    assert ids.count("groq") == 1
    assert [p.provider_id for p in router.candidates(local_only=False)] == ["ollama", "groq"]

    duplicate = ProviderSpec(
        provider_id="same",
        base_url="http://127.0.0.1:9/v1",
        data_tier="local",
        models={"balanced": "x"},
    )
    with pytest.raises(ValueError, match="Duplicate provider_id"):
        UnifiedModelRouter(providers=[duplicate, duplicate.model_copy()])


def test_provider_api_key_env_resolution_and_disabled_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VAYUOS_TEST_PROVIDER_KEY", "sk-testkey1234567890")
    spec = ProviderSpec(
        provider_id="env_provider",
        base_url="http://127.0.0.1:9/v1",
        api_key_env="VAYUOS_TEST_PROVIDER_KEY",
        data_tier="paid_zero_train",
        models={"balanced": "pay-model"},
    )
    configured = UnifiedModelRouter(providers=[spec])
    entry = configured.provider_pool()[0]
    assert entry["configured"] is True
    assert configured.candidates(local_only=False)[0].api_key == "sk-testkey1234567890"
    assert "sk-testkey1234567890" not in json.dumps(configured.describe())

    monkeypatch.delenv("VAYUOS_TEST_PROVIDER_KEY")
    unconfigured = UnifiedModelRouter(providers=[spec])
    assert unconfigured.provider_pool()[0]["configured"] is False
    assert unconfigured.candidates(local_only=False) == []


def test_serving_defaults_follow_toggles_and_record_data_tier_risk() -> None:
    with (
        _running_server(status=503) as ollama,
        _running_server(content="logged answer", model_id="logged-model") as logged,
    ):
        router = UnifiedModelRouter(
            providers=[
                ProviderSpec(
                    provider_id="ollama",
                    base_url=ollama.base_url,
                    data_tier="local",
                    priority=0,
                    models={"balanced": "deepseek-r1:7b"},
                ),
                ProviderSpec(
                    provider_id="gemini_logged",
                    base_url=logged.base_url,
                    api_key="sk-or-v1-loggedkey1234567890",
                    data_tier="free_cloud_logged",
                    priority=20,
                    models={"balanced": "logged-model"},
                ),
            ]
        )
        toggles = {"allow_logged": True, "token_saver": True}
        store = TraceStore()
        app = FastAPI()
        app.include_router(
            create_local_serving_router(
                router=router,
                trace_store=store,
                local_only_default=lambda: False,
                allow_logged_free_tier_default=lambda: toggles["allow_logged"],
                token_saver_default=lambda: toggles["token_saver"],
            )
        )
        client = TestClient(app)

        denied = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "payroll"}], "confidential": True},
        )
        assert denied.status_code == 503
        denied_step = store.steps(store.trace_ids()[-1])[0]
        assert denied_step.policy_decision == "DENY"
        assert denied_step.risk_id == "DATA_TIER"
        assert logged.hits == 0

        toggles["allow_logged"] = False
        models = client.get("/v1/models").json()
        assert "gemini_logged" not in [card["owned_by"] for card in models["data"]]
        blocked = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "public notes"}]},
        )
        assert blocked.status_code == 503
        assert store.steps(store.trace_ids()[-1])[0].risk_id == "DATA_TIER"
        assert logged.hits == 0

        toggles["allow_logged"] = True
        models = client.get("/v1/models").json()
        assert "gemini_logged" in [card["owned_by"] for card in models["data"]]

        verbose = "HEAD-MARKER\n" + "\n".join(["repeated log line"] * 200) + "\nTAIL-MARKER"
        allowed = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "summarize the log"},
                    {"role": "tool", "content": verbose, "tool_call_id": "call_9"},
                ]
            },
        )
        assert allowed.status_code == 200
        allowed_body = allowed.json()
        assert allowed_body["vayu"]["provider_id"] == "gemini_logged"
        assert allowed_body["vayu"]["tokens_saved"] > 0
        sent_tool = logged.requests[0]["body"]["messages"][1]
        assert len(sent_tool["content"]) < len(verbose)
        assert sent_tool["tool_call_id"] == "call_9"
        allowed_step = store.steps(store.trace_ids()[-1])[0]
        assert allowed_step.risk_id is None
        assert allowed_step.provider_id == "gemini_logged"
        assert allowed_step.tokens_saved > 0

        toggles["token_saver"] = False
        bypass = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "summarize the log"},
                    {"role": "tool", "content": verbose, "tool_call_id": "call_9"},
                ]
            },
        )
        assert bypass.status_code == 200
        assert bypass.json()["vayu"]["tokens_saved"] == 0
        assert logged.requests[1]["body"]["messages"][1]["content"] == verbose


def test_router_respects_proactive_rate_headers_and_expanded_free_catalog() -> None:
    """Verify proactive header cooldowns prevent wasted 429s and new free providers wire cleanly."""
    now = [200.0]

    def handler(request: httpx.Request) -> httpx.Response:
        if "primary.local" in str(request.url):
            return httpx.Response(
                200,
                headers={
                    "x-ratelimit-remaining-requests": "0",
                    "x-ratelimit-reset-requests": "25s",
                },
                json={
                    "model": "primary-fast",
                    "choices": [{"message": {"content": "from primary"}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "backup-fast",
                "choices": [{"message": {"content": "from backup"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
            },
        )

    router = UnifiedModelRouter(
        providers=[
            ProviderSpec(
                provider_id="primary",
                base_url="https://primary.local/v1",
                api_key="sk-primary",
                data_tier="free_cloud_no_train",
                priority=10,
                models={"balanced": "primary-fast"},
            ),
            ProviderSpec(
                provider_id="backup",
                base_url="https://backup.local/v1",
                api_key="sk-backup",
                data_tier="free_cloud_no_train",
                priority=20,
                models={"balanced": "backup-fast"},
            ),
        ],
        transport=httpx.MockTransport(handler),
        clock=lambda: now[0],
        breaker_failure_threshold=2,
    )

    first = router.route(_msgs("first"), local_only=False)
    assert first.provider_id == "primary"

    second = router.route(_msgs("second"), local_only=False)
    assert second.provider_id == "backup"

    now[0] += 26.0
    third = router.route(_msgs("third"), local_only=False)
    assert third.provider_id == "primary"

    expanded = UnifiedModelRouter.from_env(
        {
            "SAMBANOVA_API_KEY": "snv_test_1234567890",
            "HF_TOKEN": "hf_test_1234567890",
            "GITHUB_MODELS_TOKEN": "ghp_test_1234567890",
            "CLOUDFLARE_API_TOKEN": "cf_test_1234567890",
            "CLOUDFLARE_ACCOUNT_ID": "cf_acc_987",
        }
    )
    active_ids = {p.provider_id for p in expanded.candidates(local_only=False, allow_logged_free_tier=True)}
    assert {"sambanova", "huggingface", "github_models", "cloudflare"}.issubset(active_ids)

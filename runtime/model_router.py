"""Unified local-first OpenAI-compatible model router with fail-closed local_only."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, field_validator

from gateway.free_llm_pool import redact_secrets
from runtime.identity import AgentIdentity
from runtime.local_server_guard import LOOPBACK_HOSTS
from runtime.trace_store import TokenUsage

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LOCAL_MODEL = "deepseek-r1:7b"


class ModelUnavailableError(RuntimeError):
    """Raised when no eligible model provider can serve a request."""

    def __init__(self, message: str, *, local_only: bool = False) -> None:
        super().__init__(message)
        self.local_only = local_only


class BudgetExceededError(RuntimeError):
    """Raised when a request reaches or exceeds the identity's per-trace budget."""

    def __init__(
        self,
        message: str,
        *,
        token_usage: TokenUsage | None = None,
        cost_usd: float = 0.0,
        local_only: bool = False,
    ) -> None:
        super().__init__(message)
        self.token_usage = token_usage if token_usage is not None else TokenUsage()
        self.cost_usd = cost_usd
        self.local_only = local_only


class ProviderConfig(BaseModel):
    """OpenAI-compatible provider endpoint configuration."""

    name: str
    base_url: str
    model: str
    api_key: str = ""
    is_local: bool = False
    timeout_seconds: float = Field(default=10.0, gt=0.0)
    input_cost_per_1k_usd: float = Field(default=0.0, ge=0.0)
    output_cost_per_1k_usd: float = Field(default=0.0, ge=0.0)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlsplit(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Invalid provider base_url: {value!r}")
        return cleaned

    @field_validator("name", "model")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Provider name and model must not be empty.")
        return cleaned

    def model_post_init(self, __context: Any) -> None:
        """Reject local providers that are not bound to a loopback host."""
        if self.is_local:
            host = urlsplit(self.base_url).hostname
            if host is None or host.lower() not in LOOPBACK_HOSTS:
                raise ValueError(
                    "Local model providers must use a loopback base_url "
                    f"(127.0.0.1, localhost, ::1), got {self.base_url!r}"
                )


class ChatMessage(BaseModel):
    """Single OpenAI-compatible chat message."""

    role: Literal["system", "user", "assistant"]
    content: str


class CompletionRequest(BaseModel):
    """Chat completion request with per-call privacy flag."""

    messages: list[ChatMessage]
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)
    local_only: bool = False


class CompletionResponse(BaseModel):
    """Sanitized chat completion response with provider, usage, and cost metadata."""

    content: str
    model_id: str
    provider: str
    is_local: bool
    fallback_used: bool
    request_local_only: bool
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0


class _ProviderCallError(RuntimeError):
    """Internal signal that one provider could not serve the request."""


def _normalize_openai_base(base_url: str) -> str:
    """Ensure an Ollama-style base URL ends with /v1."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def _env_get(source: Mapping[str, str], *names: str, default: str = "") -> str:
    for name in names:
        value = source.get(name, "").strip()
        if value:
            return value
    return default


def _env_float(source: Mapping[str, str], name: str, default: float = 0.0) -> float:
    raw = source.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


class UnifiedModelRouter:
    """Routes chat completions to local providers first, then optional cloud fallback."""

    def __init__(
        self,
        *,
        local_providers: Sequence[ProviderConfig],
        cloud_fallback: ProviderConfig | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        for provider in local_providers:
            if not provider.is_local:
                raise ValueError(
                    f"Provider {provider.name!r} in local_providers must set is_local=True."
                )
        if cloud_fallback is not None and cloud_fallback.is_local:
            raise ValueError("cloud_fallback must not be marked is_local=True.")
        self._local_providers: list[ProviderConfig] = list(local_providers)
        self._cloud_fallback: ProviderConfig | None = cloud_fallback
        self._transport = transport

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> UnifiedModelRouter:
        """Build a router from environment variables without exposing secret values."""
        source: Mapping[str, str] = os.environ if env is None else env
        local_base = _normalize_openai_base(
            _env_get(
                source,
                "VAYUOS_LOCAL_BASE_URL",
                "OLLAMA_API_BASE",
                default=DEFAULT_OLLAMA_BASE_URL,
            )
        )
        local_model = _env_get(
            source, "VAYUOS_LOCAL_MODEL", "OLLAMA_MODEL", default=DEFAULT_LOCAL_MODEL
        )
        local_key = _env_get(source, "VAYUOS_LOCAL_API_KEY", default="ollama-local")
        local_providers = [
            ProviderConfig(
                name="ollama",
                base_url=local_base,
                model=local_model,
                api_key=local_key,
                is_local=True,
            )
        ]

        lmstudio_base = _env_get(source, "VAYUOS_LMSTUDIO_BASE_URL", "LMSTUDIO_BASE_URL")
        if lmstudio_base:
            local_providers.append(
                ProviderConfig(
                    name="lmstudio",
                    base_url=_normalize_openai_base(lmstudio_base),
                    model=_env_get(source, "VAYUOS_LMSTUDIO_MODEL", default=local_model),
                    api_key=_env_get(
                        source, "VAYUOS_LMSTUDIO_API_KEY", default="lmstudio-local"
                    ),
                    is_local=True,
                )
            )

        cloud_base = _env_get(
            source, "VAYUOS_CLOUD_BASE_URL", "OPENROUTER_BASE_URL", "DEEPSEEK_BASE_URL"
        )
        cloud_key = _env_get(
            source, "VAYUOS_CLOUD_API_KEY", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY"
        )
        cloud_fallback: ProviderConfig | None = None
        if cloud_base and cloud_key:
            provider_name = _env_get(
                source,
                "VAYUOS_CLOUD_PROVIDER",
                default="openrouter" if "openrouter" in cloud_base.lower() else "cloud",
            )
            cloud_fallback = ProviderConfig(
                name=provider_name,
                base_url=cloud_base,
                model=_env_get(
                    source, "VAYUOS_CLOUD_MODEL", "OPENROUTER_MODEL", default="deepseek-chat"
                ),
                api_key=cloud_key,
                is_local=False,
                input_cost_per_1k_usd=_env_float(
                    source, "VAYUOS_CLOUD_INPUT_COST_PER_1K_USD"
                ),
                output_cost_per_1k_usd=_env_float(
                    source, "VAYUOS_CLOUD_OUTPUT_COST_PER_1K_USD"
                ),
            )

        return cls(local_providers=local_providers, cloud_fallback=cloud_fallback)

    def candidates(self, *, local_only: bool) -> list[ProviderConfig]:
        """Return ordered providers; local_only requests never include cloud fallback."""
        ordered = list(self._local_providers)
        if not local_only and self._cloud_fallback is not None:
            ordered.append(self._cloud_fallback)
        return ordered

    @property
    def local_provider_names(self) -> list[str]:
        return [provider.name for provider in self._local_providers]

    @property
    def cloud_fallback_provider(self) -> ProviderConfig | None:
        return self._cloud_fallback

    def describe(self) -> dict[str, Any]:
        """Return client-safe provider metadata with no keys or secret values."""
        return {
            "local_providers": [
                {"name": p.name, "model": p.model, "base_url": p.base_url, "is_local": True}
                for p in self._local_providers
            ],
            "cloud_fallback": (
                {
                    "name": self._cloud_fallback.name,
                    "model": self._cloud_fallback.model,
                    "base_url": self._cloud_fallback.base_url,
                    "is_local": False,
                }
                if self._cloud_fallback is not None
                else None
            ),
        }

    def _call_provider(
        self, provider: ProviderConfig, request: CompletionRequest
    ) -> CompletionResponse:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"
        payload: dict[str, Any] = {
            "model": provider.model,
            "messages": [message.model_dump() for message in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        try:
            with httpx.Client(
                timeout=provider.timeout_seconds,
                transport=self._transport,
                trust_env=False,
            ) as client:
                response = client.post(
                    f"{provider.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise _ProviderCallError(redact_secrets(str(exc), (provider.api_key,))) from exc

        if response.status_code >= 400:
            raise _ProviderCallError(f"HTTP {response.status_code} from provider")
        try:
            data: Any = response.json()
            content = str(
                data.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
            )
            raw_usage = data.get("usage", {}) or {}
            prompt_tokens = int(raw_usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(raw_usage.get("completion_tokens", 0) or 0)
            total_tokens = int(
                raw_usage.get("total_tokens", prompt_tokens + completion_tokens) or 0
            )
            usage = TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )
            model_id = str(data.get("model") or provider.model)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise _ProviderCallError("Malformed OpenAI-compatible response") from exc

        cost_usd = round(
            (prompt_tokens / 1000.0) * provider.input_cost_per_1k_usd
            + (completion_tokens / 1000.0) * provider.output_cost_per_1k_usd,
            8,
        )
        return CompletionResponse(
            content=content,
            model_id=model_id,
            provider=provider.name,
            is_local=provider.is_local,
            fallback_used=not provider.is_local,
            request_local_only=request.local_only,
            token_usage=usage,
            cost_usd=cost_usd,
        )

    def complete(
        self,
        request: CompletionRequest,
        *,
        identity: AgentIdentity | None = None,
        prior_tokens: int = 0,
        prior_cost_usd: float = 0.0,
    ) -> CompletionResponse:
        """Serve a completion locally first; fail closed for local_only without cloud calls."""
        if identity is not None and (
            prior_tokens > identity.max_tokens_per_trace
            or prior_cost_usd > identity.max_cost_usd_per_trace
        ):
            raise BudgetExceededError(
                "Trace budget already exceeded before model call: "
                f"tokens {prior_tokens}/{identity.max_tokens_per_trace}, "
                f"cost ${prior_cost_usd:.6f}/${identity.max_cost_usd_per_trace:.6f}.",
                cost_usd=prior_cost_usd,
                local_only=request.local_only,
            )

        errors: list[str] = []
        attempted: list[str] = []
        for provider in self.candidates(local_only=request.local_only):
            attempted.append(f"{provider.name}:{provider.model}")
            try:
                response = self._call_provider(provider, request)
            except _ProviderCallError as exc:
                errors.append(f"{provider.name}: {exc}")
                continue
            if identity is not None:
                total_tokens = prior_tokens + response.token_usage.total_tokens
                total_cost = round(prior_cost_usd + response.cost_usd, 8)
                if (
                    total_tokens > identity.max_tokens_per_trace
                    or total_cost > identity.max_cost_usd_per_trace
                ):
                    raise BudgetExceededError(
                        "Trace budget exceeded after model call: "
                        f"tokens {total_tokens}/{identity.max_tokens_per_trace}, "
                        f"cost ${total_cost:.6f}/${identity.max_cost_usd_per_trace:.6f}.",
                        token_usage=response.token_usage,
                        cost_usd=response.cost_usd,
                        local_only=request.local_only,
                    )
            return response

        detail = "; ".join(errors) if errors else "no eligible providers configured"
        if request.local_only:
            raise ModelUnavailableError(
                "local_only request failed closed; local inference unavailable "
                f"(attempted: {attempted}; errors: {detail})",
                local_only=True,
            )
        raise ModelUnavailableError(
            f"All model providers unavailable (attempted: {attempted}; errors: {detail})",
            local_only=False,
        )

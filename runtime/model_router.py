"""Unified local-first multi-provider OpenAI-compatible router with data-tier guardrails.

Supports an ordered provider pool (local runtimes, loopback router bridges, and
official OpenAI-compatible cloud keys), model tiers (`heavy` / `balanced` / `fast`),
per-provider circuit breakers with 429/5xx/timeout failover, `local_only=true`
fail-closed behavior, pre-egress secret redaction, and RTK-style token saving.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, field_validator

from gateway.free_llm_pool import redact_secrets
from runtime.identity import AgentIdentity
from runtime.local_server_guard import LOOPBACK_HOSTS
from runtime.policy_guard import (
    PolicyDecision,
    PolicyVerdict,
    contains_private_path,
    evaluate_data_tier_egress,
)
from runtime.resilience import CircuitBreaker
from runtime.token_saver import TokenSaverStats, compress_tool_output
from runtime.trace_store import TokenUsage

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LOCAL_MODEL = "deepseek-r1:7b"

DataTier = Literal[
    "local", "local_proxy", "free_cloud_logged", "free_cloud_no_train", "paid_zero_train"
]
ModelTier = Literal["heavy", "balanced", "fast"]
DATA_TIERS: tuple[DataTier, ...] = (
    "local",
    "local_proxy",
    "free_cloud_logged",
    "free_cloud_no_train",
    "paid_zero_train",
)
MODEL_TIERS: tuple[ModelTier, ...] = ("heavy", "balanced", "fast")
_CLOUD_DATA_TIERS: frozenset[str] = frozenset(
    {"free_cloud_logged", "free_cloud_no_train", "paid_zero_train"}
)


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


def _is_loopback_url(url: str) -> bool:
    host = urlsplit(url).hostname
    return host is not None and host.lower() in LOOPBACK_HOSTS


class ProviderSpec(BaseModel):
    """Typed provider endpoint with data-tier, model-tier, quota, and cost metadata."""

    provider_id: str = ""
    base_url: str
    api_key_env: str = ""
    models: dict[str, str] = Field(default_factory=dict)
    priority: int = 100
    rpm_limit: int = Field(default=0, ge=0)
    cost_per_1k_input: float = Field(default=0.0, ge=0.0)
    cost_per_1k_output: float = Field(default=0.0, ge=0.0)
    data_tier: DataTier | None = None
    timeout_seconds: float = Field(default=10.0, gt=0.0)
    api_key: str = Field(default="", repr=False)
    configured: bool = True

    # Backward-compatible aliases used by ProviderConfig callers and describe().
    name: str = ""
    model: str = ""
    is_local: bool = False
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

    def model_post_init(self, __context: Any) -> None:
        """Derive legacy aliases, validate tiers, and enforce loopback for local tiers."""
        legacy_name = self.name.strip()
        provider_id = self.provider_id.strip() or legacy_name
        if not provider_id:
            raise ValueError("Provider provider_id and name must not be empty.")
        self.provider_id = provider_id
        self.name = legacy_name or provider_id

        legacy_model = self.model.strip()
        cleaned_models = {
            str(key).strip(): str(value).strip()
            for key, value in self.models.items()
            if str(value).strip()
        }
        unknown_tiers = set(cleaned_models) - set(MODEL_TIERS)
        if unknown_tiers:
            raise ValueError(
                f"Unknown model tier keys {sorted(unknown_tiers)}; expected {MODEL_TIERS}"
            )
        if not cleaned_models and legacy_model:
            cleaned_models = {tier: legacy_model for tier in MODEL_TIERS}
        if not cleaned_models:
            raise ValueError("Provider must define `model` or `models` for a model tier.")
        self.models = cleaned_models
        self.model = legacy_model or cleaned_models.get("balanced") or next(
            iter(cleaned_models.values())
        )

        if (
            self.cost_per_1k_input == 0.0
            and self.input_cost_per_1k_usd > 0.0
        ):
            self.cost_per_1k_input = self.input_cost_per_1k_usd
        else:
            self.input_cost_per_1k_usd = self.cost_per_1k_input
        if (
            self.cost_per_1k_output == 0.0
            and self.output_cost_per_1k_usd > 0.0
        ):
            self.cost_per_1k_output = self.output_cost_per_1k_usd
        else:
            self.output_cost_per_1k_usd = self.cost_per_1k_output

        if self.data_tier is not None and self.data_tier not in DATA_TIERS:
            raise ValueError(f"Unknown data tier: {self.data_tier!r}")
        if self.is_local:
            if self.data_tier is None:
                self.data_tier = "local"
            elif self.data_tier not in {"local", "local_proxy"}:
                raise ValueError(
                    "Providers marked is_local=True must use data_tier 'local' or 'local_proxy'."
                )
        elif self.data_tier is None:
            self.data_tier = "paid_zero_train"
        if self.data_tier == "local":
            self.is_local = True
        if self.data_tier in {"local", "local_proxy"} and not _is_loopback_url(self.base_url):
            raise ValueError(
                "Local data tier providers must use a loopback base_url "
                f"(127.0.0.1, localhost, ::1), got {self.base_url!r}"
            )

    def model_for_tier(self, tier: ModelTier) -> str:
        """Return the configured model for a tier, falling back to balanced."""
        return self.models.get(tier) or self.models.get("balanced") or self.model

    def is_loopback(self) -> bool:
        """Return True when the provider endpoint is bound to a loopback host."""
        return _is_loopback_url(self.base_url)


class ProviderConfig(ProviderSpec):
    """Backward-compatible provider config; the unified contract is `ProviderSpec`."""


class ChatMessage(BaseModel):
    """Single OpenAI-compatible chat message."""

    role: Literal["system", "user", "assistant"]
    content: str


class CompletionRequest(BaseModel):
    """Chat completion request with privacy, tier, token-saver, and data-tier flags."""

    messages: list[ChatMessage]
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)
    local_only: bool = False
    tier: ModelTier = "balanced"
    allow_logged_free_tier: bool = False
    token_saver: bool = True
    confidential: bool = False


class CompletionResponse(BaseModel):
    """Sanitized chat completion response with provider, tier, usage, and saver metadata."""

    content: str
    model_id: str
    provider: str
    is_local: bool
    fallback_used: bool
    request_local_only: bool
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    provider_id: str = ""
    tier: ModelTier = "balanced"
    data_tier: DataTier = "local"
    tokens_saved: int = Field(default=0, ge=0)
    token_saver_stats: dict[str, Any] | None = None


class _ProviderCallError(RuntimeError):
    """Internal signal that one provider could not serve the request."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        rate_limited: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.rate_limited = rate_limited


def _normalize_openai_base(base_url: str) -> str:
    """Ensure an Ollama/LM Studio/proxy base URL ends with /v1."""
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


def _tier_models(
    source: Mapping[str, str],
    prefix: str,
    defaults: Mapping[str, str],
) -> dict[str, str]:
    """Resolve `<prefix>_HEAVY|BALANCED|FAST` overrides with sane defaults per tier."""
    models: dict[str, str] = {}
    for tier in MODEL_TIERS:
        override = source.get(f"{prefix}_{tier.upper()}", "").strip()
        models[tier] = override or defaults.get(tier, defaults.get("balanced", ""))
    return models


def _catalog_specs(source: Mapping[str, str]) -> tuple[list[ProviderSpec], ProviderSpec | None]:
    """Build the built-in configurable provider catalog from env without secrets."""
    specs: list[ProviderSpec] = []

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
    specs.append(
        ProviderSpec(
            provider_id="ollama",
            name="ollama",
            base_url=local_base,
            api_key=_env_get(source, "VAYUOS_LOCAL_API_KEY", default="ollama-local"),
            data_tier="local",
            priority=0,
            models=_tier_models(
                source,
                "VAYUOS_OLLAMA_MODEL",
                {tier: local_model for tier in MODEL_TIERS},
            ),
        )
    )

    lmstudio_base = _env_get(source, "VAYUOS_LMSTUDIO_BASE_URL", "LMSTUDIO_BASE_URL")
    lmstudio_model = _env_get(source, "VAYUOS_LMSTUDIO_MODEL", default=local_model)
    specs.append(
        ProviderSpec(
            provider_id="lmstudio",
            name="lmstudio",
            base_url=_normalize_openai_base(lmstudio_base or "http://127.0.0.1:1234/v1"),
            api_key=_env_get(source, "VAYUOS_LMSTUDIO_API_KEY", default="lmstudio-local"),
            data_tier="local",
            priority=5,
            configured=bool(lmstudio_base),
            models=_tier_models(
                source,
                "VAYUOS_LMSTUDIO_MODEL",
                {tier: lmstudio_model for tier in MODEL_TIERS},
            ),
        )
    )

    router_url = _env_get(source, "VAYUOS_LOCAL_ROUTER_URL")
    specs.append(
        ProviderSpec(
            provider_id="local_proxy",
            name="local_proxy",
            base_url=_normalize_openai_base(router_url or "http://127.0.0.1:20128/v1"),
            api_key=_env_get(source, "VAYUOS_LOCAL_ROUTER_API_KEY"),
            api_key_env="VAYUOS_LOCAL_ROUTER_API_KEY",
            data_tier="local_proxy",
            priority=10,
            configured=bool(router_url),
            rpm_limit=60,
            models=_tier_models(
                source,
                "VAYUOS_LOCAL_ROUTER_MODEL",
                {tier: "local-proxy" for tier in MODEL_TIERS},
            ),
        )
    )

    # Legacy generic cloud fallback env remains supported and suppresses duplicates.
    cloud_base = _env_get(
        source, "VAYUOS_CLOUD_BASE_URL", "OPENROUTER_BASE_URL", "DEEPSEEK_BASE_URL"
    )
    cloud_key = _env_get(
        source, "VAYUOS_CLOUD_API_KEY", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY"
    )
    legacy_cloud: ProviderSpec | None = None
    if cloud_base and cloud_key:
        provider_name = _env_get(
            source,
            "VAYUOS_CLOUD_PROVIDER",
            default="openrouter" if "openrouter" in cloud_base.lower() else "cloud",
        )
        cloud_model = _env_get(
            source, "VAYUOS_CLOUD_MODEL", "OPENROUTER_MODEL", default="deepseek-chat"
        )
        cloud_tier: DataTier = (
            "free_cloud_no_train"
            if provider_name == "openrouter" and ":free" in cloud_model
            else "paid_zero_train"
        )
        legacy_cloud = ProviderSpec(
            provider_id=provider_name,
            name=provider_name,
            base_url=cloud_base,
            api_key=cloud_key,
            api_key_env="OPENROUTER_API_KEY" if provider_name == "openrouter" else "",
            data_tier=cloud_tier,
            priority=50,
            models={tier: cloud_model for tier in MODEL_TIERS},
            input_cost_per_1k_usd=_env_float(source, "VAYUOS_CLOUD_INPUT_COST_PER_1K_USD"),
            output_cost_per_1k_usd=_env_float(source, "VAYUOS_CLOUD_OUTPUT_COST_PER_1K_USD"),
        )
        specs.append(legacy_cloud)

    groq_key = _env_get(source, "GROQ_API_KEY")
    specs.append(
        ProviderSpec(
            provider_id="groq",
            name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key=groq_key,
            api_key_env="GROQ_API_KEY",
            data_tier="free_cloud_no_train",
            priority=20,
            rpm_limit=30,
            configured=bool(groq_key),
            models=_tier_models(
                source,
                "VAYUOS_GROQ_MODEL",
                {
                    "heavy": "llama-3.3-70b-versatile",
                    "balanced": "llama-3.3-70b-versatile",
                    "fast": "llama-3.1-8b-instant",
                },
            ),
        )
    )

    cerebras_key = _env_get(source, "CEREBRAS_API_KEY")
    specs.append(
        ProviderSpec(
            provider_id="cerebras",
            name="cerebras",
            base_url="https://api.cerebras.ai/v1",
            api_key=cerebras_key,
            api_key_env="CEREBRAS_API_KEY",
            data_tier="free_cloud_no_train",
            priority=21,
            rpm_limit=30,
            configured=bool(cerebras_key),
            models=_tier_models(
                source,
                "VAYUOS_CEREBRAS_MODEL",
                {"heavy": "qwen-3-32b", "balanced": "qwen-3-32b", "fast": "llama3.1-8b"},
            ),
        )
    )

    openrouter_key = _env_get(source, "OPENROUTER_API_KEY")
    legacy_openrouter = legacy_cloud is not None and legacy_cloud.provider_id == "openrouter"
    if not legacy_openrouter:
        specs.append(
            ProviderSpec(
                provider_id="openrouter",
                name="openrouter",
                base_url="https://openrouter.ai/api/v1",
                api_key=openrouter_key,
                api_key_env="OPENROUTER_API_KEY",
                data_tier="free_cloud_no_train",
                priority=22,
                rpm_limit=20,
                configured=bool(openrouter_key),
                models=_tier_models(
                    source,
                    "VAYUOS_OPENROUTER_MODEL",
                    {
                        "heavy": "deepseek/deepseek-r1:free",
                        "balanced": "qwen/qwen3-coder:free",
                        "fast": "meta-llama/llama-3.3-70b-instruct:free",
                    },
                ),
            )
        )

    nvidia_key = _env_get(source, "NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY")
    specs.append(
        ProviderSpec(
            provider_id="nvidia_nim",
            name="nvidia_nim",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=nvidia_key,
            api_key_env="NVIDIA_API_KEY",
            data_tier="free_cloud_logged",
            priority=23,
            rpm_limit=40,
            configured=bool(nvidia_key),
            models=_tier_models(
                source,
                "VAYUOS_NVIDIA_NIM_MODEL",
                {
                    "heavy": "nvidia/nemotron-3-ultra-550b-a55b",
                    "balanced": "nvidia/nemotron-3-ultra-550b-a55b",
                    "fast": "meta/llama-3.3-70b-instruct",
                },
            ),
        )
    )

    gemini_key = _env_get(source, "GEMINI_API_KEY")
    specs.append(
        ProviderSpec(
            provider_id="gemini",
            name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key=gemini_key,
            api_key_env="GEMINI_API_KEY",
            data_tier="free_cloud_logged",
            priority=24,
            rpm_limit=15,
            configured=bool(gemini_key),
            models=_tier_models(
                source,
                "VAYUOS_GEMINI_MODEL",
                {
                    "heavy": "gemini-2.5-pro",
                    "balanced": "gemini-2.5-flash",
                    "fast": "gemini-2.5-flash-lite",
                },
            ),
        )
    )

    paid_base = _env_get(source, "VAYUOS_PAID_BASE_URL")
    paid_key = _env_get(source, "VAYUOS_PAID_API_KEY")
    paid_provider = _env_get(source, "VAYUOS_PAID_PROVIDER", default="paid_endpoint")
    specs.append(
        ProviderSpec(
            provider_id=paid_provider,
            name=paid_provider,
            base_url=paid_base or "https://api.openai.com/v1",
            api_key=paid_key,
            api_key_env="VAYUOS_PAID_API_KEY",
            data_tier="paid_zero_train",
            priority=90,
            configured=bool(paid_base and paid_key),
            cost_per_1k_input=_env_float(source, "VAYUOS_PAID_COST_PER_1K_INPUT"),
            cost_per_1k_output=_env_float(source, "VAYUOS_PAID_COST_PER_1K_OUTPUT"),
            models=_tier_models(
                source,
                "VAYUOS_PAID_MODEL",
                {"heavy": "gpt-4.1", "balanced": "gpt-4.1-mini", "fast": "gpt-4.1-nano"},
            ),
        )
    )

    return specs, legacy_cloud


class UnifiedModelRouter:
    """Routes chat completions across ordered local and cloud providers with failover."""

    def __init__(
        self,
        *,
        local_providers: Sequence[ProviderSpec] | None = None,
        cloud_fallback: ProviderSpec | None = None,
        providers: Sequence[ProviderSpec] | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] | None = None,
        breaker_failure_threshold: int = 1,
        breaker_cooldown_seconds: float = 30.0,
    ) -> None:
        local_list = list(local_providers or [])
        for provider in local_list:
            if not provider.is_local:
                raise ValueError(
                    f"Provider {provider.name!r} in local_providers must set is_local=True."
                )
        if cloud_fallback is not None and cloud_fallback.is_local:
            raise ValueError("cloud_fallback must not be marked is_local=True.")

        pool: list[ProviderSpec] = list(providers or [])
        for provider in local_list:
            if not any(existing is provider for existing in pool):
                pool.append(provider)
        if cloud_fallback is not None and not any(
            existing is cloud_fallback for existing in pool
        ):
            pool.append(cloud_fallback)

        ordered = sorted(enumerate(pool), key=lambda item: (item[1].priority, item[0]))
        self._providers: list[ProviderSpec] = [provider for _, provider in ordered]
        self._local_providers: list[ProviderSpec] = [
            provider
            for provider in self._providers
            if provider.data_tier == "local" and provider.configured
        ]
        if cloud_fallback is not None:
            self._cloud_fallback: ProviderSpec | None = cloud_fallback
        else:
            self._cloud_fallback = next(
                (
                    provider
                    for provider in self._providers
                    if provider.configured and provider.data_tier in _CLOUD_DATA_TIERS
                ),
                None,
            )
        self._transport = transport
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._lock = threading.Lock()
        self._breakers: dict[str, CircuitBreaker] = {
            provider.provider_id: CircuitBreaker(
                provider.provider_id,
                failure_threshold=breaker_failure_threshold,
                cooldown_seconds=breaker_cooldown_seconds,
                clock=self._clock,
            )
            for provider in self._providers
        }
        self._attempt_times: dict[str, deque[float]] = {
            provider.provider_id: deque() for provider in self._providers
        }
        self._rate_limit_429: dict[str, int] = {
            provider.provider_id: 0 for provider in self._providers
        }
        self._token_totals: dict[str, int] = {
            "requests": 0,
            "original_chars": 0,
            "compressed_chars": 0,
            "tokens_saved": 0,
        }
        self.last_egress_denials: list[PolicyVerdict] = []

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> UnifiedModelRouter:
        """Build a router from env vars; unconfigured providers stay listed but disabled."""
        source: Mapping[str, str] = os.environ if env is None else env
        specs, legacy_cloud = _catalog_specs(source)
        return cls(providers=specs, cloud_fallback=legacy_cloud)

    def candidates(
        self,
        *,
        local_only: bool,
        allow_logged_free_tier: bool = False,
        confidential: bool = False,
    ) -> list[ProviderSpec]:
        """Return ordered eligible providers for the requested privacy and data tier."""
        eligible: list[ProviderSpec] = []
        for provider in self._providers:
            if not provider.configured:
                continue
            if local_only:
                if provider.data_tier == "local" and provider.is_loopback():
                    eligible.append(provider)
                continue
            if provider.data_tier == "free_cloud_logged" and (
                confidential or not allow_logged_free_tier
            ):
                continue
            eligible.append(provider)
        return eligible

    @property
    def local_provider_names(self) -> list[str]:
        return [provider.name for provider in self._local_providers]

    @property
    def cloud_fallback_provider(self) -> ProviderSpec | None:
        return self._cloud_fallback

    def provider_pool(self) -> list[dict[str, Any]]:
        """Return client-safe live provider status with breakers and quota counters."""
        statuses: list[dict[str, Any]] = []
        for provider in self._providers:
            breaker = self._breakers[provider.provider_id].snapshot()
            statuses.append(
                {
                    "provider_id": provider.provider_id,
                    "base_url": provider.base_url,
                    "data_tier": provider.data_tier,
                    "models": dict(provider.models),
                    "priority": provider.priority,
                    "configured": provider.configured,
                    "breaker_state": breaker.state.value,
                    "consecutive_failures": breaker.consecutive_failures,
                    "retry_in_seconds": breaker.retry_in_seconds,
                    "rpm_limit": provider.rpm_limit,
                    "rate_limit_429_count": self._rate_limit_429.get(
                        provider.provider_id, 0
                    ),
                    "is_loopback": provider.is_loopback(),
                }
            )
        return statuses

    def tier_map(self) -> dict[str, dict[str, str]]:
        """Return the active heavy/balanced/fast model mapping for configured providers."""
        return {
            tier: {
                provider.provider_id: provider.model_for_tier(tier)
                for provider in self._providers
                if provider.configured
            }
            for tier in MODEL_TIERS
        }

    def token_saver_summary(self) -> dict[str, Any]:
        """Return cumulative character/token savings for the token saver."""
        original = self._token_totals["original_chars"]
        compressed = self._token_totals["compressed_chars"]
        saved_pct = (
            round((1.0 - (compressed / original)) * 100.0, 2) if original else 0.0
        )
        return {
            "requests": self._token_totals["requests"],
            "original_chars": original,
            "compressed_chars": compressed,
            "saved_chars": max(original - compressed, 0),
            "saved_pct": max(0.0, saved_pct),
            "tokens_saved": self._token_totals["tokens_saved"],
        }

    def describe(self) -> dict[str, Any]:
        """Return client-safe provider metadata with no keys or secret values."""
        cloud = self._cloud_fallback
        return {
            "local_providers": [
                {
                    "name": provider.name,
                    "model": provider.model,
                    "base_url": provider.base_url,
                    "is_local": True,
                    "data_tier": provider.data_tier,
                    "tier_models": dict(provider.models),
                }
                for provider in self._local_providers
            ],
            "cloud_fallback": (
                {
                    "name": cloud.name,
                    "model": cloud.model,
                    "base_url": cloud.base_url,
                    "is_local": False,
                    "data_tier": cloud.data_tier,
                }
                if cloud is not None
                else None
            ),
            "providers": self.provider_pool(),
            "tiers": self.tier_map(),
            "token_saver": self.token_saver_summary(),
        }

    def _prepare_messages(
        self, request: CompletionRequest
    ) -> tuple[list[ChatMessage], int, dict[str, Any] | None]:
        """Apply RTK-style token saving to outbound message content when enabled."""
        if not request.token_saver:
            return list(request.messages), 0, None
        compressed: list[ChatMessage] = []
        original_total = 0
        compressed_total = 0
        for message in request.messages:
            stats: TokenSaverStats
            text, stats = compress_tool_output(message.content)
            original_total += stats.original_chars
            compressed_total += stats.compressed_chars
            compressed.append(message.model_copy(update={"content": text}))
        saved_chars = max(original_total - compressed_total, 0)
        tokens_saved = saved_chars // 4
        with self._lock:
            self._token_totals["requests"] += 1
            self._token_totals["original_chars"] += original_total
            self._token_totals["compressed_chars"] += compressed_total
            self._token_totals["tokens_saved"] += tokens_saved
        if saved_chars == 0 or original_total == 0:
            return compressed, 0, None
        stats_dict = {
            "original_chars": original_total,
            "compressed_chars": compressed_total,
            "saved_chars": saved_chars,
            "saved_pct": round((saved_chars / original_total) * 100.0, 2),
            "tokens_saved": tokens_saved,
        }
        return compressed, tokens_saved, stats_dict

    def _outbound_messages(
        self, provider: ProviderSpec, messages: list[ChatMessage]
    ) -> list[ChatMessage]:
        """Redact secrets from outbound content before any non-local provider call."""
        if provider.data_tier == "local":
            return messages
        extra = (provider.api_key,) if provider.api_key else ()
        return [
            message.model_copy(
                update={"content": redact_secrets(message.content, extra)}
            )
            for message in messages
        ]

    def _rate_window_allows(self, provider: ProviderSpec) -> bool:
        if provider.rpm_limit <= 0:
            return True
        now = self._clock()
        with self._lock:
            window = self._attempt_times.setdefault(provider.provider_id, deque())
            while window and now - window[0] >= 60.0:
                window.popleft()
            return len(window) < provider.rpm_limit

    def _record_attempt(self, provider: ProviderSpec) -> None:
        if provider.rpm_limit <= 0:
            return
        with self._lock:
            self._attempt_times.setdefault(provider.provider_id, deque()).append(
                self._clock()
            )

    @staticmethod
    def _exceeds_cost_cap(
        provider: ProviderSpec,
        request: CompletionRequest,
        messages: list[ChatMessage],
        identity: AgentIdentity,
        prior_cost_usd: float,
    ) -> bool:
        input_tokens = sum(len(message.content) for message in messages) / 4.0
        estimate = round(
            (input_tokens / 1000.0) * provider.cost_per_1k_input
            + (request.max_tokens / 1000.0) * provider.cost_per_1k_output,
            8,
        )
        if estimate <= 0.0:
            return False
        return (prior_cost_usd + estimate) > identity.max_cost_usd_per_trace

    def _call_provider(
        self,
        provider: ProviderSpec,
        request: CompletionRequest,
        *,
        messages: list[ChatMessage],
        model_id: str,
    ) -> CompletionResponse:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [message.model_dump() for message in messages],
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
            raise _ProviderCallError(
                redact_secrets(str(exc), (provider.api_key,))
            ) from exc

        if response.status_code >= 400:
            raise _ProviderCallError(
                f"HTTP {response.status_code} from provider",
                status_code=response.status_code,
                rate_limited=response.status_code == 429,
            )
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
            response_model = str(data.get("model") or model_id)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise _ProviderCallError("Malformed OpenAI-compatible response") from exc

        cost_usd = round(
            (prompt_tokens / 1000.0) * provider.cost_per_1k_input
            + (completion_tokens / 1000.0) * provider.cost_per_1k_output,
            8,
        )
        return CompletionResponse(
            content=content,
            model_id=response_model,
            provider=provider.provider_id,
            provider_id=provider.provider_id,
            is_local=provider.is_local,
            fallback_used=False,
            request_local_only=request.local_only,
            token_usage=usage,
            cost_usd=cost_usd,
            tier=request.tier,
            data_tier=provider.data_tier if provider.data_tier is not None else "local",
        )

    def route(
        self,
        messages: Sequence[ChatMessage | Mapping[str, Any]],
        *,
        tier: ModelTier = "balanced",
        local_only: bool = True,
        allow_logged_free_tier: bool = False,
        token_saver: bool = True,
        confidential: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 512,
        identity: AgentIdentity | None = None,
    ) -> CompletionResponse:
        """Route messages to the best eligible provider for a model tier and data policy."""
        chat = [
            message
            if isinstance(message, ChatMessage)
            else ChatMessage.model_validate(dict(message))
            for message in messages
        ]
        request = CompletionRequest(
            messages=chat,
            temperature=temperature,
            max_tokens=max_tokens,
            local_only=local_only,
            allow_logged_free_tier=allow_logged_free_tier,
            token_saver=token_saver,
            confidential=confidential,
            tier=tier,
        )
        return self.complete(request, identity=identity)

    def complete(
        self,
        request: CompletionRequest,
        *,
        identity: AgentIdentity | None = None,
        prior_tokens: int = 0,
        prior_cost_usd: float = 0.0,
    ) -> CompletionResponse:
        """Serve through the provider chain; fail closed for local_only without cloud calls."""
        self.last_egress_denials = []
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

        compressed_messages, tokens_saved, saver_stats = self._prepare_messages(request)
        contains_sensitive = request.confidential or any(
            redact_secrets(message.content) != message.content
            or contains_private_path(message.content)
            for message in request.messages
        )
        has_configured_local = bool(self._local_providers)

        errors: list[str] = []
        attempted: list[str] = []
        denials: list[PolicyVerdict] = []
        budget_skips = 0
        for provider in self._providers:
            if not provider.configured:
                continue
            breaker = self._breakers[provider.provider_id]
            if not breaker.allow():
                snapshot = breaker.snapshot()
                errors.append(
                    f"{provider.provider_id}: circuit breaker OPEN "
                    f"(retry in {snapshot.retry_in_seconds or 0.0:.2f}s)"
                )
                continue
            verdict = evaluate_data_tier_egress(
                data_tier=provider.data_tier or "paid_zero_train",
                local_only=request.local_only,
                allow_logged_free_tier=request.allow_logged_free_tier,
                confidential=request.confidential,
                contains_sensitive_content=contains_sensitive,
                is_loopback=provider.is_loopback(),
                tool_name="model_router",
                action="model_invoke",
            )
            if verdict.decision is PolicyDecision.DENY:
                denials.append(verdict)
                errors.append(
                    f"{provider.provider_id}: DENY {verdict.risk_id}: {verdict.reason}"
                )
                continue
            if not self._rate_window_allows(provider):
                errors.append(
                    f"{provider.provider_id}: rpm_limit {provider.rpm_limit} reached"
                )
                continue
            if identity is not None and self._exceeds_cost_cap(
                provider, request, compressed_messages, identity, prior_cost_usd
            ):
                budget_skips += 1
                errors.append(
                    f"{provider.provider_id}: estimated cost exceeds identity cost cap"
                )
                continue
            model_id = provider.model_for_tier(request.tier)
            attempted.append(f"{provider.provider_id}:{model_id}")
            self._record_attempt(provider)
            outbound = self._outbound_messages(provider, compressed_messages)
            try:
                response = self._call_provider(
                    provider, request, messages=outbound, model_id=model_id
                )
            except _ProviderCallError as exc:
                breaker.record_failure()
                if exc.rate_limited:
                    self._rate_limit_429[provider.provider_id] = (
                        self._rate_limit_429.get(provider.provider_id, 0) + 1
                    )
                errors.append(f"{provider.provider_id}: {exc}")
                continue
            breaker.record_success()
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
            fallback_used = len(attempted) > 1 or (
                (provider.data_tier or "local") != "local" and has_configured_local
            )
            self.last_egress_denials = denials
            return response.model_copy(
                update={
                    "fallback_used": fallback_used,
                    "tokens_saved": tokens_saved,
                    "token_saver_stats": saver_stats,
                }
            )

        self.last_egress_denials = denials
        if budget_skips > 0 and not attempted and identity is not None:
            raise BudgetExceededError(
                "Trace budget blocks every eligible provider: "
                f"cost ${prior_cost_usd:.6f}/${identity.max_cost_usd_per_trace:.6f}.",
                cost_usd=prior_cost_usd,
                local_only=request.local_only,
            )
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

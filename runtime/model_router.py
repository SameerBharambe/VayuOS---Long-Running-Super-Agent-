"""Unified local-first multi-provider OpenAI-compatible router with data-tier guardrails.

Supports an ordered provider pool (local runtimes, loopback router bridges, and
official OpenAI-compatible cloud keys), model tiers (`heavy` / `balanced` / `fast`),
per-provider circuit breakers with 429/5xx/timeout failover, `local_only=true`
fail-closed behavior, pre-egress secret redaction, and RTK-style token saving for
tool outputs.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from gateway.free_llm_pool import inspect_rate_limit_headers, redact_secrets
from runtime.identity import AgentIdentity
from runtime.policy_guard import (
    PolicyDecision,
    PolicyVerdict,
    contains_private_path,
    evaluate_data_tier_egress,
)
from runtime.provider_catalog import (
    DATA_TIERS,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    MODEL_TIERS,
    DataTier,
    ModelTier,
    ProviderConfig,
    ProviderSpec,
    catalog_specs,
)
from runtime.resilience import CircuitBreaker
from runtime.token_saver import compress_tool_output
from runtime.trace_store import TokenUsage

__all__ = [
    "DATA_TIERS",
    "DEFAULT_LOCAL_MODEL",
    "DEFAULT_OLLAMA_BASE_URL",
    "MODEL_TIERS",
    "BudgetExceededError",
    "ChatMessage",
    "CompletionRequest",
    "CompletionResponse",
    "DataTier",
    "ModelTier",
    "ModelUnavailableError",
    "ProviderConfig",
    "ProviderSpec",
    "UnifiedModelRouter",
]

_CLOUD_DATA_TIERS: frozenset[str] = frozenset(
    {"free_cloud_logged", "free_cloud_no_train", "paid_zero_train"}
)


class ModelUnavailableError(RuntimeError):
    """Raised when no eligible model provider can serve a request."""

    def __init__(
        self,
        message: str,
        *,
        local_only: bool = False,
        risk_id: str | None = None,
        denials: Sequence[PolicyVerdict] | None = None,
    ) -> None:
        super().__init__(message)
        self.local_only = local_only
        self.risk_id = risk_id
        self.denials: tuple[PolicyVerdict, ...] = tuple(denials or ())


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


class ChatMessage(BaseModel):
    """Single OpenAI-compatible chat message; `tool` role marks tool_result output."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_call_id: str | None = None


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
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.rate_limited = rate_limited
        self.retry_after_seconds = retry_after_seconds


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

        resolved = [self._resolve_provider_key(provider) for provider in pool]
        seen_ids: set[str] = set()
        for provider in resolved:
            if provider.provider_id in seen_ids:
                raise ValueError(
                    f"Duplicate provider_id {provider.provider_id!r} in router pool; "
                    "each provider must have a unique provider_id."
                )
            seen_ids.add(provider.provider_id)

        ordered = sorted(enumerate(resolved), key=lambda item: (item[1].priority, item[0]))
        self._providers: list[ProviderSpec] = [provider for _, provider in ordered]
        self._local_providers: list[ProviderSpec] = [
            provider
            for provider in self._providers
            if provider.data_tier == "local" and provider.configured
        ]
        if cloud_fallback is not None:
            self._cloud_fallback: ProviderSpec | None = next(
                (
                    provider
                    for provider in self._providers
                    if provider.provider_id == cloud_fallback.provider_id
                ),
                None,
            )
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
        self._rate_cooldown_until: dict[str, float] = {}
        self._token_totals: dict[str, int] = {
            "requests": 0,
            "original_chars": 0,
            "compressed_chars": 0,
            "tokens_saved": 0,
        }
        self.last_egress_denials: list[PolicyVerdict] = []

    @staticmethod
    def _resolve_provider_key(provider: ProviderSpec) -> ProviderSpec:
        """Resolve `api_key_env` for programmatic providers; missing cloud keys disable them."""
        if provider.api_key_env and not provider.api_key and provider.configured:
            value = os.environ.get(provider.api_key_env, "").strip()
            if value:
                return provider.model_copy(update={"api_key": value})
            if provider.data_tier not in {"local", "local_proxy"}:
                return provider.model_copy(update={"configured": False})
        return provider

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> UnifiedModelRouter:
        """Build a router from env vars; unconfigured providers stay listed but disabled."""
        source: Mapping[str, str] = os.environ if env is None else env
        specs, legacy_cloud = catalog_specs(source)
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
        with self._lock:
            totals = dict(self._token_totals)
        original = totals["original_chars"]
        compressed = totals["compressed_chars"]
        saved_pct = (
            round((1.0 - (compressed / original)) * 100.0, 2) if original else 0.0
        )
        return {
            "requests": totals["requests"],
            "original_chars": original,
            "compressed_chars": compressed,
            "saved_chars": max(original - compressed, 0),
            "saved_pct": max(0.0, saved_pct),
            "tokens_saved": totals["tokens_saved"],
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
        """Compress only `role=\"tool\"` outputs when token_saver is enabled."""
        if not request.token_saver:
            return list(request.messages), 0, None
        compressed: list[ChatMessage] = []
        original_total = 0
        compressed_total = 0
        for message in request.messages:
            if message.role != "tool":
                compressed.append(message)
                continue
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
            "messages": [message.model_dump(exclude_none=True) for message in messages],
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
            retry_after_seconds: float | None = None
            if response.status_code == 429:
                _, retry_after_seconds = inspect_rate_limit_headers(
                    response.headers,
                    default_cooldown=self._breakers[provider.provider_id].cooldown_seconds,
                    min_remaining_tokens=max(128, request.max_tokens),
                )
            raise _ProviderCallError(
                f"HTTP {response.status_code} from provider",
                status_code=response.status_code,
                rate_limited=response.status_code == 429,
                retry_after_seconds=retry_after_seconds,
            )
        exhausted, proactive_cooldown = inspect_rate_limit_headers(
            response.headers,
            default_cooldown=self._breakers[provider.provider_id].cooldown_seconds,
            min_remaining_tokens=max(128, request.max_tokens),
        )
        if exhausted:
            with self._lock:
                self._rate_cooldown_until[provider.provider_id] = (
                    self._clock() + proactive_cooldown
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

    def _set_last_denials(self, denials: list[PolicyVerdict]) -> tuple[PolicyVerdict, ...]:
        denial_tuple = tuple(denials)
        with self._lock:
            self.last_egress_denials = list(denial_tuple)
        return denial_tuple

    def complete(
        self,
        request: CompletionRequest,
        *,
        identity: AgentIdentity | None = None,
        prior_tokens: int = 0,
        prior_cost_usd: float = 0.0,
    ) -> CompletionResponse:
        """Serve through the provider chain; fail closed for local_only without cloud calls."""
        self._set_last_denials([])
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
            now = self._clock()
            with self._lock:
                cooldown_until = self._rate_cooldown_until.get(provider.provider_id, 0.0)
            if cooldown_until > now:
                errors.append(
                    f"{provider.provider_id}: rate-limit header cooldown "
                    f"(retry in {cooldown_until - now:.2f}s)"
                )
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
                    with self._lock:
                        self._rate_limit_429[provider.provider_id] = (
                            self._rate_limit_429.get(provider.provider_id, 0) + 1
                        )
                        if exc.retry_after_seconds is not None:
                            self._rate_cooldown_until[provider.provider_id] = (
                                self._clock() + exc.retry_after_seconds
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
            self._set_last_denials(denials)
            return response.model_copy(
                update={
                    "fallback_used": fallback_used,
                    "tokens_saved": tokens_saved,
                    "token_saver_stats": saver_stats,
                }
            )

        denial_tuple = self._set_last_denials(denials)
        risk_id = denial_tuple[0].risk_id if denial_tuple else None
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
                risk_id=risk_id,
                denials=denial_tuple,
            )
        raise ModelUnavailableError(
            f"All model providers unavailable (attempted: {attempted}; errors: {detail})",
            local_only=False,
            risk_id=risk_id,
            denials=denial_tuple,
        )

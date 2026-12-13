"""Model capability router with health probing, tier failover, and decoding mode selection."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field, field_validator

SELF_HOSTED_PROVIDERS: frozenset[str] = frozenset({"self-hosted-sglang", "vllm"})
HOSTED_API_PROVIDERS: frozenset[str] = frozenset(
    {"bedrock", "anthropic", "gemini", "groq", "cerebras", "openrouter"}
)


class DecodingMode(StrEnum):
    """Structured output decoding strategy matched to serving backend capabilities."""

    XGRAMMAR_FSM = "xgrammar_fsm"
    STRICT_JSON_SCHEMA = "strict_json_schema"


class NoHealthyModelError(RuntimeError):
    """Raised when all candidate model endpoints fail health verification."""


class ModelProfile(BaseModel):
    """Configuration descriptor for a self-hosted or hosted-API model endpoint."""

    model_id: str
    provider: str
    endpoint: str
    tier: int = 1
    supports_structured_output: bool = True
    max_context_tokens: int = 128_000

    @field_validator("model_id", "provider", "endpoint")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ModelProfile identifiers and endpoints must not be empty.")
        return cleaned


@runtime_checkable
class HealthProbe(Protocol):
    """Health check protocol for model serving endpoints."""

    def is_healthy(self, profile: ModelProfile) -> bool:
        """Return True if the model endpoint is healthy and ready for inference."""
        ...


class DefaultHealthProbe:
    """Mockable endpoint health probe supporting offline overrides or HTTP checks."""

    def __init__(
        self,
        unhealthy_endpoints: Iterable[str] | None = None,
        *,
        check_http: bool = False,
        timeout_seconds: float = 1.0,
    ) -> None:
        self._unhealthy_endpoints: set[str] = set(unhealthy_endpoints or ())
        self._check_http = check_http
        self._timeout_seconds = timeout_seconds

    def set_health(self, endpoint: str, healthy: bool) -> None:
        """Mark an endpoint healthy or unhealthy in local probe state."""
        if healthy:
            self._unhealthy_endpoints.discard(endpoint)
        else:
            self._unhealthy_endpoints.add(endpoint)

    def is_healthy(self, profile: ModelProfile) -> bool:
        """Return True if endpoint is not marked unhealthy and passes optional HTTP check."""
        if profile.endpoint in self._unhealthy_endpoints:
            return False
        if not self._check_http:
            return True
        try:
            response = httpx.get(profile.endpoint, timeout=self._timeout_seconds)
            return response.status_code < 500
        except httpx.HTTPError:
            return False


class CapabilityPlan(BaseModel):
    """Resolved model profile, decoding mode, and failover metadata."""

    selected_profile: ModelProfile
    decoding_mode: DecodingMode
    fallback_used: bool
    attempted_models: list[str] = Field(default_factory=list)
    decoding_kwargs: dict[str, Any] = Field(default_factory=dict)


class ModelCapabilityRouter:
    """Routes structured inference across self-hosted FSM and hosted JSON-schema APIs."""

    def __init__(
        self,
        profiles: Sequence[ModelProfile] | None = None,
        health_probe: HealthProbe | None = None,
    ) -> None:
        self._profiles: list[ModelProfile] = list(profiles or ())
        self._health_probe: HealthProbe = (
            health_probe if health_probe is not None else DefaultHealthProbe()
        )

    @staticmethod
    def select_decoding_mode(provider: str) -> DecodingMode:
        """Select XGRAMMAR_FSM for self-hosted engines and STRICT_JSON_SCHEMA for hosted APIs."""
        normalized = provider.strip().lower()
        if normalized in SELF_HOSTED_PROVIDERS:
            return DecodingMode.XGRAMMAR_FSM
        if normalized in HOSTED_API_PROVIDERS:
            return DecodingMode.STRICT_JSON_SCHEMA
        raise ValueError(f"Unsupported model provider: {provider!r}")

    @staticmethod
    def build_decoding_kwargs(mode: DecodingMode) -> dict[str, Any]:
        """Build backend-specific structured decoding parameters for the selected mode."""
        if mode is DecodingMode.XGRAMMAR_FSM:
            return {
                "guided_decoding_backend": "xgrammar",
                "structured_outputs": True,
                "grammar_fsm": True,
            }
        return {
            "response_format": {"type": "json_schema", "strict": True},
            "strict_json_schema": True,
        }

    def route(
        self,
        preferred_provider: str | None = None,
        profiles: Sequence[ModelProfile] | None = None,
    ) -> CapabilityPlan:
        """Probe candidate profiles by tier and return the first healthy CapabilityPlan."""
        pool = list(profiles if profiles is not None else self._profiles)
        if not pool:
            raise NoHealthyModelError("No model profiles configured for routing.")

        preferred_norm = preferred_provider.strip().lower() if preferred_provider else None

        def _sort_key(profile: ModelProfile) -> tuple[int, int, str]:
            is_preferred = 0 if preferred_norm and profile.provider.lower() == preferred_norm else 1
            return (is_preferred, profile.tier, profile.model_id)

        ordered = sorted(pool, key=_sort_key)
        attempted: list[str] = []

        for index, profile in enumerate(ordered):
            attempted.append(profile.model_id)
            if not profile.supports_structured_output:
                continue
            if not self._health_probe.is_healthy(profile):
                continue

            decoding_mode = self.select_decoding_mode(profile.provider)
            fallback_used = index > 0 or (
                preferred_norm is not None and profile.provider.lower() != preferred_norm
            )
            return CapabilityPlan(
                selected_profile=profile,
                decoding_mode=decoding_mode,
                fallback_used=fallback_used,
                attempted_models=attempted,
                decoding_kwargs=self.build_decoding_kwargs(decoding_mode),
            )

        raise NoHealthyModelError(
            f"All candidate models failed health or capability checks: {attempted}"
        )

"""Zero-log local-first OpenAI-compatible serving endpoint backed by UnifiedModelRouter."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from gateway.free_llm_pool import redact_secrets
from runtime.identity import AgentIdentity
from runtime.model_router import (
    BudgetExceededError,
    ChatMessage,
    CompletionRequest,
    ModelUnavailableError,
    UnifiedModelRouter,
)
from runtime.otel_exporter import OtelExporter
from runtime.trace_store import TokenUsage, TraceStep, TraceStore, redact_dict

DEFAULT_SERVING_AGENT_ID = "openai-serving"
DEFAULT_SERVING_TENANT_ID = "local"
SERVING_PLUGIN_NAME = "model_router.complete"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def default_serving_identity() -> AgentIdentity:
    """Build the serving identity with per-trace budgets from the environment."""
    agent_id = os.environ.get("VAYUOS_SERVING_AGENT_ID", "").strip() or DEFAULT_SERVING_AGENT_ID
    tenant_id = (
        os.environ.get("VAYUOS_SERVING_TENANT_ID", "").strip() or DEFAULT_SERVING_TENANT_ID
    )
    return AgentIdentity(
        agent_id=agent_id,
        tenant_id=tenant_id,
        scopes=["model:invoke"],
        max_tokens_per_trace=_env_int("VAYUOS_SERVING_MAX_TOKENS_PER_TRACE", 50_000),
        max_cost_usd_per_trace=_env_float("VAYUOS_SERVING_MAX_COST_USD_PER_TRACE", 1.0),
    )


class OpenAIChatMessage(BaseModel):
    """Single OpenAI-compatible chat message."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_call_id: str | None = None


class OpenAIChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request with client-controlled local_only."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    messages: list[OpenAIChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)
    stream: bool = False
    local_only: bool | None = None
    tier: Literal["heavy", "balanced", "fast"] = "balanced"
    allow_logged_free_tier: bool | None = None
    token_saver: bool | None = None
    confidential: bool | None = None


class OpenAIUsage(BaseModel):
    """OpenAI-compatible token usage block."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class OpenAIChoice(BaseModel):
    """Single completion choice."""

    index: int = 0
    message: OpenAIChatMessage
    finish_reason: str = "stop"


class ServingMetadata(BaseModel):
    """VayuOS routing and privacy metadata attached to each completion."""

    provider: str
    is_local: bool
    fallback_used: bool
    request_local_only: bool
    cost_usd: float
    trace_id: str | None = None
    provider_id: str | None = None
    tier: str | None = None
    data_tier: str | None = None
    tokens_saved: int = 0
    token_saver_stats: dict[str, Any] | None = None


class OpenAIChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[OpenAIChoice]
    usage: OpenAIUsage
    vayu: ServingMetadata


class OpenAIModelCard(BaseModel):
    """One served model descriptor."""

    id: str
    object: Literal["model"] = "model"
    owned_by: str
    is_local: bool


class OpenAIModelsResponse(BaseModel):
    """OpenAI-compatible model list response."""

    object: Literal["list"] = "list"
    data: list[OpenAIModelCard]
    local_only: bool


def _record_serving_step(
    trace_store: TraceStore | None,
    *,
    trace_id: str,
    payload: OpenAIChatCompletionRequest,
    identity: AgentIdentity,
    policy_decision: Literal["ALLOW", "DENY"],
    step_status: Literal["ok", "error", "budget_exceeded"],
    error: str | None,
    model_id: str | None,
    token_usage: TokenUsage,
    cost_usd: float,
    request_local_only: bool,
    duration_ms: float,
    otel_exporter: OtelExporter | None = None,
    provider_id: str | None = None,
    tier: str | None = None,
    data_tier: str | None = None,
    fallback_used: bool = False,
    tokens_saved: int = 0,
    token_saver_stats: dict[str, Any] | None = None,
    risk_id: str | None = None,
) -> None:
    if trace_store is None:
        return
    redacted_input = redact_dict(
        {
            "model": payload.model or "",
            "messages": [message.model_dump() for message in payload.messages],
            "temperature": payload.temperature,
            "max_tokens": payload.max_tokens,
            "local_only": request_local_only,
        }
    )
    step = TraceStep(
        trace_id=trace_id,
        turn=1,
        step=1,
        plugin_name=SERVING_PLUGIN_NAME,
        started_at=datetime.now(UTC),
        duration_ms=duration_ms,
        read_only=True,
        policy_decision=policy_decision,
        model_id=model_id,
        token_usage=token_usage,
        cost_usd=max(0.0, cost_usd),
        input=redacted_input,
        output={},
        status=step_status,
        error=redact_secrets(error) if error else None,
        agent=identity,
        provider_id=provider_id,
        tier=tier,
        data_tier=data_tier,
        fallback_used=fallback_used,
        tokens_saved=tokens_saved,
        token_saver_stats=token_saver_stats,
        risk_id=risk_id,
    )
    try:
        trace_store.append(step)
    except ValueError:
        return
    if otel_exporter is not None:
        otel_exporter.export_step(step)


def create_local_serving_router(
    *,
    router: UnifiedModelRouter | None = None,
    trace_store: TraceStore | None = None,
    identity: AgentIdentity | None = None,
    local_only_default: Callable[[], bool] | None = None,
    allow_logged_free_tier_default: Callable[[], bool] | None = None,
    token_saver_default: Callable[[], bool] | None = None,
    otel_exporter: OtelExporter | None = None,
) -> APIRouter:
    """Create `/v1/models` and `/v1/chat/completions` backed by the local-first router."""
    model_router = router if router is not None else UnifiedModelRouter.from_env()
    serving_identity = identity if identity is not None else default_serving_identity()
    if local_only_default is not None:
        read_default_local_only = local_only_default
    else:

        def read_default_local_only() -> bool:
            return _env_bool("VAYUOS_LOCAL_ONLY", True)

    if allow_logged_free_tier_default is not None:
        read_default_allow_logged = allow_logged_free_tier_default
    else:

        def read_default_allow_logged() -> bool:
            return _env_bool("VAYUOS_ALLOW_LOGGED_FREE_TIER", False)

    if token_saver_default is not None:
        read_default_token_saver = token_saver_default
    else:

        def read_default_token_saver() -> bool:
            return _env_bool("VAYUOS_TOKEN_SAVER", True)

    api = APIRouter(prefix="/v1", tags=["openai-serving"])

    @api.get("/models", response_model=OpenAIModelsResponse)
    async def list_models() -> OpenAIModelsResponse:
        local_only = read_default_local_only()
        cards = [
            OpenAIModelCard(id=provider.model, owned_by=provider.name, is_local=provider.is_local)
            for provider in model_router.candidates(
                local_only=local_only,
                allow_logged_free_tier=read_default_allow_logged(),
            )
        ]
        return OpenAIModelsResponse(data=cards, local_only=local_only)

    @api.post(
        "/chat/completions",
        response_model=OpenAIChatCompletionResponse,
        response_model_exclude_none=True,
    )
    async def create_chat_completion(
        payload: OpenAIChatCompletionRequest,
    ) -> OpenAIChatCompletionResponse:
        if payload.stream:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Streaming is not supported on this local endpoint. Set stream=false.",
            )
        local_only = (
            payload.local_only if payload.local_only is not None else read_default_local_only()
        )
        allow_logged_free_tier = (
            payload.allow_logged_free_tier
            if payload.allow_logged_free_tier is not None
            else read_default_allow_logged()
        )
        token_saver_enabled = (
            payload.token_saver
            if payload.token_saver is not None
            else read_default_token_saver()
        )
        confidential = bool(payload.confidential) if payload.confidential is not None else False
        trace_id = f"serve-{uuid.uuid4().hex[:12]}"
        started = time.perf_counter()

        def _elapsed_ms() -> float:
            return round((time.perf_counter() - started) * 1000.0, 3)

        try:
            response = model_router.complete(
                CompletionRequest(
                    messages=[
                        ChatMessage(
                            role=message.role,
                            content=message.content,
                            name=message.name,
                            tool_call_id=message.tool_call_id,
                        )
                        for message in payload.messages
                    ],
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                    local_only=local_only,
                    tier=payload.tier,
                    allow_logged_free_tier=allow_logged_free_tier,
                    token_saver=token_saver_enabled,
                    confidential=confidential,
                ),
                identity=serving_identity,
            )
        except BudgetExceededError as exc:
            _record_serving_step(
                trace_store,
                trace_id=trace_id,
                payload=payload,
                identity=serving_identity,
                policy_decision="DENY",
                step_status="budget_exceeded",
                error=str(exc),
                model_id=None,
                token_usage=exc.token_usage,
                cost_usd=exc.cost_usd,
                request_local_only=local_only,
                duration_ms=_elapsed_ms(),
                otel_exporter=otel_exporter,
            )
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail={
                    "status": "budget_exceeded",
                    "message": redact_secrets(str(exc)),
                    "trace_id": trace_id,
                },
            ) from exc
        except ModelUnavailableError as exc:
            _record_serving_step(
                trace_store,
                trace_id=trace_id,
                payload=payload,
                identity=serving_identity,
                policy_decision="DENY",
                step_status="error",
                error=str(exc),
                model_id=None,
                token_usage=TokenUsage(),
                cost_usd=0.0,
                request_local_only=local_only,
                duration_ms=_elapsed_ms(),
                otel_exporter=otel_exporter,
                risk_id=exc.risk_id,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "status": (
                        "local_only_unavailable" if exc.local_only else "model_unavailable"
                    ),
                    "local_only": exc.local_only,
                    "message": redact_secrets(str(exc)),
                    "trace_id": trace_id,
                },
            ) from exc

        _record_serving_step(
            trace_store,
            trace_id=trace_id,
            payload=payload,
            identity=serving_identity,
            policy_decision="ALLOW",
            step_status="ok",
            error=None,
            model_id=response.model_id,
            token_usage=response.token_usage,
            cost_usd=response.cost_usd,
            request_local_only=local_only,
            duration_ms=_elapsed_ms(),
            otel_exporter=otel_exporter,
            provider_id=response.provider_id or response.provider,
            tier=response.tier,
            data_tier=response.data_tier,
            fallback_used=response.fallback_used,
            tokens_saved=response.tokens_saved,
            token_saver_stats=response.token_saver_stats,
        )
        usage = response.token_usage
        metadata: dict[str, Any] = {
            "provider": response.provider,
            "is_local": response.is_local,
            "fallback_used": response.fallback_used,
            "request_local_only": response.request_local_only,
            "cost_usd": response.cost_usd,
            "trace_id": trace_id,
            "provider_id": response.provider_id or response.provider,
            "tier": response.tier,
            "data_tier": response.data_tier,
            "tokens_saved": response.tokens_saved,
            "token_saver_stats": response.token_saver_stats,
        }
        return OpenAIChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:16]}",
            created=int(time.time()),
            model=response.model_id,
            choices=[
                OpenAIChoice(
                    message=OpenAIChatMessage(role="assistant", content=redact_secrets(response.content))
                )
            ],
            usage=OpenAIUsage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            ),
            vayu=ServingMetadata(**metadata),
        )

    return api

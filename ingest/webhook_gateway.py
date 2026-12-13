"""Inbound webhook verification gateway for GitHub, Slack, Stripe, and Twilio."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ingest.backpressure_queue import BackpressureQueue, EnqueueStatus, QueuedEvent


class WebhookSource(StrEnum):
    """Supported inbound webhook providers."""

    GITHUB = "github"
    SLACK = "slack"
    STRIPE = "stripe"
    TWILIO = "twilio"


class WebhookSignatureError(ValueError):
    """Raised when a webhook signature or replay timestamp fails verification."""


class WebhookEvent(BaseModel):
    """Verified inbound webhook envelope tagged as untrusted external input."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source: WebhookSource
    tenant_id: str = "default"
    event_type: str
    delivery_id: str
    received_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    payload: dict[str, Any] = Field(default_factory=dict)
    headers: dict[str, str] = Field(default_factory=dict)
    verified: bool = True
    untrusted_external: bool = True


@dataclass(frozen=True)
class WebhookSecrets:
    """Provider signing secrets for webhook verification."""

    github: str = ""
    slack: str = ""
    stripe: str = ""
    twilio: str = ""


def verify_github_signature(
    payload: bytes,
    signature_header: str,
    secret: str,
) -> bool:
    """Verify GitHub `X-Hub-Signature-256` (`sha256=<hex>`) using constant-time HMAC."""
    if not secret:
        raise WebhookSignatureError("GitHub webhook secret is not configured")
    if not signature_header or not signature_header.startswith("sha256="):
        raise WebhookSignatureError("Missing or malformed X-Hub-Signature-256 header")

    expected = "sha256=" + hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature_header):
        raise WebhookSignatureError("Invalid GitHub webhook signature")
    return True


def verify_slack_signature(
    payload: bytes,
    timestamp: str,
    signature_header: str,
    secret: str,
    *,
    tolerance_seconds: int = 300,
    now: float | None = None,
) -> bool:
    """Verify Slack `X-Slack-Signature` (`v0=<hex>`) and replay timestamp window."""
    if not secret:
        raise WebhookSignatureError("Slack signing secret is not configured")
    if not timestamp or not signature_header or not signature_header.startswith("v0="):
        raise WebhookSignatureError("Missing or malformed Slack signature headers")

    try:
        ts_val = float(timestamp)
    except ValueError as exc:
        raise WebhookSignatureError("Invalid X-Slack-Request-Timestamp header") from exc

    current_time = now if now is not None else time.time()
    if abs(current_time - ts_val) > tolerance_seconds:
        raise WebhookSignatureError("Slack webhook timestamp outside replay tolerance")

    basestring = b"v0:" + timestamp.encode("utf-8") + b":" + payload
    expected = "v0=" + hmac.new(secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature_header):
        raise WebhookSignatureError("Invalid Slack webhook signature")
    return True


def verify_stripe_signature(
    payload: bytes,
    signature_header: str,
    secret: str,
    *,
    tolerance_seconds: int = 300,
    now: float | None = None,
) -> bool:
    """Verify Stripe `Stripe-Signature` (`t=<ts>,v1=<hex>`) and timestamp window."""
    if not secret:
        raise WebhookSignatureError("Stripe webhook secret is not configured")
    if not signature_header:
        raise WebhookSignatureError("Missing Stripe-Signature header")

    timestamp_str: str | None = None
    v1_signatures: list[str] = []
    for part in signature_header.split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key == "t":
            timestamp_str = value
        elif key == "v1":
            v1_signatures.append(value)

    if not timestamp_str or not v1_signatures:
        raise WebhookSignatureError("Malformed Stripe-Signature header")

    try:
        ts_val = float(timestamp_str)
    except ValueError as exc:
        raise WebhookSignatureError("Invalid Stripe signature timestamp") from exc

    current_time = now if now is not None else time.time()
    if abs(current_time - ts_val) > tolerance_seconds:
        raise WebhookSignatureError("Stripe webhook timestamp outside replay tolerance")

    signed_payload = timestamp_str.encode("utf-8") + b"." + payload
    expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    if not any(hmac.compare_digest(expected, sig) for sig in v1_signatures):
        raise WebhookSignatureError("Invalid Stripe webhook signature")
    return True


def verify_twilio_signature(
    url: str,
    params: Mapping[str, str],
    signature_header: str,
    auth_token: str,
) -> bool:
    """Verify Twilio `X-Twilio-Signature` (HMAC-SHA1 base64 over URL + sorted params)."""
    if not auth_token:
        raise WebhookSignatureError("Twilio auth token is not configured")
    if not signature_header:
        raise WebhookSignatureError("Missing X-Twilio-Signature header")

    data = url + "".join(f"{key}{params[key]}" for key in sorted(params.keys()))
    digest = hmac.new(auth_token.encode("utf-8"), data.encode("utf-8"), hashlib.sha1).digest()
    expected = base64.b64encode(digest).decode("ascii")
    if not hmac.compare_digest(expected, signature_header):
        raise WebhookSignatureError("Invalid Twilio webhook signature")
    return True


def _resolve_secrets(
    secrets: WebhookSecrets | Mapping[WebhookSource, str] | Mapping[str, str] | None,
    github_secret: str,
    slack_secret: str,
    stripe_secret: str,
    twilio_auth_token: str,
) -> WebhookSecrets:
    if isinstance(secrets, WebhookSecrets):
        return WebhookSecrets(
            github=github_secret or secrets.github,
            slack=slack_secret or secrets.slack,
            stripe=stripe_secret or secrets.stripe,
            twilio=twilio_auth_token or secrets.twilio,
        )
    if secrets is not None:
        raw: dict[str, str] = {}
        for k, v in secrets.items():
            key_str = k.value if isinstance(k, WebhookSource) else str(k)
            raw[key_str.lower()] = v
        return WebhookSecrets(
            github=github_secret or raw.get("github", ""),
            slack=slack_secret or raw.get("slack", ""),
            stripe=stripe_secret or raw.get("stripe", ""),
            twilio=twilio_auth_token or raw.get("twilio", ""),
        )
    return WebhookSecrets(
        github=github_secret,
        slack=slack_secret,
        stripe=stripe_secret,
        twilio=twilio_auth_token,
    )


def _parse_json_object(body: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON webhook payload",
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Webhook payload must be a JSON object",
        )
    return {str(k): v for k, v in parsed.items()}


def _enqueue_webhook_event(
    queue: BackpressureQueue,
    event: WebhookEvent,
    *,
    extra: dict[str, Any] | None = None,
) -> Response:
    queued = QueuedEvent(
        event_id=event.event_id,
        source=event.source.value,
        tenant_id=event.tenant_id,
        event_type=event.event_type,
        dedup_key=f"{event.source.value}:{event.tenant_id}:{event.delivery_id}",
        payload=event.payload,
        metadata={
            "untrusted_external": "true",
            "verified": "true" if event.verified else "false",
            "delivery_id": event.delivery_id,
        },
    )
    result = queue.enqueue(queued)
    body: dict[str, Any] = {
        "status": result.status.value,
        "event_id": result.event.event_id,
        "stream_id": result.stream_id,
        "reason": result.reason,
        "source": event.source.value,
        "untrusted_external": True,
    }
    if extra:
        body.update(extra)

    if result.status == EnqueueStatus.ACCEPTED:
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=body)
    if result.status == EnqueueStatus.DUPLICATE:
        return JSONResponse(status_code=status.HTTP_200_OK, content=body)
    return JSONResponse(status_code=status.HTTP_429_TOO_MANY_REQUESTS, content=body)


def create_ingest_router(
    queue: BackpressureQueue,
    *,
    secrets: WebhookSecrets | Mapping[WebhookSource, str] | Mapping[str, str] | None = None,
    github_secret: str = "",
    slack_secret: str = "",
    stripe_secret: str = "",
    twilio_auth_token: str = "",
    tolerance_seconds: int = 300,
) -> APIRouter:
    """Build a FastAPI APIRouter verifying provider webhooks and queueing events."""
    resolved = _resolve_secrets(
        secrets,
        github_secret,
        slack_secret,
        stripe_secret,
        twilio_auth_token,
    )
    router = APIRouter(prefix="/webhooks", tags=["ingest"])

    @router.get("/health")
    async def ingest_health() -> dict[str, Any]:
        return {"status": "ok", "queue": queue.stats()}

    @router.post("/github")
    async def handle_github_webhook(request: Request) -> Response:
        body = await request.body()
        sig = request.headers.get("X-Hub-Signature-256", "")
        try:
            verify_github_signature(body, sig, resolved.github)
        except WebhookSignatureError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
            ) from exc

        payload = _parse_json_object(body)
        event_type = request.headers.get("X-GitHub-Event", "unknown")
        delivery_id = request.headers.get("X-GitHub-Delivery") or hashlib.sha256(body).hexdigest()
        tenant_id = request.headers.get("X-Tenant-Id", "default")
        event = WebhookEvent(
            source=WebhookSource.GITHUB,
            tenant_id=tenant_id,
            event_type=event_type,
            delivery_id=delivery_id,
            payload=payload,
            headers={
                "x-github-event": event_type,
                "x-github-delivery": delivery_id,
            },
        )
        return _enqueue_webhook_event(queue, event)

    @router.post("/slack")
    async def handle_slack_webhook(request: Request) -> Response:
        body = await request.body()
        timestamp = request.headers.get("X-Slack-Request-Timestamp", "")
        sig = request.headers.get("X-Slack-Signature", "")
        try:
            verify_slack_signature(
                body,
                timestamp,
                sig,
                resolved.slack,
                tolerance_seconds=tolerance_seconds,
            )
        except WebhookSignatureError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
            ) from exc

        payload = _parse_json_object(body)
        inner_event = payload.get("event")
        inner_type = (
            str(inner_event.get("type", ""))
            if isinstance(inner_event, dict)
            else ""
        )
        event_type = inner_type or str(payload.get("type", "slack_event"))
        delivery_id = str(
            payload.get("event_id")
            or f"{timestamp}:{hashlib.sha256(body).hexdigest()[:16]}"
        )
        tenant_id = request.headers.get("X-Tenant-Id") or str(payload.get("team_id", "default"))
        event = WebhookEvent(
            source=WebhookSource.SLACK,
            tenant_id=tenant_id,
            event_type=event_type,
            delivery_id=delivery_id,
            payload=payload,
            headers={"x-slack-request-timestamp": timestamp},
        )
        extra = (
            {"challenge": str(payload["challenge"])}
            if payload.get("type") == "url_verification" and "challenge" in payload
            else None
        )
        return _enqueue_webhook_event(queue, event, extra=extra)

    @router.post("/stripe")
    async def handle_stripe_webhook(request: Request) -> Response:
        body = await request.body()
        sig = request.headers.get("Stripe-Signature", "")
        try:
            verify_stripe_signature(
                body,
                sig,
                resolved.stripe,
                tolerance_seconds=tolerance_seconds,
            )
        except WebhookSignatureError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
            ) from exc

        payload = _parse_json_object(body)
        event_type = str(payload.get("type", "stripe_event"))
        delivery_id = str(payload.get("id") or hashlib.sha256(body).hexdigest())
        tenant_id = request.headers.get("X-Tenant-Id", "default")
        event = WebhookEvent(
            source=WebhookSource.STRIPE,
            tenant_id=tenant_id,
            event_type=event_type,
            delivery_id=delivery_id,
            payload=payload,
        )
        return _enqueue_webhook_event(queue, event)

    @router.post("/twilio")
    async def handle_twilio_webhook(request: Request) -> Response:
        form_data = await request.form()
        params: dict[str, str] = {
            str(k): v for k, v in form_data.multi_items() if isinstance(v, str)
        }
        sig = request.headers.get("X-Twilio-Signature", "")
        try:
            verify_twilio_signature(str(request.url), params, sig, resolved.twilio)
        except WebhookSignatureError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
            ) from exc

        delivery_id = (
            params.get("MessageSid")
            or params.get("CallSid")
            or hashlib.sha256(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()
        )
        event_type = params.get("SmsStatus") or params.get("CallStatus") or "twilio_event"
        tenant_id = request.headers.get("X-Tenant-Id", "default")
        event = WebhookEvent(
            source=WebhookSource.TWILIO,
            tenant_id=tenant_id,
            event_type=event_type,
            delivery_id=delivery_id,
            payload=dict(params),
        )
        return _enqueue_webhook_event(queue, event)

    return router


def create_ingest_app(
    queue: BackpressureQueue | None = None,
    *,
    secrets: WebhookSecrets | Mapping[WebhookSource, str] | Mapping[str, str] | None = None,
    github_secret: str = "",
    slack_secret: str = "",
    stripe_secret: str = "",
    twilio_auth_token: str = "",
    tolerance_seconds: int = 300,
) -> FastAPI:
    """Create a FastAPI application hosting the verified webhook ingest router."""
    resolved_queue = queue if queue is not None else BackpressureQueue()
    app = FastAPI(title="Verifiable Agent OS Webhook Ingest Gateway", version="0.7.0")
    app.state.queue = resolved_queue
    router = create_ingest_router(
        resolved_queue,
        secrets=secrets,
        github_secret=github_secret,
        slack_secret=slack_secret,
        stripe_secret=stripe_secret,
        twilio_auth_token=twilio_auth_token,
        tolerance_seconds=tolerance_seconds,
    )
    app.include_router(router)
    return app

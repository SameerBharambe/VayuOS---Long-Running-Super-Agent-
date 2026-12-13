"""Human-in-the-Loop (HITL) approval server with HMAC-SHA256 tokens and 5-card Radar."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field


class ApprovalTokenError(ValueError):
    """Raised when an approval token is invalid, tampered, expired, or mismatched."""


class ApprovalStatus(StrEnum):
    """Lifecycle states of an HITL approval request."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class SwipeDirection(StrEnum):
    """Allowed 5-card Radar swipe directions."""

    RIGHT = "right"
    UP = "up"
    LEFT = "left"


class SignalRecord(BaseModel):
    """Recorded Temporal-compatible signal dispatched by the HITL gateway."""

    model_config = ConfigDict(extra="forbid")

    signal_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    workflow_id: str
    signal_name: str
    payload: dict[str, Any] = Field(default_factory=dict)
    dispatched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SignalDispatcher(Protocol):
    """Protocol for dispatching signals to durable workflows (e.g., Temporal)."""

    def dispatch_signal(
        self,
        workflow_id: str,
        signal_name: str,
        payload: dict[str, Any],
    ) -> SignalRecord:
        """Dispatch a signal to a running workflow and return the recorded signal."""
        ...


class InMemorySignalDispatcher:
    """Thread-safe in-memory SignalDispatcher for testing and local orchestration."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[SignalRecord] = []

    def dispatch_signal(
        self,
        workflow_id: str,
        signal_name: str,
        payload: dict[str, Any],
    ) -> SignalRecord:
        """Record a dispatched signal under lock."""
        record = SignalRecord(
            workflow_id=workflow_id,
            signal_name=signal_name,
            payload=dict(payload),
        )
        with self._lock:
            self._records.append(record)
        return record

    @property
    def signals(self) -> list[SignalRecord]:
        """Return a snapshot of all dispatched signals."""
        with self._lock:
            return list(self._records)

    def get_for_workflow(self, workflow_id: str) -> list[SignalRecord]:
        """Return all signals dispatched to a given workflow_id."""
        with self._lock:
            return [rec for rec in self._records if rec.workflow_id == workflow_id]


class ApprovalRequest(BaseModel):
    """Inbound HITL approval request for a gated tool invocation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str
    session_id: str
    workflow_id: str
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    risk_tier: str = "high"
    summary_bullets: list[str] = Field(default_factory=list)
    nonce: str = Field(default_factory=lambda: secrets.token_hex(16))
    ttl_seconds: int = Field(default=300, ge=1, le=86400)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: ApprovalStatus = ApprovalStatus.PENDING


class ApprovalDecisionInput(BaseModel):
    """Operator decision payload posted to `/approvals/decide`."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    approved: bool
    decided_by: str = "operator"
    reason: str | None = None
    ttl_seconds: int | None = Field(default=None, ge=1, le=86400)


class ApprovalVerifyInput(BaseModel):
    """Payload posted to `/approvals/verify` to validate a signed token."""

    model_config = ConfigDict(extra="forbid")

    approval_token: str
    tenant_id: str | None = None
    session_id: str | None = None
    tool_name: str | None = None
    args: dict[str, Any] | None = None


class SignedApprovalResponse(BaseModel):
    """Response from `/approvals/decide` containing the signed approval token."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    tenant_id: str
    session_id: str
    workflow_id: str
    tool_name: str
    status: ApprovalStatus
    approved: bool
    approval_token: str | None = None
    nonce: str
    expires_at: int | None = None
    decided_by: str
    reason: str | None = None
    signal_record: SignalRecord | None = None


class SwipeDecision(BaseModel):
    """Operator swipe action on a weekly 5-card Radar card."""

    model_config = ConfigDict(extra="forbid")

    card_id: str
    direction: SwipeDirection
    operator_id: str = "operator"
    week_id: str = "current"
    note: str | None = None
    swiped_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SwipeRadarResponse(BaseModel):
    """Result returned by `/radar/swipe`."""

    model_config = ConfigDict(extra="forbid")

    card_id: str
    direction: SwipeDirection
    action: str
    week_id: str
    weekly_count: int
    remaining_cards: int
    signal_record: SignalRecord | None = None


def canonicalize_approval_payload(
    *,
    tenant_id: str,
    session_id: str,
    tool_name: str,
    args: dict[str, Any],
    nonce: str,
    expires_at: int,
) -> bytes:
    """Serialize the canonical approval claim set compatible with v7 HMAC binding."""
    payload: dict[str, Any] = {
        "t": tenant_id,
        "s": session_id,
        "tool": tool_name,
        "args": args,
        "n": nonce,
        "exp": expires_at,
    }
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def sign_approval_token(
    secret: str,
    *,
    tenant_id: str,
    session_id: str,
    tool_name: str,
    args: dict[str, Any],
    nonce: str,
    expires_at: int,
) -> str:
    """Issue an HMAC-SHA256 token bound to canonical tool-approval claims."""
    if not secret:
        raise ApprovalTokenError("Signing secret must be non-empty")
    canonical_bytes = canonicalize_approval_payload(
        tenant_id=tenant_id,
        session_id=session_id,
        tool_name=tool_name,
        args=args,
        nonce=nonce,
        expires_at=expires_at,
    )
    payload_b64 = base64.urlsafe_b64encode(canonical_bytes).decode("ascii").rstrip("=")
    sig_hex = hmac.new(secret.encode("utf-8"), canonical_bytes, hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig_hex}"


def verify_approval_token(
    secret: str,
    token: str,
    *,
    expected_tenant_id: str | None = None,
    expected_session_id: str | None = None,
    expected_tool_name: str | None = None,
    expected_args: dict[str, Any] | None = None,
    now: int | None = None,
) -> dict[str, Any]:
    """Verify HMAC-SHA256 signature, canonical encoding, expiry, and bound claims."""
    if not secret:
        raise ApprovalTokenError("Signing secret must be non-empty")
    if "." not in token:
        raise ApprovalTokenError("Malformed approval token format")

    payload_b64, sig_hex = token.split(".", 1)
    if not payload_b64 or not sig_hex:
        raise ApprovalTokenError("Malformed approval token segments")

    padding = "=" * ((-len(payload_b64)) % 4)
    try:
        raw_bytes = base64.urlsafe_b64decode(payload_b64 + padding)
    except (ValueError, binascii.Error) as exc:
        raise ApprovalTokenError("Invalid base64 encoding in approval token") from exc

    expected_sig = hmac.new(secret.encode("utf-8"), raw_bytes, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_sig, sig_hex):
        raise ApprovalTokenError("Invalid approval token HMAC signature")

    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApprovalTokenError("Invalid JSON payload in approval token") from exc

    if not isinstance(parsed, dict):
        raise ApprovalTokenError("Approval token claims must be a JSON object")

    required_keys = {"t", "s", "tool", "args", "n", "exp"}
    if set(parsed.keys()) != required_keys:
        raise ApprovalTokenError("Approval token missing or extra claim fields")

    tenant_id = parsed["t"]
    session_id = parsed["s"]
    tool_name = parsed["tool"]
    args = parsed["args"]
    nonce = parsed["n"]
    expires_at = parsed["exp"]

    if (
        not isinstance(tenant_id, str)
        or not isinstance(session_id, str)
        or not isinstance(tool_name, str)
        or not isinstance(nonce, str)
        or not isinstance(args, dict)
        or isinstance(expires_at, bool)
        or not isinstance(expires_at, int)
    ):
        raise ApprovalTokenError("Approval token claim types are invalid")

    re_canonical = canonicalize_approval_payload(
        tenant_id=tenant_id,
        session_id=session_id,
        tool_name=tool_name,
        args=args,
        nonce=nonce,
        expires_at=expires_at,
    )
    if re_canonical != raw_bytes:
        raise ApprovalTokenError("Approval token payload is not canonically encoded")

    current_ts = now if now is not None else int(time.time())
    if expires_at < current_ts:
        raise ApprovalTokenError("Approval token has expired")

    if expected_tenant_id is not None and tenant_id != expected_tenant_id:
        raise ApprovalTokenError("Approval token tenant_id mismatch")
    if expected_session_id is not None and session_id != expected_session_id:
        raise ApprovalTokenError("Approval token session_id mismatch")
    if expected_tool_name is not None and tool_name != expected_tool_name:
        raise ApprovalTokenError("Approval token tool_name mismatch")
    if expected_args is not None:
        bound_args = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        target_args = json.dumps(
            expected_args,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        if bound_args != target_args:
            raise ApprovalTokenError("Approval token args mismatch")

    return dict(parsed)


_DIRECTION_TO_ACTION: dict[SwipeDirection, str] = {
    SwipeDirection.RIGHT: "approved",
    SwipeDirection.UP: "escalated",
    SwipeDirection.LEFT: "rejected",
}


def create_hitl_app(
    *,
    signing_secret: str = "dev-hitl-signing-secret",
    signal_dispatcher: SignalDispatcher | None = None,
    max_weekly_radar_cards: int = 5,
    clock: Callable[[], int] | None = None,
) -> FastAPI:
    """Create the FastAPI HITL approval & 5-card Radar gateway."""
    if not signing_secret:
        raise ValueError("signing_secret must be non-empty")
    if max_weekly_radar_cards <= 0:
        raise ValueError("max_weekly_radar_cards must be positive")

    dispatcher: SignalDispatcher = (
        signal_dispatcher if signal_dispatcher is not None else InMemorySignalDispatcher()
    )
    time_fn: Callable[[], int] = clock or (lambda: int(time.time()))

    lock = threading.RLock()
    requests_by_id: dict[str, ApprovalRequest] = {}
    radar_swipes_by_week: dict[str, dict[str, SwipeDecision]] = {}

    app = FastAPI(title="Verifiable Agent OS HITL Server", version="0.7.0")
    app.state.dispatcher = dispatcher
    app.state.signing_secret = signing_secret

    @app.post("/approvals/request", status_code=status.HTTP_201_CREATED, response_model=ApprovalRequest)
    async def request_approval(req: ApprovalRequest) -> ApprovalRequest:
        with lock:
            if req.request_id in requests_by_id:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Approval request {req.request_id} already exists",
                )
            stored = req.model_copy(update={"status": ApprovalStatus.PENDING})
            requests_by_id[stored.request_id] = stored
            return stored

    @app.get("/approvals/{request_id}", response_model=ApprovalRequest)
    async def get_approval_request(request_id: str) -> ApprovalRequest:
        with lock:
            stored = requests_by_id.get(request_id)
            if stored is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Approval request {request_id} not found",
                )
            return stored

    @app.post("/approvals/decide", response_model=SignedApprovalResponse)
    async def decide_approval(decision: ApprovalDecisionInput) -> SignedApprovalResponse:
        with lock:
            req = requests_by_id.get(decision.request_id)
            if req is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Approval request {decision.request_id} not found",
                )
            if req.status != ApprovalStatus.PENDING:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Approval request {req.request_id} already decided ({req.status.value})",
                )

            if decision.approved:
                ttl = decision.ttl_seconds if decision.ttl_seconds is not None else req.ttl_seconds
                expires_at = time_fn() + ttl
                token = sign_approval_token(
                    signing_secret,
                    tenant_id=req.tenant_id,
                    session_id=req.session_id,
                    tool_name=req.tool_name,
                    args=req.args,
                    nonce=req.nonce,
                    expires_at=expires_at,
                )
                new_status = ApprovalStatus.APPROVED
                signal_payload: dict[str, Any] = {
                    "request_id": req.request_id,
                    "approved": True,
                    "approval_token": token,
                    "nonce": req.nonce,
                    "expires_at": expires_at,
                    "decided_by": decision.decided_by,
                    "reason": decision.reason,
                }
            else:
                expires_at = None
                token = None
                new_status = ApprovalStatus.REJECTED
                signal_payload = {
                    "request_id": req.request_id,
                    "approved": False,
                    "approval_token": None,
                    "nonce": req.nonce,
                    "expires_at": None,
                    "decided_by": decision.decided_by,
                    "reason": decision.reason,
                }

            requests_by_id[req.request_id] = req.model_copy(update={"status": new_status})
            signal_rec = dispatcher.dispatch_signal(
                req.workflow_id,
                "approval_decision",
                signal_payload,
            )
            response = SignedApprovalResponse(
                request_id=req.request_id,
                tenant_id=req.tenant_id,
                session_id=req.session_id,
                workflow_id=req.workflow_id,
                tool_name=req.tool_name,
                status=new_status,
                approved=decision.approved,
                approval_token=token,
                nonce=req.nonce,
                expires_at=expires_at,
                decided_by=decision.decided_by,
                reason=decision.reason,
                signal_record=signal_rec,
            )
            return response

    @app.post("/approvals/verify")
    async def verify_approval(body: ApprovalVerifyInput) -> dict[str, Any]:
        try:
            claims = verify_approval_token(
                signing_secret,
                body.approval_token,
                expected_tenant_id=body.tenant_id,
                expected_session_id=body.session_id,
                expected_tool_name=body.tool_name,
                expected_args=body.args,
                now=time_fn(),
            )
        except ApprovalTokenError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
            ) from exc
        return {"valid": True, "claims": claims}

    @app.post("/radar/swipe", response_model=SwipeRadarResponse)
    async def swipe_radar_card(decision: SwipeDecision) -> SwipeRadarResponse:
        with lock:
            week_bucket = radar_swipes_by_week.setdefault(decision.week_id, {})
            if decision.card_id not in week_bucket and len(week_bucket) >= max_weekly_radar_cards:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Weekly radar limit of {max_weekly_radar_cards} cards reached for week {decision.week_id}",
                )
            week_bucket[decision.card_id] = decision
            weekly_count = len(week_bucket)
            remaining = max(0, max_weekly_radar_cards - weekly_count)

            action = _DIRECTION_TO_ACTION[decision.direction]
            signal_rec = dispatcher.dispatch_signal(
                f"radar-{decision.week_id}",
                "radar_swipe",
                {
                    "card_id": decision.card_id,
                    "direction": decision.direction.value,
                    "action": action,
                    "operator_id": decision.operator_id,
                    "week_id": decision.week_id,
                    "note": decision.note,
                },
            )
            return SwipeRadarResponse(
                card_id=decision.card_id,
                direction=decision.direction,
                action=action,
                week_id=decision.week_id,
                weekly_count=weekly_count,
                remaining_cards=remaining,
                signal_record=signal_rec,
            )

    return app

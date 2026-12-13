"""HMAC-SHA256 signed client invite links and least-privilege `/portal` boundary middleware."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Final

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.base import RequestResponseEndpoint

INVITE_COOKIE_NAME: Final[str] = "vayuos_client_invite"

_ALLOWED_CLIENT_EXACT_PATHS: Final[frozenset[str]] = frozenset(
    {
        "/portal",
        "/portal/plan",
        "/portal/execute",
        "/portal/apps",
        "/portal/apps/connect",
        "/portal/llm/status",
        "/org/profiles",
        "/approvals/request",
        "/approvals/decide",
        "/approvals/verify",
        "/healthz",
    }
)
_ALLOWED_CLIENT_PREFIXES: Final[tuple[str, ...]] = (
    "/ui/customer_portal/",
    "/ui/brand.json",
    "/approvals/",
)


class InviteClaims(BaseModel):
    """Decoded claims bound inside an HMAC-SHA256 client invite token."""

    model_config = ConfigDict(extra="forbid")

    org_id: str = Field(min_length=1, max_length=64)
    label: str = Field(default="client-preview", min_length=1, max_length=80)
    nonce: str = Field(min_length=8)
    exp: int


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * ((4 - len(encoded) % 4) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def create_invite_token(
    org_id: str,
    signing_secret: str,
    *,
    ttl_hours: float = 24.0,
    label: str = "client-preview",
    now_epoch: float | None = None,
) -> tuple[str, InviteClaims]:
    """Create a compact URL-safe HMAC-SHA256 client invite token bound to one `org_id`."""
    clean_org = org_id.strip()
    if not clean_org:
        raise ValueError("org_id must not be empty")
    if ttl_hours <= 0:
        raise ValueError("ttl_hours must be > 0")

    current = int(time.time() if now_epoch is None else now_epoch)
    claims = InviteClaims(
        org_id=clean_org,
        label=label.strip() or "client-preview",
        nonce=secrets.token_hex(8),
        exp=current + int(ttl_hours * 3600),
    )
    payload_bytes = json.dumps(claims.model_dump(), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    sig = hmac.new(signing_secret.encode("utf-8"), payload_bytes, hashlib.sha256).digest()
    token = f"{_b64url_encode(payload_bytes)}.{_b64url_encode(sig)}"
    return token, claims


def verify_invite_token(
    token: str,
    signing_secret: str,
    *,
    now_epoch: float | None = None,
) -> InviteClaims:
    """Verify HMAC signature and expiry of a client invite token."""
    parts = token.strip().split(".")
    if len(parts) != 2:
        raise ValueError("Malformed invite token format")

    try:
        payload_bytes = _b64url_decode(parts[0])
        provided_sig = _b64url_decode(parts[1])
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Invalid invite token encoding") from exc

    expected_sig = hmac.new(
        signing_secret.encode("utf-8"), payload_bytes, hashlib.sha256
    ).digest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise ValueError("Invite token signature mismatch")

    try:
        claims = InviteClaims.model_validate_json(payload_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Corrupt invite claims") from exc

    current = time.time() if now_epoch is None else now_epoch
    if claims.exp < current:
        raise ValueError("Invite token has expired")
    return claims


def _is_client_allowed_path(path: str) -> bool:
    if path in _ALLOWED_CLIENT_EXACT_PATHS:
        return True
    return any(path.startswith(prefix) for prefix in _ALLOWED_CLIENT_PREFIXES)


def install_invite_middleware(app: FastAPI, *, signing_secret: str) -> None:
    """Enforce isolated `/portal` client access whenever a client invite token or cookie is active."""

    @app.middleware("http")
    async def client_invite_boundary(
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        invite_query = request.query_params.get("invite")
        invite_cookie = request.cookies.get(INVITE_COOKIE_NAME)
        require_invite = os.environ.get("VAYUOS_REQUIRE_INVITE", "").strip() == "1"
        client_only = os.environ.get("VAYUOS_CLIENT_ONLY", "").strip() == "1"

        active_claims: InviteClaims | None = None
        new_cookie_token: str | None = None

        if invite_query:
            try:
                active_claims = verify_invite_token(invite_query, signing_secret)
                new_cookie_token = invite_query
            except ValueError as exc:
                return JSONResponse(
                    status_code=403,
                    content={"detail": f"Invalid or expired client invite link: {exc}"},
                )
        elif invite_cookie:
            try:
                active_claims = verify_invite_token(invite_cookie, signing_secret)
            except ValueError:
                active_claims = None

        if require_invite and active_claims is None and request.url.path != "/healthz":
            return JSONResponse(
                status_code=403,
                content={"detail": "Private invite token required."},
            )

        if client_only and request.url.path == "/":
            return Response(status_code=307, headers={"Location": "/portal"})

        if client_only and not _is_client_allowed_path(request.url.path):
            return JSONResponse(
                status_code=403,
                content={"detail": "Not available on the customer portal."},
            )

        if active_claims is not None:
            request.state.invite_org_id = active_claims.org_id
            if not _is_client_allowed_path(request.url.path):
                return JSONResponse(
                    status_code=403,
                    content={
                        "detail": (
                            f"Client invite for '{active_claims.org_id}' is scoped strictly "
                            "to the Customer Portal."
                        )
                    },
                )

        response = await call_next(request)
        if new_cookie_token is not None:
            response.set_cookie(
                key=INVITE_COOKIE_NAME,
                value=new_cookie_token,
                httponly=True,
                samesite="lax",
                path="/",
            )
        return response

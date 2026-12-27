"""Local inference server hardening: loopback bind, bearer token, and Host validation."""

from __future__ import annotations

import hmac
import json
import os
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI
from pydantic import BaseModel, Field

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

Scope = dict[str, Any]
Message = dict[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class HeaderCheck(BaseModel):
    """Outcome of Host-header and bearer-token validation."""

    allowed: bool
    status_code: int
    reason: str


def assert_loopback_bind(bind_host: str) -> str:
    """Return the normalized host or raise ValueError if it is not a loopback address."""
    cleaned = bind_host.strip().lower()
    if cleaned not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Local inference servers must bind to a loopback address, got {bind_host!r}"
        )
    return cleaned


class LocalServerGuard(BaseModel):
    """Validates Host and Authorization headers for local-only model/API servers."""

    bearer_token: str = Field(min_length=16)
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")
    bind_host: str = "127.0.0.1"

    def model_post_init(self, __context: Any) -> None:
        """Reject non-loopback bind hosts at construction time."""
        self.bind_host = assert_loopback_bind(self.bind_host)

    def validate_headers(
        self, headers: Mapping[str, str], *, require_token: bool = True
    ) -> HeaderCheck:
        """Reject missing or foreign Host headers and missing or wrong bearer tokens."""
        lower = {key.lower(): value for key, value in headers.items()}
        host_header = lower.get("host", "").strip()
        if not host_header:
            return HeaderCheck(allowed=False, status_code=403, reason="Missing Host header.")
        parsed = urlsplit(f"//{host_header}")
        hostname = parsed.hostname.lower() if parsed.hostname else ""
        allowed_hosts = {h.strip().lower() for h in self.allowed_hosts}
        if hostname not in allowed_hosts:
            return HeaderCheck(
                allowed=False,
                status_code=403,
                reason="Host header not allowed (possible DNS rebinding).",
            )
        if not require_token:
            return HeaderCheck(allowed=True, status_code=200, reason="OK")

        auth_header = lower.get("authorization", "").strip()
        expected = f"Bearer {self.bearer_token}"
        if not hmac.compare_digest(auth_header, expected):
            return HeaderCheck(
                allowed=False,
                status_code=401,
                reason="Missing or invalid bearer token.",
            )
        return HeaderCheck(allowed=True, status_code=200, reason="OK")


class LocalGuardMiddleware:
    """ASGI middleware that enforces LocalServerGuard on local-only servers."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        guard: LocalServerGuard,
        exempt_paths: tuple[str, ...] = ("/healthz",),
    ) -> None:
        self.app = app
        self.guard = guard
        self.exempt_paths = exempt_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers", [])
        headers: dict[str, str] = {}
        for key, value in raw_headers:
            headers[key.decode("latin-1")] = value.decode("latin-1")

        path = str(scope.get("path", ""))
        check = self.guard.validate_headers(headers, require_token=path not in self.exempt_paths)
        if not check.allowed:
            body = json.dumps({"detail": check.reason}).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": check.status_code,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        await self.app(scope, receive, send)


_LOCAL_SERVER_EXEMPT_PATHS: tuple[str, ...] = ("/healthz",)


def install_local_server_guard(
    app: FastAPI,
    *,
    bearer_token: str | None = None,
    bind_host: str = "127.0.0.1",
    exempt_paths: tuple[str, ...] = _LOCAL_SERVER_EXEMPT_PATHS,
) -> LocalServerGuard | None:
    """Install loopback Host + bearer-token enforcement when a token is configured.

    The token comes from `bearer_token` or `VAYUOS_LOCAL_SERVER_TOKEN`. When neither is set,
    the app keeps its existing open local-development behavior.
    """
    raw_token = (
        bearer_token
        if bearer_token is not None
        else os.environ.get("VAYUOS_LOCAL_SERVER_TOKEN", "")
    )
    token = raw_token.strip()
    if not token:
        return None
    guard = LocalServerGuard(bearer_token=token, bind_host=bind_host)
    app.add_middleware(LocalGuardMiddleware, guard=guard, exempt_paths=exempt_paths)
    return guard

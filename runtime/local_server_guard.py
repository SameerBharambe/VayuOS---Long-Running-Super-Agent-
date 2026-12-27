"""Local inference server hardening: loopback bind, bearer token, and Host validation."""

from __future__ import annotations

import hmac
import json
import os
from collections.abc import Awaitable, Callable, Mapping
from http.cookies import SimpleCookie
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

from fastapi import FastAPI
from pydantic import BaseModel, Field

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
LOCAL_SESSION_COOKIE: str = "vayuos_local_session"
LOCAL_SESSION_MAX_AGE_SECONDS: int = 12 * 3600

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

    def session_cookie_value(self) -> str:
        """Derive the HttpOnly browser session cookie value from the bearer token."""
        return hmac.new(
            self.bearer_token.encode("utf-8"),
            b"vayuos-local-browser-session",
            "sha256",
        ).hexdigest()

    def validate_headers(
        self,
        headers: Mapping[str, str],
        *,
        require_token: bool = True,
    ) -> HeaderCheck:
        """Reject missing or foreign Host headers and missing or wrong bearer credentials.

        Browser sessions may authenticate with the HttpOnly session cookie issued by the
        one-time `?token=<bearer>` sign-in exchange, or with `Authorization: Bearer <token>`.
        """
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
        if hmac.compare_digest(auth_header, expected):
            return HeaderCheck(allowed=True, status_code=200, reason="OK")
        cookie_header = lower.get("cookie", "")
        if cookie_header:
            jar: SimpleCookie = SimpleCookie()
            try:
                jar.load(cookie_header)
            except Exception:  # noqa: BLE001
                jar = SimpleCookie()
            morsel = jar.get(LOCAL_SESSION_COOKIE)
            if morsel is not None and hmac.compare_digest(
                morsel.value, self.session_cookie_value()
            ):
                return HeaderCheck(allowed=True, status_code=200, reason="OK")
        return HeaderCheck(
            allowed=False,
            status_code=401,
            reason=(
                "Missing or invalid bearer token. API clients send "
                "Authorization: Bearer <token>. For browser access, open "
                "/admin?token=<token> once to set a session cookie."
            ),
        )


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
        method = str(scope.get("method", "GET")).upper()
        raw_query = scope.get("query_string", b"")
        query_text = raw_query.decode("latin-1") if isinstance(raw_query, bytes) else ""
        query = parse_qs(query_text, keep_blank_values=True)

        # Host validation always runs first, even for the browser sign-in exchange.
        host_check = self.guard.validate_headers(headers, require_token=False)
        if not host_check.allowed:
            await self._send_json(send, host_check.status_code, host_check.reason)
            return

        # One-time browser sign-in: `GET /admin?token=<bearer>` sets an HttpOnly
        # SameSite=Strict session cookie and redirects to the same path without the token.
        if method == "GET" and "token" in query and path not in self.exempt_paths:
            supplied = query.get("token", [""])[0]
            if not hmac.compare_digest(supplied, self.guard.bearer_token):
                await self._send_json(send, 401, "Invalid local server token.")
                return
            remaining = {k: v for k, v in query.items() if k != "token"}
            new_query = urlencode(remaining, doseq=True)
            location = path + (f"?{new_query}" if new_query else "")
            cookie = (
                f"{LOCAL_SESSION_COOKIE}={self.guard.session_cookie_value()}; "
                f"HttpOnly; SameSite=Strict; Path=/; Max-Age={LOCAL_SESSION_MAX_AGE_SECONDS}"
            )
            await send(
                {
                    "type": "http.response.start",
                    "status": 303,
                    "headers": [
                        (b"location", location.encode("latin-1")),
                        (b"set-cookie", cookie.encode("latin-1")),
                        (b"cache-control", b"no-store"),
                        (b"content-length", b"0"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return

        check = self.guard.validate_headers(headers, require_token=path not in self.exempt_paths)
        if not check.allowed:
            await self._send_json(send, check.status_code, check.reason)
            return

        await self.app(scope, receive, send)

    @staticmethod
    async def _send_json(send: Send, status_code: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"cache-control", b"no-store"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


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

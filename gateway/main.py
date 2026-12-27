"""Unified FastAPI OS entrypoint composing UI, HITL, Webhook Ingest, and Google A2A servers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from gateway.a2a_server import create_a2a_app
from gateway.api_v1 import create_api_v1_router
from gateway.hitl_server import SignalDispatcher, create_hitl_app
from gateway.invite_auth import install_invite_middleware
from ingest.backpressure_queue import BackpressureQueue
from ingest.webhook_gateway import WebhookSecrets, create_ingest_router
from runtime.local_server_guard import install_local_server_guard
from ui.ui_server import mount_ui_on_app


def create_os_app(
    *,
    signing_secret: str | None = None,
    dispatcher: SignalDispatcher | None = None,
    queue: BackpressureQueue | None = None,
    webhook_secrets: WebhookSecrets | None = None,
    ui_dir: Path | str | None = None,
    wiki_dir: Path | str | None = None,
    enable_x402: bool = False,
) -> FastAPI:
    """Create the unified Verifiable Agent OS FastAPI application."""
    resolved_secret = signing_secret or os.environ.get(
        "HITL_SIGNING_SECRET",
        "dev-change-in-prod-32bytes-minimum",
    )
    app = create_hitl_app(signing_secret=resolved_secret, signal_dispatcher=dispatcher)
    app.title = "Verifiable Agent OS (v7)"

    resolved_queue = queue if queue is not None else BackpressureQueue()
    resolved_webhooks = webhook_secrets or WebhookSecrets(
        github=os.environ.get("GITHUB_WEBHOOK_SECRET", "dev-github-secret"),
        slack=os.environ.get("SLACK_SIGNING_SECRET", "dev-slack-secret"),
        stripe=os.environ.get("STRIPE_WEBHOOK_SECRET", "dev-stripe-secret"),
        twilio=os.environ.get("TWILIO_AUTH_TOKEN", "dev-twilio-token"),
    )
    app.state.ingest_queue = resolved_queue
    app.include_router(create_ingest_router(resolved_queue, secrets=resolved_webhooks))

    a2a_app = create_a2a_app(enable_x402=enable_x402)
    app.include_router(a2a_app.router)
    app.state.agent_card = a2a_app.state.agent_card
    app.include_router(create_api_v1_router(signing_secret=resolved_secret))
    if (
        os.environ.get("VAYUOS_CLIENT_ONLY", "").strip() == "1"
        or os.environ.get("VAYUOS_ALLOW_EXPORTED_CLIENT", "").strip() == "1"
    ):
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type"],
        )
    install_invite_middleware(app, signing_secret=resolved_secret)
    install_local_server_guard(app)

    mount_ui_on_app(
        app,
        ui_dir=Path(ui_dir) if ui_dir is not None else None,
        wiki_dir=Path(wiki_dir) if wiki_dir is not None else None,
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.7.0",
            "release": "v1.0-rc1",
            "surfaces": ["/", "/portal", "/admin"],
            "planes": ["ingest", "hitl", "a2a", "ui"],
            "local_server_token_required": bool(
                os.environ.get("VAYUOS_LOCAL_SERVER_TOKEN", "").strip()
            ),
        }

    return app

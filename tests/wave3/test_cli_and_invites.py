"""Tests for `vayuos` CLI/SDK entrypoint and signed client invite links."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gateway.cli import collect_doctor_report, run_default_benchmark
from gateway.cli import main as cli_main
from gateway.invite_auth import create_invite_token, verify_invite_token
from gateway.main import create_os_app


def test_vayuos_cli_doctor_and_benchmark(capsys: object) -> None:
    """Verify CLI doctor and benchmark execute cleanly on local/client machines."""
    report = collect_doctor_report()
    assert report["brand"] == "VayuOS"
    assert report["ready_for_local_ui_demo"] is True

    exit_doc = cli_main(["doctor", "--json"])
    assert exit_doc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    parsed_doc = json.loads(captured.out)
    assert parsed_doc["brand"] == "VayuOS"

    bench = run_default_benchmark()
    assert bench["harness_lift_pct"] > 0.0
    exit_bench = cli_main(["benchmark", "--json"])
    assert exit_bench == 0


def test_signed_client_invite_token_locks_portal_and_blocks_internal_routes() -> None:
    """Verify signed `/portal?invite=...` sets cookie scoped to 1 org and blocks workspace/admin."""
    secret = "test-invite-signing-secret-32chars"
    app = create_os_app(signing_secret=secret)
    client = TestClient(app)

    create_res = client.post(
        "/api/v1/invites/create",
        json={"org_id": "beacon-ops", "ttl_hours": 12.0, "label": "beacon-reviewer"},
    )
    assert create_res.status_code == 200
    invite_path = create_res.json()["portal_path"]
    assert invite_path.startswith("/portal?invite=")

    # Tampered invite rejected cleanly.
    bad_res = client.get("/portal?invite=tampered.token")
    assert bad_res.status_code == 403

    # Expired token verification rejected cleanly.
    expired_tok, _ = create_invite_token(
        "beacon-ops",
        secret,
        ttl_hours=1.0,
        now_epoch=time.time() - 7200.0,
    )
    try:
        verify_invite_token(expired_tok, secret)
        raise AssertionError("Expected expired token to raise ValueError")
    except ValueError as exc:
        assert "expired" in str(exc).lower()

    # Valid invite opens Portal cleanly and issues scoped cookie.
    portal_res = client.get(invite_path)
    assert portal_res.status_code == 200
    assert "vayuos_client_invite" in portal_res.headers.get("set-cookie", "")

    # Subsequent calls with cookie only see their invited org profile (`beacon-ops`).
    profiles_res = client.get("/org/profiles")
    assert profiles_res.status_code == 200
    profiles_data = profiles_res.json()
    assert profiles_data["locked_org_id"] == "beacon-ops"
    assert [p["org_id"] for p in profiles_data["profiles"]] == ["beacon-ops"]

    # External client invite holders cannot open builder workspace, admin console, or `/api/v1/*`.
    assert client.get("/workspace").status_code == 403
    assert client.get("/admin").status_code == 403
    assert client.post("/api/v1/compliance/erase", json={"tenant_id": "x"}).status_code == 403
    assert client.get("/workspace/files").status_code == 403

    # Client approval decision endpoints remain functional for their portal session.
    req_res = client.post(
        "/approvals/request",
        json={
            "request_id": "invite-req-1",
            "tenant_id": "beacon-ops",
            "session_id": "portal-web",
            "workflow_id": "wf-invite-1",
            "tool_name": "monday.update_timeline",
            "args": {"title": "Shift Q1 milestone"},
            "summary_bullets": ["a", "b", "c", "d", "e"],
        },
    )
    assert req_res.status_code == 201


def test_client_only_mode_blocks_all_backend_and_operator_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `VAYUOS_CLIENT_ONLY=1` lets anyone use `/portal` while blocking internal sides."""
    monkeypatch.setenv("VAYUOS_CLIENT_ONLY", "1")
    app = create_os_app(signing_secret="test-client-only-secret-32bytes")
    client = TestClient(app)

    # Root redirects directly to customer `/portal`.
    root_res = client.get("/", follow_redirects=False)
    assert root_res.status_code == 307
    assert root_res.headers["location"] == "/portal"

    # Any individual can use `/portal`, `/portal/apps`, and `/portal/plan` freely.
    assert client.get("/portal").status_code == 200
    assert client.get("/portal/apps").status_code == 200
    assert (
        client.post(
            "/portal/plan",
            json={"goal": "Build a personal habit tracker web app with daily summary"},
        ).status_code
        == 200
    )

    # All internal developer, operator, and system APIs are blocked strictly.
    assert client.get("/workspace").status_code == 403
    assert client.get("/admin").status_code == 403
    assert client.get("/workspace/files").status_code == 403
    assert client.get("/api/v1/directory").status_code == 403
    assert client.post("/api/v1/compliance/erase", json={"tenant_id": "x"}).status_code == 403


def test_export_standalone_client_html_has_zero_backend_code_or_secrets(tmp_path: Path) -> None:
    """Verify `vayuos export-client` writes 1 portable HTML file with zero secrets or dev routes."""
    out_file = tmp_path / "VayuOS-Client.html"
    rc = cli_main(
        [
            "export-client",
            "--output",
            str(out_file),
            "--server-url",
            "https://portal.example.com",
        ]
    )
    assert rc == 0
    assert out_file.is_file()
    content = out_file.read_text(encoding="utf-8")
    assert "What would you like to do?" in content
    assert 'data-theme="dark"' in content
    assert "https://portal.example.com" in content
    assert "/ui/customer_portal/portal.js" not in content
    for forbidden in ("/workspace", "/admin", "GROQ_API_KEY", "gsk_", "PolicyEngine"):
        assert forbidden not in content

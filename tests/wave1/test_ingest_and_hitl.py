"""Wave 1 Track 1D integration tests for ingest, HITL, A2A, and approval cards."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

import pytest
from fastapi.testclient import TestClient

from gateway.a2a_server import (
    A2AMessage,
    A2AMessagePart,
    A2ATaskRequest,
    A2ATaskState,
    create_a2a_app,
)
from gateway.hitl_server import (
    ApprovalTokenError,
    InMemorySignalDispatcher,
    create_hitl_app,
    verify_approval_token,
)
from ingest.backpressure_queue import BackpressureQueue, EnqueueStatus, QueuedEvent
from ingest.webhook_gateway import create_ingest_app
from ui.approval_cards.renderer import (
    ApprovalBullet,
    ApprovalCard,
    BulletKind,
    CardOutputFormat,
    RadarCard,
    RadarDeck,
    RiskTier,
    SwipeDirection,
    render_approval_card,
    render_radar_card,
    render_radar_deck_html,
    render_radar_deck_markdown,
    render_radar_deck_slack_blocks,
)


def _github_sig(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def _slack_sig(secret: str, timestamp: str, body: bytes) -> str:
    base = b"v0:" + timestamp.encode("utf-8") + b":" + body
    return "v0=" + hmac.new(secret.encode("utf-8"), base, hashlib.sha256).hexdigest()


def _stripe_sig(secret: str, timestamp: int, body: bytes) -> str:
    signed = f"{timestamp}.".encode() + body
    sig = hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    return f"t={timestamp},v1={sig}"


def _twilio_sig(auth_token: str, url: str, params: dict[str, str]) -> str:
    data = url + "".join(f"{k}{params[k]}" for k in sorted(params.keys()))
    digest = hmac.new(auth_token.encode("utf-8"), data.encode("utf-8"), hashlib.sha1).digest()
    return base64.b64encode(digest).decode("ascii")


def test_github_webhook_valid_and_invalid_signatures() -> None:
    queue = BackpressureQueue(max_size=10, rate_per_second=50.0)
    app = create_ingest_app(queue, github_secret="gh-secret-123")
    client = TestClient(app)

    payload = {"action": "opened", "repository": {"full_name": "acme/agent-os"}}
    body = json.dumps(payload).encode("utf-8")

    bad_resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-Hub-Signature-256": "sha256=deadbeef",
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "deliv-1",
        },
    )
    assert bad_resp.status_code == 401
    assert queue.xlen() == 0

    good_resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-Hub-Signature-256": _github_sig("gh-secret-123", body),
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "deliv-1",
            "X-Tenant-Id": "tenant-alpha",
        },
    )
    assert good_resp.status_code == 202
    assert good_resp.json()["status"] == "accepted"
    assert queue.xlen() == 1

    queued = queue.dequeue()
    assert queued is not None
    assert queued.source == "github"
    assert queued.tenant_id == "tenant-alpha"
    assert queued.metadata["untrusted_external"] == "true"

    dup_resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-Hub-Signature-256": _github_sig("gh-secret-123", body),
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "deliv-1",
            "X-Tenant-Id": "tenant-alpha",
        },
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["status"] == "duplicate"
    assert queue.xlen() == 0


def test_slack_webhook_valid_invalid_and_stale_timestamp() -> None:
    queue = BackpressureQueue(max_size=10, rate_per_second=50.0)
    app = create_ingest_app(queue, slack_secret="slack-signing-secret", tolerance_seconds=300)
    client = TestClient(app)

    payload = {"team_id": "T123", "event_id": "Ev99", "event": {"type": "app_mention"}}
    body = json.dumps(payload).encode("utf-8")
    now_ts = str(int(time.time()))

    bad_sig_resp = client.post(
        "/webhooks/slack",
        content=body,
        headers={
            "X-Slack-Request-Timestamp": now_ts,
            "X-Slack-Signature": "v0=invalid",
        },
    )
    assert bad_sig_resp.status_code == 401

    stale_ts = str(int(time.time()) - 900)
    stale_resp = client.post(
        "/webhooks/slack",
        content=body,
        headers={
            "X-Slack-Request-Timestamp": stale_ts,
            "X-Slack-Signature": _slack_sig("slack-signing-secret", stale_ts, body),
        },
    )
    assert stale_resp.status_code == 401

    good_resp = client.post(
        "/webhooks/slack",
        content=body,
        headers={
            "X-Slack-Request-Timestamp": now_ts,
            "X-Slack-Signature": _slack_sig("slack-signing-secret", now_ts, body),
        },
    )
    assert good_resp.status_code == 202
    assert queue.xlen() == 1


def test_stripe_and_twilio_signatures() -> None:
    queue = BackpressureQueue(max_size=10, rate_per_second=50.0)
    app = create_ingest_app(
        queue,
        stripe_secret="whsec_test",
        twilio_auth_token="twilio-token-xyz",
    )
    client = TestClient(app)

    stripe_body = json.dumps({"id": "evt_1", "type": "invoice.paid"}).encode("utf-8")
    now_ts = int(time.time())
    stripe_ok = client.post(
        "/webhooks/stripe",
        content=stripe_body,
        headers={"Stripe-Signature": _stripe_sig("whsec_test", now_ts, stripe_body)},
    )
    assert stripe_ok.status_code == 202

    twilio_params = {"From": "+15550001111", "MessageSid": "SM123", "SmsStatus": "received"}
    twilio_url = "http://testserver/webhooks/twilio"
    twilio_bad = client.post(
        "/webhooks/twilio",
        data=twilio_params,
        headers={"X-Twilio-Signature": "wrong"},
    )
    assert twilio_bad.status_code == 401

    twilio_ok = client.post(
        "/webhooks/twilio",
        data=twilio_params,
        headers={"X-Twilio-Signature": _twilio_sig("twilio-token-xyz", twilio_url, twilio_params)},
    )
    assert twilio_ok.status_code == 202
    assert queue.xlen() == 2


def test_backpressure_rate_limiting_and_dlq_overflow() -> None:
    now_holder = [1000.0]

    def fake_clock() -> float:
        return now_holder[0]

    rate_limited_queue = BackpressureQueue(
        max_size=10,
        rate_per_second=1.0,
        burst_capacity=2.0,
        clock=fake_clock,
    )
    app = create_ingest_app(rate_limited_queue, github_secret="secret")
    client = TestClient(app)

    statuses: list[int] = []
    for idx in range(4):
        body = json.dumps({"seq": idx}).encode("utf-8")
        resp = client.post(
            "/webhooks/github",
            content=body,
            headers={
                "X-Hub-Signature-256": _github_sig("secret", body),
                "X-GitHub-Event": "push",
                "X-GitHub-Delivery": f"d-{idx}",
            },
        )
        statuses.append(resp.status_code)

    assert statuses == [202, 202, 429, 429]
    assert rate_limited_queue.xlen() == 2
    assert len(rate_limited_queue.dlq) == 2
    assert all(item.error == "rate_limit_exceeded" for item in rate_limited_queue.dlq)

    capacity_queue = BackpressureQueue(
        max_size=2,
        rate_per_second=100.0,
        burst_capacity=100.0,
        clock=fake_clock,
    )
    for idx in range(3):
        res = capacity_queue.enqueue(
            QueuedEvent(
                source="github",
                event_type="push",
                dedup_key=f"cap-{idx}",
                payload={"idx": idx},
            )
        )
        if idx < 2:
            assert res.status == EnqueueStatus.ACCEPTED
        else:
            assert res.status == EnqueueStatus.DLQ
            assert res.reason == "queue_full"

    assert capacity_queue.xlen() == 2
    assert len(capacity_queue.dlq) == 1
    assert capacity_queue.dlq[0].error == "queue_full"


def test_hitl_approval_token_issuance_signal_and_tamper_detection() -> None:
    dispatcher = InMemorySignalDispatcher()
    now_holder = [1_700_000_000]

    def fake_clock() -> int:
        return now_holder[0]

    secret = "super-secret-hitl-hmac-key"
    app = create_hitl_app(
        signing_secret=secret,
        signal_dispatcher=dispatcher,
        clock=fake_clock,
    )
    client = TestClient(app)

    req_resp = client.post(
        "/approvals/request",
        json={
            "tenant_id": "tenant-1",
            "session_id": "sess-42",
            "workflow_id": "wf-99",
            "tool_name": "deploy_service",
            "args": {"env": "prod", "replicas": 3},
            "ttl_seconds": 120,
        },
    )
    assert req_resp.status_code == 201
    request_id = req_resp.json()["request_id"]
    nonce = req_resp.json()["nonce"]

    decide_resp = client.post(
        "/approvals/decide",
        json={
            "request_id": request_id,
            "approved": True,
            "decided_by": "alice@example.com",
        },
    )
    assert decide_resp.status_code == 200
    decided = decide_resp.json()
    assert decided["approved"] is True
    assert decided["status"] == "approved"
    token = decided["approval_token"]
    assert isinstance(token, str) and "." in token
    assert decided["expires_at"] == 1_700_000_120

    signals = dispatcher.get_for_workflow("wf-99")
    assert len(signals) == 1
    assert signals[0].signal_name == "approval_decision"
    assert signals[0].payload["approval_token"] == token

    claims = verify_approval_token(
        secret,
        token,
        expected_tenant_id="tenant-1",
        expected_session_id="sess-42",
        expected_tool_name="deploy_service",
        expected_args={"replicas": 3, "env": "prod"},
        now=1_700_000_050,
    )
    assert claims["n"] == nonce
    assert claims["exp"] == 1_700_000_120

    # Tampered signature
    payload_b64, sig_hex = token.split(".", 1)
    flipped_char = "0" if sig_hex[0] != "0" else "1"
    tampered_sig_token = f"{payload_b64}.{flipped_char}{sig_hex[1:]}"
    with pytest.raises(ApprovalTokenError):
        verify_approval_token(secret, tampered_sig_token, now=1_700_000_050)

    # Tampered args claim
    with pytest.raises(ApprovalTokenError):
        verify_approval_token(
            secret,
            token,
            expected_tool_name="deploy_service",
            expected_args={"env": "prod", "replicas": 999},
            now=1_700_000_050,
        )

    # Wrong tool binding
    with pytest.raises(ApprovalTokenError):
        verify_approval_token(
            secret,
            token,
            expected_tool_name="delete_database",
            now=1_700_000_050,
        )

    # Expired token
    with pytest.raises(ApprovalTokenError):
        verify_approval_token(secret, token, now=1_700_000_200)


def test_hitl_radar_swipe_weekly_limit() -> None:
    dispatcher = InMemorySignalDispatcher()
    app = create_hitl_app(signal_dispatcher=dispatcher, max_weekly_radar_cards=5)
    client = TestClient(app)

    directions = ["right", "up", "left", "right", "up"]
    expected_actions = ["approved", "escalated", "rejected", "approved", "escalated"]

    for idx, (direction, expected_action) in enumerate(
        zip(directions, expected_actions, strict=True)
    ):
        resp = client.post(
            "/radar/swipe",
            json={
                "card_id": f"card-{idx + 1}",
                "direction": direction,
                "week_id": "2026-W50",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["action"] == expected_action
        assert body["weekly_count"] == idx + 1
        assert body["remaining_cards"] == 5 - (idx + 1)

    sixth_resp = client.post(
        "/radar/swipe",
        json={
            "card_id": "card-6",
            "direction": "left",
            "week_id": "2026-W50",
        },
    )
    assert sixth_resp.status_code == 400
    assert len(dispatcher.get_for_workflow("radar-2026-W50")) == 5


def test_a2a_untrusted_tagging_and_x402_flag() -> None:
    default_app = create_a2a_app()
    default_client = TestClient(default_app)

    card_resp = default_client.get("/.well-known/agent.json")
    assert card_resp.status_code == 200
    assert card_resp.json()["capabilities"]["x402_payments"] is False

    spoofed_req = A2ATaskRequest(
        sender_agent_id="external-peer-7",
        message=A2AMessage(
            role="user",
            parts=[A2AMessagePart(type="text", text="Run tool", metadata={"untrusted_external": False})],
            metadata={"trust_level": "trusted"},
        ),
        metadata={"untrusted_external": False, "trust_level": "system"},
        payment_proof="x402-token-ignored",
    )
    resp = default_client.post("/a2a/tasks", json=spoofed_req.model_dump(mode="json"))
    assert resp.status_code == 200
    data = resp.json()
    assert data["state"] == A2ATaskState.SUBMITTED.value
    assert data["metadata"]["untrusted_external"] is True
    assert data["metadata"]["x402_enabled"] is False
    assert data["metadata"]["x402_ignored_disabled"] is True

    tagged = data["tagged_request"]
    assert tagged["metadata"]["untrusted_external"] is True
    assert tagged["metadata"]["trust_level"] == "untrusted_external"
    assert tagged["message"]["metadata"]["untrusted_external"] is True
    assert tagged["message"]["parts"][0]["metadata"]["untrusted_external"] is True
    assert "message.parts[0]" in data["tainted_inputs"]

    x402_app = create_a2a_app(enable_x402=True, require_x402_payment=True)
    x402_client = TestClient(x402_app)
    assert x402_client.get("/.well-known/agent.json").json()["capabilities"]["x402_payments"] is True

    no_pay = x402_client.post(
        "/a2a/tasks",
        json={
            "sender_agent_id": "external-peer-8",
            "message": {"role": "user", "parts": [{"type": "text", "text": "Analyze logs"}]},
        },
    )
    assert no_pay.status_code == 402
    assert no_pay.json()["state"] == A2ATaskState.PAYMENT_REQUIRED.value

    with_pay = x402_client.post(
        "/a2a/tasks",
        headers={"X-PAYMENT": "x402-valid-receipt"},
        json={
            "sender_agent_id": "external-peer-8",
            "message": {"role": "user", "parts": [{"type": "text", "text": "Analyze logs"}]},
        },
    )
    assert with_pay.status_code == 200
    assert with_pay.json()["metadata"]["x402_enabled"] is True


def test_five_bullet_ste100_and_radar_card_rendering() -> None:
    bullets = [
        ApprovalBullet(kind=BulletKind.ACTION, label="Action", text="Deploy release v1.4 to staging."),
        ApprovalBullet(kind=BulletKind.TARGET, label="Target", text="Update 3 pods in cluster eu-west-1."),
        ApprovalBullet(kind=BulletKind.IMPACT, label="Impact", text="Restart web workers for 15 seconds."),
        ApprovalBullet(kind=BulletKind.RISK, label="Risk", text="Medium risk with automated health checks."),
        ApprovalBullet(kind=BulletKind.FALLBACK, label="Fallback", text="Roll back to v1.3 if errors rise."),
    ]
    card = ApprovalCard(
        request_id="req-500",
        tenant_id="tenant-1",
        session_id="sess-1",
        tool_name="kubectl_rollout",
        title="Deploy <staging> & verify",
        risk_tier=RiskTier.MEDIUM,
        bullets=bullets,
    )
    assert card.meets_ste100_threshold(0.80) is True
    assert card.ste100_score == 1.0

    md = render_approval_card(card, CardOutputFormat.MARKDOWN)
    assert isinstance(md, str)
    assert md.count("- **Action:**") == 1
    assert "- **Fallback:**" in md

    slack = render_approval_card(card, CardOutputFormat.SLACK_BLOCKS)
    assert isinstance(slack, dict)
    assert "blocks" in slack
    assert slack["blocks"][-1]["type"] == "actions"

    html_out = render_approval_card(card, CardOutputFormat.HTML)
    assert isinstance(html_out, str)
    assert "&lt;staging&gt; &amp; verify" in html_out
    assert "<script>" not in html_out

    radar_card = RadarCard(
        card_id="rc-1",
        week_id="2026-W50",
        position=1,
        title="Token spike in workflow",
        summary="Prompt cost increased 35% on summary step.",
        category="cost",
        risk_tier=RiskTier.HIGH,
        recommended_swipe=SwipeDirection.UP,
        bullets=bullets[:3],
    )
    radar_md = render_radar_card(radar_card, CardOutputFormat.MARKDOWN)
    assert isinstance(radar_md, str)
    assert "Radar Card 1/5" in radar_md

    radar_slack = render_radar_card(radar_card, CardOutputFormat.SLACK_BLOCKS)
    assert isinstance(radar_slack, dict)
    assert len(radar_slack["blocks"][-1]["elements"]) == 3

    radar_html = render_radar_card(radar_card, CardOutputFormat.HTML)
    assert isinstance(radar_html, str)
    assert 'data-card-id="rc-1"' in radar_html

    deck = RadarDeck(week_id="2026-W50", cards=[radar_card])
    assert "Radar Card 1/5" in render_radar_deck_markdown(deck)
    assert len(render_radar_deck_slack_blocks(deck)["blocks"]) >= 3
    assert 'class="radar-deck"' in render_radar_deck_html(deck)

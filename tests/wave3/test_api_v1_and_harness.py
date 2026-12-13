"""Tests for `/api/v1/*` unified OS directory routes, ECC/workspace skill files, and Harness A/B Benchmarker."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from eval.harness_benchmark import (
    HarnessProfile,
    HarnessRunResult,
    evaluate_harness_matrix,
)
from gateway.main import create_os_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ecc_and_workspace_skills_exist_on_disk_cleanly() -> None:
    """Verify vendored ECC skills/hooks and workspace `.agents/skills` files exist cleanly."""
    ecc_skills = list((REPO_ROOT / "vendor" / "ecc" / "skills").glob("*.md"))
    assert len(ecc_skills) >= 4
    assert (REPO_ROOT / "vendor" / "ecc" / "hooks" / "session_start_cap.json").is_file()

    agent_skills = list((REPO_ROOT / ".agents" / "skills").glob("*/SKILL.md"))
    assert len(agent_skills) >= 4


def test_harness_benchmark_quantifies_lift_and_token_reduction() -> None:
    """Verify full VayuOS harness benchmark outscores bare model with positive token reduction."""
    runs = [
        HarnessRunResult(
            task_id="t1",
            model_alias="claude-sonnet-4-6",
            harness_profile=HarnessProfile.BARE_MODEL,
            passed=False,
            tokens_used=20_000,
            latency_ms=4000.0,
            cost_usd=0.06,
        ),
        HarnessRunResult(
            task_id="t2",
            model_alias="claude-sonnet-4-6",
            harness_profile=HarnessProfile.BARE_MODEL,
            passed=True,
            tokens_used=16_000,
            latency_ms=3400.0,
            cost_usd=0.05,
        ),
        HarnessRunResult(
            task_id="t1",
            model_alias="claude-sonnet-4-6",
            harness_profile=HarnessProfile.FULL_VAYUOS_HARNESS,
            passed=True,
            tokens_used=8_000,
            latency_ms=2100.0,
            cost_usd=0.02,
            used_lsp_semantics=True,
            used_headroom_compression=True,
            used_ecc_subagents=True,
            used_reflexion_loop_breaker=True,
        ),
        HarnessRunResult(
            task_id="t2",
            model_alias="claude-sonnet-4-6",
            harness_profile=HarnessProfile.FULL_VAYUOS_HARNESS,
            passed=True,
            tokens_used=7_000,
            latency_ms=1900.0,
            cost_usd=0.018,
            used_lsp_semantics=True,
            used_headroom_compression=True,
            used_ecc_subagents=True,
            used_reflexion_loop_breaker=True,
        ),
    ]
    report = evaluate_harness_matrix(runs)
    assert report.winning_harness_profile == HarnessProfile.FULL_VAYUOS_HARNESS
    assert report.winning_pass_rate == 1.0
    assert report.harness_lift_pct == 50.0
    assert report.token_reduction_pct > 50.0


def test_gateway_api_v1_directory_and_subsystems_end_to_end() -> None:
    """Verify every runtime/policy/eval/compliance/billing subsystem is mounted in `create_os_app`."""
    client = TestClient(create_os_app())

    dir_res = client.get("/api/v1/directory")
    assert dir_res.status_code == 200
    dir_data = dir_res.json()
    assert dir_data["brand"] == "VayuOS"
    assert len(dir_data["skills"]["vendor_ecc"]) >= 5
    assert len(dir_data["skills"]["workspace_skills"]) >= 4

    ok_spawn = client.post(
        "/api/v1/agents/spawn",
        json={
            "tenant_id": "acme-finance",
            "user_id": "u-1",
            "session_id": "sess-1",
            "oauth_scopes": ["quickbooks.read", "stripe.draft"],
            "agent_name": "ap-checker",
            "requested_tools": ["quickbooks.read"],
        },
    )
    assert ok_spawn.status_code == 200
    assert ok_spawn.json()["granted_tools"] == ["quickbooks.read"]

    bad_spawn = client.post(
        "/api/v1/agents/spawn",
        json={
            "tenant_id": "acme-finance",
            "user_id": "u-1",
            "session_id": "sess-1",
            "oauth_scopes": ["quickbooks.read"],
            "agent_name": "escalated",
            "requested_tools": ["stripe.wire_funds"],
        },
    )
    assert bad_spawn.status_code == 403

    spec_res = client.post(
        "/api/v1/specs/compile",
        json={
            "domain_id": "finance_ap",
            "plain_english_goal": "Check unpaid vendor invoices cleanly.",
            "connected_tools": ["quickbooks.list_invoices", "stripe.stage_draft"],
            "owner_handle": "@sameer",
        },
    )
    assert spec_res.status_code == 200
    assert len(spec_res.json()["ste100_contract_bullets"]) == 5

    blocked_policy = client.post(
        "/api/v1/policy/evaluate",
        json={
            "tool_name": "stripe.transfer",
            "privileged_fields": ["recipient_iban"],
            "external_args": {"recipient_iban": "EVIL-999"},
            "human_approved": False,
        },
    )
    assert blocked_policy.status_code == 200
    assert blocked_policy.json()["allowed"] is False
    assert blocked_policy.json()["status"] == "blocked_by_policy"

    route_res = client.post(
        "/api/v1/router/evaluate",
        json={"task_id": "t-1", "calibrated_confidence": 0.94, "token_count": 1200},
    )
    assert route_res.status_code == 200

    erase_res = client.post("/api/v1/compliance/erase", json={"tenant_id": "acme-test"})
    assert erase_res.status_code == 200
    assert erase_res.json()["verified_zero_remaining"] is True

    bill_res = client.post(
        "/api/v1/billing/record",
        json={
            "tenant_id": "acme-finance",
            "agent_id": "ap-checker",
            "run_id": "run-1",
            "outcome_type": "invoice_reconciled",
            "tokens_used": 900,
            "usd_cost": 0.002,
            "outcome_value_usd": 12.0,
        },
    )
    assert bill_res.status_code == 200

    bench_res = client.post("/api/v1/harness/benchmark", json={})
    assert bench_res.status_code == 200
    assert bench_res.json()["harness_lift_pct"] > 0.0

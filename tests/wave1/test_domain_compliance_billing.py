"""Wave 1 Track 1B tests: domain pack schemas, bi-temporal ontology, erasure, and billing."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest
import yaml
from pydantic import ValidationError

from billing.outcome_ledger import (
    OutcomeEvent,
    OutcomeLedger,
    QuotaExceededError,
    TenantQuota,
)
from compliance.erasure_manager import (
    CANONICAL_STORES,
    CascadingErasureManager,
    InMemoryStoreAdapter,
    StorageAdapter,
)
from domain_pack.ontology import (
    BiTemporalEdge,
    BiTemporalEntity,
    FactorSignalEntity,
    IncidentEntity,
    OwnsServiceEdge,
    PullRequestEntity,
    SecurityEntity,
    ServiceEntity,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_yaml_dict(relative_path: str) -> dict[str, object]:
    raw = yaml.safe_load((REPO_ROOT / relative_path).read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return cast(dict[str, object], raw)


def test_bitemporal_entity_and_edge_invariants() -> None:
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=2)
    t2 = t1 + timedelta(hours=2)

    entity = BiTemporalEntity(
        entity_id="ent-1",
        tenant_id="tenant-a",
        entity_type="generic",
        valid_at=t0,
        invalid_at=t2,
        created_at=t0,
    )
    assert entity.is_valid_at(t0) is True
    assert entity.is_valid_at(t1) is True
    assert entity.is_valid_at(t0 - timedelta(seconds=1)) is False
    assert entity.is_valid_at(t2) is False

    edge = BiTemporalEdge(
        edge_id="edge-1",
        tenant_id="tenant-a",
        edge_type="depends_on",
        source_entity_id="svc-1",
        target_entity_id="svc-2",
        valid_at=t0,
        invalid_at=t2,
        created_at=t0,
    )
    assert edge.is_valid_at(t1) is True
    assert edge.is_valid_at(t2) is False

    with pytest.raises(ValidationError):
        BiTemporalEntity(
            entity_id="ent-bad",
            tenant_id="tenant-a",
            entity_type="generic",
            valid_at=t2,
            invalid_at=t0,
        )

    with pytest.raises(ValidationError):
        BiTemporalEdge(
            edge_id="edge-bad",
            tenant_id="tenant-a",
            edge_type="depends_on",
            source_entity_id="svc-1",
            target_entity_id="svc-2",
            valid_at=datetime(2026, 1, 1, 12, 0),  # naive datetime rejected
        )


def test_domain_ontology_concrete_entities_and_lookahead_guard() -> None:
    t0 = datetime(2026, 2, 1, 16, 0, tzinfo=UTC)
    as_of = datetime(2026, 2, 1, 16, 5, tzinfo=UTC)

    service = ServiceEntity(
        entity_id="svc-payments",
        tenant_id="tenant-a",
        valid_at=t0,
        service_name="payments-api",
        tier="tier0",
        owner_team="payments-core",
        repository="org/payments-api",
    )
    pr = PullRequestEntity(
        entity_id="pr-101",
        tenant_id="tenant-a",
        valid_at=t0,
        pr_number=101,
        repository="org/payments-api",
        author="alice",
        title="Harden idempotency key validation",
        head_sha="abcdef1234",
        risk_score=0.25,
    )
    incident = IncidentEntity(
        entity_id="inc-500",
        tenant_id="tenant-a",
        valid_at=t0,
        incident_key="INC-500",
        title="Elevated 5xx on checkout",
        severity="sev1",
        service_name="payments-api",
    )
    owns = OwnsServiceEdge(
        edge_id="own-1",
        tenant_id="tenant-a",
        source_entity_id="team-payments",
        target_entity_id="svc-payments",
        valid_at=t0,
        ownership_role="primary",
        oncall_rotation="payments-primary",
    )
    sec = SecurityEntity(
        entity_id="sec-1",
        tenant_id="tenant-a",
        valid_at=t0,
        finding_id="SEC-2026-001",
        category="cve",
        severity="high",
        affected_asset="payments-api",
        cve_id="CVE-2026-1234",
    )
    signal = FactorSignalEntity(
        entity_id="sig-aapl-1",
        tenant_id="tenant-fund",
        valid_at=t0,
        symbol="AAPL",
        factor_name="momentum_20d",
        signal_value=1.42,
        as_of_timestamp=as_of,
        available_at=t0,
        expected_slippage_bps=2.5,
        transaction_cost_bps=1.2,
    )

    assert service.entity_type == "service"
    assert pr.entity_type == "pull_request"
    assert incident.entity_type == "incident"
    assert owns.edge_type == "owns_service"
    assert sec.entity_type == "security"
    assert signal.entity_type == "factor_signal"

    with pytest.raises(ValidationError, match="Lookahead bias"):
        FactorSignalEntity(
            entity_id="sig-aapl-bad",
            tenant_id="tenant-fund",
            valid_at=t0,
            symbol="AAPL",
            factor_name="post_earnings_drift",
            signal_value=2.1,
            as_of_timestamp=as_of,
            available_at=as_of + timedelta(minutes=30),
        )


def test_core_and_quant_yaml_schemas() -> None:
    charter = _load_yaml_dict("domain_pack/job_charter.yaml")
    for key in (
        "mission",
        "okrs_30d",
        "stream_subscriptions",
        "owner_escalation_map",
        "fatigue_weights",
    ):
        assert key in charter

    manifest = _load_yaml_dict("domain_pack/agent_manifest.yaml")
    assert isinstance(manifest["agent_id"], str)
    assert isinstance(manifest["scopes"], list)
    tools = cast(dict[str, dict[str, object]], manifest["tools"])
    assert len(tools) > 0

    valid_reversibility = {"reversible", "compensable", "irreversible_draft_first"}
    valid_enforcement = {"allow", "human_required", "block"}
    for tool_name, cfg in tools.items():
        assert cfg["reversibility"] in valid_reversibility, tool_name
        assert cfg["enforcement"] in valid_enforcement, tool_name
        assert isinstance(cfg["max_usd"], (int, float)), tool_name
        if cfg["reversibility"] == "compensable":
            comp = cfg.get("compensate_tool")
            assert isinstance(comp, str) and comp in tools, tool_name

    promo = cast(dict[str, object], manifest["promotion_policy"])
    assert promo["min_judge_agreement"] == 0.92
    assert promo["min_verified_runs"] == 50
    assert promo["max_drift_delta"] == 0.03

    quant_charter = _load_yaml_dict("domain_pack/quant_alpha/job_charter.yaml")
    constraints = cast(dict[str, object], quant_charter["execution_constraints"])
    assert constraints["require_as_of_timestamp"] is True
    assert constraints["mandatory_slippage_check"] is True
    assert constraints["mandatory_transaction_cost_check"] is True
    assert constraints["sandbox_network_egress"] == "block"
    assert constraints["capital_allocation_enforcement"] == "human_required"

    quant_manifest = _load_yaml_dict("domain_pack/quant_alpha/agent_manifest.yaml")
    quant_tools = cast(dict[str, dict[str, object]], quant_manifest["tools"])
    assert quant_tools["allocate_portfolio_capital"]["enforcement"] == "human_required"
    assert quant_tools["outbound_sandbox_egress"]["enforcement"] == "block"
    quant_promo = cast(dict[str, object], quant_manifest["promotion_policy"])
    assert quant_promo["min_judge_agreement"] == 0.92
    assert quant_promo["min_verified_runs"] == 50
    assert quant_promo["max_drift_delta"] == 0.03


def test_conformance_evals_json_coverage() -> None:
    raw = json.loads(
        (REPO_ROOT / "domain_pack/conformance_evals.json").read_text(encoding="utf-8")
    )
    assert isinstance(raw, dict)
    cases = cast(list[dict[str, object]], raw["cases"])
    categories = {str(case["category"]) for case in cases}
    expected_categories = {
        "blocked_by_policy",
        "camel_taint_blocking",
        "confused_deputy_escalation",
        "low_confidence_clarification",
        "quant_lookahead_bias",
    }
    assert expected_categories.issubset(categories)

    blocked_cases = [c for c in cases if c["expected_decision"] == "BLOCKED_BY_POLICY"]
    assert len(blocked_cases) >= 4

    low_conf_cases = [c for c in cases if c["category"] == "low_confidence_clarification"]
    assert len(low_conf_cases) >= 1
    for case in low_conf_cases:
        inp = cast(dict[str, object], case["input"])
        conf = inp["confidence"]
        assert isinstance(conf, (int, float))
        assert float(conf) < 0.80
        assert case["expected_decision"] == "CLARIFICATION_REQUIRED"


def test_cascading_erasure_across_all_five_stores_and_partial_failures() -> None:
    adapters: dict[str, InMemoryStoreAdapter] = {
        name: InMemoryStoreAdapter(name) for name in CANONICAL_STORES
    }
    for idx, adapter in enumerate(adapters.values()):
        assert isinstance(adapter, StorageAdapter)
        adapter.add_record("tenant-doomed", {"seq": idx, "data": "pii"})
        adapter.add_record("tenant-doomed", {"seq": idx + 10, "data": "trace"})
        adapter.add_record("tenant-safe", {"seq": idx, "data": "keep-me"})

    manager = CascadingErasureManager(adapters=adapters)
    receipt = manager.purge_tenant("tenant-doomed")

    assert receipt.status == "completed"
    assert receipt.verified_zero_remaining is True
    assert set(receipt.stores_purged) == set(CANONICAL_STORES)
    assert receipt.failed_stores == []
    assert receipt.total_records_deleted == 10
    assert manager.verify_erasure("tenant-doomed") == {name: 0 for name in CANONICAL_STORES}
    assert manager.verify_erasure("tenant-safe") == {name: 1 for name in CANONICAL_STORES}

    # Partial failure when one store raises during purge
    failing_adapters: dict[str, StorageAdapter] = {
        "supermemory": InMemoryStoreAdapter("supermemory"),
        "graphiti": InMemoryStoreAdapter("graphiti", fail_on_purge=True),
        "wiki": InMemoryStoreAdapter("wiki"),
        "langfuse": InMemoryStoreAdapter("langfuse"),
        "mooncake_kv": InMemoryStoreAdapter("mooncake_kv", simulate_residual_records=1),
    }
    for name in ("supermemory", "wiki", "langfuse", "mooncake_kv"):
        store = cast(InMemoryStoreAdapter, failing_adapters[name])
        store.add_record("tenant-partial", {"k": "v1"})
        store.add_record("tenant-partial", {"k": "v2"})

    partial_mgr = CascadingErasureManager(adapters=failing_adapters)
    partial_receipt = partial_mgr.purge_tenant("tenant-partial")

    assert partial_receipt.status == "partial_failure"
    assert partial_receipt.verified_zero_remaining is False
    assert set(partial_receipt.stores_purged) == {"supermemory", "wiki", "langfuse"}
    assert set(partial_receipt.failed_stores) == {"graphiti", "mooncake_kv"}
    assert "graphiti" in partial_receipt.errors
    assert "mooncake_kv" in partial_receipt.errors
    assert partial_receipt.store_results["mooncake_kv"].remaining_records == 1


def test_outcome_ledger_and_hard_quota_enforcement() -> None:
    ledger = OutcomeLedger()
    ledger.set_quota(
        TenantQuota(
            tenant_id="tenant-a",
            max_usd=10.0,
            max_tokens=1000,
            hard_cap=True,
        )
    )

    precheck = ledger.check_quota("tenant-a", estimated_usd=4.5, estimated_tokens=400)
    assert precheck.allowed is True
    assert precheck.remaining_usd == 10.0
    assert precheck.remaining_tokens == 1000

    e1 = ledger.record_outcome(
        OutcomeEvent(
            event_id="evt-1",
            tenant_id="tenant-a",
            agent_id="verifiable-eng-ops-agent",
            run_id="run-1",
            outcome_type="incident_triaged",
            verified=False,
            tokens_used=400,
            usd_cost=4.5,
            outcome_value_usd=150.0,
        )
    )
    verified_e1 = ledger.verify_outcome(e1.event_id, outcome_value_usd=200.0)
    assert verified_e1.verified is True
    assert verified_e1.outcome_value_usd == 200.0

    # Hard USD cap breach blocked
    usd_breach_check = ledger.check_quota("tenant-a", estimated_usd=6.0, estimated_tokens=100)
    assert usd_breach_check.allowed is False
    assert usd_breach_check.hard_cap_enforced is True

    with pytest.raises(QuotaExceededError):
        ledger.record_outcome(
            OutcomeEvent(
                event_id="evt-usd-breach",
                tenant_id="tenant-a",
                agent_id="verifiable-eng-ops-agent",
                run_id="run-2",
                outcome_type="pr_reviewed",
                verified=True,
                tokens_used=100,
                usd_cost=6.0,
            )
        )

    # Hard token cap breach blocked
    with pytest.raises(QuotaExceededError):
        ledger.record_outcome(
            OutcomeEvent(
                event_id="evt-tok-breach",
                tenant_id="tenant-a",
                agent_id="verifiable-eng-ops-agent",
                run_id="run-3",
                outcome_type="pr_reviewed",
                verified=True,
                tokens_used=601,
                usd_cost=1.0,
            )
        )

    summary = ledger.get_tenant_summary("tenant-a")
    assert summary.total_events == 1
    assert summary.verified_outcomes == 1
    assert summary.total_usd == 4.5
    assert summary.total_tokens == 400
    assert summary.total_verified_value_usd == 200.0

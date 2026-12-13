"""Wave 1 Track 1E tests for runtime control plane components."""

from __future__ import annotations

from dataclasses import is_dataclass

import pytest

from runtime.agent_factory import (
    AgentFactory,
    AgentSpawnRequest,
    CreatorSession,
    PrivilegeEscalationError,
)
from runtime.confidence_gate import ConfidenceGate, max_sentence_word_count
from runtime.idempotency_guard import (
    IdempotencyGuard,
    InMemoryLockBackend,
    LockAcquisitionError,
    LockBackend,
)
from runtime.model_capabilities import (
    HOSTED_API_PROVIDERS,
    SELF_HOSTED_PROVIDERS,
    DecodingMode,
    DefaultHealthProbe,
    HealthProbe,
    ModelCapabilityRouter,
    ModelProfile,
    NoHealthyModelError,
)
from runtime.spec_compiler import CompiledDomainPack, SpecCompiler


def test_confidence_gate_halts_below_threshold_with_ste100_questions() -> None:
    gate = ConfidenceGate(threshold=0.80)

    decision = gate.evaluate(
        calibrated_confidence=0.64,
        blast_radius="low",
        action_name="update customer invoice",
        context={"target": "invoice #1042"},
    )

    assert decision.halted is True
    assert decision.allowed is False
    assert 2 <= len(decision.questions) <= 3
    for req in decision.questions:
        assert max_sentence_word_count(req.question) <= 20
        assert req.question.endswith("?")


def test_confidence_gate_halts_on_medium_or_high_blast_radius_unless_overridden() -> None:
    gate = ConfidenceGate(threshold=0.80)

    medium_decision = gate.evaluate(
        calibrated_confidence=0.92,
        blast_radius="medium",
        action_name="bulk refund",
    )
    assert medium_decision.halted is True
    assert medium_decision.allowed is False
    assert 2 <= len(medium_decision.questions) <= 3
    for req in medium_decision.questions:
        assert max_sentence_word_count(req.question) <= 20

    high_override = gate.evaluate(
        calibrated_confidence=0.92,
        blast_radius="high",
        action_name="bulk refund",
        explicit_override=True,
    )
    assert high_override.halted is False
    assert high_override.allowed is True
    assert high_override.override_applied is True
    assert high_override.questions == []

    low_pass = gate.evaluate(calibrated_confidence=0.80, blast_radius="low")
    assert low_pass.halted is False
    assert low_pass.allowed is True


def test_idempotency_guard_deterministic_key_duplicate_block_and_ttl_expiry() -> None:
    current_time = [100.0]

    def fake_clock() -> float:
        return current_time[0]

    backend = InMemoryLockBackend(clock=fake_clock)
    assert isinstance(backend, LockBackend)
    guard = IdempotencyGuard(backend=backend, default_ttl_seconds=10.0)

    key_a = guard.compute_lock_key("tenant-1", "wire_funds", {"amount": 250, "currency": "USD"})
    key_b = guard.compute_lock_key("tenant-1", "wire_funds", {"currency": "USD", "amount": 250})
    assert key_a == key_b
    assert len(key_a) == 64

    writes = 0

    def external_write() -> str:
        nonlocal writes
        writes += 1
        return f"tx-{writes}"

    result = guard.execute_once(
        "tenant-1",
        "wire_funds",
        {"amount": 250, "currency": "USD"},
        external_write,
        ttl_seconds=5.0,
    )
    assert result == "tx-1"
    assert writes == 1

    with pytest.raises(LockAcquisitionError):
        guard.execute_once(
            "tenant-1",
            "wire_funds",
            {"currency": "USD", "amount": 250},
            external_write,
            ttl_seconds=5.0,
        )
    assert writes == 1

    # Advance clock past TTL; lock expires and write may proceed.
    current_time[0] = 105.1
    result_after_ttl = guard.execute_once(
        "tenant-1",
        "wire_funds",
        {"amount": 250, "currency": "USD"},
        external_write,
        ttl_seconds=5.0,
    )
    assert result_after_ttl == "tx-2"
    assert writes == 2


def test_idempotency_guard_release_allows_reacquire() -> None:
    guard = IdempotencyGuard(default_ttl_seconds=30.0)
    payload = {"invoice_id": "inv-99"}

    handle = guard.acquire("tenant-2", "close_invoice", payload)
    assert guard.is_locked("tenant-2", "close_invoice", payload) is True

    with pytest.raises(LockAcquisitionError):
        guard.acquire("tenant-2", "close_invoice", payload)

    assert guard.release(handle) is True
    assert guard.is_locked("tenant-2", "close_invoice", payload) is False
    reacquired = guard.acquire("tenant-2", "close_invoice", payload)
    assert guard.release(reacquired) is True


def test_spec_compiler_outputs_four_files_and_five_ste100_bullets() -> None:
    assert is_dataclass(CompiledDomainPack)

    pack = SpecCompiler.compile_intent(
        domain_id="accounts_payable",
        plain_english_goal="Reconcile vendor invoices and prepare payment approvals.",
        connected_tools=["read_invoices", "update_ledger_entry", "send_vendor_payment"],
        owner_handle="@finance-lead",
        max_auto_dollar_limit=75.0,
    )

    files = pack.to_files_dict()
    assert set(files.keys()) == {
        "job_charter.yaml",
        "agent_manifest.yaml",
        "ontology_spec.yaml",
        "conformance_evals.yaml",
    }
    yaml_files = pack.to_yaml_files()
    assert set(yaml_files.keys()) == set(files.keys())

    tools_by_name = {entry["name"]: entry for entry in pack.agent_manifest["tools"]}
    assert tools_by_name["read_invoices"]["mutating"] is False
    assert tools_by_name["read_invoices"]["approval_policy"] == "auto_allowed"

    assert tools_by_name["update_ledger_entry"]["mutating"] is True
    assert tools_by_name["update_ledger_entry"]["approval_policy"] == "human_required"

    assert tools_by_name["send_vendor_payment"]["mutating"] is True
    assert tools_by_name["send_vendor_payment"]["approval_policy"] == "human_required"
    assert tools_by_name["send_vendor_payment"]["irreversible_draft_first"] is True

    assert pack.job_charter["max_auto_dollar_limit"] == 75.0
    assert len(pack.conformance_evals["cases"]) >= 3
    assert len(pack.ste100_contract_bullets) == 5
    for bullet in pack.ste100_contract_bullets:
        assert bullet.startswith("Agent ")
        assert max_sentence_word_count(bullet) <= 20


def test_agent_factory_enforces_oauth_scopes_ttl_depth_and_hawcx() -> None:
    factory = AgentFactory(high_spend_threshold=100.0)
    creator = CreatorSession(
        tenant_id="tenant-acme",
        user_id="usr-42",
        session_id="mcp-sess-999",
        oauth_scopes=frozenset({"read_orders", "create_draft"}),
        hawcx_device_verified=False,
    )
    assert creator.mcp_session_header == {"Mcp-Session-Id": "mcp-sess-999"}

    valid_spec = factory.spawn(
        creator,
        AgentSpawnRequest(
            agent_name="order-helper",
            requested_tools=["read_orders", "create_draft"],
            ttl_hours=48.0,
            max_depth=2,
            dollar_ceiling=50.0,
        ),
    )
    assert valid_spec.granted_tools == ["read_orders", "create_draft"]
    assert valid_spec.mcp_session_id == "mcp-sess-999"
    assert valid_spec.ttl_hours == 48.0
    assert valid_spec.max_depth == 2

    with pytest.raises(PrivilegeEscalationError) as exc_info:
        factory.spawn(
            creator,
            AgentSpawnRequest(
                agent_name="escalated-helper",
                requested_tools=["read_orders", "wire_transfer"],
                ttl_hours=12.0,
                max_depth=1,
            ),
        )
    assert "wire_transfer" in exc_info.value.out_of_scope_tools

    with pytest.raises(ValueError):
        factory.spawn(
            creator,
            AgentSpawnRequest(
                agent_name="too-long-ttl",
                requested_tools=["read_orders"],
                ttl_hours=169.0,
            ),
        )

    with pytest.raises(ValueError):
        factory.spawn(
            creator,
            AgentSpawnRequest(
                agent_name="too-deep",
                requested_tools=["read_orders"],
                max_depth=3,
            ),
        )

    with pytest.raises(PrivilegeEscalationError):
        factory.spawn(
            creator,
            AgentSpawnRequest(
                agent_name="high-spend-unverified",
                requested_tools=["read_orders"],
                dollar_ceiling=500.0,
            ),
        )

    verified_creator = creator.model_copy(update={"hawcx_device_verified": True})
    high_spend_spec = factory.spawn(
        verified_creator,
        AgentSpawnRequest(
            agent_name="high-spend-verified",
            requested_tools=["read_orders"],
            dollar_ceiling=500.0,
        ),
    )
    assert high_spend_spec.hawcx_verified is True
    assert high_spend_spec.dollar_ceiling == 500.0


def test_model_capability_router_decoding_modes_and_failover() -> None:
    for provider in SELF_HOSTED_PROVIDERS:
        assert ModelCapabilityRouter.select_decoding_mode(provider) is DecodingMode.XGRAMMAR_FSM
    for provider in HOSTED_API_PROVIDERS:
        assert (
            ModelCapabilityRouter.select_decoding_mode(provider)
            is DecodingMode.STRICT_JSON_SCHEMA
        )

    sglang = ModelProfile(
        model_id="qwen2.5-72b",
        provider="self-hosted-sglang",
        endpoint="http://sglang.internal:30000/health",
        tier=1,
    )
    vllm = ModelProfile(
        model_id="llama-3.3-70b",
        provider="vllm",
        endpoint="http://vllm.internal:8000/health",
        tier=2,
    )
    anthropic = ModelProfile(
        model_id="claude-sonnet-4",
        provider="anthropic",
        endpoint="https://api.anthropic.com/v1/messages",
        tier=3,
    )

    probe = DefaultHealthProbe(unhealthy_endpoints=[sglang.endpoint, vllm.endpoint])
    assert isinstance(probe, HealthProbe)
    router = ModelCapabilityRouter(profiles=[sglang, vllm, anthropic], health_probe=probe)

    failover_plan = router.route(preferred_provider="self-hosted-sglang")
    assert failover_plan.selected_profile.model_id == "claude-sonnet-4"
    assert failover_plan.decoding_mode is DecodingMode.STRICT_JSON_SCHEMA
    assert failover_plan.fallback_used is True
    assert failover_plan.attempted_models == ["qwen2.5-72b", "llama-3.3-70b", "claude-sonnet-4"]
    assert failover_plan.decoding_kwargs["strict_json_schema"] is True

    probe.set_health(sglang.endpoint, True)
    primary_plan = router.route(preferred_provider="self-hosted-sglang")
    assert primary_plan.selected_profile.model_id == "qwen2.5-72b"
    assert primary_plan.decoding_mode is DecodingMode.XGRAMMAR_FSM
    assert primary_plan.fallback_used is False
    assert primary_plan.decoding_kwargs["guided_decoding_backend"] == "xgrammar"

    probe.set_health(sglang.endpoint, False)
    probe.set_health(anthropic.endpoint, False)
    with pytest.raises(NoHealthyModelError):
        router.route()

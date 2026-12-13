"""Tests for StreamWatcher (<5 ms, $0) and VerifiedRouter (skill bypass, logprob, loop break)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from runtime.confidence_gate import ConfidenceGate
from runtime.model_capabilities import DefaultHealthProbe, ModelCapabilityRouter, ModelProfile
from runtime.stream_watcher import StreamAction, StreamEvent, StreamWatcher
from runtime.verified_router import (
    RoutingTier,
    SkillNotReadyError,
    SkillRegistry,
    TaskSignals,
    VerifiedRouter,
)


def _sample_charter() -> dict[str, Any]:
    return {
        "mission": "Guard CI pipelines, database reliability, and security advisories.",
        "subscriptions": [
            "ci pipeline failure regression",
            "database latency outage replica",
            "security vulnerability cve advisory",
        ],
    }


def test_stream_watcher_silent_pass_and_fatigue_savings() -> None:
    watcher = StreamWatcher(charter_data=_sample_charter())
    event = StreamEvent(
        event_id="evt-chitchat-1",
        source="slack",
        channel="random",
        text="Anyone want tacos or coffee in the kitchen today?",
    )

    decision = watcher.triage(event)

    assert decision.action is StreamAction.SILENT_PASS
    assert decision.similarity_score < 0.25
    assert decision.fatigue_saved_notifications == 1
    assert decision.estimated_cost_usd == 0.0
    assert decision.latency_ms < 5.0


def test_stream_watcher_ten_percent_shadow_audit_is_deterministic() -> None:
    watcher = StreamWatcher(charter_data=_sample_charter(), shadow_audit_rate=0.10)
    audited_ids: list[str] = []

    for idx in range(200):
        decision = watcher.triage(
            StreamEvent(
                event_id=f"noise-{idx}",
                text="Good morning team, happy Friday!",
            )
        )
        assert decision.action is StreamAction.SILENT_PASS
        if decision.shadow_audit:
            audited_ids.append(decision.event_id)

    assert 10 <= len(audited_ids) <= 35

    replay = StreamWatcher(charter_data=_sample_charter(), shadow_audit_rate=0.10)
    replayed_ids = [
        f"noise-{idx}"
        for idx in range(200)
        if replay.triage(
            StreamEvent(event_id=f"noise-{idx}", text="Good morning team, happy Friday!")
        ).shadow_audit
    ]
    assert replayed_ids == audited_ids

    stats = watcher.stats()
    assert stats["total_events"] == 200
    assert stats["silent_pass_count"] == 200
    assert stats["fatigue_saved_notifications"] == 200
    assert stats["shadow_audit_count"] == len(audited_ids)


def test_stream_watcher_urgency_and_yaml_charter_loading(tmp_path: Path) -> None:
    charter_file = tmp_path / "job_charter.yaml"
    charter_file.write_text(
        "mission: Monitor database migrations and ci pipeline health.\n"
        "subscriptions:\n"
        "  - database migration schema change\n"
        "  - ci pipeline build verification\n",
        encoding="utf-8",
    )
    watcher = StreamWatcher(charter_path=charter_file)

    urgent = watcher.triage(
        StreamEvent(event_id="evt-sev0", text="SEV-0 production service down right now!")
    )
    assert urgent.action is StreamAction.INVESTIGATE
    assert "critical_incident" in urgent.urgency_matched
    assert urgent.fatigue_saved_notifications == 0
    assert urgent.latency_ms < 5.0

    question = watcher.triage(
        StreamEvent(
            event_id="evt-reply",
            text="@agent please review this database migration schema change?",
        )
    )
    assert question.action is StreamAction.REPLY
    assert question.similarity_score >= 0.25


def test_verified_router_compiled_skill_bypass() -> None:
    registry = SkillRegistry(default_min_repeats=3)
    registry.register(
        "format-imports",
        lambda payload: {"formatted": True, "file": payload.get("file")},
        repeat_count=2,
    )
    router = VerifiedRouter(skill_registry=registry)

    with pytest.raises(SkillNotReadyError):
        registry.execute("format-imports", {"file": "app.py"})

    not_ready_decision = router.route(
        TaskSignals(
            task_id="task-skill-2",
            skill_id="format-imports",
            skill_payload={"file": "app.py"},
        )
    )
    assert not_ready_decision.tier is RoutingTier.TIER_1A_FAST_API
    assert not_ready_decision.skill_result is None

    registry.record_pattern("format-imports")
    ready_decision = router.route(
        TaskSignals(
            task_id="task-skill-3",
            skill_id="format-imports",
            skill_payload={"file": "app.py"},
        )
    )
    assert ready_decision.tier is RoutingTier.TIER_1A_SKILL
    assert ready_decision.estimated_cost_usd == 0.0
    assert ready_decision.estimated_latency_ms == 0.0
    assert ready_decision.skill_result is not None
    assert ready_decision.skill_result.output == {"formatted": True, "file": "app.py"}


def test_verified_router_rule_fast_and_long_horizon_tiers() -> None:
    router = VerifiedRouter()

    rule_decision = router.route(TaskSignals(task_id="t-rule", rule_matched=True))
    assert rule_decision.tier is RoutingTier.TIER_0_RULE
    assert rule_decision.estimated_cost_usd == 0.0
    assert rule_decision.estimated_latency_ms == 0.0

    fast_decision = router.route(TaskSignals(task_id="t-fast", token_count=1200, multi_file=False))
    assert fast_decision.tier is RoutingTier.TIER_1A_FAST_API
    assert fast_decision.capability_plan is not None
    assert fast_decision.capability_plan.selected_profile.provider == "groq"

    long_decision = router.route(TaskSignals(task_id="t-long", token_count=64_000, multi_file=True))
    assert long_decision.tier is RoutingTier.TIER_1B_LONG_HORIZON
    assert long_decision.capability_plan is not None
    assert long_decision.capability_plan.selected_profile.provider == "gemini"


def test_verified_router_logprob_and_confidence_escalation() -> None:
    router = VerifiedRouter(confidence_gate=ConfidenceGate(threshold=0.80))

    low_logprob = router.route(
        TaskSignals(
            task_id="t-logprob",
            logprob_margin=0.34,
            calibrated_confidence=0.92,
            blast_radius="low",
        )
    )
    assert low_logprob.tier is RoutingTier.TIER_2_FRONTIER
    assert low_logprob.escalated is True
    assert low_logprob.halted is False
    assert low_logprob.gate_decision.allowed is True

    low_conf = router.route(
        TaskSignals(
            task_id="t-conf",
            logprob_margin=0.70,
            calibrated_confidence=0.65,
            blast_radius="low",
        )
    )
    assert low_conf.tier is RoutingTier.TIER_2_FRONTIER
    assert low_conf.escalated is True
    assert low_conf.halted is True
    assert low_conf.gate_decision.halted is True
    assert len(low_conf.gate_decision.questions) >= 2


def test_verified_router_two_failure_loop_breaker_and_health_failover() -> None:
    probe = DefaultHealthProbe(unhealthy_endpoints=["https://primary.invalid"])
    cap_router = ModelCapabilityRouter(
        profiles=[
            ModelProfile(
                model_id="primary-groq",
                provider="groq",
                endpoint="https://primary.invalid",
                tier=1,
            ),
            ModelProfile(
                model_id="backup-anthropic",
                provider="anthropic",
                endpoint="https://backup.valid",
                tier=2,
            ),
        ],
        health_probe=probe,
    )
    router = VerifiedRouter(capability_router=cap_router)

    single_failure = router.route(
        TaskSignals(task_id="t-fail-1", consecutive_test_failures=1, logprob_margin=0.80)
    )
    assert single_failure.trigger_loop_break is False
    assert single_failure.halted is False
    assert single_failure.capability_plan is not None
    assert single_failure.capability_plan.fallback_used is True
    assert single_failure.capability_plan.selected_profile.model_id == "backup-anthropic"

    second_failure = router.route(
        TaskSignals(
            task_id="t-fail-2",
            action_name="patch router",
            consecutive_test_failures=2,
        )
    )
    assert second_failure.trigger_loop_break is True
    assert second_failure.halted is True
    assert second_failure.tier is RoutingTier.TIER_2_FRONTIER
    assert second_failure.gate_decision.halted is True
    assert second_failure.saga_rollback is not None
    assert second_failure.saga_rollback.action == "rollback_branch"
    assert second_failure.saga_rollback.branch_id == "saga/t-fail-2"
    assert second_failure.reflexion_note is not None
    assert second_failure.reflexion_note.failure_count == 2

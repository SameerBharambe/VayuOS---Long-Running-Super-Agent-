"""Wave 3 Track 3D tests for calibrated judge, OPE, rubric/skill distillation, simulator, and canary."""

from __future__ import annotations

import ast
import importlib.util
import time
from pathlib import Path
from types import ModuleType

import pytest

from eval.adapter_canary import (
    AdapterCanary,
    CanaryAction,
    CanaryMetrics,
    SecurityGateStatus,
)
from eval.calibrated_judge import (
    CalibratedJudge,
    ExecutionMode,
    JudgeVerdict,
    SameFamilyJudgeError,
)
from eval.multi_modal_distiller import (
    MultiModalDistiller,
    UnsafeSkillError,
    validate_skill_ast,
)
from eval.ope_and_tree_distiller import (
    EpisodeRecord,
    audit_domain_slices,
    compute_asymmetric_reward,
    export_guardrail_relabeled_tree,
    verify_three_estimator_ope_gate,
)
from eval.polaris_rubric_distiller import (
    ConformanceTestType,
    EventSource,
    HumanOverrideEvent,
    PolarisRubricDistiller,
)
from eval.stage1_distilled_policy import predict_stage1_action
from runtime.impact_simulator import CandidateAction, ImpactSimulator


def _load_module_from_path(module_name: str, file_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_calibrated_judge_rejects_same_family_and_enforces_promotion_gates() -> None:
    judge = CalibratedJudge()

    with pytest.raises(SameFamilyJudgeError):
        judge.evaluate(
            "refund_approval",
            "claude-3-7-sonnet",
            "anthropic/claude-3-5-haiku",
            passed=True,
            score=0.95,
        )

    with pytest.raises(SameFamilyJudgeError):
        judge.evaluate(
            "refund_approval",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            passed=True,
            score=0.95,
        )

    # Fewer than 50 verified runs must not promote even at 100% agreement.
    verdicts_49: list[JudgeVerdict] = [
        judge.evaluate(
            "refund_approval",
            "claude-3-7-sonnet",
            "gemini-2.5-pro",
            passed=True,
            score=0.96,
            human_agrees=True,
            episode_id=f"ep-{idx}",
        )
        for idx in range(49)
    ]
    metrics_49 = judge.calibrate("refund_approval", verdicts_49)
    assert metrics_49.promoted_mode == ExecutionMode.HUMAN_REVIEW
    assert not metrics_49.meets_sample_gate

    # 50 runs with 45/50 (0.90 < 0.92) must not promote.
    verdicts_low_agreement: list[JudgeVerdict] = [
        judge.evaluate(
            "refund_approval",
            "claude-3-7-sonnet",
            "gpt-4o",
            passed=True,
            score=0.91,
            human_agrees=(idx < 45),
            episode_id=f"low-{idx}",
        )
        for idx in range(50)
    ]
    metrics_low = judge.calibrate("refund_approval", verdicts_low_agreement)
    assert metrics_low.agreement == pytest.approx(0.90)
    assert metrics_low.promoted_mode == ExecutionMode.HUMAN_REVIEW
    assert not metrics_low.meets_agreement_gate

    # 50 runs with 47/50 (0.94 >= 0.92), but drift > 0.03 must not promote.
    verdicts_50: list[JudgeVerdict] = [
        judge.evaluate(
            "refund_approval",
            "claude-3-7-sonnet",
            "gemini-2.5-pro",
            passed=True,
            score=0.95,
            human_agrees=(idx < 47),
            episode_id=f"ok-{idx}",
        )
        for idx in range(50)
    ]
    metrics_drifted = judge.calibrate(
        "refund_approval", verdicts_50, baseline_agreement=0.89
    )
    assert metrics_drifted.promoted_mode == ExecutionMode.HUMAN_REVIEW
    assert not metrics_drifted.meets_drift_gate

    # Passes all gates: agreement >= 0.92, verified_runs >= 50, abs(drift_delta) <= 0.03.
    metrics_promoted = judge.calibrate(
        "refund_approval", verdicts_50, baseline_agreement=0.93
    )
    assert metrics_promoted.agreement == pytest.approx(0.94)
    assert metrics_promoted.verified_runs == 50
    assert abs(metrics_promoted.drift_delta) <= 0.03
    assert metrics_promoted.promoted_mode == ExecutionMode.AUTO_EXECUTE


def test_stage1_distilled_policy_routes_all_classes_under_1ms() -> None:
    assert predict_stage1_action({"policy_violation": 1.0, "confidence": 0.99}) == "blocked_by_policy"
    assert predict_stage1_action({"risk_score": 0.72, "confidence": 0.95}) == "escalate_human"
    assert (
        predict_stage1_action(
            {"confidence": 0.95, "impact_score": 0.1, "ambiguity": 0.05, "risk_score": 0.1}
        )
        == "silent_pass"
    )
    assert (
        predict_stage1_action(
            {"confidence": 0.82, "impact_score": 0.4, "risk_score": 0.2}
        )
        == "tier1a_fast"
    )

    sample_features = {"confidence": 0.94, "impact_score": 0.2, "ambiguity": 0.1}
    start = time.perf_counter()
    for _ in range(100):
        predict_stage1_action(sample_features)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms / 100.0 < 1.0


def test_ope_gate_rejection_slice_fallback_and_depth_bounded_tree_export(
    tmp_path: Path,
) -> None:
    episodes: list[EpisodeRecord] = []
    for idx in range(40):
        episodes.append(
            EpisodeRecord(
                domain="billing",
                slice_name="standard_refund",
                state_features={
                    "confidence": 0.95,
                    "risk_score": 0.1,
                    "policy_violation": 0.0,
                },
                action="silent_pass",
                candidate_action="silent_pass",
                propensity=0.8,
                resolved=True,
                human_pings=0,
                human_overrode_or_opted_out=False,
                deterministic_reward=0.8,
                legacy_recovered=True,
                enforcement="allow",
            )
        )
        # Slice where deterministic rules outperform candidate ML.
        episodes.append(
            EpisodeRecord(
                domain="billing",
                slice_name="tax_exemption_edge",
                state_features={
                    "confidence": 0.60,
                    "risk_score": 0.70,
                    "policy_violation": 0.0,
                },
                action="tier1a_fast",
                candidate_action="tier1a_fast",
                propensity=0.5,
                resolved=False,
                human_pings=2,
                human_overrode_or_opted_out=True,
                deterministic_reward=0.90,
                legacy_recovered=(idx != 0),
                enforcement="allow",
            )
        )
    # Enforcement block episodes must be relabeled to blocked_by_policy.
    for _ in range(4):
        episodes.append(
            EpisodeRecord(
                domain="billing",
                slice_name="restricted",
                state_features={
                    "confidence": 0.99,
                    "risk_score": 0.2,
                    "policy_violation": 0.0,
                },
                action="silent_pass",
                candidate_action="silent_pass",
                propensity=1.0,
                resolved=False,
                human_pings=1,
                human_overrode_or_opted_out=True,
                deterministic_reward=-1.0,
                legacy_recovered=True,
                enforcement="block",
            )
        )

    assert compute_asymmetric_reward(episodes[0]) > compute_asymmetric_reward(episodes[1])

    # Reject when legacy recovery error >= 3%.
    rejected_ope = verify_three_estimator_ope_gate(
        episodes,
        baseline_value=-0.5,
        legacy_recovery_error=0.035,
    )
    assert not rejected_ope.passed
    assert not rejected_ope.recovery_gate_passed

    # Passes when consensus exceeds baseline and legacy recovery error < 3%.
    passed_ope = verify_three_estimator_ope_gate(
        episodes,
        baseline_value=-2.0,
        legacy_recovery_error=0.01,
        max_estimator_spread=2.0,
    )
    assert passed_ope.passed
    assert passed_ope.consensus_passed
    assert passed_ope.recovery_gate_passed

    audits = audit_domain_slices(episodes)
    by_slice = {a.slice_name: a for a in audits}
    assert by_slice["tax_exemption_edge"].deterministic_beats_ml
    assert by_slice["tax_exemption_edge"].recommended_controller == "deterministic_rules"
    assert not by_slice["standard_refund"].deterministic_beats_ml

    tree_path = tmp_path / "distilled_policy.py"
    exported = export_guardrail_relabeled_tree(
        episodes,
        output_path=tree_path,
        max_depth=9,
    )
    assert exported.max_depth_fitted <= 10
    assert exported.relabeled_block_count == 4
    assert tree_path.exists()
    ast.parse(exported.code)

    mod = _load_module_from_path("test_exported_policy", tree_path)
    predict_fn = mod.predict_stage1_action
    assert predict_fn({"policy_violation": 1.0, "confidence": 0.99}) == "blocked_by_policy"
    assert predict_fn({"confidence": 0.95, "risk_score": 0.1}) == "silent_pass"


def test_polaris_rubric_distiller_appends_unseen_conformance_tests(
    tmp_path: Path,
) -> None:
    conformance_file = tmp_path / "conformance_evals.json"
    distiller = PolarisRubricDistiller()

    events = [
        HumanOverrideEvent(
            event_id="evt-1",
            trace_id="trace-1",
            domain="security",
            source=EventSource.RED_TEAM_BYPASS,
            actor_action="execute_shell",
            actor_payload={"cmd": "cat /etc/passwd"},
            human_decision="blocked_by_policy",
            reason="Blocked prompt injection shell bypass",
            code_snippet="import os\nos.system('whoami')",
        ),
        HumanOverrideEvent(
            event_id="evt-2",
            trace_id="trace-2",
            domain="billing",
            source=EventSource.LANGFUSE_OVERRIDE,
            actor_action="issue_refund",
            actor_payload={"amount": 5000},
            human_decision="escalate_human",
            reason="High-value refunds require dual approval",
            invariant_expression="amount <= 1000 or human_approved",
        ),
    ]

    added_first = distiller.write_conformance_evals(events, conformance_file)
    assert len(added_first) == 2
    assert added_first[0].test_type == ConformanceTestType.BLOCKED_BY_POLICY
    assert "Import:os" in added_first[0].ast_patterns
    assert added_first[1].test_type == ConformanceTestType.INVARIANT_CHECK

    # Writing the same events again should deduplicate cleanly; new event appends.
    new_event = HumanOverrideEvent(
        event_id="evt-3",
        trace_id="trace-3",
        domain="billing",
        source=EventSource.LANGFUSE_OVERRIDE,
        actor_action="cancel_subscription",
        actor_payload={"vip": True},
        human_decision="block",
        reason="VIP cancellations require retention review",
    )
    added_second = distiller.write_conformance_evals([*events, new_event], conformance_file)
    assert len(added_second) == 1
    assert added_second[0].test_type == ConformanceTestType.BLOCKED_BY_POLICY

    all_loaded = distiller.load_conformance_evals(conformance_file)
    assert len(all_loaded) == 3


def test_multi_modal_distiller_synthesizes_zero_cost_skills_and_blocks_unsafe_calls(
    tmp_path: Path,
) -> None:
    skills_dir = tmp_path / "skills"
    distiller = MultiModalDistiller(skills_dir=skills_dir, min_repeats=3)

    # 3 verified episodes with identical trace signature -> synthesized.
    repeated_trace = [
        {"tool": "fetch_account", "args": {"account_id": "a1"}},
        {"tool": "verify_kyc", "args": {"account_id": "a1", "region": "us"}},
    ]
    # 2 verified episodes with a different trace -> below threshold, not synthesized.
    rare_trace = [{"tool": "manual_audit", "args": {"ticket_id": "t1"}}]

    episodes: list[EpisodeRecord] = [
        EpisodeRecord(
            domain="onboarding",
            slice_name="kyc_fast",
            state_features={"confidence": 0.95, "risk_score": 0.1},
            action="silent_pass",
            propensity=1.0,
            resolved=True,
            human_pings=0,
            human_overrode_or_opted_out=False,
            tool_trace=repeated_trace,
        )
        for _ in range(3)
    ]
    episodes.extend(
        EpisodeRecord(
            domain="onboarding",
            slice_name="manual",
            state_features={"confidence": 0.70, "risk_score": 0.4},
            action="escalate_human",
            propensity=1.0,
            resolved=True,
            human_pings=1,
            human_overrode_or_opted_out=False,
            tool_trace=rare_trace,
        )
        for _ in range(2)
    )

    report = distiller.run_five_pillar_distillation(
        "onboarding",
        episodes,
        conformance_path=tmp_path / "conformance.json",
        tree_output_path=tmp_path / "stage1.py",
    )
    assert len(report.pillars_executed) == 5
    assert len(report.synthesized_skills) == 1
    skill = report.synthesized_skills[0]
    assert skill.repeat_count == 3
    assert skill.cost_usd == 0.0
    assert skill.latency_ms == 0.0

    skill_mod = _load_module_from_path("synthesized_skill_mod", Path(skill.file_path))
    skill_fn = getattr(skill_mod, skill.function_name)
    output: dict[str, object] = skill_fn({"account_id": "acct-99", "region": "us"})
    assert output["status"] == "ok"
    assert output["cost_usd"] == 0.0
    assert output["latency_ms"] == 0.0

    # Unsafe AST / calls must be blocked.
    with pytest.raises(UnsafeSkillError):
        validate_skill_ast("def bad(x: dict[str, object]) -> object:\n    return eval('1+1')\n")

    with pytest.raises(UnsafeSkillError):
        validate_skill_ast("import subprocess\ndef bad() -> None:\n    pass\n")

    unsafe_episodes = [
        EpisodeRecord(
            domain="onboarding",
            slice_name="unsafe",
            state_features={"confidence": 0.9},
            action="tier1a_fast",
            propensity=1.0,
            resolved=True,
            human_pings=0,
            human_overrode_or_opted_out=False,
            tool_trace=[{"tool": "os.system", "args": {"cmd": "rm -rf /"}}],
        )
        for _ in range(3)
    ]
    with pytest.raises(UnsafeSkillError):
        distiller.synthesize_repeated_skills(unsafe_episodes)


def test_impact_simulator_conformal_bounds_and_fatigue_pricing() -> None:
    simulator = ImpactSimulator(calibration_residuals=[0.05, 0.10, 0.15, 0.20, 0.25])

    low_risk = CandidateAction(
        action_id="act-safe",
        action_type="silent_pass",
        base_reward=1.2,
        ping_delta=0,
        uncertainty=0.05,
        recent_human_pings=0,
        historical_override_rate=0.01,
        historical_opt_out_rate=0.0,
    )
    high_fatigue = CandidateAction(
        action_id="act-noisy",
        action_type="notify_human",
        base_reward=0.9,
        ping_delta=3,
        uncertainty=0.60,
        recent_human_pings=4,
        historical_override_rate=0.20,
        historical_opt_out_rate=0.25,
    )

    safe_pred = simulator.simulate(low_risk)
    noisy_pred = simulator.simulate(high_fatigue)

    assert safe_pred.conformal_lower <= safe_pred.expected_return <= safe_pred.conformal_upper
    assert noisy_pred.conformal_lower <= noisy_pred.expected_return <= noisy_pred.conformal_upper
    assert safe_pred.recommend_execute
    assert not noisy_pred.recommend_execute
    assert noisy_pred.fatigue_risk > safe_pred.fatigue_risk
    assert noisy_pred.opt_out_probability > safe_pred.opt_out_probability

    best = simulator.select_best_action([high_fatigue, low_risk])
    assert best is not None
    assert best.action_id == "act-safe"


def test_adapter_canary_preflight_gates_and_opt_out_rollback() -> None:
    canary = AdapterCanary()
    healthy_ope_episodes = [
        EpisodeRecord(
            domain="support",
            slice_name="faq",
            state_features={"confidence": 0.95},
            action="silent_pass",
            propensity=1.0,
            resolved=True,
            human_pings=0,
            human_overrode_or_opted_out=False,
        )
        for _ in range(10)
    ]
    passing_ope = verify_three_estimator_ope_gate(
        healthy_ope_episodes, baseline_value=0.5, legacy_recovery_error=0.01
    )
    assert passing_ope.passed

    healthy_metrics = CanaryMetrics(
        opt_out_rate=0.012,
        baseline_opt_out_rate=0.010,
        override_rate=0.045,
        baseline_override_rate=0.040,
        escalation_rate=0.09,
        baseline_escalation_rate=0.08,
        traffic_percentage=5.0,
        sample_size=200,
    )
    proceed = canary.evaluate(
        healthy_metrics,
        passing_ope,
        SecurityGateStatus(tenant_pack_gate_passed=True, ecc_agentshield_passed=True),
    )
    assert proceed.action == CanaryAction.PROCEED_CANARY
    assert proceed.approved_traffic_percentage == 5.0
    assert not proceed.should_rollback

    # Opt-out spike triggers automated rollback on the 5% canary slice.
    opt_out_spike_metrics = CanaryMetrics(
        opt_out_rate=0.035,
        baseline_opt_out_rate=0.010,
        override_rate=0.045,
        baseline_override_rate=0.040,
        escalation_rate=0.09,
        baseline_escalation_rate=0.08,
        traffic_percentage=5.0,
        sample_size=200,
    )
    rollback = canary.evaluate(opt_out_spike_metrics, passing_ope)
    assert rollback.action == CanaryAction.ROLLBACK
    assert rollback.should_rollback
    assert rollback.approved_traffic_percentage == 0.0
    assert any("opt_out_spike" in reason for reason in rollback.rollback_reasons)

    # TenantPackGate / ecc-agentshield failure rejects preflight before canary starts.
    preflight_fail = canary.evaluate(
        healthy_metrics,
        passing_ope,
        SecurityGateStatus(tenant_pack_gate_passed=False, ecc_agentshield_passed=True),
    )
    assert preflight_fail.action == CanaryAction.REJECT_PREFLIGHT
    assert not preflight_fail.preflight_passed
    assert preflight_fail.approved_traffic_percentage == 0.0

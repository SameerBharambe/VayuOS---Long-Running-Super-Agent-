"""Wave 3 Track 3C tests for ConferenceRadar and ResearchEvolver."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from runtime.conference_radar import (
    TIER1_CONFERENCES,
    CandidateModelEntry,
    ConferenceRadar,
    FeedSource,
    RadarFinding,
    ThreatLevel,
)
from runtime.research_evolver import (
    MAX_WEEKLY_SWIPE_CARDS,
    MAX_WORDS_PER_SENTENCE,
    MIN_ASD_STE100_RATIO,
    ComputeAllocationRecord,
    ResearchEvolver,
    SwipeAction,
    SwipeCard,
    validate_asd_ste100,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LITELLM_CONFIG_PATH = REPO_ROOT / "config" / "litellm_config.yaml"


def _make_finding(
    finding_id: str,
    *,
    source: FeedSource = FeedSource.TIER1_CONFERENCE,
    published_at: datetime,
    conference: str | None = "NeurIPS",
    capability_area: str = "reasoning",
    relevance: float = 0.85,
    novelty: float = 0.80,
    benchmark_score: float | None = None,
    candidate_model: CandidateModelEntry | None = None,
) -> RadarFinding:
    metrics = {"benchmark_score": benchmark_score} if benchmark_score is not None else {}
    return RadarFinding(
        finding_id=finding_id,
        title=f"Finding {finding_id} Fast Graph Method",
        source=source,
        published_at=published_at,
        url=f"https://example.org/{finding_id}",
        conference=conference if source == FeedSource.TIER1_CONFERENCE else None,
        summary=f"Concise improvement for {capability_area}.",
        capability_area=capability_area,
        tags=[capability_area, "agent", "eval"],
        relevance_score=relevance,
        novelty_score=novelty,
        metrics=metrics,
        candidate_model=candidate_model,
    )


def test_14_day_multi_source_sweep_and_gap_matrix() -> None:
    """Verify 14-day window filtering, Tier-1 conference enforcement, and Gap & Threat Matrix."""
    now = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    radar = ConferenceRadar(
        sweep_days=14,
        baseline_capabilities={"reasoning": 0.72, "memory_graph": 0.70},
    )

    candidate = CandidateModelEntry(
        litellm_model="openrouter/deepseek/deepseek-r1-candidate",
        finding_id="hf-1",
        source_url="https://huggingface.co/deepseek-ai/r1-candidate",
        metadata={"adapter_recipe": "cispo_r32"},
    )

    def collect_conferences(start: datetime, end: datetime) -> list[RadarFinding]:
        assert (end - start) == timedelta(days=14)
        return [
            _make_finding(
                "conf-neurips",
                source=FeedSource.TIER1_CONFERENCE,
                published_at=now - timedelta(days=2),
                conference="NeurIPS",
                capability_area="reasoning",
                benchmark_score=0.93,
            ),
            _make_finding(
                "conf-osdi",
                source=FeedSource.TIER1_CONFERENCE,
                published_at=now - timedelta(days=5),
                conference="OSDI",
                capability_area="long_horizon_swe",
                benchmark_score=0.84,
            ),
            # Out of 14-day window -> must be dropped.
            _make_finding(
                "conf-stale",
                source=FeedSource.TIER1_CONFERENCE,
                published_at=now - timedelta(days=15),
                conference="ICLR",
                capability_area="reasoning",
            ),
            # Non-Tier-1 conference -> must be dropped.
            _make_finding(
                "conf-non-tier1",
                source=FeedSource.TIER1_CONFERENCE,
                published_at=now - timedelta(days=1),
                conference="LocalWorkshop",
                capability_area="reasoning",
            ),
        ]

    def collect_github(_start: datetime, _end: datetime) -> list[RadarFinding]:
        return [
            _make_finding(
                "gh-hipporag",
                source=FeedSource.GITHUB_TRENDING,
                published_at=now - timedelta(days=3),
                capability_area="memory_graph",
                benchmark_score=0.88,
            )
        ]

    def collect_hf(_start: datetime, _end: datetime) -> list[RadarFinding]:
        return [
            _make_finding(
                "hf-1",
                source=FeedSource.HUGGINGFACE_RELEASE,
                published_at=now - timedelta(days=1),
                capability_area="reasoning",
                benchmark_score=0.91,
                candidate_model=candidate,
            )
        ]

    def collect_startups(_start: datetime, _end: datetime) -> list[RadarFinding]:
        return [
            _make_finding(
                "startup-1",
                source=FeedSource.STARTUP_LAUNCH,
                published_at=now - timedelta(days=4),
                capability_area="eval_security",
                benchmark_score=0.82,
            )
        ]

    radar.register_collector(FeedSource.TIER1_CONFERENCE, collect_conferences)
    radar.register_collector(FeedSource.GITHUB_TRENDING, collect_github)
    radar.register_collector(FeedSource.HUGGINGFACE_RELEASE, collect_hf)
    radar.register_collector(FeedSource.STARTUP_LAUNCH, collect_startups)

    langfuse_logs: list[dict[str, Any]] = [
        {
            "trace_id": "tr-101",
            "timestamp": (now - timedelta(days=1)).isoformat(),
            "capability_area": "reasoning",
            "model_alias": "router-fast",
            "error_type": "loop_timeout",
            "latency_ms": 22000,
            "user_feedback_score": 0.1,
        },
        {
            "trace_id": "tr-102",
            "timestamp": (now - timedelta(days=2)).isoformat(),
            "capability_area": "reasoning",
            "model_alias": "swe-long-horizon",
            "error_type": "verification_mismatch",
            "latency_ms": 18000,
            "user_feedback_score": 0.2,
        },
    ]

    report = radar.sweep(
        langfuse_logs=langfuse_logs,
        reference_time=now,
        cycle_id="cycle-2026w50",
    )

    assert report.cycle_id == "cycle-2026w50"
    assert report.dropped_out_of_window_count == 1
    assert report.dropped_non_tier1_count == 1
    assert set(report.sources_covered) == set(FeedSource)
    assert set(report.conferences_covered).issubset(set(TIER1_CONFERENCES))
    assert report.conferences_covered == ["NeurIPS", "OSDI"]
    assert len(report.candidate_entries_prepared) == 1
    assert report.candidate_entries_prepared[0].litellm_model == candidate.litellm_model

    reasoning_gap = next(
        g for g in report.gap_threat_matrix if g.capability_area == "reasoning"
    )
    assert reasoning_gap.threat_level == ThreatLevel.CRITICAL
    assert reasoning_gap.friction_count == 2
    assert reasoning_gap.gap_delta == pytest.approx(0.21, abs=1e-4)


def test_candidate_eval_registration_preserves_production_routes() -> None:
    """Verify `candidate-eval` registration leaves `router-fast` and `swe-long-horizon` intact."""
    radar = ConferenceRadar()
    original_config = radar.load_litellm_config(LITELLM_CONFIG_PATH)

    orig_router_fast = [
        e for e in original_config["model_list"] if e["model_name"] == "router-fast"
    ]
    orig_swe_long = [
        e for e in original_config["model_list"] if e["model_name"] == "swe-long-horizon"
    ]
    assert len(orig_router_fast) >= 4
    assert len(orig_swe_long) == 2

    new_candidate = CandidateModelEntry(
        litellm_model="openrouter/qwen/qwen3-next-candidate",
        api_base="os.environ/CANDIDATE_EVAL_API_BASE",
        finding_id="hf-qwen3-next",
        source_url="https://huggingface.co/Qwen/qwen3-next",
        metadata={"adapter_recipe": "seal_r16"},
    )

    updated = radar.prepare_litellm_candidate_config(original_config, [new_candidate])

    # Original config dict must remain untouched.
    assert len(updated["model_list"]) == len(original_config["model_list"]) + 1

    # Production routes must remain bit-for-bit equal.
    new_router_fast = [e for e in updated["model_list"] if e["model_name"] == "router-fast"]
    new_swe_long = [e for e in updated["model_list"] if e["model_name"] == "swe-long-horizon"]
    assert new_router_fast == orig_router_fast
    assert new_swe_long == orig_swe_long

    candidate_entries = [
        e for e in updated["model_list"] if e["model_name"] == "candidate-eval"
    ]
    assert any(
        e["litellm_params"]["model"] == "openrouter/qwen/qwen3-next-candidate"
        for e in candidate_entries
    )
    assert any(
        e["litellm_params"]["model"] == "openai/reef-lora-candidate"
        for e in candidate_entries
    )

    # Re-applying the same candidate is idempotent.
    idempotent = radar.prepare_litellm_candidate_config(updated, [new_candidate])
    assert len(idempotent["model_list"]) == len(updated["model_list"])

    # YAML round-trip preserves production routes too.
    yaml_out = radar.prepare_litellm_candidate_yaml(
        LITELLM_CONFIG_PATH.read_text(encoding="utf-8"),
        [new_candidate],
    )
    assert "router-fast" in yaml_out
    assert "swe-long-horizon" in yaml_out
    assert "openrouter/qwen/qwen3-next-candidate" in yaml_out

    # Attempting to target a production alias must fail validation.
    with pytest.raises(ValidationError):
        CandidateModelEntry(
            model_name="router-fast",
            litellm_model="openrouter/evil/override",
        )


def test_concept_law_sheet_synthesis_and_max_5_weekly_card_cap() -> None:
    """Verify PaperQA2/LightRAG/HippoRAG synthesis and hard max-5 cap per ISO week."""
    now = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    radar = ConferenceRadar()
    findings = [
        _make_finding(
            f"f-{i}",
            source=FeedSource.TIER1_CONFERENCE if i % 2 == 0 else FeedSource.GITHUB_TRENDING,
            published_at=now - timedelta(days=i % 5),
            conference="ICML" if i % 2 == 0 else None,
            capability_area="memory_graph" if i < 4 else "reasoning",
            relevance=0.95 - (i * 0.03),
            novelty=0.85,
            benchmark_score=0.90 - (i * 0.02),
        )
        for i in range(8)
    ]
    report = radar.sweep(
        findings=findings,
        langfuse_logs=[
            {
                "trace_id": "lf-mem-1",
                "timestamp": now.isoformat(),
                "capability_area": "memory_graph",
                "model_alias": "swe-long-horizon",
                "error_type": "context_miss",
                "friction_severity": 0.72,
            }
        ],
        reference_time=now,
    )

    evolver = ResearchEvolver()
    sheets = evolver.synthesize_law_sheets(report)
    assert len(sheets) == 8
    sample_sheet = sheets[0]
    assert sample_sheet.synthesis_pattern == "PaperQA2+LightRAG+HippoRAG"
    assert len(sample_sheet.evidence_citations) >= 1
    assert len(sample_sheet.entity_graph_edges) >= 2
    assert len(sample_sheet.associative_bridge_hops) >= 3

    # Queueing 8 sheets in the same week caps strictly at 5 cards.
    week1_cards = evolver.build_weekly_swipe_queue(sheets, reference_time=now)
    assert len(week1_cards) == MAX_WEEKLY_SWIPE_CARDS == 5
    week_key = week1_cards[0].week_key
    assert evolver.remaining_weekly_capacity(week_key) == 0

    # Adding more sheets in the same week yields 0 additional cards.
    overflow_cards = evolver.build_weekly_swipe_queue(sheets[5:], reference_time=now)
    assert overflow_cards == []
    assert len(evolver.get_weekly_queue(week_key)) == 5

    # Next ISO week gets a fresh cap of up to 5 cards.
    next_week = now + timedelta(days=7)
    week2_cards = evolver.build_weekly_swipe_queue(sheets[5:], reference_time=next_week)
    assert len(week2_cards) == 3
    assert evolver.remaining_weekly_capacity(week2_cards[0].week_key) == 2


def test_asd_ste100_card_validation_and_rejection() -> None:
    """Verify >=80% ASD-STE100 compliance and <=20 words/sentence enforcement."""
    now = datetime(2026, 12, 11, 14, 0, tzinfo=UTC)
    evolver = ResearchEvolver()
    finding = _make_finding(
        "paperqa2-graph",
        published_at=now,
        conference="ACL",
        capability_area="memory_graph",
        candidate_model=CandidateModelEntry(
            litellm_model="openrouter/qwen/qwen3-coder-candidate",
            finding_id="paperqa2-graph",
        ),
    )
    sheets = evolver.synthesize_law_sheets([finding], reference_time=now)
    cards = evolver.build_weekly_swipe_queue(sheets, reference_time=now)
    assert len(cards) == 1

    card = cards[0]
    assert card.ste_compliance_ratio >= MIN_ASD_STE100_RATIO
    assert card.max_sentence_words <= MAX_WORDS_PER_SENTENCE
    recheck = validate_asd_ste100(f"{card.summary_ste} {card.action_prompt_ste}")
    assert recheck.is_valid is True
    assert recheck.ste_compliance_ratio >= 0.80
    assert recheck.max_sentence_words <= 20

    # Sentence exceeding 20 words must fail validation.
    long_sentence = (
        "This single sentence contains way more than twenty words so that our "
        "automated simplified technical english validator must reject it immediately today."
    )
    long_result = validate_asd_ste100(long_sentence)
    assert long_result.is_valid is False
    assert long_result.max_sentence_words > 20

    # Jargon-heavy text (<80% ASD-STE100) must fail validation even if short.
    jargon_text = (
        "Subsequently utilize this aforementioned methodology to facilitate "
        "synergistic functionality across heterogeneous paradigms."
    )
    jargon_result = validate_asd_ste100(jargon_text)
    assert jargon_result.is_valid is False
    assert jargon_result.ste_compliance_ratio < 0.80

    # SwipeCard model validator blocks invalid cards directly.
    with pytest.raises(ValidationError):
        SwipeCard(
            card_id="bad-card",
            sheet_id="law-bad",
            finding_id="f-bad",
            week_key="2026-W50",
            title="Bad Card",
            summary_ste=jargon_text,
            action_prompt_ste="Swipe right now.",
            ste_compliance_ratio=0.90,
            max_sentence_words=15,
            priority_score=0.5,
            created_at=now,
        )


def test_zero_idle_sandbox_compute_until_right_benchmark_pr() -> None:
    """Verify zero sandbox compute is allocated before explicit RIGHT_BENCHMARK_PR."""
    now = datetime(2026, 12, 12, 8, 0, tzinfo=UTC)
    provision_calls: list[tuple[str, str]] = []

    def fake_provisioner(card: SwipeCard, actor: str) -> ComputeAllocationRecord:
        provision_calls.append((card.card_id, actor))
        return ComputeAllocationRecord(
            allocation_id=f"sbx-{card.card_id}",
            card_id=card.card_id,
            triggered_by=actor,
            action=SwipeAction.RIGHT_BENCHMARK_PR,
            sandbox_tier="ephemeral-eval",
            cpu_cores=8,
            gpu_count=1,
            ttl_minutes=45,
            allocated_at=now,
        )

    radar = ConferenceRadar()
    findings = [
        _make_finding(
            f"cand-{i}",
            published_at=now - timedelta(days=i),
            conference="NeurIPS",
            capability_area="long_horizon_swe",
            candidate_model=CandidateModelEntry(
                litellm_model=f"openrouter/test/cand-{i}",
                finding_id=f"cand-{i}",
            ),
        )
        for i in range(3)
    ]
    report = radar.sweep(findings=findings, reference_time=now)

    evolver = ResearchEvolver(sandbox_provisioner=fake_provisioner)
    sheets = evolver.synthesize_law_sheets(report, reference_time=now)
    cards = evolver.build_weekly_swipe_queue(sheets, reference_time=now)
    assert len(cards) == 3

    # Zero compute allocated during sweep, synthesis, or queue creation.
    assert provision_calls == []
    assert evolver.total_sandbox_allocations == 0
    assert evolver.active_allocations == {}

    # LEFT_DISMISS allocates zero compute.
    dismiss_outcome = evolver.handle_swipe(
        cards[0].card_id,
        SwipeAction.LEFT_DISMISS,
        actor="bob@team",
        reference_time=now,
    )
    assert dismiss_outcome.sandbox_compute_allocated is False
    assert dismiss_outcome.allocation is None
    assert dismiss_outcome.archived is True
    assert provision_calls == []
    assert evolver.total_sandbox_allocations == 0

    # UP_WIKI_NOTES writes wiki note and allocates zero compute.
    wiki_outcome = evolver.handle_swipe(
        cards[1].card_id,
        SwipeAction.UP_WIKI_NOTES,
        actor="carol@team",
        reference_time=now,
    )
    assert wiki_outcome.sandbox_compute_allocated is False
    assert wiki_outcome.allocation is None
    assert wiki_outcome.wiki_note_markdown is not None
    assert len(evolver.wiki_notes) == 1
    assert provision_calls == []
    assert evolver.total_sandbox_allocations == 0

    # Empty actor must be rejected before allocating compute.
    with pytest.raises(ValueError):
        evolver.handle_swipe(cards[2].card_id, SwipeAction.RIGHT_BENCHMARK_PR, actor="   ")
    assert provision_calls == []

    # ONLY explicit RIGHT_BENCHMARK_PR allocates sandbox prototype compute.
    pr_outcome = evolver.handle_swipe(
        cards[2].card_id,
        SwipeAction.RIGHT_BENCHMARK_PR,
        actor="alice@team",
        reference_time=now,
    )
    assert pr_outcome.sandbox_compute_allocated is True
    assert pr_outcome.allocation is not None
    assert pr_outcome.allocation.triggered_by == "alice@team"
    assert pr_outcome.benchmark_pr_payload is not None
    assert pr_outcome.benchmark_pr_payload["candidate_alias"] == "candidate-eval"
    assert provision_calls == [(cards[2].card_id, "alice@team")]
    assert evolver.total_sandbox_allocations == 1

    # Double-swiping the same card is blocked.
    with pytest.raises(ValueError):
        evolver.handle_swipe(
            cards[2].card_id,
            SwipeAction.RIGHT_BENCHMARK_PR,
            actor="alice@team",
        )

    assert pr_outcome.benchmark_pr_payload["triggered_by"] == "alice@team"

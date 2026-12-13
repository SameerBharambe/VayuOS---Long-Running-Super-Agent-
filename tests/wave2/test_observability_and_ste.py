"""Tests for Wave 2 Track 2D: Langfuse/OTel observability and ASD-STE100 linter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval.langfuse_exporter import (
    REDACTED_KEYS,
    REDACTED_PLACEHOLDER,
    LangfuseExporter,
    OverrideOutcome,
    OverrideRecord,
    PropensityLogRecord,
    SpanStatus,
    TraceSpan,
    scrub_dict,
)
from eval.ste_linter import (
    STELinter,
    STEViolationKind,
    lint_ste100,
)


def test_redacted_keys_contains_required_fields() -> None:
    expected = {
        "card_number",
        "cvv",
        "passport",
        "api_key",
        "secret",
        "token",
        "password",
    }
    assert expected.issubset(REDACTED_KEYS)


def test_scrubbing_redacts_secrets_and_cards_while_keeping_llm_token_counts() -> None:
    raw_payload = {
        "card_number": "4111-1111-1111-1111",
        "virtual_card_number": "5500000000000004",
        "cvv": "842",
        "passport": "P99887766",
        "api_key": "sk_live_supersecret123456",
        "infisical_secret": "ultra-secret-value",
        "access_token": "st.proj12345.secret67890",
        "db_password": "correct-horse-battery-staple",
        "prompt_tokens": 312,
        "completion_tokens": 88,
        "total_tokens": 400,
        "nested": {
            "note": (
                "Fetched st.workspace1.abc987xyz and card_number: 4111 1111 1111 1111 "
                "with Bearer tok_abc123"
            ),
            "items": [{"secret": "hidden"}, {"status": "ok"}],
        },
    }

    scrubbed = scrub_dict(raw_payload)

    assert scrubbed["card_number"] == REDACTED_PLACEHOLDER
    assert scrubbed["virtual_card_number"] == REDACTED_PLACEHOLDER
    assert scrubbed["cvv"] == REDACTED_PLACEHOLDER
    assert scrubbed["passport"] == REDACTED_PLACEHOLDER
    assert scrubbed["api_key"] == REDACTED_PLACEHOLDER
    assert scrubbed["infisical_secret"] == REDACTED_PLACEHOLDER
    assert scrubbed["access_token"] == REDACTED_PLACEHOLDER
    assert scrubbed["db_password"] == REDACTED_PLACEHOLDER

    # LLM token telemetry counters must remain intact
    assert scrubbed["prompt_tokens"] == 312
    assert scrubbed["completion_tokens"] == 88
    assert scrubbed["total_tokens"] == 400

    note = scrubbed["nested"]["note"]
    assert "st.workspace1.abc987xyz" not in note
    assert "4111" not in note
    assert "tok_abc123" not in note
    assert scrubbed["nested"]["items"][0]["secret"] == REDACTED_PLACEHOLDER
    assert scrubbed["nested"]["items"][1]["status"] == "ok"


def test_exporter_otel_span_and_disk_scrubbing(tmp_path: Path) -> None:
    exporter = LangfuseExporter(export_dir=tmp_path, secret_key="lf_secret_do_not_leak")
    span = TraceSpan(
        trace_id="4bf92f3577b34da6a3ce929d0e0e4736",
        name="issue_virtual_card",
        episode_id="ep-001",
        tenant_id="tenant-acme",
        status=SpanStatus.OK,
        attributes={
            "card_number": "4111111111111111",
            "cvv": "999",
            "infisical_token": "st.env123.rawsecret999",
            "prompt_tokens": 120,
        },
        events=[
            {"event": "tool_call", "api_key": "sk-testkey1234567890abcdef"},
        ],
    )

    otel_span = exporter.export_span(span)
    assert otel_span["traceId"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert otel_span["status"] == {"code": "OK"}
    assert otel_span["attributes"]["card_number"] == REDACTED_PLACEHOLDER
    assert otel_span["attributes"]["cvv"] == REDACTED_PLACEHOLDER
    assert otel_span["attributes"]["infisical_token"] == REDACTED_PLACEHOLDER
    assert otel_span["attributes"]["prompt_tokens"] == 120
    assert otel_span["events"][0]["api_key"] == REDACTED_PLACEHOLDER

    batch = exporter.export_otel_batch([span])
    assert len(batch["resourceSpans"][0]["scopeSpans"][0]["spans"]) == 1

    spans_file = tmp_path / "spans.jsonl"
    raw_disk = spans_file.read_text(encoding="utf-8")
    assert "4111111111111111" not in raw_disk
    assert "st.env123.rawsecret999" not in raw_disk
    assert "sk-testkey1234567890abcdef" not in raw_disk
    assert "lf_secret_do_not_leak" not in raw_disk


@pytest.mark.parametrize("invalid_propensity", [0.0, -0.25, 1.01, float("nan"), float("inf")])
def test_propensity_log_rejects_out_of_range_values(invalid_propensity: float) -> None:
    with pytest.raises(ValidationError):
        PropensityLogRecord(
            episode_id="ep-bad",
            tenant_id="tenant-acme",
            domain="payments",
            slice_name="virtual_card_issue",
            action="issue_card",
            propensity=invalid_propensity,
            resolved=True,
        )


def test_propensity_override_and_billing_summary_export(tmp_path: Path) -> None:
    exporter = LangfuseExporter(export_dir=tmp_path)

    rec1 = exporter.log_propensity(
        PropensityLogRecord(
            episode_id="ep-101",
            tenant_id="tenant-acme",
            domain="travel",
            slice_name="flight_rebook",
            action="rebook_flight",
            propensity=1.0,
            resolved=True,
            human_pings=0,
            human_overrode_or_opted_out=False,
            tool_trace=[
                {"tool": "infisical_fetch", "secret": "raw-secret-123", "passport": "US123456"}
            ],
            usd_cost=0.45,
        )
    )
    assert rec1.tool_trace[0]["secret"] == REDACTED_PLACEHOLDER
    assert rec1.tool_trace[0]["passport"] == REDACTED_PLACEHOLDER

    exporter.log_propensity(
        PropensityLogRecord(
            episode_id="ep-102",
            tenant_id="tenant-acme",
            domain="travel",
            slice_name="hotel_refund",
            action="request_refund",
            propensity=0.35,
            resolved=True,
            human_pings=1,
            human_overrode_or_opted_out=True,
            tool_trace=[{"tool": "refund_api", "password": "pw-value"}],
            usd_cost=0.55,
        )
    )
    exporter.log_propensity(
        PropensityLogRecord(
            episode_id="ep-103",
            tenant_id="tenant-acme",
            domain="travel",
            slice_name="hotel_refund",
            action="escalate",
            propensity=0.20,
            resolved=False,
            human_pings=2,
            human_overrode_or_opted_out=False,
            usd_cost=0.20,
        )
    )

    override = exporter.record_override(
        OverrideRecord(
            episode_id="ep-102",
            tenant_id="tenant-acme",
            actor_id="ops-alice",
            domain="travel",
            original_action="request_refund",
            override_action="approve_partial_refund",
            outcome=OverrideOutcome.MODIFIED,
            reason="Verified voucher with token=st.ops999.secret888",
            metadata={"api_key": "sk-override-1234567890abcdef"},
        )
    )
    assert "st.ops999.secret888" not in override.reason
    assert override.metadata["api_key"] == REDACTED_PLACEHOLDER

    billing = exporter.export_outcome_billing_summary(tenant_id="tenant-acme", domain="travel")
    assert billing["total_episodes"] == 3
    assert billing["total_resolved"] == 2
    assert billing["total_autonomous_resolved"] == 1
    assert billing["total_usd_cost"] == pytest.approx(1.20)

    summary = billing["summaries"][0]
    assert summary["human_override_count"] == 1
    assert summary["total_human_pings"] == 3
    assert summary["resolution_rate"] == pytest.approx(0.666667, rel=1e-4)

    billing_file = tmp_path / "billing_summary.json"
    assert billing_file.exists()
    persisted = json.loads(billing_file.read_text(encoding="utf-8"))
    assert persisted["total_episodes"] == 3


def test_ste_linter_passes_crisp_active_voice_bullets() -> None:
    memo = """
    - Restart the worker process.
    - Check the queue depth on each node.
    - Rotate the Infisical token before expiry.
    - Verify the database pool stays healthy.
    """
    result = lint_ste100(memo)

    assert result.passed is True
    assert result.score == 1.0
    assert result.sentence_count == 4
    assert result.violations == []


def test_ste_linter_flags_passive_voice_and_adverbial_passive() -> None:
    text = (
        "- The worker node was restarted by the operator.\n"
        "- Secrets are automatically scrubbed before export.\n"
        "- The payload has been written to disk."
    )
    result = lint_ste100(text)

    assert result.passed is False
    assert result.score == 0.0
    assert result.sentence_count == 3
    passive_violations = [
        v for v in result.violations if v.kind == STEViolationKind.PASSIVE_VOICE
    ]
    assert len(passive_violations) == 3
    matched = [v.matched_text.lower() for v in passive_violations]
    assert "was restarted" in matched
    assert "are automatically scrubbed" in matched
    assert "been written" in matched


def test_ste_linter_enforces_20_word_limit_and_banned_phrases() -> None:
    exact_20 = " ".join(["Check"] + ["the"] * 18 + ["log."])
    assert STELinter().count_words(exact_20) == 20
    assert lint_ste100(exact_20).passed is True

    twenty_one_words = " ".join(["Check"] + ["the"] * 19 + ["log."])
    long_result = lint_ste100(twenty_one_words)
    assert long_result.passed is False
    assert long_result.violations[0].kind == STEViolationKind.SENTENCE_TOO_LONG
    assert long_result.violations[0].word_count == 21

    jargon_text = "Utilize the dashboard in order to leverage telemetry."
    jargon_result = lint_ste100(jargon_text)
    assert jargon_result.passed is False
    banned = [
        v for v in jargon_result.violations if v.kind == STEViolationKind.BANNED_PHRASE
    ]
    assert len(banned) == 3
    assert any("use" in v.suggestion.lower() for v in banned)


def test_ste_linter_rejects_empty_text() -> None:
    result = lint_ste100("   \n  ")
    assert result.passed is False
    assert result.score == 0.0
    assert result.sentence_count == 0

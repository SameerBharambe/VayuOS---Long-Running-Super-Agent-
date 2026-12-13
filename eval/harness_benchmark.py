"""Cross-model and cross-harness A/B benchmarker measuring the Harness Effect on pass@1 and token tax."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class HarnessProfile(StrEnum):
    """Standardized agent harness evaluation profiles."""

    BARE_MODEL = "bare_model"
    ECC_SKILLS_ONLY = "ecc_skills_only"
    FULL_VAYUOS_HARNESS = "full_vayuos_harness"


class HarnessRunResult(BaseModel):
    """Single task evaluation outcome under a `(model_alias, harness_profile)` pair."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    model_alias: str = Field(min_length=1)
    harness_profile: HarnessProfile
    passed: bool
    tokens_used: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    used_lsp_semantics: bool = False
    used_headroom_compression: bool = False
    used_ecc_subagents: bool = False
    used_reflexion_loop_breaker: bool = False


class HarnessArmSummary(BaseModel):
    """Aggregated performance summary for one `(model_alias, harness_profile)` arm."""

    model_config = ConfigDict(extra="forbid")

    model_alias: str
    harness_profile: HarnessProfile
    total_tasks: int = Field(ge=1)
    passed_tasks: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    avg_tokens: float = Field(ge=0.0)
    avg_latency_ms: float = Field(ge=0.0)
    total_cost_usd: float = Field(ge=0.0)
    score_per_dollar: float = Field(ge=0.0)


class HarnessComparisonReport(BaseModel):
    """Cross-model & cross-harness comparison showing Harness Effect lift over bare models."""

    model_config = ConfigDict(extra="forbid")

    arms: list[HarnessArmSummary]
    winning_model_alias: str
    winning_harness_profile: HarnessProfile
    winning_pass_rate: float
    bare_baseline_pass_rate: float
    harness_lift_pct: float
    token_reduction_pct: float


def evaluate_harness_matrix(runs: Sequence[HarnessRunResult]) -> HarnessComparisonReport:
    """Compare bare model runs against ECC and full VayuOS harness configurations."""
    if not runs:
        raise ValueError("runs must contain at least one HarnessRunResult")

    grouped: dict[tuple[str, HarnessProfile], list[HarnessRunResult]] = defaultdict(list)
    for run in runs:
        grouped[(run.model_alias, run.harness_profile)].append(run)

    summaries: list[HarnessArmSummary] = []
    for (model_alias, profile), arm_runs in sorted(grouped.items(), key=lambda kv: kv[0]):
        total = len(arm_runs)
        passed = sum(1 for r in arm_runs if r.passed)
        pass_rate = round(passed / total, 4)
        avg_tokens = round(sum(r.tokens_used for r in arm_runs) / total, 2)
        avg_latency = round(sum(r.latency_ms for r in arm_runs) / total, 2)
        total_cost = round(sum(r.cost_usd for r in arm_runs), 6)
        effective_cost = total_cost if total_cost > 0.0 else 0.001
        score_per_dollar = round((pass_rate * 100.0) / effective_cost, 2)
        summaries.append(
            HarnessArmSummary(
                model_alias=model_alias,
                harness_profile=profile,
                total_tasks=total,
                passed_tasks=passed,
                pass_rate=pass_rate,
                avg_tokens=avg_tokens,
                avg_latency_ms=avg_latency,
                total_cost_usd=total_cost,
                score_per_dollar=score_per_dollar,
            )
        )

    winner = max(summaries, key=lambda s: (s.pass_rate, -s.avg_tokens, -s.avg_latency_ms))
    bare_arms = [s for s in summaries if s.harness_profile == HarnessProfile.BARE_MODEL]
    if bare_arms:
        bare_pass = round(sum(s.pass_rate for s in bare_arms) / len(bare_arms), 4)
        bare_tokens = sum(s.avg_tokens for s in bare_arms) / len(bare_arms)
    else:
        bare_pass = winner.pass_rate
        bare_tokens = winner.avg_tokens

    harness_lift = round((winner.pass_rate - bare_pass) * 100.0, 2)
    token_reduction = (
        round(((bare_tokens - winner.avg_tokens) / bare_tokens) * 100.0, 2)
        if bare_tokens > 0.0
        else 0.0
    )

    return HarnessComparisonReport(
        arms=summaries,
        winning_model_alias=winner.model_alias,
        winning_harness_profile=winner.harness_profile,
        winning_pass_rate=winner.pass_rate,
        bare_baseline_pass_rate=bare_pass,
        harness_lift_pct=harness_lift,
        token_reduction_pct=token_reduction,
    )

"""Cross-family calibrated judge and auto-execution promotion gates."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, Field


class SameFamilyJudgeError(ValueError):
    """Raised when an actor model is evaluated by a judge from the same model family."""


class ModelFamily(StrEnum):
    """Canonical model provider families for cross-family judging enforcement."""

    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OPENAI = "openai"
    META = "meta"
    MISTRAL = "mistral"
    COHERE = "cohere"
    DEEPSEEK = "deepseek"
    LOCAL = "local"


class ExecutionMode(StrEnum):
    """Execution autonomy tier assigned to an action class."""

    AUTO_EXECUTE = "auto_execute"
    HUMAN_REVIEW = "human_review"


_FAMILY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("anthropic", ModelFamily.ANTHROPIC),
    ("claude", ModelFamily.ANTHROPIC),
    ("gemini", ModelFamily.GEMINI),
    ("google", ModelFamily.GEMINI),
    ("palm", ModelFamily.GEMINI),
    ("openai", ModelFamily.OPENAI),
    ("gpt", ModelFamily.OPENAI),
    ("o1", ModelFamily.OPENAI),
    ("o3", ModelFamily.OPENAI),
    ("o4", ModelFamily.OPENAI),
    ("meta", ModelFamily.META),
    ("llama", ModelFamily.META),
    ("mistral", ModelFamily.MISTRAL),
    ("mixtral", ModelFamily.MISTRAL),
    ("cohere", ModelFamily.COHERE),
    ("command", ModelFamily.COHERE),
    ("deepseek", ModelFamily.DEEPSEEK),
    ("local", ModelFamily.LOCAL),
)


def resolve_model_family(model_or_family: str) -> str:
    """Resolve a model identifier or provider name into its canonical model family."""
    normalized = model_or_family.strip().lower()
    if not normalized:
        raise ValueError("Model or family identifier must not be empty.")
    if "/" in normalized:
        prefix = normalized.split("/", maxsplit=1)[0]
        for token, family in _FAMILY_PREFIXES:
            if prefix == token or prefix.startswith(token):
                return family
    for token, family in _FAMILY_PREFIXES:
        if normalized == token or normalized.startswith(f"{token}-") or token in normalized:
            return family
    return normalized


class JudgeVerdict(BaseModel):
    """Single cross-family evaluation verdict for a candidate action."""

    action_class: str
    actor_model: str
    actor_family: str
    judge_model: str
    judge_family: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    human_agrees: bool | None = None
    rationale: str = ""
    rubric_version: str = "v1"
    episode_id: str = ""


class CalibrationMetrics(BaseModel):
    """Aggregated calibration metrics and promotion decision for an action class."""

    action_class: str
    verified_runs: int = Field(ge=0)
    agreement: float = Field(ge=0.0, le=1.0)
    baseline_agreement: float = Field(ge=0.0, le=1.0)
    drift_delta: float
    promoted_mode: ExecutionMode
    meets_agreement_gate: bool
    meets_sample_gate: bool
    meets_drift_gate: bool
    reasons: list[str] = Field(default_factory=list)


class CalibratedJudge:
    """Enforces cross-family judging and promotes actions only after calibration."""

    MIN_AGREEMENT: float = 0.92
    MIN_VERIFIED_RUNS: int = 50
    MAX_ABS_DRIFT_DELTA: float = 0.03

    def __init__(
        self,
        *,
        min_agreement: float = MIN_AGREEMENT,
        min_verified_runs: int = MIN_VERIFIED_RUNS,
        max_abs_drift_delta: float = MAX_ABS_DRIFT_DELTA,
    ) -> None:
        if not 0.0 <= min_agreement <= 1.0:
            raise ValueError("min_agreement must be between 0.0 and 1.0.")
        if min_verified_runs < 1:
            raise ValueError("min_verified_runs must be at least 1.")
        if max_abs_drift_delta < 0.0:
            raise ValueError("max_abs_drift_delta must be non-negative.")
        self.min_agreement = min_agreement
        self.min_verified_runs = min_verified_runs
        self.max_abs_drift_delta = max_abs_drift_delta

    def assert_cross_family(self, actor_model: str, judge_model: str) -> tuple[str, str]:
        """Verify actor and judge belong to distinct model families."""
        actor_family = resolve_model_family(actor_model)
        judge_family = resolve_model_family(judge_model)
        if actor_family == judge_family:
            raise SameFamilyJudgeError(
                f"Cross-family judging violation: actor '{actor_model}' ({actor_family}) "
                f"cannot be graded by judge '{judge_model}' ({judge_family})."
            )
        return actor_family, judge_family

    def evaluate(
        self,
        action_class: str,
        actor_model: str,
        judge_model: str,
        *,
        passed: bool,
        score: float,
        human_agrees: bool | None = None,
        rationale: str = "",
        rubric_version: str = "v1",
        episode_id: str = "",
    ) -> JudgeVerdict:
        """Record a judge verdict after enforcing strict cross-family separation."""
        actor_family, judge_family = self.assert_cross_family(actor_model, judge_model)
        return JudgeVerdict(
            action_class=action_class,
            actor_model=actor_model,
            actor_family=actor_family,
            judge_model=judge_model,
            judge_family=judge_family,
            passed=passed,
            score=score,
            human_agrees=human_agrees,
            rationale=rationale,
            rubric_version=rubric_version,
            episode_id=episode_id,
        )

    def calibrate(
        self,
        action_class: str,
        verdicts: Sequence[JudgeVerdict],
        *,
        baseline_agreement: float | None = None,
    ) -> CalibrationMetrics:
        """Compute calibration agreement and decide whether to promote to auto_execute."""
        class_verdicts = [v for v in verdicts if v.action_class == action_class]
        for verdict in class_verdicts:
            self.assert_cross_family(verdict.actor_model, verdict.judge_model)

        verified = [v for v in class_verdicts if v.human_agrees is not None]
        verified_runs = len(verified)
        if verified_runs == 0:
            baseline = baseline_agreement if baseline_agreement is not None else 0.0
            return CalibrationMetrics(
                action_class=action_class,
                verified_runs=0,
                agreement=0.0,
                baseline_agreement=baseline,
                drift_delta=0.0 - baseline if baseline_agreement is not None else 0.0,
                promoted_mode=ExecutionMode.HUMAN_REVIEW,
                meets_agreement_gate=False,
                meets_sample_gate=False,
                meets_drift_gate=baseline_agreement is None or abs(baseline) <= self.max_abs_drift_delta,
                reasons=["insufficient_verified_runs", "agreement_below_threshold"],
            )

        agreements = sum(1 for v in verified if v.human_agrees is True)
        agreement = agreements / verified_runs
        effective_baseline = agreement if baseline_agreement is None else baseline_agreement
        drift_delta = agreement - effective_baseline

        meets_agreement = agreement >= self.min_agreement
        meets_samples = verified_runs >= self.min_verified_runs
        meets_drift = abs(drift_delta) <= self.max_abs_drift_delta

        reasons: list[str] = []
        if not meets_agreement:
            reasons.append(f"agreement {agreement:.4f} < {self.min_agreement:.4f}")
        if not meets_samples:
            reasons.append(f"verified_runs {verified_runs} < {self.min_verified_runs}")
        if not meets_drift:
            reasons.append(f"abs(drift_delta) {abs(drift_delta):.4f} > {self.max_abs_drift_delta:.4f}")

        promoted_mode = (
            ExecutionMode.AUTO_EXECUTE
            if (meets_agreement and meets_samples and meets_drift)
            else ExecutionMode.HUMAN_REVIEW
        )
        return CalibrationMetrics(
            action_class=action_class,
            verified_runs=verified_runs,
            agreement=agreement,
            baseline_agreement=effective_baseline,
            drift_delta=drift_delta,
            promoted_mode=promoted_mode,
            meets_agreement_gate=meets_agreement,
            meets_sample_gate=meets_samples,
            meets_drift_gate=meets_drift,
            reasons=reasons,
        )

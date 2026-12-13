"""First-principles research synthesis, ASD-STE100 swipe queue, and gated sandbox allocation."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from runtime.conference_radar import (
    CandidateModelEntry,
    FeedSource,
    RadarCycleReport,
    RadarFinding,
)

MAX_WEEKLY_SWIPE_CARDS: int = 5
MAX_WORDS_PER_SENTENCE: int = 20
MIN_ASD_STE100_RATIO: float = 0.80

STE100_UNAPPROVED_WORDS: frozenset[str] = frozenset(
    {
        "aforementioned",
        "ameliorate",
        "approximately",
        "cognizant",
        "commence",
        "disseminate",
        "endeavor",
        "endeavour",
        "facilitate",
        "functionality",
        "heretofore",
        "heterogeneous",
        "leverage",
        "methodology",
        "myriad",
        "notwithstanding",
        "paradigm",
        "plethora",
        "subsequently",
        "synergistic",
        "synergize",
        "ubiquitous",
        "utilize",
    }
)

STE100_REPLACEMENTS: dict[str, str] = {
    "aforementioned": "this",
    "ameliorate": "improve",
    "approximately": "about",
    "commence": "start",
    "disseminate": "share",
    "endeavor": "try",
    "endeavour": "try",
    "facilitate": "help",
    "functionality": "function",
    "leverage": "use",
    "methodology": "method",
    "subsequently": "next",
    "synergize": "combine",
    "utilize": "use",
}

STE100_CORE_VOCAB: frozenset[str] = frozenset(
    {
        # Closed-class function words
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "over",
        "per",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "this",
        "to",
        "under",
        "up",
        "we",
        "when",
        "which",
        "while",
        "with",
        "you",
        # Approved STE action verbs & descriptors
        "add",
        "allow",
        "apply",
        "archive",
        "audit",
        "base",
        "best",
        "bound",
        "bridge",
        "build",
        "cap",
        "capability",
        "capture",
        "cause",
        "change",
        "check",
        "clear",
        "close",
        "combine",
        "compare",
        "compute",
        "confirm",
        "connect",
        "control",
        "copy",
        "core",
        "cost",
        "count",
        "create",
        "cut",
        "define",
        "detect",
        "dismiss",
        "drop",
        "dual",
        "each",
        "enable",
        "ensure",
        "eval",
        "evaluate",
        "exact",
        "fail",
        "fast",
        "filter",
        "find",
        "first",
        "fix",
        "focus",
        "full",
        "gain",
        "get",
        "give",
        "good",
        "guard",
        "help",
        "high",
        "hold",
        "improve",
        "include",
        "increase",
        "keep",
        "key",
        "large",
        "last",
        "less",
        "limit",
        "link",
        "list",
        "load",
        "local",
        "low",
        "main",
        "make",
        "match",
        "max",
        "measure",
        "merge",
        "min",
        "more",
        "most",
        "move",
        "need",
        "new",
        "next",
        "now",
        "old",
        "one",
        "only",
        "open",
        "pass",
        "percent",
        "plan",
        "prevent",
        "prune",
        "put",
        "raise",
        "rank",
        "read",
        "reduce",
        "register",
        "remove",
        "replace",
        "report",
        "require",
        "result",
        "review",
        "right",
        "run",
        "safe",
        "same",
        "save",
        "scan",
        "search",
        "see",
        "select",
        "send",
        "set",
        "share",
        "short",
        "show",
        "single",
        "slow",
        "small",
        "sort",
        "start",
        "stay",
        "stop",
        "store",
        "strong",
        "sweep",
        "swipe",
        "tag",
        "take",
        "target",
        "test",
        "top",
        "track",
        "train",
        "trigger",
        "true",
        "try",
        "two",
        "update",
        "use",
        "valid",
        "validate",
        "verify",
        "wait",
        "watch",
        "weak",
        "week",
        "weekly",
        "work",
        "write",
        "zero",
        # Approved technical nouns for agent/eval engineering
        "action",
        "adapter",
        "agent",
        "alias",
        "area",
        "baseline",
        "batch",
        "benchmark",
        "branch",
        "cache",
        "canary",
        "card",
        "chain",
        "citation",
        "code",
        "concept",
        "config",
        "context",
        "cycle",
        "data",
        "day",
        "days",
        "delta",
        "distillation",
        "drift",
        "edge",
        "error",
        "evidence",
        "failure",
        "feed",
        "file",
        "finding",
        "flow",
        "form",
        "friction",
        "function",
        "gap",
        "graph",
        "hop",
        "horizon",
        "idle",
        "index",
        "input",
        "issue",
        "item",
        "judge",
        "law",
        "layer",
        "latency",
        "left",
        "level",
        "log",
        "long",
        "loop",
        "loss",
        "matrix",
        "memory",
        "method",
        "metric",
        "mode",
        "model",
        "name",
        "node",
        "noise",
        "note",
        "novelty",
        "output",
        "paper",
        "path",
        "pattern",
        "policy",
        "pr",
        "priority",
        "prompt",
        "proof",
        "queue",
        "rate",
        "ratio",
        "reason",
        "reasoning",
        "record",
        "release",
        "retrieval",
        "risk",
        "route",
        "router",
        "routing",
        "rule",
        "sandbox",
        "score",
        "security",
        "sentence",
        "shadow",
        "sheet",
        "signal",
        "size",
        "source",
        "speed",
        "state",
        "step",
        "summary",
        "system",
        "task",
        "team",
        "term",
        "text",
        "threat",
        "tier",
        "time",
        "title",
        "token",
        "tool",
        "trace",
        "tree",
        "type",
        "unit",
        "url",
        "value",
        "weight",
        "wiki",
        "window",
        "word",
    }
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)[.!?]+(?=\s|$)")
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_-]*")


class SwipeAction(StrEnum):
    """Explicit triage actions available on the weekly Swipe Queue."""

    RIGHT_BENCHMARK_PR = "right_benchmark_pr"
    UP_WIKI_NOTES = "up_wiki_notes"
    LEFT_DISMISS = "left_dismiss"


class SteValidationResult(BaseModel):
    """Validation metrics for ASD-STE100 sentence length and vocabulary compliance."""

    is_valid: bool
    ste_compliance_ratio: float = Field(ge=0.0, le=1.0)
    sentence_count: int = Field(ge=0)
    max_sentence_words: int = Field(ge=0)
    unapproved_words: list[str] = Field(default_factory=list)
    oversized_sentences: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


class ConceptLawSheet(BaseModel):
    """First-principles synthesis sheet built using PaperQA2, LightRAG, and HippoRAG patterns."""

    sheet_id: str
    title: str
    capability_area: str
    synthesis_pattern: str = "PaperQA2+LightRAG+HippoRAG"
    first_principles_law: str
    mathematical_or_algorithmic_form: str
    evidence_citations: list[str] = Field(default_factory=list)
    entity_graph_edges: list[tuple[str, str, str]] = Field(default_factory=list)
    associative_bridge_hops: list[str] = Field(default_factory=list)
    failure_modes: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    primary_finding_id: str
    candidate_model: CandidateModelEntry | None = None
    created_at: datetime


class SwipeCard(BaseModel):
    """ASD-STE100 compliant review card in the weekly max-5 swipe queue."""

    card_id: str
    sheet_id: str
    finding_id: str
    week_key: str
    title: str
    summary_ste: str
    action_prompt_ste: str
    ste_compliance_ratio: float = Field(ge=MIN_ASD_STE100_RATIO, le=1.0)
    max_sentence_words: int = Field(ge=1, le=MAX_WORDS_PER_SENTENCE)
    priority_score: float = Field(ge=0.0, le=1.0)
    candidate_model: CandidateModelEntry | None = None
    created_at: datetime

    @model_validator(mode="after")
    def _validate_card_ste_compliance(self) -> SwipeCard:
        combined = f"{self.summary_ste.strip()} {self.action_prompt_ste.strip()}".strip()
        result = validate_asd_ste100(combined)
        if not result.is_valid:
            msg = f"SwipeCard failed ASD-STE100 validation: {'; '.join(result.violations)}"
            raise ValueError(msg)
        return self


class ComputeAllocationRecord(BaseModel):
    """Audit record for prototype sandbox compute allocated on RIGHT_BENCHMARK_PR."""

    allocation_id: str
    card_id: str
    triggered_by: str
    action: SwipeAction
    sandbox_tier: str = "ephemeral-eval"
    cpu_cores: int = Field(default=4, ge=1)
    gpu_count: int = Field(default=1, ge=0)
    ttl_minutes: int = Field(default=60, ge=1)
    allocated_at: datetime


class SwipeOutcome(BaseModel):
    """Result returned when a team member processes a SwipeCard."""

    card_id: str
    action: SwipeAction
    actor: str
    processed_at: datetime
    sandbox_compute_allocated: bool
    allocation: ComputeAllocationRecord | None = None
    wiki_note_markdown: str | None = None
    benchmark_pr_payload: dict[str, Any] | None = None
    archived: bool = False


SandboxProvisioner = Callable[[SwipeCard, str], ComputeAllocationRecord]


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _iso_week_key(dt: datetime) -> str:
    iso = _ensure_utc(dt).isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _is_in_ste_vocab(token_lower: str) -> bool:
    if token_lower in STE100_CORE_VOCAB:
        return True
    if token_lower.endswith("'s") and token_lower[:-2] in STE100_CORE_VOCAB:
        return True
    if len(token_lower) > 3 and token_lower.endswith("s") and token_lower[:-1] in STE100_CORE_VOCAB:
        return True
    if (
        len(token_lower) > 4
        and token_lower.endswith("es")
        and token_lower[:-2] in STE100_CORE_VOCAB
    ):
        return True
    if (
        len(token_lower) > 4
        and token_lower.endswith("ed")
        and (token_lower[:-2] in STE100_CORE_VOCAB or token_lower[:-1] in STE100_CORE_VOCAB)
    ):
        return True
    return False


def _is_technical_name(token: str, *, at_sentence_start: bool) -> bool:
    if any(ch.isdigit() for ch in token):
        return True
    if "-" in token or "_" in token:
        return True
    if token.isupper() and len(token) >= 2:
        return True
    if not at_sentence_start and token[0].isupper():
        return True
    if any(ch.isupper() for ch in token[1:]):
        return True
    return False


def validate_asd_ste100(
    text: str,
    *,
    max_words_per_sentence: int = MAX_WORDS_PER_SENTENCE,
    min_ste_ratio: float = MIN_ASD_STE100_RATIO,
) -> SteValidationResult:
    """Validate text against ASD-STE100 rules (`<= 20` words/sentence and `>= 80%` STE compliance)."""
    cleaned = text.strip()
    if not cleaned:
        return SteValidationResult(
            is_valid=False,
            ste_compliance_ratio=0.0,
            sentence_count=0,
            max_sentence_words=0,
            violations=["Text must not be empty."],
        )

    raw_sentences = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(cleaned) if seg.strip()]
    oversized: list[str] = []
    max_words = 0
    total_tokens = 0
    approved_tokens = 0
    unapproved: list[str] = []

    for sentence in raw_sentences:
        tokens = _TOKEN_RE.findall(sentence)
        if not tokens:
            continue
        word_count = len(tokens)
        max_words = max(max_words, word_count)
        if word_count > max_words_per_sentence:
            oversized.append(sentence)

        for idx, token in enumerate(tokens):
            total_tokens += 1
            lower = token.lower()
            if lower in STE100_UNAPPROVED_WORDS:
                unapproved.append(token)
                continue
            if _is_in_ste_vocab(lower) or _is_technical_name(
                token, at_sentence_start=(idx == 0)
            ):
                approved_tokens += 1
            else:
                unapproved.append(token)

    ratio = round(approved_tokens / total_tokens, 4) if total_tokens > 0 else 0.0
    violations: list[str] = []
    if max_words > max_words_per_sentence:
        violations.append(
            f"Sentence word count {max_words} exceeds limit of {max_words_per_sentence}."
        )
    if ratio < min_ste_ratio:
        violations.append(
            f"ASD-STE100 ratio {ratio:.2f} is below required minimum {min_ste_ratio:.2f}."
        )

    return SteValidationResult(
        is_valid=(len(violations) == 0),
        ste_compliance_ratio=ratio,
        sentence_count=len(raw_sentences),
        max_sentence_words=max_words,
        unapproved_words=unapproved,
        oversized_sentences=oversized,
        violations=violations,
    )


def _rewrite_to_ste_tokens(text: str, *, max_words: int = 12) -> str:
    """Normalize arbitrary text into concise STE-safe tokens bounded by `max_words`."""
    tokens = _TOKEN_RE.findall(text)
    cleaned: list[str] = []
    for idx, token in enumerate(tokens):
        lower = token.lower()
        if lower in STE100_REPLACEMENTS:
            cleaned.append(STE100_REPLACEMENTS[lower])
        elif lower in STE100_UNAPPROVED_WORDS:
            continue
        elif _is_in_ste_vocab(lower) or _is_technical_name(
            token, at_sentence_start=(idx == 0)
        ):
            cleaned.append(token)
        else:
            # Preserve unknown lowercase terms only as hyphenated/titled technical tags when short.
            if len(cleaned) < max_words:
                cleaned.append(token.capitalize())
        if len(cleaned) >= max_words:
            break
    return " ".join(cleaned)


class ResearchEvolver:
    """Synthesizes radar findings into Concept Law Sheets and a max-5 STE-100 Swipe Queue.

    Allocates zero sandbox prototype compute until a team member explicitly triggers
    `SwipeAction.RIGHT_BENCHMARK_PR`.
    """

    def __init__(
        self,
        *,
        max_weekly_cards: int = MAX_WEEKLY_SWIPE_CARDS,
        max_words_per_sentence: int = MAX_WORDS_PER_SENTENCE,
        min_ste_ratio: float = MIN_ASD_STE100_RATIO,
        sandbox_provisioner: SandboxProvisioner | None = None,
    ) -> None:
        if max_weekly_cards < 1:
            msg = f"max_weekly_cards must be >= 1, got {max_weekly_cards}."
            raise ValueError(msg)
        self.max_weekly_cards = max_weekly_cards
        self.max_words_per_sentence = max_words_per_sentence
        self.min_ste_ratio = min_ste_ratio
        self._sandbox_provisioner = sandbox_provisioner

        self._sheets: dict[str, ConceptLawSheet] = {}
        self._cards: dict[str, SwipeCard] = {}
        self._weekly_queues: dict[str, list[str]] = {}
        self._outcomes: dict[str, SwipeOutcome] = {}
        self._active_allocations: dict[str, ComputeAllocationRecord] = {}
        self._wiki_notes: list[str] = []
        self._benchmark_prs: list[dict[str, Any]] = []
        self._priority_hints: dict[str, float] = {}

    @property
    def active_allocations(self) -> dict[str, ComputeAllocationRecord]:
        """Return currently allocated sandbox prototype compute records."""
        return dict(self._active_allocations)

    @property
    def total_sandbox_allocations(self) -> int:
        """Return total number of sandbox prototype allocations made."""
        return len(self._active_allocations)

    @property
    def wiki_notes(self) -> list[str]:
        """Return markdown notes archived via `UP_WIKI_NOTES`."""
        return list(self._wiki_notes)

    @property
    def benchmark_prs(self) -> list[dict[str, Any]]:
        """Return benchmark PR specs triggered via `RIGHT_BENCHMARK_PR`."""
        return list(self._benchmark_prs)

    def get_weekly_queue(self, week_key: str) -> list[SwipeCard]:
        """Return the ordered SwipeCards currently queued for an ISO week."""
        return [self._cards[cid] for cid in self._weekly_queues.get(week_key, ())]

    def remaining_weekly_capacity(self, week_key: str) -> int:
        """Return remaining swipe card slots for the given ISO week."""
        used = len(self._weekly_queues.get(week_key, ()))
        return max(0, self.max_weekly_cards - used)

    def synthesize_law_sheets(
        self,
        source: RadarCycleReport | Sequence[RadarFinding],
        *,
        max_sheets: int | None = None,
        reference_time: datetime | None = None,
    ) -> list[ConceptLawSheet]:
        """Synthesize findings into First-Principles Concept Law Sheets (zero compute allocated)."""
        now = _ensure_utc(reference_time) if reference_time is not None else datetime.now(UTC)
        if isinstance(source, RadarCycleReport):
            findings = list(source.findings)
            gap_by_area = {g.capability_area: g.gap_delta for g in source.gap_threat_matrix}
        else:
            findings = list(source)
            gap_by_area = {}

        if not findings:
            return []

        friction_by_area: dict[str, list[RadarFinding]] = {}
        external_findings: list[RadarFinding] = []
        for item in findings:
            if item.source == FeedSource.LANGFUSE_FRICTION:
                friction_by_area.setdefault(item.capability_area, []).append(item)
            else:
                external_findings.append(item)

        # Fallback: if only Langfuse friction findings exist, synthesize from those directly.
        targets = external_findings if external_findings else findings

        ranked_targets = sorted(
            targets,
            key=lambda f: self._score_finding(f, gap_by_area.get(f.capability_area, 0.0)),
            reverse=True,
        )
        if max_sheets is not None:
            ranked_targets = ranked_targets[: max(0, max_sheets)]

        synthesized: list[ConceptLawSheet] = []
        for finding in ranked_targets:
            area = finding.capability_area
            local_friction = friction_by_area.get(area, [])

            # PaperQA2 pattern: grounded citations across primary finding and friction evidence.
            citations: list[str] = [
                f"{finding.finding_id} [{finding.source.value}]: {finding.title}"
                + (f" ({finding.url})" if finding.url else "")
            ]
            for fr in local_friction[:2]:
                citations.append(f"{fr.finding_id} [langfuse]: {fr.title}")

            # LightRAG pattern: dual-level entity-relation triples.
            edges: list[tuple[str, str, str]] = [
                (finding.finding_id, "advances", area),
                (finding.source.value, "surfaced", finding.finding_id),
            ]
            for tag in finding.tags[:3]:
                edges.append((tag, "modulates", area))
            for fr in local_friction[:2]:
                edges.append((fr.finding_id, "signals_gap_in", area))

            # HippoRAG pattern: associative multi-hop memory bridge.
            hops = [
                finding.finding_id,
                area,
                local_friction[0].finding_id if local_friction else "internal_baseline",
                "candidate-eval" if finding.candidate_model is not None else "wiki_law_index",
            ]

            first_law = self._derive_first_principles_law(finding, local_friction)
            math_form = self._derive_algorithmic_form(finding, gap_by_area.get(area, 0.0))
            failure_modes = self._derive_failure_modes(finding, local_friction)
            confidence = round(
                min(
                    1.0,
                    max(
                        0.1,
                        0.55 * finding.relevance_score
                        + 0.30 * finding.novelty_score
                        + (0.15 if local_friction else 0.05),
                    ),
                ),
                4,
            )

            sheet = ConceptLawSheet(
                sheet_id=f"law-{finding.finding_id}",
                title=finding.title,
                capability_area=area,
                synthesis_pattern="PaperQA2+LightRAG+HippoRAG",
                first_principles_law=first_law,
                mathematical_or_algorithmic_form=math_form,
                evidence_citations=citations,
                entity_graph_edges=edges,
                associative_bridge_hops=hops,
                failure_modes=failure_modes,
                confidence=confidence,
                primary_finding_id=finding.finding_id,
                candidate_model=finding.candidate_model,
                created_at=now,
            )
            self._sheets[sheet.sheet_id] = sheet
            self._priority_hints[sheet.sheet_id] = self._score_finding(
                finding, gap_by_area.get(area, 0.0)
            )
            synthesized.append(sheet)

        return synthesized

    @staticmethod
    def _score_finding(finding: RadarFinding, area_gap: float) -> float:
        candidate_bonus = 0.08 if finding.candidate_model is not None else 0.0
        gap_bonus = max(0.0, area_gap) * 0.4
        return min(
            1.0,
            0.50 * finding.relevance_score
            + 0.30 * finding.novelty_score
            + 0.20 * finding.friction_severity
            + candidate_bonus
            + gap_bonus,
        )

    @staticmethod
    def _derive_first_principles_law(
        finding: RadarFinding,
        friction_items: Sequence[RadarFinding],
    ) -> str:
        area = finding.capability_area.replace("_", " ")
        if friction_items:
            return (
                f"In {area}, coupling {finding.title} with internal Langfuse friction signals "
                f"bounds error propagation before production routing drift occurs."
            )
        return (
            f"In {area}, isolating {finding.title} under shadow evaluation preserves "
            f"production invariants while bounding regression risk."
        )

    @staticmethod
    def _derive_algorithmic_form(finding: RadarFinding, gap_delta: float) -> str:
        bench = finding.metrics.get("benchmark_score")
        if bench is not None:
            return (
                f"Score_ext={bench:.3f}, GapDelta={gap_delta:+.3f}, "
                f"Gate(RIGHT_BENCHMARK_PR) => Compute > 0 iff human_approved"
            )
        return (
            f"Priority = 0.50*R({finding.relevance_score:.2f}) + "
            f"0.30*N({finding.novelty_score:.2f}) + Gap({gap_delta:+.2f}); Compute=0 until swipe"
        )

    @staticmethod
    def _derive_failure_modes(
        finding: RadarFinding,
        friction_items: Sequence[RadarFinding],
    ) -> list[str]:
        modes = [
            f"Distribution mismatch between {finding.source.value} benchmarks and live traces.",
            "Unverified tail-latency regression if promoted outside `candidate-eval` canary.",
        ]
        if friction_items:
            modes.append(
                f"Recurring friction ({friction_items[0].title}) if root cause is unaddressed."
            )
        return modes

    def build_weekly_swipe_queue(
        self,
        sheets: Sequence[ConceptLawSheet],
        *,
        reference_time: datetime | None = None,
    ) -> list[SwipeCard]:
        """Build ASD-STE100 compliant SwipeCards capped at max 5 per ISO week.

        Allocates zero sandbox prototype compute.
        """
        now = _ensure_utc(reference_time) if reference_time is not None else datetime.now(UTC)
        week_key = _iso_week_key(now)
        existing_ids = self._weekly_queues.setdefault(week_key, [])
        existing_sheet_ids = {self._cards[cid].sheet_id for cid in existing_ids}

        remaining = self.max_weekly_cards - len(existing_ids)
        if remaining <= 0:
            return []

        ordered_sheets = sorted(
            (s for s in sheets if s.sheet_id not in existing_sheet_ids),
            key=lambda s: (self._priority_hints.get(s.sheet_id, s.confidence), s.confidence),
            reverse=True,
        )

        newly_queued: list[SwipeCard] = []
        for sheet in ordered_sheets[:remaining]:
            self._sheets.setdefault(sheet.sheet_id, sheet)
            summary_ste, action_ste = self._compose_ste_card_text(sheet)
            validation = validate_asd_ste100(
                f"{summary_ste} {action_ste}",
                max_words_per_sentence=self.max_words_per_sentence,
                min_ste_ratio=self.min_ste_ratio,
            )
            priority = round(self._priority_hints.get(sheet.sheet_id, sheet.confidence), 4)
            card = SwipeCard(
                card_id=f"card-{week_key}-{uuid4().hex[:8]}",
                sheet_id=sheet.sheet_id,
                finding_id=sheet.primary_finding_id,
                week_key=week_key,
                title=sheet.title,
                summary_ste=summary_ste,
                action_prompt_ste=action_ste,
                ste_compliance_ratio=validation.ste_compliance_ratio,
                max_sentence_words=validation.max_sentence_words,
                priority_score=priority,
                candidate_model=sheet.candidate_model,
                created_at=now,
            )
            self._cards[card.card_id] = card
            existing_ids.append(card.card_id)
            newly_queued.append(card)

        return newly_queued

    def _compose_ste_card_text(self, sheet: ConceptLawSheet) -> tuple[str, str]:
        """Compose short active ASD-STE100 sentences (`<= 20` words each, `>= 80%` STE)."""
        area_tag = sheet.capability_area.replace("_", "-")
        short_title = _rewrite_to_ste_tokens(sheet.title, max_words=6) or sheet.primary_finding_id
        s1 = f"New finding {short_title} targets {area_tag} area."
        s2 = f"Evidence links {len(sheet.evidence_citations)} records with zero idle compute."
        summary_ste = f"{s1} {s2}"

        if sheet.candidate_model is not None:
            action_ste = (
                "Swipe right to run candidate-eval benchmark PR. "
                "Swipe up for wiki notes or left to drop."
            )
        else:
            action_ste = (
                "Swipe right to run sandbox benchmark PR. "
                "Swipe up to save wiki notes or left to drop."
            )
        return summary_ste, action_ste

    def handle_swipe(
        self,
        card_id: str,
        action: SwipeAction,
        *,
        actor: str,
        reference_time: datetime | None = None,
    ) -> SwipeOutcome:
        """Process a human triage swipe; allocate sandbox compute ONLY on RIGHT_BENCHMARK_PR."""
        clean_actor = actor.strip()
        if not clean_actor:
            msg = "A non-empty team member actor is required to process a swipe action."
            raise ValueError(msg)
        if card_id not in self._cards:
            msg = f"Unknown SwipeCard {card_id!r}."
            raise ValueError(msg)
        if card_id in self._outcomes:
            msg = f"SwipeCard {card_id!r} was already processed."
            raise ValueError(msg)

        now = _ensure_utc(reference_time) if reference_time is not None else datetime.now(UTC)
        card = self._cards[card_id]
        sheet = self._sheets.get(card.sheet_id)

        if action == SwipeAction.LEFT_DISMISS:
            outcome = SwipeOutcome(
                card_id=card_id,
                action=action,
                actor=clean_actor,
                processed_at=now,
                sandbox_compute_allocated=False,
                archived=True,
            )
        elif action == SwipeAction.UP_WIKI_NOTES:
            wiki_md = self._format_wiki_note(card, sheet, clean_actor, now)
            self._wiki_notes.append(wiki_md)
            outcome = SwipeOutcome(
                card_id=card_id,
                action=action,
                actor=clean_actor,
                processed_at=now,
                sandbox_compute_allocated=False,
                wiki_note_markdown=wiki_md,
            )
        elif action == SwipeAction.RIGHT_BENCHMARK_PR:
            allocation = self._allocate_sandbox_compute(card, clean_actor, now)
            self._active_allocations[card_id] = allocation
            pr_payload = self._build_benchmark_pr_payload(card, sheet, allocation, clean_actor, now)
            self._benchmark_prs.append(pr_payload)
            outcome = SwipeOutcome(
                card_id=card_id,
                action=action,
                actor=clean_actor,
                processed_at=now,
                sandbox_compute_allocated=True,
                allocation=allocation,
                benchmark_pr_payload=pr_payload,
            )
        else:
            msg = f"Unsupported SwipeAction: {action!r}."
            raise ValueError(msg)

        self._outcomes[card_id] = outcome
        return outcome

    def _allocate_sandbox_compute(
        self,
        card: SwipeCard,
        actor: str,
        now: datetime,
    ) -> ComputeAllocationRecord:
        if self._sandbox_provisioner is not None:
            record = self._sandbox_provisioner(card, actor)
            if record.action != SwipeAction.RIGHT_BENCHMARK_PR:
                msg = "Sandbox compute allocation must correspond to RIGHT_BENCHMARK_PR."
                raise ValueError(msg)
            return record
        return ComputeAllocationRecord(
            allocation_id=f"sbx-{uuid4().hex[:10]}",
            card_id=card.card_id,
            triggered_by=actor,
            action=SwipeAction.RIGHT_BENCHMARK_PR,
            sandbox_tier="ephemeral-eval",
            cpu_cores=4,
            gpu_count=1 if card.candidate_model is not None else 0,
            ttl_minutes=60,
            allocated_at=now,
        )

    @staticmethod
    def _format_wiki_note(
        card: SwipeCard,
        sheet: ConceptLawSheet | None,
        actor: str,
        now: datetime,
    ) -> str:
        law = sheet.first_principles_law if sheet is not None else card.summary_ste
        citations = "\n".join(f"- {c}" for c in (sheet.evidence_citations if sheet else []))
        return (
            f"# {card.title}\n"
            f"- Card: `{card.card_id}` | Week: `{card.week_key}` | Archived by: `{actor}`\n"
            f"- Timestamp: `{now.isoformat()}`\n\n"
            f"## First-Principles Law\n{law}\n\n"
            f"## Citations\n{citations or '- None'}\n"
        )

    @staticmethod
    def _build_benchmark_pr_payload(
        card: SwipeCard,
        sheet: ConceptLawSheet | None,
        allocation: ComputeAllocationRecord,
        actor: str,
        now: datetime,
    ) -> dict[str, Any]:
        return {
            "pr_branch": f"bench/{card.finding_id.lower()}",
            "card_id": card.card_id,
            "sheet_id": card.sheet_id,
            "finding_id": card.finding_id,
            "title": f"[Benchmark PR] {card.title}",
            "triggered_by": actor,
            "allocation_id": allocation.allocation_id,
            "candidate_alias": "candidate-eval" if card.candidate_model is not None else None,
            "candidate_model": (
                card.candidate_model.litellm_model if card.candidate_model is not None else None
            ),
            "first_principles_law": sheet.first_principles_law if sheet is not None else "",
            "created_at": now.isoformat(),
        }

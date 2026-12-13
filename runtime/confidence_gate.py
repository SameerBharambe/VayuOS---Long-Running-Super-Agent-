"""Confidence and blast-radius gate with ASD-STE100 clarifying questions."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, Field, field_validator

BlastRadius = Literal["low", "medium", "high"]

_VALID_BLAST_RADII: frozenset[str] = frozenset({"low", "medium", "high"})
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_WORD_RE = re.compile(r"\S+")


def max_sentence_word_count(text: str) -> int:
    """Return the maximum word count across all sentences in text."""
    sentences = [segment.strip() for segment in _SENTENCE_SPLIT_RE.split(text) if segment.strip()]
    if not sentences:
        return 0
    return max(len(_WORD_RE.findall(sentence)) for sentence in sentences)


def _sanitize_action_label(action_name: str) -> str:
    """Return a concise action label so interpolated questions stay under 20 words."""
    words = _WORD_RE.findall(action_name.strip())
    if not words:
        return "this action"
    return " ".join(words[:3])


class ClarificationRequest(BaseModel):
    """Single concise clarifying question adhering to ASD-STE100 length limits."""

    field: str
    question: str
    required: bool = True

    @field_validator("question")
    @classmethod
    def validate_ste100_sentence_length(cls, value: str) -> str:
        """Ensure question is non-empty and every sentence has at most 20 words."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Clarification question must not be empty.")
        if max_sentence_word_count(cleaned) > 20:
            raise ValueError("Clarification question sentences must not exceed 20 words.")
        return cleaned


class GateDecision(BaseModel):
    """Outcome emitted by ConfidenceGate evaluation."""

    allowed: bool
    halted: bool
    reason: str
    calibrated_confidence: float
    threshold: float
    blast_radius: BlastRadius
    override_applied: bool = False
    questions: list[ClarificationRequest] = Field(default_factory=list)


class ConfidenceGate:
    """Halts low-confidence or elevated-blast-radius actions with STE-100 questions."""

    def __init__(self, threshold: float = 0.80) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold}")
        self.threshold = threshold

    def evaluate(
        self,
        calibrated_confidence: float,
        blast_radius: BlastRadius = "low",
        *,
        action_name: str = "this action",
        explicit_override: bool = False,
        context: Mapping[str, object] | None = None,
    ) -> GateDecision:
        """Evaluate confidence and blast radius, halting with 2-3 clarifying questions if unsafe."""
        if not 0.0 <= calibrated_confidence <= 1.0:
            raise ValueError(
                f"calibrated_confidence must be between 0.0 and 1.0, got {calibrated_confidence}"
            )
        if blast_radius not in _VALID_BLAST_RADII:
            raise ValueError(f"Unsupported blast_radius: {blast_radius}")

        halt_for_confidence = calibrated_confidence < self.threshold
        halt_for_blast = blast_radius in {"medium", "high"} and not explicit_override
        should_halt = halt_for_confidence or halt_for_blast

        if not should_halt:
            override_used = blast_radius in {"medium", "high"} and explicit_override
            reason = (
                "Explicit override approved elevated blast radius above confidence threshold."
                if override_used
                else "Confidence meets threshold and blast radius is within policy."
            )
            return GateDecision(
                allowed=True,
                halted=False,
                reason=reason,
                calibrated_confidence=calibrated_confidence,
                threshold=self.threshold,
                blast_radius=blast_radius,
                override_applied=override_used,
                questions=[],
            )

        questions = self._build_questions(
            action_name=action_name,
            halt_for_confidence=halt_for_confidence,
            halt_for_blast=halt_for_blast,
            blast_radius=blast_radius,
            context=context,
        )
        reasons: list[str] = []
        if halt_for_confidence:
            reasons.append(
                f"calibrated_confidence {calibrated_confidence:.2f} < threshold {self.threshold:.2f}"
            )
        if halt_for_blast:
            reasons.append(f"blast_radius '{blast_radius}' lacks explicit override")

        return GateDecision(
            allowed=False,
            halted=True,
            reason="; ".join(reasons),
            calibrated_confidence=calibrated_confidence,
            threshold=self.threshold,
            blast_radius=blast_radius,
            override_applied=False,
            questions=questions,
        )

    def _build_questions(
        self,
        *,
        action_name: str,
        halt_for_confidence: bool,
        halt_for_blast: bool,
        blast_radius: BlastRadius,
        context: Mapping[str, object] | None,
    ) -> list[ClarificationRequest]:
        """Generate 2-3 active-voice ASD-STE100 questions of at most 20 words each."""
        label = _sanitize_action_label(action_name)
        target_hint = "target"
        if context and isinstance(context.get("target"), str):
            target_words = _WORD_RE.findall(str(context["target"]))
            if target_words:
                target_hint = " ".join(target_words[:2])

        questions: list[ClarificationRequest] = []
        if halt_for_confidence:
            questions.append(
                ClarificationRequest(
                    field="target_scope",
                    question=f"Which exact {target_hint} should {label} modify?",
                )
            )
            questions.append(
                ClarificationRequest(
                    field="success_criteria",
                    question=f"What exact output confirms that {label} succeeded?",
                )
            )

        if halt_for_blast:
            questions.append(
                ClarificationRequest(
                    field="explicit_override",
                    question=f"Do you approve {blast_radius} blast radius for {label}?",
                )
            )
            if not halt_for_confidence:
                questions.append(
                    ClarificationRequest(
                        field="rollback_plan",
                        question=f"Which rollback step reverses {label} if it fails?",
                    )
                )

        return questions[:3]

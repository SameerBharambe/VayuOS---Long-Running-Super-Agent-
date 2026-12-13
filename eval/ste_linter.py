"""ASD-STE100 Simplified Technical English deterministic linter."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, Field

DEFAULT_MAX_WORDS_PER_SENTENCE = 20
DEFAULT_MIN_STE_SCORE = 0.80

BANNED_PHRASES: dict[str, str] = {
    "in order to": "to",
    "due to the fact that": "because",
    "at this point in time": "now",
    "at the present time": "now",
    "in the event that": "if",
    "for the purpose of": "for",
    "with regard to": "about",
    "with respect to": "about",
    "in accordance with": "under",
    "prior to": "before",
    "subsequent to": "after",
    "in close proximity to": "near",
    "on a daily basis": "daily",
    "take into consideration": "consider",
    "make a decision": "decide",
    "perform an analysis": "analyze",
    "is able to": "can",
    "are able to": "can",
    "has the ability to": "can",
    "a large number of": "many",
    "the majority of": "most",
    "utilize": "use",
    "utilization": "use",
    "leverage": "use",
    "facilitate": "help",
    "commence": "start",
    "endeavor": "try",
    "ascertain": "check",
    "aforementioned": "this",
    "heretofore": "before",
    "hereinafter": "below",
    "going forward": "from now on",
    "circle back": "follow up",
    "low-hanging fruit": "easy task",
    "move the needle": "improve",
    "deep dive": "review",
    "synergy": "cooperation",
    "holistic": "complete",
}

_BE_FORMS: frozenset[str] = frozenset(
    {"am", "is", "are", "was", "were", "be", "being", "been"}
)

_INTERVENING_ADVERBS: frozenset[str] = frozenset(
    {
        "not",
        "never",
        "also",
        "always",
        "often",
        "now",
        "still",
        "already",
        "just",
        "only",
        "recently",
        "currently",
        "automatically",
        "manually",
        "immediately",
        "properly",
        "successfully",
        "explicitly",
        "implicitly",
        "safely",
        "strictly",
        "directly",
    }
)

_NON_ADVERB_LY_WORDS: frozenset[str] = frozenset(
    {
        "apply",
        "comply",
        "family",
        "fly",
        "imply",
        "july",
        "multiply",
        "rely",
        "reply",
        "supply",
    }
)

_NON_PARTICIPLE_ED_WORDS: frozenset[str] = frozenset(
    {
        "bed",
        "bled",
        "creed",
        "deed",
        "fled",
        "greed",
        "hundred",
        "naked",
        "need",
        "red",
        "sacred",
        "seed",
        "shed",
        "sled",
        "speed",
        "steed",
        "wed",
        "weed",
        "wicked",
    }
)

_IRREGULAR_PAST_PARTICIPLES: frozenset[str] = frozenset(
    {
        "beaten",
        "begun",
        "bitten",
        "blown",
        "born",
        "broken",
        "brought",
        "built",
        "bought",
        "cast",
        "caught",
        "chosen",
        "cut",
        "done",
        "drawn",
        "driven",
        "drunk",
        "eaten",
        "fallen",
        "fed",
        "felt",
        "fought",
        "flown",
        "forbidden",
        "forgotten",
        "forgiven",
        "found",
        "frozen",
        "given",
        "gone",
        "grown",
        "held",
        "hidden",
        "hit",
        "hung",
        "hurt",
        "kept",
        "known",
        "laid",
        "led",
        "left",
        "let",
        "lost",
        "made",
        "met",
        "overridden",
        "paid",
        "put",
        "read",
        "ridden",
        "risen",
        "run",
        "rung",
        "said",
        "seen",
        "sent",
        "set",
        "shaken",
        "shown",
        "shut",
        "sold",
        "spent",
        "split",
        "spoken",
        "spread",
        "stolen",
        "struck",
        "stuck",
        "sung",
        "sunk",
        "sworn",
        "swung",
        "taken",
        "taught",
        "thought",
        "thrown",
        "told",
        "torn",
        "understood",
        "withdrawn",
        "woken",
        "won",
        "worn",
        "written",
    }
)

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)(?<!\bvs)(?<=[.!?])\s+")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")


class STEViolationKind(StrEnum):
    """Supported ASD-STE100 rule violation categories."""

    SENTENCE_TOO_LONG = "sentence_too_long"
    PASSIVE_VOICE = "passive_voice"
    BANNED_PHRASE = "banned_phrase"


class STEViolation(BaseModel):
    """Actionable ASD-STE100 lint violation for a single sentence."""

    kind: STEViolationKind
    sentence_index: int = Field(..., ge=0)
    sentence: str
    message: str
    suggestion: str = ""
    matched_text: str = ""
    word_count: int | None = None


class STEValidationResult(BaseModel):
    """Aggregate deterministic validation result for ASD-STE100 compliance."""

    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    min_ste_score: float = Field(..., ge=0.0, le=1.0)
    max_words_per_sentence: int = Field(..., ge=1)
    sentence_count: int = Field(..., ge=0)
    violations: list[STEViolation] = Field(default_factory=list)
    summary: str = ""


def _is_intervening_adverb(token: str) -> bool:
    """Return True when a token is an adverb or negator between 'be' and a participle."""
    lowered = token.lower()
    if lowered in _INTERVENING_ADVERBS:
        return True
    return (
        lowered.endswith("ly")
        and len(lowered) > 3
        and lowered.isalpha()
        and lowered not in _NON_ADVERB_LY_WORDS
    )


def _is_past_participle(token: str) -> bool:
    """Return True when a token is a regular -ed or irregular past participle."""
    lowered = token.lower()
    if not lowered.isalpha():
        return False
    if lowered in _IRREGULAR_PAST_PARTICIPLES:
        return True
    if lowered in _NON_PARTICIPLE_ED_WORDS or lowered.endswith("eed"):
        return False
    return len(lowered) >= 4 and lowered.endswith("ed")


class STELinter:
    """Deterministic validator enforcing ASD-STE100 writing rules."""

    def __init__(
        self,
        *,
        max_words_per_sentence: int = DEFAULT_MAX_WORDS_PER_SENTENCE,
        min_ste_score: float = DEFAULT_MIN_STE_SCORE,
        banned_phrases: Mapping[str, str] | None = None,
    ) -> None:
        if max_words_per_sentence < 1:
            raise ValueError("max_words_per_sentence must be >= 1")
        if not (0.0 <= min_ste_score <= 1.0):
            raise ValueError("min_ste_score must be in [0.0, 1.0]")

        self.max_words_per_sentence = max_words_per_sentence
        self.min_ste_score = min_ste_score
        self.banned_phrases: dict[str, str] = (
            dict(banned_phrases) if banned_phrases is not None else dict(BANNED_PHRASES)
        )
        self._banned_patterns: list[tuple[str, str, re.Pattern[str]]] = [
            (
                phrase,
                replacement,
                re.compile(rf"(?i)(?<!\w){re.escape(phrase)}(?!\w)"),
            )
            for phrase, replacement in sorted(
                self.banned_phrases.items(),
                key=lambda item: len(item[0]),
                reverse=True,
            )
        ]

    def split_sentences(self, text: str) -> list[str]:
        """Split bulleted or prose text into normalized sentence units."""
        sentences: list[str] = []
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            cleaned_line = _BULLET_PREFIX_RE.sub("", stripped).strip()
            if not cleaned_line:
                continue
            for part in _SENTENCE_SPLIT_RE.split(cleaned_line):
                candidate = part.strip()
                if candidate:
                    sentences.append(candidate)
        return sentences

    def count_words(self, sentence: str) -> int:
        """Count lexical word tokens in a sentence."""
        return len(_WORD_TOKEN_RE.findall(sentence))

    def _check_sentence_length(
        self,
        sentence: str,
        sentence_index: int,
    ) -> list[STEViolation]:
        """Check that a sentence does not exceed max_words_per_sentence."""
        word_count = self.count_words(sentence)
        if word_count <= self.max_words_per_sentence:
            return []
        return [
            STEViolation(
                kind=STEViolationKind.SENTENCE_TOO_LONG,
                sentence_index=sentence_index,
                sentence=sentence,
                word_count=word_count,
                matched_text=sentence,
                message=(
                    f"Sentence has {word_count} words, exceeding the limit of "
                    f"{self.max_words_per_sentence} words."
                ),
                suggestion="Split this sentence into shorter imperative or single-clause statements.",
            )
        ]

    def _check_passive_voice(
        self,
        sentence: str,
        sentence_index: int,
    ) -> list[STEViolation]:
        """Flag 'be + past participle' passive voice constructions."""
        tokens = _WORD_TOKEN_RE.findall(sentence)
        violations: list[STEViolation] = []
        idx = 0
        while idx < len(tokens):
            if tokens[idx].lower() not in _BE_FORMS:
                idx += 1
                continue

            lookahead = idx + 1
            adverb_steps = 0
            while lookahead < len(tokens) and adverb_steps < 2:
                if _is_intervening_adverb(tokens[lookahead]):
                    lookahead += 1
                    adverb_steps += 1
                else:
                    break

            # Defer to a consecutive 'be' form (e.g., "is being deployed" -> "being deployed").
            if lookahead < len(tokens) and tokens[lookahead].lower() in _BE_FORMS:
                idx += 1
                continue

            if lookahead < len(tokens) and _is_past_participle(tokens[lookahead]):
                matched = " ".join(tokens[idx : lookahead + 1])
                violations.append(
                    STEViolation(
                        kind=STEViolationKind.PASSIVE_VOICE,
                        sentence_index=sentence_index,
                        sentence=sentence,
                        matched_text=matched,
                        message=f"Passive voice detected ('{matched}').",
                        suggestion="Rewrite in active voice with an explicit actor or imperative verb.",
                    )
                )
                idx = lookahead + 1
                continue

            idx += 1
        return violations

    def _check_banned_phrases(
        self,
        sentence: str,
        sentence_index: int,
    ) -> list[STEViolation]:
        """Flag verbose or jargon phrases mapped to simpler STE alternatives."""
        violations: list[STEViolation] = []
        for _phrase, replacement, pattern in self._banned_patterns:
            for match in pattern.finditer(sentence):
                matched = match.group(0)
                violations.append(
                    STEViolation(
                        kind=STEViolationKind.BANNED_PHRASE,
                        sentence_index=sentence_index,
                        sentence=sentence,
                        matched_text=matched,
                        message=f"Banned verbose or jargon phrase detected ('{matched}').",
                        suggestion=f"Replace '{matched}' with '{replacement}'.",
                    )
                )
        return violations

    def lint(self, text: str) -> STEValidationResult:
        """Validate text against ASD-STE100 constraints and return exact score + violations."""
        sentences = self.split_sentences(text)
        sentence_count = len(sentences)
        if sentence_count == 0:
            return STEValidationResult(
                passed=False,
                score=0.0,
                min_ste_score=self.min_ste_score,
                max_words_per_sentence=self.max_words_per_sentence,
                sentence_count=0,
                violations=[],
                summary="No sentences found to validate.",
            )

        violations: list[STEViolation] = []
        for idx, sentence in enumerate(sentences):
            violations.extend(self._check_sentence_length(sentence, idx))
            violations.extend(self._check_passive_voice(sentence, idx))
            violations.extend(self._check_banned_phrases(sentence, idx))

        raw_score = 1.0 - (len(violations) / sentence_count)
        score = max(0.0, round(raw_score, 4))
        passed = score >= self.min_ste_score
        status_label = "PASSED" if passed else "FAILED"
        summary = (
            f"STE-100 {status_label}: score={score:.4f} "
            f"(min={self.min_ste_score:.2f}), sentences={sentence_count}, "
            f"violations={len(violations)}."
        )

        return STEValidationResult(
            passed=passed,
            score=score,
            min_ste_score=self.min_ste_score,
            max_words_per_sentence=self.max_words_per_sentence,
            sentence_count=sentence_count,
            violations=violations,
            summary=summary,
        )


def lint_ste100(
    text: str,
    max_words_per_sentence: int = DEFAULT_MAX_WORDS_PER_SENTENCE,
    min_ste_score: float = DEFAULT_MIN_STE_SCORE,
) -> STEValidationResult:
    """Validate text using ASD-STE100 rules and return an STEValidationResult."""
    linter = STELinter(
        max_words_per_sentence=max_words_per_sentence,
        min_ste_score=min_ste_score,
    )
    return linter.lint(text)


__all__ = [
    "BANNED_PHRASES",
    "DEFAULT_MAX_WORDS_PER_SENTENCE",
    "DEFAULT_MIN_STE_SCORE",
    "STELinter",
    "STEValidationResult",
    "STEViolation",
    "STEViolationKind",
    "lint_ste100",
]

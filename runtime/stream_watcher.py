"""Deterministic sub-5 ms, $0 stream triage watcher with charter cosine matching."""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)

_DEFAULT_CHARTER: dict[str, Any] = {
    "mission": (
        "Maintain verifiable software delivery, monitor CI/CD pipelines, "
        "triage production incidents, and enforce security and rollback gates."
    ),
    "subscriptions": [
        "ci pipeline failure and test regression",
        "production outage and database latency alert",
        "security vulnerability advisory and dependency cve",
        "pull request review and deployment rollback verification",
    ],
}

_DEFAULT_URGENCY_PATTERNS: dict[str, str] = {
    "critical_incident": (
        r"\b(?:sev[- ]?[01]|p[01]|outage|service\s+down|panic|fatal|"
        r"breach|ransomware|exploit|cve-\d{4}-\d+)\b"
    ),
    "urgent_escalation": (
        r"\b(?:urgent|asap|immediately|emergency|rollback|"
        r"prod(?:uction)?\s+(?:fail(?:ed|ure)?|error|crash|broken)|build\s+failed)\b"
    ),
    "direct_question": r"(?:@\w+|\bplease\s+(?:review|check|approve|respond|reply)\b|\?$)",
    "acknowledgement_cue": r"\b(?:fyi|merged|deployed|resolved|fixed|lgtm|shipped|completed)\b",
}


class StreamAction(StrEnum):
    """Triage decision emitted for an incoming stream event."""

    REPLY = "reply"
    REACT = "react"
    INVESTIGATE = "investigate"
    SILENT_PASS = "silent_pass"


class StreamEvent(BaseModel):
    """Normalized inbound stream event evaluated by StreamWatcher."""

    event_id: str
    source: str = "stream"
    channel: str = ""
    sender: str = ""
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp_ms: int | None = None

    @field_validator("event_id")
    @classmethod
    def _validate_event_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("StreamEvent.event_id must not be empty.")
        return cleaned


class WatcherDecision(BaseModel):
    """Deterministic triage outcome including similarity, shadow audit, and fatigue metrics."""

    event_id: str
    action: StreamAction
    similarity_score: float
    urgency_matched: list[str] = Field(default_factory=list)
    matched_subscriptions: list[str] = Field(default_factory=list)
    shadow_audit: bool = False
    fatigue_saved_notifications: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float
    reason: str


def _normalize_token(token: str) -> str:
    """Apply lightweight deterministic suffix normalization for token matching."""
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokenize(text: str) -> Counter[str]:
    """Extract normalized non-stopword term frequencies from text."""
    counts: Counter[str] = Counter()
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS or len(raw) < 2:
            continue
        counts[_normalize_token(raw)] += 1
    return counts


def _vector_norm(vec: Mapping[str, int]) -> float:
    """Compute Euclidean norm of a sparse term-frequency vector."""
    return math.sqrt(sum(count * count for count in vec.values()))


def _cosine_similarity(
    left: Mapping[str, int],
    left_norm: float,
    right: Mapping[str, int],
    right_norm: float,
) -> float:
    """Compute cosine similarity between two pre-normed sparse term-frequency vectors."""
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = sum(weight * right.get(term, 0) for term, weight in left.items())
    if dot <= 0:
        return 0.0
    return min(1.0, dot / (left_norm * right_norm))


def _extract_charter_segments(charter_data: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Extract labeled mission and subscription strings from parsed charter data."""
    segments: list[tuple[str, str]] = []

    mission = charter_data.get("mission")
    if isinstance(mission, str) and mission.strip():
        segments.append(("mission", mission.strip()))
    elif isinstance(mission, Sequence) and not isinstance(mission, (str, bytes)):
        for idx, item in enumerate(mission):
            if isinstance(item, str) and item.strip():
                segments.append((f"mission:{idx}", item.strip()))

    subscriptions = charter_data.get("subscriptions")
    if isinstance(subscriptions, Sequence) and not isinstance(subscriptions, (str, bytes)):
        for idx, entry in enumerate(subscriptions):
            if isinstance(entry, str) and entry.strip():
                segments.append((entry.strip(), entry.strip()))
            elif isinstance(entry, Mapping):
                label = str(entry.get("name") or entry.get("topic") or f"sub:{idx}").strip()
                parts = [
                    str(entry[key]).strip()
                    for key in ("topic", "description", "keywords")
                    if key in entry and entry[key] is not None
                ]
                combined = " ".join(parts).strip()
                if combined:
                    segments.append((label, combined))

    for extra_key in ("responsibilities", "keywords", "watch_topics"):
        extra = charter_data.get(extra_key)
        if isinstance(extra, Sequence) and not isinstance(extra, (str, bytes)):
            for item in extra:
                if isinstance(item, str) and item.strip():
                    segments.append((item.strip(), item.strip()))

    return segments


class StreamWatcher:
    """Sub-5 ms, $0 deterministic stream watcher with regex urgency and charter similarity."""

    def __init__(
        self,
        charter_path: str | Path | None = None,
        *,
        charter_data: Mapping[str, Any] | None = None,
        similarity_threshold: float = 0.25,
        shadow_audit_rate: float = 0.10,
        urgency_patterns: Mapping[str, str | re.Pattern[str]] | None = None,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError(
                f"similarity_threshold must be between 0.0 and 1.0, got {similarity_threshold}"
            )
        if not 0.0 <= shadow_audit_rate <= 1.0:
            raise ValueError(
                f"shadow_audit_rate must be between 0.0 and 1.0, got {shadow_audit_rate}"
            )

        self.similarity_threshold = similarity_threshold
        self.shadow_audit_rate = shadow_audit_rate
        self._charter_data = self._load_charter(charter_path, charter_data)
        self._segments = self._build_segment_index(self._charter_data)

        raw_patterns = urgency_patterns if urgency_patterns is not None else _DEFAULT_URGENCY_PATTERNS
        self._urgency_rules: list[tuple[str, re.Pattern[str]]] = [
            (
                name,
                pattern if isinstance(pattern, re.Pattern) else re.compile(pattern, re.IGNORECASE),
            )
            for name, pattern in raw_patterns.items()
        ]

        self._total_events = 0
        self._silent_pass_count = 0
        self._fatigue_saved_total = 0
        self._shadow_audit_count = 0

    @staticmethod
    def _load_charter(
        charter_path: str | Path | None,
        charter_data: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if charter_data is not None:
            return {str(k): v for k, v in charter_data.items()}
        if charter_path is not None:
            path = Path(charter_path)
            if not path.is_file():
                raise FileNotFoundError(f"Charter file not found: {path}")
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                return {str(k): v for k, v in loaded.items()}
            return dict(_DEFAULT_CHARTER)

        default_path = Path("job_charter.yaml")
        if default_path.is_file():
            loaded = yaml.safe_load(default_path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                return {str(k): v for k, v in loaded.items()}
        return dict(_DEFAULT_CHARTER)

    @staticmethod
    def _build_segment_index(
        charter_data: Mapping[str, Any],
    ) -> list[tuple[str, Counter[str], float]]:
        segments = _extract_charter_segments(charter_data)
        if not segments:
            segments = _extract_charter_segments(_DEFAULT_CHARTER)
        indexed: list[tuple[str, Counter[str], float]] = []
        for label, text in segments:
            vec = _tokenize(text)
            norm = _vector_norm(vec)
            if norm > 0.0:
                indexed.append((label, vec, norm))
        return indexed

    def _should_shadow_audit(self, event_id: str) -> bool:
        """Deterministically sample shadow_audit_rate (default 10%) of dropped events."""
        if self.shadow_audit_rate <= 0.0:
            return False
        threshold_buckets = round(self.shadow_audit_rate * 100)
        digest = hashlib.blake2b(event_id.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest, "big") % 100
        return bucket < threshold_buckets

    def triage(self, event: StreamEvent) -> WatcherDecision:
        """Classify a stream event deterministically in < 5 ms at $0 inference cost."""
        start = time.perf_counter()

        event_vec = _tokenize(event.text)
        event_norm = _vector_norm(event_vec)

        best_similarity = 0.0
        matched_subs: list[str] = []
        for label, seg_vec, seg_norm in self._segments:
            score = _cosine_similarity(event_vec, event_norm, seg_vec, seg_norm)
            if score > best_similarity:
                best_similarity = score
            if score >= self.similarity_threshold:
                matched_subs.append(label)

        urgency_hits = [
            name for name, pattern in self._urgency_rules if pattern.search(event.text) is not None
        ]

        has_critical = "critical_incident" in urgency_hits or "urgent_escalation" in urgency_hits
        has_question = "direct_question" in urgency_hits
        has_ack = "acknowledgement_cue" in urgency_hits

        shadow_audit = False
        fatigue_saved = 0

        if has_critical:
            action = StreamAction.INVESTIGATE
            reason = f"Urgency rule matched ({', '.join(urgency_hits)}); escalating for investigation."
        elif best_similarity < self.similarity_threshold:
            action = StreamAction.SILENT_PASS
            fatigue_saved = 1
            shadow_audit = self._should_shadow_audit(event.event_id)
            reason = (
                f"Similarity {best_similarity:.3f} < threshold {self.similarity_threshold:.2f}; "
                "suppressed as SILENT_PASS to prevent notification fatigue."
            )
        elif has_question:
            action = StreamAction.REPLY
            reason = f"Charter similarity {best_similarity:.3f} with direct reply cue."
        elif has_ack and best_similarity < 0.65:
            action = StreamAction.REACT
            reason = f"Charter similarity {best_similarity:.3f} with acknowledgement cue."
        elif best_similarity >= 0.50:
            action = StreamAction.INVESTIGATE
            reason = f"High charter similarity {best_similarity:.3f} warrants investigation."
        else:
            action = StreamAction.REACT
            reason = f"Moderate charter similarity {best_similarity:.3f} warrants lightweight reaction."

        self._total_events += 1
        if action is StreamAction.SILENT_PASS:
            self._silent_pass_count += 1
            self._fatigue_saved_total += fatigue_saved
            if shadow_audit:
                self._shadow_audit_count += 1

        latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        return WatcherDecision(
            event_id=event.event_id,
            action=action,
            similarity_score=round(best_similarity, 6),
            urgency_matched=urgency_hits,
            matched_subscriptions=matched_subs,
            shadow_audit=shadow_audit,
            fatigue_saved_notifications=fatigue_saved,
            estimated_cost_usd=0.0,
            latency_ms=round(latency_ms, 4),
            reason=reason,
        )

    def stats(self) -> dict[str, int]:
        """Return cumulative triage, fatigue-savings, and shadow-audit counters."""
        return {
            "total_events": self._total_events,
            "silent_pass_count": self._silent_pass_count,
            "fatigue_saved_notifications": self._fatigue_saved_total,
            "shadow_audit_count": self._shadow_audit_count,
        }

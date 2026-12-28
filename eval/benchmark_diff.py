"""Live paired A/B benchmark diff runner for local dataset slices.

Compares two modes on a local JSONL slice of LongMemEval, LoCoMo, BFCL, or the
generic normalized schema:

- ``baseline``: raw lexical retrieval (no query rewrite, no ``as_of`` temporal
  lookup, no token saver).
- ``vayuos``: full ``MemoryLoop`` retrieval/act/reflect/maintain pipeline with
  deterministic query rewrite, ``as_of`` RRF retrieval, provenance checks, and
  the token saver flag enabled.

All metrics come from live model responses on the supplied slice. The runner
never hardcodes, fabricates, or extrapolates dataset scores. If the dataset
file is missing or no live provider is reachable/configured, it exits with a
clear message and a non-zero exit code.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pydantic import BaseModel, Field  # noqa: E402

from memory.quarantine_manager import QuarantineManager  # noqa: E402
from memory.temporal_store import GraphitiTemporalStore, SupermemoryStore  # noqa: E402
from runtime.builtin_plugins import (  # noqa: E402
    AsOfRetrievalPlugin,
    RetrievalInput,
    build_default_registry,
)
from runtime.checkpoint_store import CheckpointStore  # noqa: E402
from runtime.memory_loop import MemoryLoop  # noqa: E402
from runtime.model_router import (  # noqa: E402
    ChatMessage,
    CompletionRequest,
    ModelUnavailableError,
    UnifiedModelRouter,
)
from runtime.plugin_registry import PluginContext  # noqa: E402
from runtime.policy_guard import PolicyGuard, SandboxConfig  # noqa: E402
from runtime.provider_catalog import ProviderSpec, catalog_specs  # noqa: E402
from runtime.trace_store import TraceStore  # noqa: E402

ModeName = Literal["baseline", "vayuos"]
ModeSelection = Literal["both", "baseline", "vayuos"]
ModelTierName = Literal["heavy", "balanced", "fast"]
SourceKind = Literal["user_stated", "document", "agent_inference"]

_BASELINE_LIMIT = 5
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "doing",
        "have",
        "has",
        "had",
        "what",
        "when",
        "where",
        "who",
        "whom",
        "which",
        "why",
        "how",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "about",
        "from",
        "by",
        "as",
        "into",
        "please",
        "tell",
        "me",
        "my",
        "i",
        "you",
        "your",
        "we",
        "our",
        "they",
        "their",
        "there",
        "can",
        "could",
        "would",
        "should",
        "will",
        "if",
    }
)
_ABSTAIN_PHRASES: tuple[str, ...] = (
    "i don't know",
    "i do not know",
    "not enough information",
    "no information",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "not mentioned",
    "not provided",
    "unanswerable",
    "unknown",
    "no relevant",
)
_SOURCE_KINDS: frozenset[str] = frozenset({"user_stated", "document", "agent_inference"})


class BenchmarkError(RuntimeError):
    """Base error for benchmark diff input and provider failures."""


class BenchmarkInputError(BenchmarkError):
    """Invalid CLI input, missing dataset, or unconfigured provider."""


class BenchmarkDatasetError(BenchmarkError):
    """Malformed local dataset slice."""


class BenchmarkUnavailableError(BenchmarkError):
    """No live model response could be recorded for a requested mode."""


class MemoryRecord(BaseModel):
    """One seeded memory entry with a dataset-level source label."""

    source_id: str
    content: str
    source_kind: SourceKind = "document"


class EdgeRecord(BaseModel):
    """One seeded bi-temporal graph edge with a dataset-level source label."""

    source_id: str
    subject: str
    predicate: str
    object: str
    valid_at: datetime
    invalid_at: datetime | None = None


class BenchmarkRow(BaseModel):
    """Normalized benchmark item used by both modes."""

    row_id: str
    dataset: str
    question: str
    gold_answers: list[str] = Field(default_factory=list)
    unanswerable: bool = False
    as_of: datetime | None = None
    gold_source_ids: list[str] = Field(default_factory=list)
    memories: list[MemoryRecord] = Field(default_factory=list)
    edges: list[EdgeRecord] = Field(default_factory=list)


class RowResult(BaseModel):
    """One mode's measured result for one dataset row."""

    row_id: str
    dataset: str
    mode: ModeName
    answer: str = ""
    abstained: bool = False
    correct: bool = False
    exact_match: bool = False
    f1: float = 0.0
    has_temporal: bool = False
    unanswerable: bool = False
    has_gold_sources: bool = False
    citation_hit: bool | None = None
    citations: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    tokens_used: int = 0
    tokens_saved: int = 0
    cost_usd: float = 0.0
    provider_id: str | None = None
    model_id: str | None = None
    rewritten_query: str | None = None
    error: str | None = None


class ModeMetrics(BaseModel):
    """Aggregated measured metrics for one mode."""

    mode: ModeName
    rows_scored: int
    rows_error: int
    accuracy: float | None = None
    exact_match: float | None = None
    f1: float | None = None
    temporal_accuracy: float | None = None
    abstention_accuracy: float | None = None
    citation_hit_rate: float | None = None
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    total_tokens: int = 0
    tokens_saved: int = 0
    cost_usd: float = 0.0
    provider_id: str | None = None
    model_id: str | None = None


class MetricDelta(BaseModel):
    """Measured difference ``vayuos - baseline`` for each metric."""

    accuracy: float | None = None
    exact_match: float | None = None
    f1: float | None = None
    temporal_accuracy: float | None = None
    abstention_accuracy: float | None = None
    citation_hit_rate: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    total_tokens: int | None = None
    tokens_saved: int | None = None
    cost_usd: float | None = None


class BenchmarkDiffReport(BaseModel):
    """Structured JSON scorecard plus Markdown diff table for one A/B run."""

    benchmark: str = "vayu-benchmark-diff"
    generated_at: str
    dataset_path: str
    dataset_name: str
    provider_requested: str
    tier: str
    mode_selection: str
    rows_loaded: int
    evaluation_mode: str = "live_llm"
    notes: list[str] = Field(default_factory=list)
    modes: dict[str, ModeMetrics] = Field(default_factory=dict)
    delta: MetricDelta | None = None
    per_row: list[RowResult] = Field(default_factory=list)
    markdown_table: str = ""


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return " ".join(part for part in (_text(item) for item in value) if part)
    return str(value).strip()


def _gold_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [item for item in (_text(entry) for entry in value) if item]
    text = _text(value)
    return [text] if text else []


def _source_kind(value: Any) -> SourceKind:
    raw = _text(value)
    if raw in _SOURCE_KINDS:
        return raw  # type: ignore[return-value]
    return "document"


def _parse_datetime(value: Any, *, field: str, row_id: str) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        parsed = datetime.fromtimestamp(float(value), tz=UTC)
    else:
        raw = _text(value)
        if not raw:
            return None
        candidate = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            parsed = datetime.fromisoformat(candidate)
        except ValueError as exc:
            raise BenchmarkDatasetError(
                f"{row_id}: invalid {field} value {raw!r}; expected ISO-8601."
            ) from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _memories_from_rows(value: Any, row_id: str) -> list[MemoryRecord]:
    source = value if isinstance(value, list) else []
    memories: list[MemoryRecord] = []
    for index, item in enumerate(source):
        if isinstance(item, str):
            content = item.strip()
            source_id = f"{row_id}#mem-{index}"
            kind: SourceKind = "document"
        elif isinstance(item, dict):
            content = _text(
                item.get("content")
                or item.get("text")
                or item.get("value")
                or item.get("memory")
            )
            source_id = (
                _text(item.get("id") or item.get("source_id") or item.get("dia_id"))
                or f"{row_id}#mem-{index}"
            )
            kind = _source_kind(item.get("source_kind"))
        else:
            continue
        if content:
            memories.append(MemoryRecord(source_id=source_id, content=content, source_kind=kind))
    return memories


def _edges_from_rows(value: Any, row_id: str) -> list[EdgeRecord]:
    source = value if isinstance(value, list) else []
    edges: list[EdgeRecord] = []
    for index, item in enumerate(source):
        if not isinstance(item, dict):
            continue
        subject = _text(item.get("subject"))
        predicate = _text(item.get("predicate"))
        obj = _text(item.get("object"))
        if not (subject and predicate and obj):
            raise BenchmarkDatasetError(
                f"{row_id}: edge #{index} needs non-empty subject, predicate, and object."
            )
        valid_at = _parse_datetime(
            item.get("valid_at"), field=f"edges[{index}].valid_at", row_id=row_id
        )
        if valid_at is None:
            raise BenchmarkDatasetError(f"{row_id}: edge #{index} needs valid_at.")
        invalid_at = _parse_datetime(
            item.get("invalid_at"), field=f"edges[{index}].invalid_at", row_id=row_id
        )
        source_id = (
            _text(item.get("id") or item.get("source_id") or item.get("edge_id"))
            or f"{row_id}#edge-{index}"
        )
        edges.append(
            EdgeRecord(
                source_id=source_id,
                subject=subject,
                predicate=predicate,
                object=obj,
                valid_at=valid_at,
                invalid_at=invalid_at,
            )
        )
    return edges


def _turns_from_session(session: Any) -> list[Any]:
    if isinstance(session, list):
        return session
    if isinstance(session, dict):
        for key in ("messages", "turns", "session", "conversation"):
            candidate = session.get(key)
            if isinstance(candidate, list):
                return candidate
    return []


def _session_memories(
    sessions: Any, row_id: str
) -> tuple[list[MemoryRecord], list[datetime]]:
    memories: list[MemoryRecord] = []
    dates: list[datetime] = []
    if isinstance(sessions, dict):
        items: list[tuple[str, Any]] = [(_text(key), value) for key, value in sessions.items()]
    elif isinstance(sessions, list):
        items = [(f"{row_id}#session-{index}", value) for index, value in enumerate(sessions)]
    else:
        return memories, dates
    for session_label, session in items:
        session_id = session_label
        if isinstance(session, dict):
            explicit_id = _text(session.get("session_id") or session.get("id"))
            if explicit_id:
                session_id = explicit_id
            for date_key in ("date_time", "date", "timestamp", "_date_time"):
                parsed = _parse_datetime(
                    session.get(date_key),
                    field=f"session {session_id} {date_key}",
                    row_id=row_id,
                )
                if parsed is not None:
                    dates.append(parsed)
                    break
        for turn_index, turn in enumerate(_turns_from_session(session)):
            if isinstance(turn, str):
                content = turn.strip()
                kind: SourceKind = "document"
            elif isinstance(turn, dict):
                content = _text(turn.get("content") or turn.get("text"))
                role = _text(turn.get("role") or turn.get("speaker")).lower()
                kind = "user_stated" if role in {"user", "human"} else "document"
            else:
                continue
            if content:
                memories.append(
                    MemoryRecord(
                        source_id=session_id or f"{row_id}#turn-{turn_index}",
                        content=content,
                        source_kind=kind,
                    )
                )
    return memories, dates


def _normalize_longmemeval(row: Mapping[str, Any], index: int) -> list[BenchmarkRow]:
    row_id = _text(row.get("question_id") or row.get("id")) or f"row-{index}"
    question = _text(row.get("question"))
    if not question:
        raise BenchmarkDatasetError(f"{row_id}: missing question.")
    gold = _gold_list(
        row.get("answer")
        if row.get("answer") is not None
        else row.get("gold_answer", row.get("gold_answers"))
    )
    unanswerable = bool(row.get("unanswerable", False))
    as_of = _parse_datetime(
        row.get(
            "question_date",
            row.get("question_timestamp", row.get("as_of", row.get("date"))),
        ),
        field="question_date",
        row_id=row_id,
    )
    gold_ids = [
        item
        for item in (
            _text(entry) for entry in (row.get("answer_session_ids") or row.get("gold_source_ids") or [])
        )
        if item
    ]
    memories, _dates = _session_memories(row.get("haystack_sessions"), row_id)
    if not memories:
        memories = _memories_from_rows(row.get("memories"), row_id)
    edges = _edges_from_rows(row.get("edges"), row_id)
    return [
        BenchmarkRow(
            row_id=row_id,
            dataset="longmemeval",
            question=question,
            gold_answers=gold,
            unanswerable=unanswerable,
            as_of=as_of,
            gold_source_ids=gold_ids,
            memories=memories,
            edges=edges,
        )
    ]


def _normalize_locomo_sample(row: Mapping[str, Any], index: int) -> list[BenchmarkRow]:
    sample_id = _text(row.get("sample_id") or row.get("id")) or f"locomo-{index}"
    conversation = row.get("conversation")
    memories, session_dates = _session_memories(conversation, sample_id)
    if not memories:
        memories = _memories_from_rows(row.get("memories"), sample_id)
    edges = _edges_from_rows(row.get("edges"), sample_id)
    raw_qa = row.get("qa")
    qa_items: list[Mapping[str, Any]] = (
        [item for item in raw_qa if isinstance(item, dict)] if isinstance(raw_qa, list) else []
    )
    if not qa_items:
        qa_items = [row]
    fallback_date = max(session_dates) if session_dates else None
    rows: list[BenchmarkRow] = []
    for qa_index, qa in enumerate(qa_items):
        question = _text(qa.get("question"))
        if not question:
            raise BenchmarkDatasetError(f"{sample_id}: qa #{qa_index} missing question.")
        category = _text(qa.get("category")).lower()
        unanswerable = bool(qa.get("unanswerable", False)) or category in {"5", "adversarial"}
        answer_value = qa.get("answer")
        if answer_value is None:
            answer_value = qa.get("adversarial_answer")
        if answer_value is None:
            answer_value = qa.get("gold_answer", qa.get("gold_answers"))
        gold = _gold_list(answer_value)
        evidence = qa.get("evidence") or qa.get("gold_source_ids") or []
        gold_ids = [item for item in (_text(entry) for entry in evidence) if item]
        qa_date = _parse_datetime(
            qa.get("as_of", qa.get("question_date", row.get("date"))),
            field="as_of",
            row_id=f"{sample_id}#qa{qa_index}",
        )
        rows.append(
            BenchmarkRow(
                row_id=f"{sample_id}#qa{qa_index}",
                dataset="locomo",
                question=question,
                gold_answers=gold,
                unanswerable=unanswerable,
                as_of=qa_date or fallback_date,
                gold_source_ids=gold_ids,
                memories=list(memories),
                edges=list(edges),
            )
        )
    return rows


def _normalize_bfcl(row: Mapping[str, Any], index: int) -> list[BenchmarkRow]:
    row_id = _text(row.get("id") or row.get("question_id")) or f"bfcl-{index}"
    raw_question = row.get("question", row.get("prompt"))
    if isinstance(raw_question, list):
        messages: list[Any] = raw_question
        if messages and isinstance(messages[0], list):
            nested = messages[-1]
            messages = list(nested) if isinstance(nested, list) else []
        question = ""
        for message in reversed(messages):
            if isinstance(message, dict):
                role = _text(message.get("role")).lower()
                if role == "user":
                    question = _text(message.get("content"))
                    break
        if not question:
            for message in reversed(messages):
                if isinstance(message, dict):
                    question = _text(message.get("content"))
                    if question:
                        break
        if not question:
            question = _text(raw_question)
    else:
        question = _text(raw_question)
    if not question:
        raise BenchmarkDatasetError(f"{row_id}: missing question/prompt.")
    gold = _gold_list(
        row.get("answer", row.get("ground_truth", row.get("expected", row.get("gold_answer"))))
    )
    memories: list[MemoryRecord] = []
    functions = row.get("functions") or row.get("tools") or row.get("function") or []
    if isinstance(functions, list):
        for fn_index, function in enumerate(functions):
            if not isinstance(function, dict):
                continue
            name = _text(function.get("name"))
            if not name and isinstance(function.get("function"), dict):
                name = _text(function["function"].get("name"))
            memories.append(
                MemoryRecord(
                    source_id=name or f"{row_id}#fn-{fn_index}",
                    content=json.dumps(function, sort_keys=True, ensure_ascii=False),
                    source_kind="document",
                )
            )
    if not memories:
        memories = _memories_from_rows(row.get("memories"), row_id)
    gold_ids = [
        item
        for item in (_text(entry) for entry in (row.get("gold_source_ids") or []))
        if item
    ]
    return [
        BenchmarkRow(
            row_id=row_id,
            dataset="bfcl",
            question=question,
            gold_answers=gold,
            unanswerable=bool(row.get("unanswerable", False)),
            as_of=_parse_datetime(row.get("as_of"), field="as_of", row_id=row_id),
            gold_source_ids=gold_ids,
            memories=memories,
            edges=_edges_from_rows(row.get("edges"), row_id),
        )
    ]


def _normalize_generic(row: Mapping[str, Any], index: int) -> list[BenchmarkRow]:
    row_id = _text(row.get("id") or row.get("question_id")) or f"row-{index}"
    question = _text(row.get("question"))
    if not question:
        raise BenchmarkDatasetError(f"{row_id}: missing question.")
    unanswerable = bool(row.get("unanswerable", False))
    gold = _gold_list(
        row.get(
            "gold_answers",
            row.get("answer", row.get("gold_answer", row.get("expected"))),
        )
    )
    memories = _memories_from_rows(row.get("memories"), row_id)
    if not memories and row.get("context") is not None:
        context = row.get("context")
        memories = _memories_from_rows(
            context if isinstance(context, list) else [context], row_id
        )
    return [
        BenchmarkRow(
            row_id=row_id,
            dataset=_text(row.get("dataset")) or "generic",
            question=question,
            gold_answers=gold,
            unanswerable=unanswerable,
            as_of=_parse_datetime(row.get("as_of"), field="as_of", row_id=row_id),
            gold_source_ids=[
                item
                for item in (_text(entry) for entry in (row.get("gold_source_ids") or []))
                if item
            ],
            memories=memories,
            edges=_edges_from_rows(
                row.get("edges") if row.get("edges") is not None else row.get("temporal_edges"),
                row_id,
            ),
        )
    ]


def _normalize_row(row: Mapping[str, Any], index: int) -> list[BenchmarkRow]:
    dataset_name = _text(row.get("dataset")).lower()
    if "haystack_sessions" in row or (
        "question_id" in row
        and "qa" not in row
        and "conversation" not in row
        and "memories" not in row
        and "edges" not in row
    ):
        normalized = _normalize_longmemeval(row, index)
    elif "qa" in row and ("conversation" in row or "sample_id" in row):
        normalized = _normalize_locomo_sample(row, index)
    elif dataset_name == "bfcl" or (
        "functions" in row
        and "qa" not in row
        and "conversation" not in row
        and "memories" not in row
        and "edges" not in row
    ):
        normalized = _normalize_bfcl(row, index)
    elif "sample_id" in row and ("evidence" in row or "conversation" in row) and "memories" not in row:
        normalized = _normalize_locomo_sample(row, index)
    else:
        normalized = _normalize_generic(row, index)
    for item in normalized:
        if not item.unanswerable and not item.gold_answers:
            raise BenchmarkDatasetError(
                f"{item.row_id}: missing gold answer (set 'answer'/'gold_answers' or "
                "'unanswerable': true)."
            )
    return normalized


def load_dataset(path: Path | str, *, limit: int | None = None) -> tuple[list[BenchmarkRow], str]:
    """Load and normalize a local JSONL dataset slice; never fetches the network."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise BenchmarkInputError(
            f"Dataset file not found: {dataset_path}\n"
            "Supply a local JSONL slice with --dataset <path>. See README "
            "'Live A/B benchmark diff' for LongMemEval, LoCoMo, and BFCL download commands."
        )
    if limit is not None and limit <= 0:
        raise BenchmarkInputError("--limit must be a positive integer.")
    rows: list[BenchmarkRow] = []
    for line_no, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        cleaned = line.strip()
        if not cleaned:
            continue
        try:
            raw: Any = json.loads(cleaned)
        except ValueError as exc:
            raise BenchmarkDatasetError(
                f"{dataset_path}:{line_no}: invalid JSON: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise BenchmarkDatasetError(
                f"{dataset_path}:{line_no}: each JSONL line must be a JSON object."
            )
        rows.extend(_normalize_row(raw, line_no))
    if not rows:
        raise BenchmarkDatasetError(
            f"Dataset file {dataset_path} has no rows. Supply a non-empty JSONL slice."
        )
    if limit is not None:
        rows = rows[:limit]
    names = sorted({row.dataset for row in rows})
    dataset_name = names[0] if len(names) == 1 else f"mixed:{'+'.join(names)}"
    return rows, dataset_name


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


def rewrite_query(question: str) -> str:
    """Apply the deterministic stopword-stripped VayuOS query rewrite."""
    tokens = re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.'-]*", question)
    kept = [
        token
        for token in tokens
        if token.lower() not in _STOPWORDS and (len(token) > 1 or token.isdigit())
    ]
    rewritten = " ".join(kept).strip()
    return rewritten or question.strip()


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation and articles, and collapse whitespace."""
    lowered = text.lower()
    tokens = re.findall(r"[a-z0-9]+", lowered)
    return " ".join(token for token in tokens if token not in {"a", "an", "the"})


def token_f1(prediction: str, gold: str) -> float:
    """SQuAD-style bag-of-token F1 against one gold answer."""
    pred_tokens = normalize_text(prediction).split()
    gold_tokens = normalize_text(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    gold_counts = Counter(gold_tokens)
    common = sum((pred_counts & gold_counts).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return round(2 * precision * recall / (precision + recall), 6)


def is_abstention_answer(text: str) -> bool:
    """Return True when an answer is empty or uses an explicit abstention phrase."""
    cleaned = text.strip().lower()
    if not cleaned:
        return True
    return any(phrase in cleaned for phrase in _ABSTAIN_PHRASES)


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (len(ordered) - 1) * percentile
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    interpolated = ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
    return round(interpolated, 3)


def _score_row(
    row: BenchmarkRow,
    mode: ModeName,
    answer: str,
    *,
    latency_ms: float,
    tokens_used: int,
    tokens_saved: int,
    cost_usd: float,
    provider_id: str | None,
    model_id: str | None,
    citations: Sequence[str],
    rewritten_query: str | None = None,
) -> RowResult:
    abstained = is_abstention_answer(answer)
    citation_list = sorted(set(citations))
    has_gold_sources = bool(row.gold_source_ids)
    citation_hit = (
        bool(set(citation_list) & set(row.gold_source_ids)) if has_gold_sources else None
    )
    if row.unanswerable:
        correct = abstained
        exact_match = abstained
        f1 = 1.0 if abstained else 0.0
    else:
        norm_answer = normalize_text(answer)
        norm_golds = [normalize_text(gold) for gold in row.gold_answers]
        norm_golds = [gold for gold in norm_golds if gold]
        exact_match = bool(norm_golds) and any(norm_answer == gold for gold in norm_golds)
        correct = exact_match or any(gold in norm_answer for gold in norm_golds)
        f1 = max((token_f1(answer, gold) for gold in row.gold_answers), default=0.0)
    return RowResult(
        row_id=row.row_id,
        dataset=row.dataset,
        mode=mode,
        answer=answer,
        abstained=abstained,
        correct=correct,
        exact_match=exact_match,
        f1=f1,
        has_temporal=row.as_of is not None,
        unanswerable=row.unanswerable,
        has_gold_sources=has_gold_sources,
        citation_hit=citation_hit,
        citations=citation_list,
        latency_ms=round(latency_ms, 3),
        tokens_used=tokens_used,
        tokens_saved=tokens_saved,
        cost_usd=round(cost_usd, 8),
        provider_id=provider_id,
        model_id=model_id,
        rewritten_query=rewritten_query,
    )


# ---------------------------------------------------------------------------
# Seeding and provider selection
# ---------------------------------------------------------------------------


class _Seed(NamedTuple):
    supermemory: SupermemoryStore
    graphiti: GraphitiTemporalStore
    entry_sources: dict[str, str]
    edge_sources: dict[str, str]


def _seed_row(row: BenchmarkRow, tenant_id: str) -> _Seed:
    supermemory = SupermemoryStore()
    graphiti = GraphitiTemporalStore()
    entry_sources: dict[str, str] = {}
    edge_sources: dict[str, str] = {}
    for memory in row.memories:
        entry = supermemory.add_memory(
            tenant_id,
            memory.content,
            kind="note",
            metadata={"source_id": memory.source_id},
            source_kind=memory.source_kind,
        )
        entry_sources[entry.entry_id] = memory.source_id
    for edge in row.edges:
        created = graphiti.add_edge(
            edge.subject,
            edge.predicate,
            edge.object,
            valid_at=edge.valid_at,
            invalid_at=edge.invalid_at,
            tenant_id=tenant_id,
            auto_invalidate_conflicts=False,
            metadata={"source_id": edge.source_id, "source_kind": "document"},
        )
        edge_sources[created.edge_id] = edge.source_id
    return _Seed(
        supermemory=supermemory,
        graphiti=graphiti,
        entry_sources=entry_sources,
        edge_sources=edge_sources,
    )


def build_provider_router(
    provider_id: str, *, env: Mapping[str, str] | None = None
) -> tuple[UnifiedModelRouter, ProviderSpec]:
    """Build a single-provider router from the env catalog; fail clearly if not ready."""
    source: Mapping[str, str] = os.environ if env is None else env
    specs, _legacy = catalog_specs(source)
    by_id = {spec.provider_id: spec for spec in specs}
    spec = by_id.get(provider_id)
    if spec is None:
        available = ", ".join(sorted(by_id))
        raise BenchmarkInputError(
            f"Unknown provider {provider_id!r}. Available providers: {available}. "
            "Use --provider <id> from the built-in catalog."
        )
    if not spec.configured:
        key_hint = spec.api_key_env or "the provider API key env var"
        raise BenchmarkInputError(
            f"Provider {provider_id!r} is not configured: set {key_hint} in the environment "
            "before running live inference. For local inference, start Ollama and set "
            "VAYUOS_LOCAL_BASE_URL/VAYUOS_LOCAL_MODEL if needed. No live call was made."
        )
    if spec.data_tier == "local":
        router = UnifiedModelRouter(local_providers=[spec])
    else:
        router = UnifiedModelRouter(providers=[spec], cloud_fallback=spec)
    return router, spec


def _request_flags(spec: ProviderSpec) -> tuple[bool, bool]:
    local_only = spec.data_tier == "local"
    allow_logged = spec.data_tier == "free_cloud_logged"
    return local_only, allow_logged


def _run_baseline(
    row: BenchmarkRow,
    spec: ProviderSpec,
    router: UnifiedModelRouter,
    tenant_id: str,
    tier: ModelTierName,
) -> RowResult:
    seed = _seed_row(row, tenant_id)
    local_only, allow_logged = _request_flags(spec)
    start = time.perf_counter()
    plugin = AsOfRetrievalPlugin(supermemory=seed.supermemory, graphiti=seed.graphiti)
    retrieval = plugin.execute(
        PluginContext(trace_id=f"bench-baseline-{row.row_id}", tenant_id=tenant_id),
        RetrievalInput(
            query=row.question,
            tenant_id=tenant_id,
            as_of=None,
            limit=_BASELINE_LIMIT,
        ),
    )
    retrieved = retrieval.output or {}
    entries = list(retrieved.get("entries", []))
    mapped: set[str] = set()
    for citation in retrieval.citation_refs:
        if citation.source_id in seed.entry_sources:
            mapped.add(seed.entry_sources[citation.source_id])
        elif citation.source_id in seed.edge_sources:
            mapped.add(seed.edge_sources[citation.source_id])
    context_lines = [
        str(entry.get("content", ""))[:400] for entry in entries[:4] if entry.get("content")
    ]
    prompt = f"Answer only from this context.\n{chr(10).join(context_lines)}\nQuestion: {row.question}"
    response = router.complete(
        CompletionRequest(
            messages=[ChatMessage(role="user", content=prompt)],
            local_only=local_only,
            allow_logged_free_tier=allow_logged,
            token_saver=False,
            tier=tier,
        )
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    return _score_row(
        row,
        "baseline",
        response.content,
        latency_ms=latency_ms,
        tokens_used=response.token_usage.total_tokens,
        tokens_saved=0,
        cost_usd=response.cost_usd,
        provider_id=response.provider_id or response.provider,
        model_id=response.model_id,
        citations=sorted(mapped),
    )


def _run_vayuos(
    row: BenchmarkRow,
    spec: ProviderSpec,
    router: UnifiedModelRouter,
    tenant_id: str,
    tier: ModelTierName,
) -> RowResult:
    seed = _seed_row(row, tenant_id)
    local_only, allow_logged = _request_flags(spec)
    registry = build_default_registry(
        supermemory=seed.supermemory,
        graphiti=seed.graphiti,
        quarantine_manager=QuarantineManager(),
    )
    guard = PolicyGuard(SandboxConfig(), execution_mode="APPROVE")
    trace_store = TraceStore()
    loop = MemoryLoop(
        registry=registry,
        trace_store=trace_store,
        policy_guard=guard,
        router=router,
        checkpoint_store=CheckpointStore.in_memory(),
        request_local_only=local_only,
        allow_logged_free_tier=allow_logged,
        token_saver=True,
    )
    rewritten = rewrite_query(row.question)
    thread_id = f"bench-vayuos-{row.row_id}"
    start = time.perf_counter()
    result = loop.run(
        query=rewritten,
        tenant_id=tenant_id,
        as_of=row.as_of,
        trace_id=thread_id,
        thread_id=thread_id,
        approval_granted=False,
        limit=_BASELINE_LIMIT,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    if result.model_id is None:
        denials = router.last_egress_denials
        if denials:
            detail = "; ".join(
                f"{denial.risk_id or 'POLICY'}: {denial.reason}" for denial in denials
            )
        else:
            detail = "model returned no answer (endpoint unreachable, invalid response, or denied)"
        raise ModelUnavailableError(
            f"Provider {spec.provider_id!r} failed during MemoryLoop: {detail}",
            local_only=local_only,
        )
    mapped: set[str] = set()
    for step in result.steps:
        for citation in step.citation_refs:
            if citation.source_id in seed.entry_sources:
                mapped.add(seed.entry_sources[citation.source_id])
            elif citation.source_id in seed.edge_sources:
                mapped.add(seed.edge_sources[citation.source_id])
    provider_id = next(
        (step.provider_id for step in result.steps if step.provider_id), spec.provider_id
    )
    tokens_saved = sum(step.tokens_saved for step in result.steps)
    return _score_row(
        row,
        "vayuos",
        result.answer,
        latency_ms=latency_ms,
        tokens_used=result.token_usage.total_tokens,
        tokens_saved=tokens_saved,
        cost_usd=result.cost_usd,
        provider_id=provider_id,
        model_id=result.model_id,
        citations=sorted(mapped),
        rewritten_query=rewritten,
    )


def _error_row(row: BenchmarkRow, mode: ModeName, error: str) -> RowResult:
    return RowResult(
        row_id=row.row_id,
        dataset=row.dataset,
        mode=mode,
        has_temporal=row.as_of is not None,
        unanswerable=row.unanswerable,
        has_gold_sources=bool(row.gold_source_ids),
        error=error,
    )


# ---------------------------------------------------------------------------
# Aggregation and rendering
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _aggregate_mode(mode: ModeName, rows: Sequence[RowResult]) -> ModeMetrics:
    valid = [row for row in rows if row.error is None]
    errors = len(rows) - len(valid)
    latencies = [row.latency_ms for row in valid]
    temporal = [1.0 if row.correct else 0.0 for row in valid if row.has_temporal]
    abstention = [1.0 if row.correct else 0.0 for row in valid if row.unanswerable]
    citation = [
        1.0 if row.citation_hit else 0.0
        for row in valid
        if row.has_gold_sources and row.citation_hit is not None
    ]
    providers = sorted({row.provider_id for row in valid if row.provider_id})
    models = sorted({row.model_id for row in valid if row.model_id})
    return ModeMetrics(
        mode=mode,
        rows_scored=len(valid),
        rows_error=errors,
        accuracy=_mean([1.0 if row.correct else 0.0 for row in valid]),
        exact_match=_mean([1.0 if row.exact_match else 0.0 for row in valid]),
        f1=_mean([row.f1 for row in valid]),
        temporal_accuracy=_mean(temporal),
        abstention_accuracy=_mean(abstention),
        citation_hit_rate=_mean(citation),
        latency_p50_ms=_percentile(latencies, 0.5),
        latency_p95_ms=_percentile(latencies, 0.95),
        total_tokens=sum(row.tokens_used for row in valid),
        tokens_saved=sum(row.tokens_saved for row in valid),
        cost_usd=round(sum(row.cost_usd for row in valid), 8),
        provider_id=",".join(providers) if providers else None,
        model_id=",".join(models) if models else None,
    )


def _delta_value(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return round(right - left, 6)


def _compute_delta(baseline: ModeMetrics, vayuos: ModeMetrics) -> MetricDelta:
    return MetricDelta(
        accuracy=_delta_value(baseline.accuracy, vayuos.accuracy),
        exact_match=_delta_value(baseline.exact_match, vayuos.exact_match),
        f1=_delta_value(baseline.f1, vayuos.f1),
        temporal_accuracy=_delta_value(baseline.temporal_accuracy, vayuos.temporal_accuracy),
        abstention_accuracy=_delta_value(
            baseline.abstention_accuracy, vayuos.abstention_accuracy
        ),
        citation_hit_rate=_delta_value(
            baseline.citation_hit_rate, vayuos.citation_hit_rate
        ),
        latency_p50_ms=_delta_value(baseline.latency_p50_ms, vayuos.latency_p50_ms),
        latency_p95_ms=_delta_value(baseline.latency_p95_ms, vayuos.latency_p95_ms),
        total_tokens=vayuos.total_tokens - baseline.total_tokens,
        tokens_saved=vayuos.tokens_saved - baseline.tokens_saved,
        cost_usd=_delta_value(baseline.cost_usd, vayuos.cost_usd),
    )


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _format_int(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def _format_cost(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.6f}"


def _format_delta_float(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.4f}"


def _format_delta_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}"


def _format_delta_int(value: int | None) -> str:
    return "n/a" if value is None else f"{value:+d}"


def _format_delta_cost(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.6f}"


def _render_markdown(report: BenchmarkDiffReport) -> str:
    baseline = report.modes.get("baseline")
    vayuos = report.modes.get("vayuos")
    delta = report.delta
    lines = [
        "### VayuOS live A/B benchmark diff",
        "",
        f"- Dataset: `{report.dataset_path}` ({report.dataset_name})",
        f"- Provider: `{report.provider_requested}` · tier: `{report.tier}` · "
        f"modes: `{report.mode_selection}` · rows: {report.rows_loaded}",
        f"- Generated: {report.generated_at}",
        "",
        "| Metric | baseline | vayuos | Delta (vayuos - baseline) |",
        "| --- | ---: | ---: | ---: |",
        f"| accuracy | {_format_rate(baseline.accuracy if baseline else None)} | "
        f"{_format_rate(vayuos.accuracy if vayuos else None)} | "
        f"{_format_delta_float(delta.accuracy if delta else None)} |",
        f"| exact_match | {_format_rate(baseline.exact_match if baseline else None)} | "
        f"{_format_rate(vayuos.exact_match if vayuos else None)} | "
        f"{_format_delta_float(delta.exact_match if delta else None)} |",
        f"| f1 | {_format_rate(baseline.f1 if baseline else None)} | "
        f"{_format_rate(vayuos.f1 if vayuos else None)} | "
        f"{_format_delta_float(delta.f1 if delta else None)} |",
        f"| temporal_accuracy | {_format_rate(baseline.temporal_accuracy if baseline else None)} | "
        f"{_format_rate(vayuos.temporal_accuracy if vayuos else None)} | "
        f"{_format_delta_float(delta.temporal_accuracy if delta else None)} |",
        f"| abstention_accuracy | "
        f"{_format_rate(baseline.abstention_accuracy if baseline else None)} | "
        f"{_format_rate(vayuos.abstention_accuracy if vayuos else None)} | "
        f"{_format_delta_float(delta.abstention_accuracy if delta else None)} |",
        f"| citation_hit_rate | {_format_rate(baseline.citation_hit_rate if baseline else None)} | "
        f"{_format_rate(vayuos.citation_hit_rate if vayuos else None)} | "
        f"{_format_delta_float(delta.citation_hit_rate if delta else None)} |",
        f"| latency_p50_ms | {_format_ms(baseline.latency_p50_ms if baseline else None)} | "
        f"{_format_ms(vayuos.latency_p50_ms if vayuos else None)} | "
        f"{_format_delta_ms(delta.latency_p50_ms if delta else None)} |",
        f"| latency_p95_ms | {_format_ms(baseline.latency_p95_ms if baseline else None)} | "
        f"{_format_ms(vayuos.latency_p95_ms if vayuos else None)} | "
        f"{_format_delta_ms(delta.latency_p95_ms if delta else None)} |",
        f"| total_tokens | {_format_int(baseline.total_tokens if baseline else None)} | "
        f"{_format_int(vayuos.total_tokens if vayuos else None)} | "
        f"{_format_delta_int(delta.total_tokens if delta else None)} |",
        f"| tokens_saved | {_format_int(baseline.tokens_saved if baseline else None)} | "
        f"{_format_int(vayuos.tokens_saved if vayuos else None)} | "
        f"{_format_delta_int(delta.tokens_saved if delta else None)} |",
        f"| cost_usd | {_format_cost(baseline.cost_usd if baseline else None)} | "
        f"{_format_cost(vayuos.cost_usd if vayuos else None)} | "
        f"{_format_delta_cost(delta.cost_usd if delta else None)} |",
        "",
        "Notes:",
    ]
    lines.extend(f"- {note}" for note in report.notes)
    return "\n".join(lines)


def run_benchmark_diff(
    dataset_path: Path | str,
    *,
    provider: str = "ollama",
    mode: ModeSelection = "both",
    tier: ModelTierName = "balanced",
    limit: int | None = None,
    tenant: str = "benchmark",
    env: Mapping[str, str] | None = None,
) -> BenchmarkDiffReport:
    """Run live paired A/B evaluation on a local dataset slice."""
    if mode not in {"both", "baseline", "vayuos"}:
        raise BenchmarkInputError(
            f"Invalid mode {mode!r}; expected 'both', 'baseline', or 'vayuos'."
        )
    if tier not in {"heavy", "balanced", "fast"}:
        raise BenchmarkInputError(f"Invalid tier {tier!r}; expected heavy, balanced, or fast.")
    rows, dataset_name = load_dataset(dataset_path, limit=limit)
    router, spec = build_provider_router(provider, env=env)
    selected: list[ModeName] = (
        ["baseline", "vayuos"] if mode == "both" else [mode]
    )
    per_row: list[RowResult] = []
    first_errors: dict[ModeName, str] = {}
    for row in rows:
        for current in selected:
            try:
                if current == "baseline":
                    result = _run_baseline(row, spec, router, tenant, tier)
                else:
                    result = _run_vayuos(row, spec, router, tenant, tier)
            except (ModelUnavailableError, BenchmarkError) as exc:
                result = _error_row(row, current, f"{type(exc).__name__}: {exc}")
                first_errors.setdefault(current, result.error or str(exc))
            except Exception as exc:  # noqa: BLE001 - record and continue other rows
                result = _error_row(row, current, f"{type(exc).__name__}: {exc}")
                first_errors.setdefault(current, result.error or str(exc))
            per_row.append(result)
    modes: dict[str, ModeMetrics] = {}
    for current in selected:
        mode_rows = [item for item in per_row if item.mode == current]
        metrics = _aggregate_mode(current, mode_rows)
        if metrics.rows_scored == 0:
            detail = first_errors.get(current, "no live responses recorded")
            raise BenchmarkUnavailableError(
                f"No live model responses were recorded for provider {provider!r} "
                f"(mode {current!r}): {detail}\n"
                "Check that the provider endpoint is running and reachable, or set its API key "
                "env var, then rerun. For local inference, verify VAYUOS_LOCAL_BASE_URL and "
                "VAYUOS_LOCAL_MODEL. No report was written."
            )
        modes[current] = metrics
    delta: MetricDelta | None = None
    if "baseline" in modes and "vayuos" in modes:
        delta = _compute_delta(modes["baseline"], modes["vayuos"])
    notes = [
        "All values are measured from live model calls on the supplied local JSONL slice; "
        "no scores are hardcoded, fabricated, or extrapolated.",
        "Deterministic string scoring: normalized exact match, SQuAD-style token F1, and "
        "containment accuracy (normalized gold answer appears in the prediction).",
        "Unanswerable rows are scored by explicit abstention; temporal_accuracy covers rows "
        "with as_of metadata; citation_hit_rate covers rows with gold_source_ids.",
        "baseline = raw lexical retrieval without query rewrite, as_of temporal lookup, or "
        "token_saver. vayuos = MemoryLoop with stopword query rewrite, as_of RRF retrieval, "
        "provenance checks, and token_saver enabled.",
        "This runner is an A/B measurement harness, not an official leaderboard scorer. "
        "Use each dataset's official evaluation script for leaderboard claims.",
    ]
    report = BenchmarkDiffReport(
        generated_at=datetime.now(UTC).isoformat(),
        dataset_path=str(dataset_path),
        dataset_name=dataset_name,
        provider_requested=provider,
        tier=tier,
        mode_selection=mode,
        rows_loaded=len(rows),
        notes=notes,
        modes=modes,
        delta=delta,
        per_row=per_row,
    )
    return report.model_copy(update={"markdown_table": _render_markdown(report)})


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a live paired A/B benchmark diff (baseline vs vayuos) on a local "
            "JSONL slice of LongMemEval, LoCoMo, BFCL, or the generic schema."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to a local JSONL dataset slice (never downloaded automatically).",
    )
    parser.add_argument(
        "--provider",
        default="ollama",
        help="Provider id from the built-in catalog (default: ollama).",
    )
    parser.add_argument(
        "--mode",
        choices=["both", "baseline", "vayuos"],
        default="both",
        help="Which mode(s) to run (default: both, side-by-side).",
    )
    parser.add_argument(
        "--tier",
        choices=["heavy", "balanced", "fast"],
        default="balanced",
        help="Model tier passed to the provider catalog (default: balanced).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on normalized rows evaluated (for example --limit 50).",
    )
    parser.add_argument(
        "--tenant",
        default="benchmark",
        help="Tenant container tag used while seeding memory (default: benchmark).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the exact JSON report to this path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: print Markdown + JSON, return 0 only after a live run."""
    args = _build_parser().parse_args(argv)
    try:
        report = run_benchmark_diff(
            args.dataset,
            provider=args.provider,
            mode=args.mode,
            tier=args.tier,
            limit=args.limit,
            tenant=args.tenant,
        )
    except (BenchmarkInputError, BenchmarkDatasetError) as exc:
        print(f"benchmark_diff: {exc}", file=sys.stderr)
        return 2
    except BenchmarkError as exc:
        print(f"benchmark_diff: {exc}", file=sys.stderr)
        return 2
    payload = json.dumps(report.model_dump(mode="json"), indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
        print(report.markdown_table)
        print(f"\nJSON report written to {args.output}", file=sys.stderr)
    else:
        print(report.markdown_table)
        print()
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

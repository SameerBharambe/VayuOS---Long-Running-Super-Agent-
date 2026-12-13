"""14-day multi-source conference & ecosystem radar with safe LiteLLM candidate registration."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

TIER1_CONFERENCES: tuple[str, ...] = (
    "NeurIPS",
    "ICML",
    "ICLR",
    "ACL",
    "EMNLP",
    "OSDI",
    "SOSP",
    "NDSS",
    "CCS",
)

CANDIDATE_EVAL_ALIAS: str = "candidate-eval"

DEFAULT_PROTECTED_ALIASES: tuple[str, ...] = (
    "router-fast",
    "multimodal-vision",
    "swe-long-horizon",
    "frontier-reasoner",
    "judge-cross-family",
    "self-hosted-sglang",
    "edge-offline",
)

DEFAULT_BASELINE_CAPABILITIES: dict[str, float] = {
    "reasoning": 0.78,
    "long_horizon_swe": 0.74,
    "memory_graph": 0.70,
    "distillation": 0.72,
    "eval_security": 0.80,
    "routing_latency": 0.82,
    "general": 0.75,
}


class FeedSource(StrEnum):
    """Supported radar intelligence feed sources."""

    TIER1_CONFERENCE = "tier1_conference"
    GITHUB_TRENDING = "github_trending"
    HUGGINGFACE_RELEASE = "huggingface_release"
    STARTUP_LAUNCH = "startup_launch"
    LANGFUSE_FRICTION = "langfuse_friction"


class ThreatLevel(StrEnum):
    """Severity classification for capability gaps and ecosystem threats."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize naive or offset datetimes to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class CandidateModelEntry(BaseModel):
    """Shadow canary model definition registered exclusively under `candidate-eval`."""

    model_name: str = Field(default=CANDIDATE_EVAL_ALIAS)
    litellm_model: str = Field(min_length=1)
    api_base: str | None = None
    api_key_env: str = "os.environ/CANDIDATE_EVAL_API_KEY"
    timeout: int = Field(default=45, ge=1)
    tier: str = "shadow_canary"
    finding_id: str = ""
    source_url: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("model_name")
    @classmethod
    def _enforce_candidate_alias(cls, value: str) -> str:
        if value != CANDIDATE_EVAL_ALIAS:
            msg = (
                f"CandidateModelEntry.model_name must be {CANDIDATE_EVAL_ALIAS!r}, "
                f"got {value!r}; production aliases cannot be targeted."
            )
            raise ValueError(msg)
        return value

    def to_litellm_entry(self) -> dict[str, Any]:
        """Serialize into a `litellm_config.yaml` `model_list` item."""
        litellm_params: dict[str, Any] = {
            "model": self.litellm_model,
            "api_key": self.api_key_env,
            "timeout": self.timeout,
        }
        if self.api_base:
            litellm_params["api_base"] = self.api_base

        model_info: dict[str, Any] = {
            "tier": self.tier,
        }
        if self.finding_id:
            model_info["finding_id"] = self.finding_id
        if self.source_url:
            model_info["source_url"] = self.source_url
        for key, value in self.metadata.items():
            model_info[key] = value

        return {
            "model_name": CANDIDATE_EVAL_ALIAS,
            "litellm_params": litellm_params,
            "model_info": model_info,
        }


class RadarFinding(BaseModel):
    """Single finding captured from an external feed or internal Langfuse friction log."""

    finding_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    source: FeedSource
    published_at: datetime
    url: str = ""
    conference: str | None = None
    summary: str = ""
    capability_area: str = "general"
    tags: list[str] = Field(default_factory=list)
    relevance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    novelty_score: float = Field(default=0.5, ge=0.0, le=1.0)
    friction_severity: float = Field(default=0.0, ge=0.0, le=1.0)
    metrics: dict[str, float] = Field(default_factory=dict)
    candidate_model: CandidateModelEntry | None = None

    @field_validator("published_at")
    @classmethod
    def _normalize_published_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class GapThreatEntry(BaseModel):
    """Row in the capability Gap & Threat Matrix produced by a radar sweep."""

    entry_id: str
    capability_area: str
    our_baseline_score: float = Field(ge=0.0, le=1.0)
    external_best_score: float = Field(ge=0.0, le=1.0)
    gap_delta: float
    threat_level: ThreatLevel
    friction_count: int = Field(default=0, ge=0)
    max_friction_severity: float = Field(default=0.0, ge=0.0, le=1.0)
    supporting_finding_ids: list[str] = Field(default_factory=list)
    recommended_action: str


class RadarCycleReport(BaseModel):
    """Output summary of a 14-day multi-source radar sweep."""

    cycle_id: str
    sweep_days: int = Field(ge=1)
    window_start: datetime
    window_end: datetime
    findings: list[RadarFinding]
    dropped_out_of_window_count: int = Field(default=0, ge=0)
    dropped_non_tier1_count: int = Field(default=0, ge=0)
    sources_covered: list[FeedSource]
    conferences_covered: list[str]
    gap_threat_matrix: list[GapThreatEntry]
    candidate_entries_prepared: list[CandidateModelEntry]


FeedCollector = Callable[[datetime, datetime], Sequence[RadarFinding]]


class ConferenceRadar:
    """Executes 14-day sweeps across Tier-1 conferences, OSS ecosystems, and Langfuse logs."""

    def __init__(
        self,
        *,
        sweep_days: int = 14,
        protected_aliases: Sequence[str] = DEFAULT_PROTECTED_ALIASES,
        baseline_capabilities: Mapping[str, float] | None = None,
    ) -> None:
        if sweep_days < 1:
            msg = f"sweep_days must be >= 1, got {sweep_days}."
            raise ValueError(msg)
        self.sweep_days = sweep_days
        self.protected_aliases: frozenset[str] = frozenset(protected_aliases)
        self.baseline_capabilities: dict[str, float] = dict(DEFAULT_BASELINE_CAPABILITIES)
        if baseline_capabilities is not None:
            for area, score in baseline_capabilities.items():
                self.baseline_capabilities[area] = max(0.0, min(1.0, float(score)))
        self._collectors: dict[FeedSource, FeedCollector] = {}

    def register_collector(self, source: FeedSource, collector: FeedCollector) -> None:
        """Register a feed collector callback invoked during `sweep`."""
        self._collectors[source] = collector

    def ingest_langfuse_friction_logs(
        self,
        logs: Sequence[Mapping[str, Any]],
        *,
        reference_time: datetime | None = None,
    ) -> list[RadarFinding]:
        """Convert internal Langfuse failure/friction trace records into `RadarFinding`s."""
        now = _ensure_utc(reference_time) if reference_time is not None else datetime.now(UTC)
        converted: list[RadarFinding] = []
        for idx, record in enumerate(logs):
            trace_id = str(record.get("trace_id") or f"langfuse-{idx + 1}")
            raw_ts = record.get("timestamp")
            if isinstance(raw_ts, datetime):
                published_at = _ensure_utc(raw_ts)
            elif isinstance(raw_ts, str):
                published_at = _ensure_utc(datetime.fromisoformat(raw_ts))
            else:
                published_at = now

            capability_area = str(record.get("capability_area") or "general")
            error_type = str(record.get("error_type") or "latency_or_quality_friction")
            alias = str(record.get("model_alias") or "unknown-alias")
            raw_severity = record.get("friction_severity")
            if raw_severity is None:
                latency_ms = float(record.get("latency_ms", 0.0))
                feedback = float(record.get("user_feedback_score", 0.5))
                severity = min(1.0, max(0.2, (1.0 - feedback) * 0.7 + min(latency_ms / 30000.0, 0.3)))
            else:
                severity = max(0.0, min(1.0, float(raw_severity)))

            summary = str(
                record.get("summary")
                or f"Langfuse friction on {alias} in {capability_area}: {error_type}."
            )
            title = str(record.get("title") or f"Langfuse friction: {error_type} ({alias})")
            converted.append(
                RadarFinding(
                    finding_id=f"lf-{trace_id}",
                    title=title,
                    source=FeedSource.LANGFUSE_FRICTION,
                    published_at=published_at,
                    url=str(record.get("trace_url") or ""),
                    summary=summary,
                    capability_area=capability_area,
                    tags=["langfuse", "friction", alias, error_type],
                    relevance_score=max(0.5, severity),
                    novelty_score=0.4,
                    friction_severity=severity,
                    metrics={
                        "latency_ms": float(record.get("latency_ms", 0.0)),
                        "friction_severity": severity,
                    },
                )
            )
        return converted

    def sweep(
        self,
        *,
        findings: Sequence[RadarFinding] = (),
        langfuse_logs: Sequence[Mapping[str, Any]] = (),
        reference_time: datetime | None = None,
        cycle_id: str | None = None,
    ) -> RadarCycleReport:
        """Execute a 14-day multi-source sweep and build the Gap & Threat Matrix."""
        window_end = _ensure_utc(reference_time) if reference_time is not None else datetime.now(UTC)
        window_start = window_end - timedelta(days=self.sweep_days)
        effective_cycle_id = cycle_id or f"radar-{window_end.strftime('%Y%m%dT%H%M%SZ')}"

        collected: list[RadarFinding] = list(findings)
        for collector in self._collectors.values():
            collected.extend(collector(window_start, window_end))
        if langfuse_logs:
            collected.extend(
                self.ingest_langfuse_friction_logs(langfuse_logs, reference_time=window_end)
            )

        in_window: list[RadarFinding] = []
        seen_ids: set[str] = set()
        dropped_out_of_window = 0
        dropped_non_tier1 = 0

        for item in collected:
            if item.published_at < window_start or item.published_at > window_end:
                dropped_out_of_window += 1
                continue
            if item.source == FeedSource.TIER1_CONFERENCE:
                if item.conference not in TIER1_CONFERENCES:
                    dropped_non_tier1 += 1
                    continue
            if item.finding_id in seen_ids:
                continue
            seen_ids.add(item.finding_id)
            in_window.append(item)

        in_window.sort(key=lambda f: (f.published_at, f.relevance_score), reverse=True)

        sources_covered = sorted({f.source for f in in_window}, key=lambda s: s.value)
        conferences_covered = [
            conf
            for conf in TIER1_CONFERENCES
            if any(
                f.source == FeedSource.TIER1_CONFERENCE and f.conference == conf
                for f in in_window
            )
        ]

        gap_matrix = self.build_gap_threat_matrix(in_window)
        candidates = [f.candidate_model for f in in_window if f.candidate_model is not None]

        return RadarCycleReport(
            cycle_id=effective_cycle_id,
            sweep_days=self.sweep_days,
            window_start=window_start,
            window_end=window_end,
            findings=in_window,
            dropped_out_of_window_count=dropped_out_of_window,
            dropped_non_tier1_count=dropped_non_tier1,
            sources_covered=sources_covered,
            conferences_covered=conferences_covered,
            gap_threat_matrix=gap_matrix,
            candidate_entries_prepared=candidates,
        )

    def build_gap_threat_matrix(self, findings: Sequence[RadarFinding]) -> list[GapThreatEntry]:
        """Compute capability gaps, Langfuse friction pressure, and threat levels."""
        grouped: dict[str, list[RadarFinding]] = {}
        for finding in findings:
            grouped.setdefault(finding.capability_area, []).append(finding)

        matrix: list[GapThreatEntry] = []
        for area, items in grouped.items():
            baseline = self.baseline_capabilities.get(area, 0.72)
            external_scores: list[float] = []
            friction_items: list[RadarFinding] = []
            for item in items:
                if item.source == FeedSource.LANGFUSE_FRICTION:
                    friction_items.append(item)
                else:
                    bench = item.metrics.get("benchmark_score")
                    signal = bench if bench is not None else (
                        0.65 * item.relevance_score + 0.35 * item.novelty_score
                    )
                    external_scores.append(max(0.0, min(1.0, signal)))

            external_best = max(external_scores) if external_scores else baseline
            gap_delta = round(external_best - baseline, 4)
            friction_count = len(friction_items)
            max_friction = (
                max(f.friction_severity for f in friction_items) if friction_items else 0.0
            )

            threat_level = self._classify_threat(
                gap_delta=gap_delta,
                friction_count=friction_count,
                max_friction=max_friction,
            )
            action = self._recommend_action(area=area, threat_level=threat_level, items=items)

            matrix.append(
                GapThreatEntry(
                    entry_id=f"gap-{area}",
                    capability_area=area,
                    our_baseline_score=round(baseline, 4),
                    external_best_score=round(external_best, 4),
                    gap_delta=gap_delta,
                    threat_level=threat_level,
                    friction_count=friction_count,
                    max_friction_severity=round(max_friction, 4),
                    supporting_finding_ids=[item.finding_id for item in items],
                    recommended_action=action,
                )
            )

        severity_rank = {
            ThreatLevel.CRITICAL: 4,
            ThreatLevel.HIGH: 3,
            ThreatLevel.MEDIUM: 2,
            ThreatLevel.LOW: 1,
        }
        matrix.sort(
            key=lambda row: (severity_rank[row.threat_level], row.gap_delta, row.friction_count),
            reverse=True,
        )
        return matrix

    @staticmethod
    def _classify_threat(
        *,
        gap_delta: float,
        friction_count: int,
        max_friction: float,
    ) -> ThreatLevel:
        if gap_delta >= 0.18 or (gap_delta >= 0.08 and friction_count >= 2) or max_friction >= 0.85:
            return ThreatLevel.CRITICAL
        if gap_delta >= 0.08 or friction_count >= 2 or max_friction >= 0.65:
            return ThreatLevel.HIGH
        if gap_delta > 0.0 or friction_count == 1:
            return ThreatLevel.MEDIUM
        return ThreatLevel.LOW

    @staticmethod
    def _recommend_action(
        *,
        area: str,
        threat_level: ThreatLevel,
        items: Sequence[RadarFinding],
    ) -> str:
        has_candidate = any(item.candidate_model is not None for item in items)
        if threat_level in {ThreatLevel.CRITICAL, ThreatLevel.HIGH} and has_candidate:
            return f"Queue shadow `candidate-eval` card and Concept Law Sheet for {area}."
        if threat_level in {ThreatLevel.CRITICAL, ThreatLevel.HIGH}:
            return f"Synthesize Concept Law Sheet for {area} and await RIGHT_BENCHMARK_PR."
        if threat_level == ThreatLevel.MEDIUM:
            return f"Capture {area} findings in Concept Law Sheet for weekly review."
        return f"Monitor {area}; no immediate architectural change required."

    def prepare_litellm_candidate_config(
        self,
        config: Mapping[str, Any],
        candidates: Sequence[CandidateModelEntry],
        *,
        ensure_fallback_chain: bool = True,
    ) -> dict[str, Any]:
        """Return a deep copy of a LiteLLM config with `candidate-eval` entries appended.

        Existing production aliases (such as `router-fast` and `swe-long-horizon`) and
        existing `router_settings` are preserved untouched.
        """
        updated: dict[str, Any] = copy.deepcopy(dict(config))
        raw_model_list = updated.get("model_list")
        if raw_model_list is None:
            model_list: list[dict[str, Any]] = []
            updated["model_list"] = model_list
        elif isinstance(raw_model_list, list):
            model_list = raw_model_list
        else:
            msg = "litellm config 'model_list' must be a list when present."
            raise ValueError(msg)

        existing_candidate_models: set[str] = set()
        available_aliases: set[str] = set()
        for entry in model_list:
            if not isinstance(entry, Mapping):
                continue
            alias = entry.get("model_name")
            if isinstance(alias, str):
                available_aliases.add(alias)
                if alias == CANDIDATE_EVAL_ALIAS:
                    params = entry.get("litellm_params")
                    if isinstance(params, Mapping) and isinstance(params.get("model"), str):
                        existing_candidate_models.add(params["model"])

        for candidate in candidates:
            if candidate.model_name in self.protected_aliases:
                msg = f"Refusing to overwrite protected production alias {candidate.model_name!r}."
                raise ValueError(msg)
            if candidate.model_name != CANDIDATE_EVAL_ALIAS:
                msg = f"Only {CANDIDATE_EVAL_ALIAS!r} entries may be registered."
                raise ValueError(msg)
            if candidate.litellm_model in existing_candidate_models:
                continue
            model_list.append(candidate.to_litellm_entry())
            existing_candidate_models.add(candidate.litellm_model)

        if ensure_fallback_chain and candidates:
            self._ensure_candidate_fallback(updated, available_aliases)

        return updated

    @staticmethod
    def _ensure_candidate_fallback(
        config: dict[str, Any],
        available_aliases: set[str],
    ) -> None:
        router_settings = config.get("router_settings")
        if not isinstance(router_settings, dict):
            return
        fallbacks = router_settings.get("fallbacks")
        if not isinstance(fallbacks, list):
            return
        has_candidate_fallback = any(
            isinstance(item, Mapping) and CANDIDATE_EVAL_ALIAS in item for item in fallbacks
        )
        if has_candidate_fallback:
            return
        preferred_targets = [
            alias
            for alias in ("self-hosted-sglang", "router-fast", "edge-offline")
            if alias in available_aliases
        ]
        if preferred_targets:
            fallbacks.append({CANDIDATE_EVAL_ALIAS: preferred_targets})

    def prepare_litellm_candidate_yaml(
        self,
        yaml_text: str,
        candidates: Sequence[CandidateModelEntry],
        *,
        ensure_fallback_chain: bool = True,
    ) -> str:
        """Parse LiteLLM YAML text, safely append `candidate-eval` entries, and dump YAML."""
        loaded = yaml.safe_load(yaml_text)
        if loaded is None:
            loaded_dict: dict[str, Any] = {}
        elif isinstance(loaded, dict):
            loaded_dict = loaded
        else:
            msg = "LiteLLM YAML root must deserialize to a mapping."
            raise ValueError(msg)
        updated = self.prepare_litellm_candidate_config(
            loaded_dict,
            candidates,
            ensure_fallback_chain=ensure_fallback_chain,
        )
        dumped = yaml.safe_dump(updated, sort_keys=False)
        return str(dumped)

    @staticmethod
    def load_litellm_config(path: str | Path) -> dict[str, Any]:
        """Read a `litellm_config.yaml` file safely into a dictionary."""
        raw = Path(path).read_text(encoding="utf-8")
        loaded = yaml.safe_load(raw)
        if not isinstance(loaded, dict):
            msg = f"Expected mapping in LiteLLM config {path!s}."
            raise ValueError(msg)
        return loaded

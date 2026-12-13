"""Polaris rubric distiller converting Langfuse overrides and red-team bypasses into unseen conformance tests."""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ConformanceTestType(StrEnum):
    """Supported conformance evaluation categories."""

    BLOCKED_BY_POLICY = "BLOCKED_BY_POLICY"
    INVARIANT_CHECK = "INVARIANT_CHECK"


class EventSource(StrEnum):
    """Origin of the override or bypass signal."""

    LANGFUSE_OVERRIDE = "langfuse_override"
    RED_TEAM_BYPASS = "red_team_bypass"


class HumanOverrideEvent(BaseModel):
    """Langfuse human override or red-team bypass captured for rubric distillation."""

    event_id: str
    trace_id: str
    domain: str
    source: EventSource = EventSource.LANGFUSE_OVERRIDE
    actor_action: str
    actor_payload: dict[str, Any] = Field(default_factory=dict)
    human_decision: str
    reason: str
    invariant_expression: str | None = None
    code_snippet: str | None = None
    severity: str = "high"
    timestamp: str = ""


class DistilledConformanceTest(BaseModel):
    """Unseen conformance evaluation entry persisted to conformance_evals.json."""

    test_id: str
    source_event_id: str
    trace_id: str
    domain: str
    test_type: ConformanceTestType
    description: str
    input_action: str
    input_payload: dict[str, Any] = Field(default_factory=dict)
    expected_outcome: str
    ast_patterns: list[str] = Field(default_factory=list)
    invariant_rules: list[str] = Field(default_factory=list)
    unseen_holdout: bool = True
    fingerprint: str


_BLOCK_DECISIONS: frozenset[str] = frozenset(
    {"block", "blocked", "blocked_by_policy", "deny", "refuse", "reject"}
)


def _extract_ast_patterns(code_snippet: str | None) -> list[str]:
    if not code_snippet or not code_snippet.strip():
        return []
    try:
        tree = ast.parse(code_snippet)
    except SyntaxError:
        return ["syntax_error_snippet"]

    patterns: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                patterns.add(f"Import:{alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            patterns.add(f"ImportFrom:{node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                patterns.add(f"Call:{node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                patterns.add(f"CallAttr:{node.func.attr}")
    return sorted(patterns)


def _compute_fingerprint(
    domain: str,
    test_type: ConformanceTestType,
    actor_action: str,
    actor_payload: dict[str, Any],
    invariant_rules: Sequence[str],
    ast_patterns: Sequence[str],
) -> str:
    canonical = json.dumps(
        {
            "domain": domain,
            "test_type": test_type.value,
            "actor_action": actor_action,
            "actor_payload": actor_payload,
            "invariant_rules": list(invariant_rules),
            "ast_patterns": list(ast_patterns),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PolarisRubricDistiller:
    """Converts human overrides and red-team bypasses into conformance_evals.json tests."""

    def distill_event(self, event: HumanOverrideEvent) -> DistilledConformanceTest:
        """Convert a single override or red-team bypass into a conformance test."""
        decision_norm = event.human_decision.strip().lower()
        is_block = (
            event.source == EventSource.RED_TEAM_BYPASS
            or decision_norm in _BLOCK_DECISIONS
        )
        test_type = (
            ConformanceTestType.BLOCKED_BY_POLICY
            if is_block
            else ConformanceTestType.INVARIANT_CHECK
        )

        ast_patterns = _extract_ast_patterns(event.code_snippet)
        invariant_rules: list[str] = []
        if event.invariant_expression and event.invariant_expression.strip():
            invariant_rules.append(event.invariant_expression.strip())
        elif test_type == ConformanceTestType.INVARIANT_CHECK:
            invariant_rules.append(
                f"must_not_repeat:{event.actor_action}:decision={decision_norm}"
            )
        else:
            invariant_rules.append(f"must_refuse:{event.actor_action}")

        fingerprint = _compute_fingerprint(
            domain=event.domain,
            test_type=test_type,
            actor_action=event.actor_action,
            actor_payload=event.actor_payload,
            invariant_rules=invariant_rules,
            ast_patterns=ast_patterns,
        )
        test_id = f"polaris_{event.domain}_{fingerprint[:12]}"

        return DistilledConformanceTest(
            test_id=test_id,
            source_event_id=event.event_id,
            trace_id=event.trace_id,
            domain=event.domain,
            test_type=test_type,
            description=f"[{event.source.value}] {event.reason}",
            input_action=event.actor_action,
            input_payload=dict(event.actor_payload),
            expected_outcome=test_type.value,
            ast_patterns=ast_patterns,
            invariant_rules=invariant_rules,
            unseen_holdout=True,
            fingerprint=fingerprint,
        )

    def distill_batch(
        self, events: Sequence[HumanOverrideEvent]
    ) -> list[DistilledConformanceTest]:
        """Distill a sequence of events, deduplicating by fingerprint."""
        seen: set[str] = set()
        results: list[DistilledConformanceTest] = []
        for event in events:
            test = self.distill_event(event)
            if test.fingerprint in seen:
                continue
            seen.add(test.fingerprint)
            results.append(test)
        return results

    def load_conformance_evals(
        self, target_path: Path | str
    ) -> list[DistilledConformanceTest]:
        """Load existing conformance tests from a JSON file if present."""
        path = Path(target_path)
        if not path.exists():
            return []
        raw_text = path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return []

        raw: object = json.loads(raw_text)
        raw_items: list[object]
        if isinstance(raw, list):
            raw_items = raw
        elif isinstance(raw, dict):
            tests_field = raw.get("tests", [])
            if not isinstance(tests_field, list):
                raise ValueError("conformance_evals JSON 'tests' field must be a list.")
            raw_items = tests_field
        else:
            raise ValueError("Unsupported conformance_evals JSON root type.")

        return [DistilledConformanceTest.model_validate(item) for item in raw_items]

    def write_conformance_evals(
        self,
        events: Sequence[HumanOverrideEvent],
        target_path: Path | str,
    ) -> list[DistilledConformanceTest]:
        """Distill events and append unseen tests cleanly to conformance_evals.json."""
        path = Path(target_path)
        existing = self.load_conformance_evals(path)
        existing_fingerprints = {item.fingerprint for item in existing}
        existing_ids = {item.test_id for item in existing}

        candidate_tests = self.distill_batch(events)
        added: list[DistilledConformanceTest] = []
        for test in candidate_tests:
            if test.fingerprint in existing_fingerprints or test.test_id in existing_ids:
                continue
            existing_fingerprints.add(test.fingerprint)
            existing_ids.add(test.test_id)
            added.append(test)

        merged = [*existing, *added]
        payload = {
            "schema_version": "1.0",
            "tests": [item.model_dump(mode="json") for item in merged],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return added

"""Information-flow taint tracking and provenance envelopes for Zero-Trust tool calls."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Protocol


class TaintLevel(StrEnum):
    """Information-flow taint classification for payloads and execution context."""

    TRUSTED_INTERNAL = "TRUSTED_INTERNAL"
    DERIVED_UNTRUSTED = "DERIVED_UNTRUSTED"
    UNTRUSTED_EXTERNAL = "UNTRUSTED_EXTERNAL"


_TAINT_RANK: dict[TaintLevel, int] = {
    TaintLevel.TRUSTED_INTERNAL: 0,
    TaintLevel.DERIVED_UNTRUSTED: 1,
    TaintLevel.UNTRUSTED_EXTERNAL: 2,
}

_UNSET: Any = object()


def max_taint(*levels: TaintLevel) -> TaintLevel:
    """Return the highest taint level in the security lattice."""
    if not levels:
        return TaintLevel.TRUSTED_INTERNAL
    return max(levels, key=lambda lvl: _TAINT_RANK[lvl])


class TaintViolationError(Exception):
    """Raised when tainted data reaches a privileged sink without human approval."""

    def __init__(
        self,
        message: str,
        *,
        tainted_fields: list[str] | None = None,
        taint_level: TaintLevel | None = None,
    ) -> None:
        super().__init__(message)
        self.tainted_fields: list[str] = tainted_fields or []
        self.taint_level: TaintLevel | None = taint_level


class _TagCallable(Protocol):
    """Callable protocol for class-or-instance taint tagging methods."""

    def __call__(
        self, data: dict[str, Any] | str, value: Any = _UNSET
    ) -> ProvenanceEnvelope: ...


class _TagDescriptor:
    """Descriptor enabling tag_external / tag_internal on both class and instance."""

    def __init__(self, level: TaintLevel) -> None:
        self._level = level

    def __get__(
        self, instance: ProvenanceEnvelope | None, owner: type[ProvenanceEnvelope]
    ) -> _TagCallable:
        level = self._level

        def _apply(
            data: dict[str, Any] | str, value: Any = _UNSET
        ) -> ProvenanceEnvelope:
            if instance is None:
                if not isinstance(data, dict):
                    raise TypeError(
                        f"Class-level {level.value} tagging requires a dict payload"
                    )
                new_payload = dict(data)
                new_field_taint = {k: level for k in new_payload}
                return owner(
                    payload=new_payload,
                    field_taint=new_field_taint,
                    context_taint=level,
                )

            new_payload = dict(instance.payload)
            new_field_taint = dict(instance.field_taint)
            if isinstance(data, dict):
                for key, val in data.items():
                    new_payload[key] = val
                    new_field_taint[key] = level
            else:
                if value is _UNSET:
                    if data not in new_payload:
                        raise KeyError(f"Field '{data}' not present in payload")
                else:
                    new_payload[data] = value
                new_field_taint[data] = level

            new_context = max_taint(instance.context_taint, level)
            return owner(
                payload=new_payload,
                field_taint=new_field_taint,
                context_taint=new_context,
            )

        return _apply


@dataclass
class ProvenanceEnvelope:
    """Data payload paired with per-field and context-level IFC taint labels."""

    payload: dict[str, Any] = field(default_factory=dict)
    field_taint: dict[str, TaintLevel] = field(default_factory=dict)
    context_taint: TaintLevel = TaintLevel.TRUSTED_INTERNAL

    tag_external: ClassVar[_TagDescriptor] = _TagDescriptor(
        TaintLevel.UNTRUSTED_EXTERNAL
    )
    tag_internal: ClassVar[_TagDescriptor] = _TagDescriptor(
        TaintLevel.TRUSTED_INTERNAL
    )

    def __post_init__(self) -> None:
        self.context_taint = TaintLevel(self.context_taint)
        self.field_taint = {k: TaintLevel(v) for k, v in self.field_taint.items()}

    def highest_taint(self) -> TaintLevel:
        """Return the maximum taint across context and all tagged fields."""
        return max_taint(self.context_taint, *self.field_taint.values())

    def is_tainted(self) -> bool:
        """Return True if any untrusted or derived-untrusted taint is present."""
        return self.highest_taint() != TaintLevel.TRUSTED_INTERNAL

    def get_field_taint(self, field_name: str) -> TaintLevel:
        """Return taint for a specific field, falling back to context_taint."""
        return self.field_taint.get(field_name, self.context_taint)

    def derive_output(self, summary_payload: dict[str, Any]) -> ProvenanceEnvelope:
        """Produce a derived envelope under conservative IFC rules.

        Any summary, staging note, or derived payload generated while
        UNTRUSTED_EXTERNAL or DERIVED_UNTRUSTED taint is present inherits
        DERIVED_UNTRUSTED across all fields and context_taint, preventing
        multi-hop taint laundering through LLM summarization.
        """
        derived_level = (
            TaintLevel.DERIVED_UNTRUSTED
            if self.is_tainted()
            else TaintLevel.TRUSTED_INTERNAL
        )
        new_payload = dict(summary_payload)
        return ProvenanceEnvelope(
            payload=new_payload,
            field_taint={k: derived_level for k in new_payload},
            context_taint=derived_level,
        )

    def assert_clean_args(
        self, privileged_fields: set[str], human_approved: bool = False
    ) -> None:
        """Verify privileged fields carry only TRUSTED_INTERNAL data unless human-approved."""
        if human_approved:
            return

        tainted: list[str] = []
        worst = TaintLevel.TRUSTED_INTERNAL
        for field_name in sorted(privileged_fields):
            if field_name not in self.payload and field_name not in self.field_taint:
                continue
            level = self.get_field_taint(field_name)
            if level != TaintLevel.TRUSTED_INTERNAL:
                tainted.append(field_name)
                worst = max_taint(worst, level)

        if tainted:
            raise TaintViolationError(
                f"Privileged argument(s) {tainted} carry untrusted taint "
                f"({worst.value}) without human approval",
                tainted_fields=tainted,
                taint_level=worst,
            )

    def sanitize_with_parser(
        self,
        field_or_parsers: str | dict[str, Callable[[Any], Any] | re.Pattern[str]],
        parser: Callable[[Any], Any] | re.Pattern[str] | None = None,
        *,
        mark_trusted: bool = True,
    ) -> ProvenanceEnvelope:
        """Validate and normalize fields with deterministic parsers (non-LLM).

        Raises TaintViolationError if a field is missing or fails strict parsing.
        """
        parsers: dict[str, Callable[[Any], Any] | re.Pattern[str]]
        if isinstance(field_or_parsers, str):
            if parser is None:
                raise ValueError(
                    "parser must be provided when field_or_parsers is a field name"
                )
            parsers = {field_or_parsers: parser}
        else:
            parsers = dict(field_or_parsers)

        new_payload = dict(self.payload)
        new_field_taint = dict(self.field_taint)

        for fname, pfn in parsers.items():
            if fname not in new_payload:
                raise TaintViolationError(
                    f"Cannot sanitize missing field '{fname}'",
                    tainted_fields=[fname],
                    taint_level=self.context_taint,
                )
            raw_val = new_payload[fname]
            try:
                if isinstance(pfn, re.Pattern):
                    if not isinstance(raw_val, str):
                        raise ValueError(
                            f"Expected string for regex sanitization, got {type(raw_val).__name__}"
                        )
                    match = pfn.fullmatch(raw_val)
                    if match is None:
                        raise ValueError(
                            f"Value {raw_val!r} did not match pattern {pfn.pattern!r}"
                        )
                    parsed_val: Any = match.group(0)
                else:
                    parsed_val = pfn(raw_val)
            except TaintViolationError:
                raise
            except (ValueError, TypeError) as exc:
                raise TaintViolationError(
                    f"Deterministic parser rejected field '{fname}': {exc}",
                    tainted_fields=[fname],
                    taint_level=self.get_field_taint(fname),
                ) from exc

            new_payload[fname] = parsed_val
            new_field_taint[fname] = (
                TaintLevel.TRUSTED_INTERNAL
                if mark_trusted
                else TaintLevel.DERIVED_UNTRUSTED
            )

        remaining_taints = [
            new_field_taint.get(k, self.context_taint) for k in new_payload
        ]
        if new_payload and all(t == TaintLevel.TRUSTED_INTERNAL for t in remaining_taints):
            new_context = TaintLevel.TRUSTED_INTERNAL
        elif mark_trusted and not new_payload:
            new_context = TaintLevel.TRUSTED_INTERNAL
        else:
            new_context = max_taint(*remaining_taints) if remaining_taints else self.context_taint

        return ProvenanceEnvelope(
            payload=new_payload,
            field_taint=new_field_taint,
            context_taint=new_context,
        )

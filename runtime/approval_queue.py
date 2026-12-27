"""Human-in-the-loop approval queue for paused AWAIT_APPROVAL write actions."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

ApprovalStatus = Literal["PENDING", "APPROVED", "DENIED"]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ApprovalEntry(BaseModel):
    """One paused write action awaiting an approve-once or deny decision."""

    approval_id: str = Field(default_factory=lambda: f"apr_{uuid4().hex[:16]}")
    trace_id: str
    turn: int = Field(ge=1)
    step: int = Field(ge=1)
    plugin_name: str
    action: str
    reason: str = ""
    payload_preview: dict[str, Any] = Field(default_factory=dict)
    status: ApprovalStatus = "PENDING"
    consumed: bool = False
    created_at: datetime = Field(default_factory=_utc_now)
    decided_by: str | None = None
    decided_at: datetime | None = None


class ApprovalQueue:
    """Thread-safe queue where each approval decision is single-use."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, int], ApprovalEntry] = {}

    def enqueue(
        self,
        *,
        trace_id: str,
        turn: int,
        step: int,
        plugin_name: str,
        action: str,
        reason: str,
        payload_preview: dict[str, Any],
    ) -> ApprovalEntry:
        """Add a paused action, returning the existing entry for the same step."""
        key = (trace_id, step)
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                return existing
            entry = ApprovalEntry(
                trace_id=trace_id,
                turn=turn,
                step=step,
                plugin_name=plugin_name,
                action=action,
                reason=reason,
                payload_preview=dict(payload_preview),
            )
            self._entries[key] = entry
            return entry

    def get(self, trace_id: str, step: int) -> ApprovalEntry | None:
        """Return the approval entry for a trace step, or None."""
        with self._lock:
            return self._entries.get((trace_id, step))

    def decide(
        self,
        trace_id: str,
        step: int,
        *,
        approved: bool,
        decided_by: str = "operator",
    ) -> ApprovalEntry:
        """Approve once or deny a pending entry; repeated decisions are rejected."""
        with self._lock:
            entry = self._entries.get((trace_id, step))
            if entry is None:
                raise KeyError(f"Unknown approval request at trace={trace_id!r} step={step}")
            if entry.status != "PENDING":
                raise ValueError(
                    f"Approval for trace={trace_id!r} step={step} is already {entry.status}"
                )
            updated = entry.model_copy(
                update={
                    "status": "APPROVED" if approved else "DENIED",
                    "decided_by": decided_by.strip() or "operator",
                    "decided_at": _utc_now(),
                }
            )
            self._entries[(trace_id, step)] = updated
            return updated

    def consume_approval(self, trace_id: str, step: int) -> bool:
        """Consume an APPROVED decision exactly once (Approve Once semantics)."""
        with self._lock:
            entry = self._entries.get((trace_id, step))
            if entry is None or entry.status != "APPROVED" or entry.consumed:
                return False
            self._entries[(trace_id, step)] = entry.model_copy(update={"consumed": True})
            return True

    def pending(self) -> list[ApprovalEntry]:
        """Return all PENDING entries in creation order."""
        with self._lock:
            return [entry for entry in self._entries.values() if entry.status == "PENDING"]

    def list_all(self) -> list[ApprovalEntry]:
        """Return every entry in creation order."""
        with self._lock:
            return list(self._entries.values())

    def purge_trace(self, trace_id: str) -> int:
        """Remove every in-memory entry for one trace id (ghost session purge)."""
        with self._lock:
            keys = [key for key in self._entries if key[0] == trace_id]
            for key in keys:
                del self._entries[key]
            return len(keys)

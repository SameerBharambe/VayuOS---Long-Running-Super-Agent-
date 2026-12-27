"""Durable MemoryLoop checkpoints with resume/replay (skipped in Ghost Mode)."""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

_SAFE_THREAD_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def default_checkpoint_dir() -> Path:
    """Return the local checkpoint directory (outside the repository by default)."""
    raw = os.environ.get("VAYUOS_CHECKPOINT_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path.home() / ".vayuos" / "checkpoints"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _safe_thread_filename(thread_id: str) -> str:
    cleaned = _SAFE_THREAD_RE.sub("_", thread_id).strip("._") or "thread"
    if len(cleaned) > 120:
        cleaned = cleaned[:120]
    return f"{cleaned}.json"


@dataclass
class Checkpoint:
    """One saved MemoryLoop stage snapshot under a `thread_id`."""

    thread_id: str
    checkpoint_id: str
    step_index: int
    stage_name: str
    state: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=_utc_now)
    parent_checkpoint_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the checkpoint to JSON-safe primitives."""
        return {
            "thread_id": self.thread_id,
            "checkpoint_id": self.checkpoint_id,
            "step_index": self.step_index,
            "stage_name": self.stage_name,
            "state": self.state,
            "created_at": self.created_at.isoformat(),
            "parent_checkpoint_id": self.parent_checkpoint_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Checkpoint:
        """Rebuild a checkpoint from persisted JSON data."""
        created_raw = data.get("created_at")
        created_at = _utc_now()
        if isinstance(created_raw, str):
            try:
                created_at = datetime.fromisoformat(created_raw)
            except ValueError:
                created_at = _utc_now()
        parent = data.get("parent_checkpoint_id")
        raw_state = data.get("state")
        return cls(
            thread_id=str(data["thread_id"]),
            checkpoint_id=str(data["checkpoint_id"]),
            step_index=int(data["step_index"]),
            stage_name=str(data["stage_name"]),
            state=dict(raw_state) if isinstance(raw_state, dict) else {},
            created_at=created_at,
            parent_checkpoint_id=str(parent) if isinstance(parent, str) else None,
        )


class CheckpointStore:
    """Thread-safe local JSON checkpoint store; memory-only when `ghost_mode=True`."""

    def __init__(
        self,
        directory: str | Path | None = None,
        *,
        ghost_mode: bool = False,
    ) -> None:
        self.ghost_mode: bool = bool(ghost_mode)
        self._dir: Path | None = (
            None
            if self.ghost_mode
            else (Path(directory) if directory is not None else default_checkpoint_dir())
        )
        self._memory: dict[str, list[Checkpoint]] = {}
        self._lock = threading.Lock()
        if self._dir is not None:
            self._dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def in_memory(cls) -> CheckpointStore:
        """Create a zero-disk in-memory checkpoint store."""
        return cls(ghost_mode=True)

    @property
    def directory(self) -> Path | None:
        """Return the persistence directory, or None for in-memory stores."""
        return self._dir

    @property
    def is_memory_only(self) -> bool:
        """Return True when checkpoints are never written to disk."""
        return self._dir is None

    # -- persistence helpers -------------------------------------------------
    def _path_for(self, thread_id: str) -> Path:
        assert self._dir is not None
        return self._dir / _safe_thread_filename(thread_id)

    def _read_thread_locked(self, thread_id: str) -> list[Checkpoint]:
        if self._dir is None:
            return list(self._memory.get(thread_id, []))
        path = self._path_for(thread_id)
        if not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        items = raw.get("checkpoints") if isinstance(raw, dict) else None
        if not isinstance(items, list):
            return []
        checkpoints: list[Checkpoint] = []
        for item in items:
            if isinstance(item, dict):
                try:
                    checkpoints.append(Checkpoint.from_dict(item))
                except (KeyError, TypeError, ValueError):
                    continue
        return checkpoints

    def _write_thread_locked(self, thread_id: str, checkpoints: list[Checkpoint]) -> None:
        assert self._dir is not None
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._path_for(thread_id)
        tmp = path.with_suffix(f".{uuid4().hex[:8]}.tmp")
        payload = {
            "thread_id": thread_id,
            "checkpoints": [checkpoint.to_dict() for checkpoint in checkpoints],
        }
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    # -- public API ----------------------------------------------------------
    def save(self, checkpoint: Checkpoint) -> Checkpoint:
        """Append a checkpoint (persisted unless Ghost Mode / in-memory)."""
        with self._lock:
            if self._dir is None:
                self._memory.setdefault(checkpoint.thread_id, []).append(checkpoint)
                return checkpoint
            checkpoints = self._read_thread_locked(checkpoint.thread_id)
            checkpoints.append(checkpoint)
            self._write_thread_locked(checkpoint.thread_id, checkpoints)
            return checkpoint

    def record(
        self,
        *,
        thread_id: str,
        step_index: int,
        stage_name: str,
        state: dict[str, Any],
        parent_checkpoint_id: str | None = None,
    ) -> Checkpoint:
        """Build a new checkpoint with a unique id and save it."""
        checkpoint = Checkpoint(
            thread_id=thread_id,
            checkpoint_id=f"cp_{uuid4().hex[:12]}",
            step_index=step_index,
            stage_name=stage_name,
            state=dict(state),
            parent_checkpoint_id=parent_checkpoint_id,
        )
        return self.save(checkpoint)

    def list_checkpoints(self, thread_id: str) -> list[Checkpoint]:
        """Return all checkpoints for one thread in creation order."""
        with self._lock:
            return self._read_thread_locked(thread_id)

    def get_checkpoint(self, thread_id: str, checkpoint_id: str) -> Checkpoint | None:
        """Return one checkpoint by id, or None when absent."""
        for checkpoint in self.list_checkpoints(thread_id):
            if checkpoint.checkpoint_id == checkpoint_id:
                return checkpoint
        return None

    def latest(self, thread_id: str) -> Checkpoint | None:
        """Return the newest checkpoint for a thread, or None."""
        checkpoints = self.list_checkpoints(thread_id)
        return checkpoints[-1] if checkpoints else None

    def thread_ids(self) -> list[str]:
        """Return every thread id known to this store, in sorted order."""
        with self._lock:
            ids: set[str] = set(self._memory)
            if self._dir is not None and self._dir.is_dir():
                for path in self._dir.glob("*.json"):
                    try:
                        raw = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if isinstance(raw, dict) and isinstance(raw.get("thread_id"), str):
                        ids.add(raw["thread_id"])
            return sorted(ids)

    def purge_thread(self, thread_id: str) -> bool:
        """Remove every in-memory and on-disk checkpoint for a thread."""
        with self._lock:
            removed = self._memory.pop(thread_id, None) is not None
            if self._dir is not None:
                path = self._path_for(thread_id)
                if path.is_file():
                    try:
                        path.unlink()
                        removed = True
                    except OSError:
                        pass
            return removed

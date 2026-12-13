"""Cross-compute handoff packaging and monotonic fencing-token split-brain protection."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
import uuid
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class ComputeTarget(StrEnum):
    """Supported execution environments for live session state handoffs."""

    LAPTOP = "LAPTOP"
    DAYTONA_VM = "DAYTONA_VM"
    SKYPILOT_GPU = "SKYPILOT_GPU"


def _normalize_target(value: ComputeTarget | str) -> ComputeTarget:
    """Normalize string or enum compute targets into ComputeTarget."""
    if isinstance(value, ComputeTarget):
        return value
    normalized = str(value).strip().upper()
    try:
        return ComputeTarget(normalized)
    except ValueError as exc:
        raise ValueError(f"Unsupported compute target: {value!r}") from exc


class HandoffSplitBrainError(RuntimeError):
    """Raised when a stale, duplicate, or out-of-order fencing token threatens split-brain."""

    def __init__(
        self,
        session_id: str,
        received_token: int,
        current_token: int,
        message: str | None = None,
    ) -> None:
        self.session_id = session_id
        self.received_token = received_token
        self.current_token = current_token
        detail = message or (
            f"Split-brain handoff rejected for session '{session_id}': "
            f"received fencing_token={received_token}, current_token={current_token}"
        )
        super().__init__(detail)


class HandoffIntegrityError(ValueError):
    """Raised when a HandoffSnapshot fails SHA-256 payload integrity verification."""

    def __init__(self, snapshot_id: str, expected_sha256: str, actual_sha256: str) -> None:
        self.snapshot_id = snapshot_id
        self.expected_sha256 = expected_sha256
        self.actual_sha256 = actual_sha256
        super().__init__(
            f"HandoffSnapshot '{snapshot_id}' integrity check failed: "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )


class HandoffSnapshot(BaseModel):
    """Portable, integrity-sealed snapshot of workspace and MCP session state."""

    snapshot_id: str
    session_id: str
    mcp_session_id: str
    source_target: ComputeTarget
    dest_target: ComputeTarget
    git_diff: str = ""
    untracked_files: dict[str, str] = Field(default_factory=dict)
    fencing_token: int
    snapshot_sha256: str = ""
    created_at: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("snapshot_id", "session_id", "mcp_session_id")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier must not be empty")
        return cleaned

    @field_validator("source_target", "dest_target", mode="before")
    @classmethod
    def _validate_target(cls, value: ComputeTarget | str) -> ComputeTarget:
        return _normalize_target(value)

    @field_validator("fencing_token")
    @classmethod
    def _validate_fencing_token(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"fencing_token must be >= 1, got {value}")
        return value

    @model_validator(mode="after")
    def _populate_sha256_if_empty(self) -> HandoffSnapshot:
        if not self.snapshot_sha256:
            self.snapshot_sha256 = self.compute_sha256()
        return self

    @staticmethod
    def compute_payload_sha256(
        *,
        snapshot_id: str,
        session_id: str,
        mcp_session_id: str,
        source_target: ComputeTarget,
        dest_target: ComputeTarget,
        git_diff: str,
        untracked_files: Mapping[str, str],
        fencing_token: int,
    ) -> str:
        """Compute deterministic SHA-256 hex digest over canonical snapshot state fields."""
        canonical_payload = {
            "snapshot_id": snapshot_id,
            "session_id": session_id,
            "mcp_session_id": mcp_session_id,
            "source_target": source_target.value,
            "dest_target": dest_target.value,
            "git_diff": git_diff,
            "untracked_files": dict(sorted(untracked_files.items())),
            "fencing_token": fencing_token,
        }
        encoded = json.dumps(
            canonical_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def compute_sha256(self) -> str:
        """Compute the expected SHA-256 digest for this snapshot."""
        return self.compute_payload_sha256(
            snapshot_id=self.snapshot_id,
            session_id=self.session_id,
            mcp_session_id=self.mcp_session_id,
            source_target=self.source_target,
            dest_target=self.dest_target,
            git_diff=self.git_diff,
            untracked_files=self.untracked_files,
            fencing_token=self.fencing_token,
        )

    def verify_integrity(self) -> bool:
        """Return True if snapshot_sha256 matches the canonical payload digest."""
        expected = self.compute_sha256()
        return hmac.compare_digest(self.snapshot_sha256, expected)


class HandoffManager:
    """Manages state handoffs across Laptop, Daytona VM, and SkyPilot GPU with monotonic fencing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._highest_token: dict[str, int] = {}
        self._accepted_token: dict[str, int] = {}
        self._active_target: dict[str, ComputeTarget] = {}
        self._snapshots: dict[str, HandoffSnapshot] = {}
        self._session_history: dict[str, list[str]] = {}

    def get_fencing_token(self, session_id: str) -> int:
        """Return the highest fencing token seen for session_id (0 if none)."""
        with self._lock:
            return self._highest_token.get(session_id, 0)

    def get_accepted_token(self, session_id: str) -> int:
        """Return the highest accepted fencing token for session_id (0 if none)."""
        with self._lock:
            return self._accepted_token.get(session_id, 0)

    def get_active_target(self, session_id: str) -> ComputeTarget | None:
        """Return the current active ComputeTarget for session_id, or None if unknown."""
        with self._lock:
            return self._active_target.get(session_id)

    def get_snapshot(self, snapshot_id: str) -> HandoffSnapshot | None:
        """Look up a recorded HandoffSnapshot by snapshot_id."""
        with self._lock:
            snap = self._snapshots.get(snapshot_id)
            return snap.model_copy(deep=True) if snap is not None else None

    def list_session_snapshots(self, session_id: str) -> list[HandoffSnapshot]:
        """Return all recorded snapshots for session_id in chronological order."""
        with self._lock:
            ids = list(self._session_history.get(session_id, ()))
            return [self._snapshots[sid].model_copy(deep=True) for sid in ids if sid in self._snapshots]

    def package_handoff(
        self,
        session_id: str,
        mcp_session_id: str,
        source_target: ComputeTarget | str,
        dest_target: ComputeTarget | str,
        *,
        git_diff: str = "",
        untracked_files: Mapping[str, str] | None = None,
        fencing_token: int | None = None,
        snapshot_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> HandoffSnapshot:
        """Package workspace state into an integrity-hashed HandoffSnapshot with monotonic fencing."""
        clean_session = session_id.strip()
        clean_mcp = mcp_session_id.strip()
        if not clean_session:
            raise ValueError("session_id must not be empty")
        if not clean_mcp:
            raise ValueError("mcp_session_id must not be empty")

        src = _normalize_target(source_target)
        dst = _normalize_target(dest_target)
        files_copy = dict(untracked_files) if untracked_files is not None else {}
        meta_copy = dict(metadata) if metadata is not None else {}

        with self._lock:
            current_highest = self._highest_token.get(clean_session, 0)
            if fencing_token is None:
                token = current_highest + 1
            else:
                if fencing_token <= current_highest:
                    raise HandoffSplitBrainError(
                        session_id=clean_session,
                        received_token=fencing_token,
                        current_token=current_highest,
                    )
                token = fencing_token

            resolved_id = (snapshot_id.strip() if snapshot_id else "") or f"handoff_{uuid.uuid4().hex}"
            digest = HandoffSnapshot.compute_payload_sha256(
                snapshot_id=resolved_id,
                session_id=clean_session,
                mcp_session_id=clean_mcp,
                source_target=src,
                dest_target=dst,
                git_diff=git_diff,
                untracked_files=files_copy,
                fencing_token=token,
            )
            snapshot = HandoffSnapshot(
                snapshot_id=resolved_id,
                session_id=clean_session,
                mcp_session_id=clean_mcp,
                source_target=src,
                dest_target=dst,
                git_diff=git_diff,
                untracked_files=files_copy,
                fencing_token=token,
                snapshot_sha256=digest,
                metadata=meta_copy,
            )

            self._highest_token[clean_session] = token
            self._snapshots[resolved_id] = snapshot
            history = self._session_history.setdefault(clean_session, [])
            if resolved_id not in history:
                history.append(resolved_id)
            return snapshot.model_copy(deep=True)

    def accept_handoff(self, snapshot: HandoffSnapshot) -> HandoffSnapshot:
        """Validate snapshot integrity and strictly monotonic fencing token, then activate dest_target."""
        expected_sha = snapshot.compute_sha256()
        if not hmac.compare_digest(snapshot.snapshot_sha256, expected_sha):
            raise HandoffIntegrityError(
                snapshot_id=snapshot.snapshot_id,
                expected_sha256=expected_sha,
                actual_sha256=snapshot.snapshot_sha256,
            )

        sid = snapshot.session_id
        with self._lock:
            accepted = self._accepted_token.get(sid, 0)
            highest = self._highest_token.get(sid, 0)

            if snapshot.fencing_token <= accepted:
                raise HandoffSplitBrainError(
                    session_id=sid,
                    received_token=snapshot.fencing_token,
                    current_token=accepted,
                    message=(
                        f"Stale or replayed handoff for session '{sid}': "
                        f"fencing_token={snapshot.fencing_token} <= accepted_token={accepted}"
                    ),
                )
            if snapshot.fencing_token < highest:
                raise HandoffSplitBrainError(
                    session_id=sid,
                    received_token=snapshot.fencing_token,
                    current_token=highest,
                    message=(
                        f"Out-of-order handoff for session '{sid}': "
                        f"fencing_token={snapshot.fencing_token} < highest_token={highest}"
                    ),
                )

            stored = snapshot.model_copy(deep=True)
            self._accepted_token[sid] = stored.fencing_token
            self._highest_token[sid] = max(highest, stored.fencing_token)
            self._active_target[sid] = stored.dest_target
            self._snapshots[stored.snapshot_id] = stored
            history = self._session_history.setdefault(sid, [])
            if stored.snapshot_id not in history:
                history.append(stored.snapshot_id)
            return stored.model_copy(deep=True)

    def transfer(
        self,
        session_id: str,
        mcp_session_id: str,
        source_target: ComputeTarget | str,
        dest_target: ComputeTarget | str,
        *,
        git_diff: str = "",
        untracked_files: Mapping[str, str] | None = None,
        fencing_token: int | None = None,
        snapshot_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> HandoffSnapshot:
        """Package and immediately accept a handoff snapshot between compute targets."""
        snapshot = self.package_handoff(
            session_id=session_id,
            mcp_session_id=mcp_session_id,
            source_target=source_target,
            dest_target=dest_target,
            git_diff=git_diff,
            untracked_files=untracked_files,
            fencing_token=fencing_token,
            snapshot_id=snapshot_id,
            metadata=metadata,
        )
        return self.accept_handoff(snapshot)

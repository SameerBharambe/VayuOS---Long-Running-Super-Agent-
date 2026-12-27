"""Temporal, user-profile, code-chunk, and hierarchical sleep-time memory stores."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from memory.quarantine_manager import MemoryStage, QuarantineManager


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _normalize_utc(dt: datetime) -> datetime:
    """Ensure a datetime is timezone-aware in UTC for safe temporal comparisons."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _new_id() -> str:
    """Generate a hex UUID string."""
    return uuid4().hex


class UserProfile(BaseModel):
    """Supermemory tenant-scoped profile separating static and dynamic facts."""

    container_tag: str
    static_facts: dict[str, Any] = Field(default_factory=dict)
    dynamic_facts: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=_utc_now)


class SupermemoryEntry(BaseModel):
    """Indexed memory or code-chunk entry isolated by containerTags."""

    entry_id: str = Field(default_factory=_new_id)
    container_tag: str
    container_tags: list[str] = Field(default_factory=list)
    content: str
    kind: str = "note"
    file_path: str | None = None
    symbol_name: str | None = None
    language: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_kind: Literal["user_stated", "document", "agent_inference"] = "document"
    created_at: datetime = Field(default_factory=_utc_now)


class SupermemoryStore:
    """Tenant-isolated memory store supporting UserProfile and code-chunk indexing."""

    def __init__(self) -> None:
        self._profiles: dict[str, UserProfile] = {}
        self._entries: dict[str, list[SupermemoryEntry]] = {}

    @staticmethod
    def _validate_tag(container_tag: str) -> str:
        """Ensure container_tag is non-empty."""
        cleaned = container_tag.strip()
        if not cleaned:
            raise ValueError("container_tag must be a non-empty string")
        return cleaned

    def upsert_profile(
        self,
        container_tag: str,
        *,
        static_facts: dict[str, Any] | None = None,
        dynamic_facts: dict[str, Any] | None = None,
    ) -> UserProfile:
        """Create or update a tenant UserProfile merging static and dynamic facts."""
        tag = self._validate_tag(container_tag)
        existing = self._profiles.get(tag)
        merged_static = dict(existing.static_facts) if existing else {}
        merged_dynamic = dict(existing.dynamic_facts) if existing else {}
        if static_facts:
            merged_static.update(static_facts)
        if dynamic_facts:
            merged_dynamic.update(dynamic_facts)

        profile = UserProfile(
            container_tag=tag,
            static_facts=merged_static,
            dynamic_facts=merged_dynamic,
            updated_at=_utc_now(),
        )
        self._profiles[tag] = profile
        return profile

    def get_profile(self, container_tag: str) -> UserProfile | None:
        """Retrieve the UserProfile for container_tag, or None if absent."""
        tag = self._validate_tag(container_tag)
        return self._profiles.get(tag)

    def add_memory(
        self,
        container_tag: str,
        content: str,
        *,
        kind: str = "note",
        extra_tags: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        source_kind: Literal["user_stated", "document", "agent_inference"] = "document",
    ) -> SupermemoryEntry:
        """Store a memory entry scoped strictly to container_tag."""
        tag = self._validate_tag(container_tag)
        tags = [tag]
        if extra_tags:
            for item in extra_tags:
                cleaned = item.strip()
                if cleaned and cleaned not in tags:
                    tags.append(cleaned)
        entry_metadata = dict(metadata) if metadata else {}
        entry_metadata.setdefault("source_kind", source_kind)

        entry = SupermemoryEntry(
            container_tag=tag,
            container_tags=tags,
            content=content,
            kind=kind,
            metadata=entry_metadata,
            source_kind=source_kind,
        )
        self._entries.setdefault(tag, []).append(entry)
        return entry

    def index_code_chunk(
        self,
        container_tag: str,
        code: str,
        *,
        file_path: str,
        symbol_name: str | None = None,
        language: str = "python",
        metadata: dict[str, Any] | None = None,
        source_kind: Literal["user_stated", "document", "agent_inference"] = "document",
    ) -> SupermemoryEntry:
        """Index a source code chunk with kind='code-chunk' isolated to container_tag."""
        tag = self._validate_tag(container_tag)
        chunk_meta = dict(metadata) if metadata else {}
        chunk_meta.setdefault("index_type", "code-chunk")
        chunk_meta.setdefault("source_kind", source_kind)
        entry = SupermemoryEntry(
            container_tag=tag,
            container_tags=[tag, "code-chunk"],
            content=code,
            kind="code-chunk",
            file_path=file_path,
            symbol_name=symbol_name,
            language=language,
            metadata=chunk_meta,
            source_kind=source_kind,
        )
        self._entries.setdefault(tag, []).append(entry)
        return entry

    def search(
        self,
        query: str,
        *,
        container_tags: str | Sequence[str],
        kind: str | None = None,
        limit: int = 10,
    ) -> list[SupermemoryEntry]:
        """Search entries strictly restricted to the specified containerTags."""
        if isinstance(container_tags, str):
            requested_tags = [self._validate_tag(container_tags)]
        else:
            requested_tags = [self._validate_tag(t) for t in container_tags]

        if not requested_tags:
            raise ValueError("container_tags must include at least one tenant tag")

        query_tokens = [tok for tok in re.findall(r"[a-z0-9_]+", query.lower()) if tok]
        scored: list[tuple[int, SupermemoryEntry]] = []

        for tenant_tag in dict.fromkeys(requested_tags):
            for entry in self._entries.get(tenant_tag, []):
                if kind is not None and entry.kind != kind:
                    continue
                haystack = " ".join(
                    part
                    for part in (
                        entry.content,
                        entry.file_path or "",
                        entry.symbol_name or "",
                        entry.language or "",
                    )
                    if part
                ).lower()
                if not query_tokens:
                    scored.append((1, entry))
                    continue
                hits = sum(1 for tok in query_tokens if tok in haystack)
                if hits > 0:
                    scored.append((hits, entry))

        scored.sort(key=lambda pair: (pair[0], pair[1].created_at), reverse=True)
        return [entry for _, entry in scored[:limit]]

    def list_entries(
        self,
        container_tag: str,
        *,
        kind: str | None = None,
    ) -> list[SupermemoryEntry]:
        """List all stored entries for container_tag, optionally filtered by kind."""
        tag = self._validate_tag(container_tag)
        entries = self._entries.get(tag, [])
        if kind is None:
            return list(entries)
        return [entry for entry in entries if entry.kind == kind]

    def purge_tenant(self, container_tag: str) -> int:
        """Delete profile and all entries/code-chunks for container_tag."""
        tag = self._validate_tag(container_tag)
        removed = 0
        if tag in self._profiles:
            del self._profiles[tag]
            removed += 1
        removed += len(self._entries.pop(tag, []))
        return removed


class TemporalGraphEdge(BaseModel):
    """Bi-temporal knowledge graph edge tracking event validity and transaction time."""

    edge_id: str = Field(default_factory=_new_id)
    tenant_id: str = "default"
    subject: str
    predicate: str
    object: str
    valid_at: datetime
    invalid_at: datetime | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    expired_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """Normalize temporal fields to timezone-aware UTC."""
        self.valid_at = _normalize_utc(self.valid_at)
        if self.invalid_at is not None:
            self.invalid_at = _normalize_utc(self.invalid_at)
        self.created_at = _normalize_utc(self.created_at)
        if self.expired_at is not None:
            self.expired_at = _normalize_utc(self.expired_at)

    def is_valid_at(self, as_of: datetime) -> bool:
        """Return True when the edge is active at event timestamp as_of."""
        ts = _normalize_utc(as_of)
        if ts < self.valid_at:
            return False
        if self.invalid_at is not None and ts >= self.invalid_at:
            return False
        return True


class GraphitiTemporalStore:
    """Bi-temporal edge store supporting point-in-time queries and conflict invalidation."""

    def __init__(self) -> None:
        self._edges: dict[str, TemporalGraphEdge] = {}

    def add_edge(
        self,
        subject: str,
        predicate: str,
        object: str,
        *,
        valid_at: datetime,
        invalid_at: datetime | None = None,
        created_at: datetime | None = None,
        tenant_id: str = "default",
        auto_invalidate_conflicts: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> TemporalGraphEdge:
        """Insert a temporal edge and optionally invalidate conflicting active edges."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        norm_valid = _normalize_utc(valid_at)
        norm_invalid = _normalize_utc(invalid_at) if invalid_at is not None else None
        if norm_invalid is not None and norm_invalid < norm_valid:
            raise ValueError("invalid_at cannot be earlier than valid_at")

        if auto_invalidate_conflicts:
            for existing_id, existing in list(self._edges.items()):
                if (
                    existing.tenant_id == tenant_id
                    and existing.subject == subject
                    and existing.predicate == predicate
                    and existing.object != object
                    and existing.invalid_at is None
                    and existing.valid_at <= norm_valid
                ):
                    self._edges[existing_id] = existing.model_copy(
                        update={"invalid_at": norm_valid}
                    )

        edge = TemporalGraphEdge(
            tenant_id=tenant_id,
            subject=subject,
            predicate=predicate,
            object=object,
            valid_at=norm_valid,
            invalid_at=norm_invalid,
            created_at=_normalize_utc(created_at) if created_at is not None else _utc_now(),
            metadata=dict(metadata) if metadata else {},
        )
        self._edges[edge.edge_id] = edge
        return edge

    def invalidate_edge(
        self,
        edge_id: str,
        invalid_at: datetime | None = None,
        *,
        tenant_id: str | None = None,
        expired_at: datetime | None = None,
    ) -> TemporalGraphEdge:
        """Explicitly invalidate an edge at invalid_at (defaults to current UTC time)."""
        edge = self._edges.get(edge_id)
        if edge is None:
            raise KeyError(f"Unknown edge_id '{edge_id}'")
        if tenant_id is not None and edge.tenant_id != tenant_id:
            raise PermissionError(
                f"Edge '{edge_id}' belongs to tenant '{edge.tenant_id}', not '{tenant_id}'"
            )

        norm_invalid = _normalize_utc(invalid_at) if invalid_at is not None else _utc_now()
        if norm_invalid < edge.valid_at:
            raise ValueError("invalid_at cannot be earlier than edge.valid_at")

        norm_expired = (
            _normalize_utc(expired_at) if expired_at is not None else edge.expired_at
        )
        updated = edge.model_copy(
            update={"invalid_at": norm_invalid, "expired_at": norm_expired}
        )
        self._edges[edge_id] = updated
        return updated

    def query_as_of(
        self,
        as_of: datetime,
        *,
        tenant_id: str = "default",
        subject: str | None = None,
        predicate: str | None = None,
        object: str | None = None,
        transaction_as_of: datetime | None = None,
    ) -> list[TemporalGraphEdge]:
        """Return all edges for tenant_id valid at event time as_of (and optional tx time)."""
        tx_ts = _normalize_utc(transaction_as_of) if transaction_as_of is not None else None
        results: list[TemporalGraphEdge] = []
        for edge in self._edges.values():
            if edge.tenant_id != tenant_id:
                continue
            if subject is not None and edge.subject != subject:
                continue
            if predicate is not None and edge.predicate != predicate:
                continue
            if object is not None and edge.object != object:
                continue
            if not edge.is_valid_at(as_of):
                continue
            if tx_ts is not None:
                if tx_ts < edge.created_at:
                    continue
                if edge.expired_at is not None and tx_ts >= edge.expired_at:
                    continue
            results.append(edge)
        results.sort(key=lambda e: (e.valid_at, e.created_at))
        return results

    def get_edge(self, edge_id: str) -> TemporalGraphEdge:
        """Fetch an edge by edge_id or raise KeyError."""
        edge = self._edges.get(edge_id)
        if edge is None:
            raise KeyError(f"Unknown edge_id '{edge_id}'")
        return edge

    def purge_tenant(self, tenant_id: str) -> int:
        """Delete all temporal edges owned by tenant_id and return count removed."""
        to_delete = [eid for eid, edge in self._edges.items() if edge.tenant_id == tenant_id]
        for eid in to_delete:
            del self._edges[eid]
        return len(to_delete)


class EpisodicNote(BaseModel):
    """Short-term episodic staging note awaiting sleep-time consolidation."""

    note_id: str = Field(default_factory=_new_id)
    tenant_id: str = "default"
    block_label: str = "general"
    content: str
    tags: list[str] = Field(default_factory=list)
    quarantine_record_id: str | None = None
    consolidated: bool = False
    created_at: datetime = Field(default_factory=_utc_now)


class SemanticMemoryBlock(BaseModel):
    """Consolidated long-term semantic memory block in LettaMemFS."""

    block_id: str = Field(default_factory=_new_id)
    tenant_id: str = "default"
    label: str
    content: str
    source_note_ids: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=_utc_now)


class LettaMemFS:
    """Hierarchical episodic-to-semantic memory filesystem with sleep-time consolidation."""

    def __init__(self, base_dir: Path | str | None = None) -> None:
        self._base_dir: Path | None = Path(base_dir) if base_dir is not None else None
        self._episodic: dict[str, EpisodicNote] = {}
        self._semantic: dict[tuple[str, str], SemanticMemoryBlock] = {}

    def write_episodic_note(
        self,
        content: str,
        *,
        tenant_id: str = "default",
        block_label: str = "general",
        tags: Sequence[str] | None = None,
        quarantine_record_id: str | None = None,
    ) -> EpisodicNote:
        """Record an episodic staging note for later sleep-time consolidation."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        if not block_label.strip():
            raise ValueError("block_label must be a non-empty string")

        note = EpisodicNote(
            tenant_id=tenant_id,
            block_label=block_label.strip(),
            content=content.strip(),
            tags=list(tags) if tags else [],
            quarantine_record_id=quarantine_record_id,
        )
        self._episodic[note.note_id] = note

        if self._base_dir is not None:
            ep_dir = self._base_dir / tenant_id / "episodic"
            ep_dir.mkdir(parents=True, exist_ok=True)
            (ep_dir / f"{note.note_id}.md").write_text(note.content + "\n", encoding="utf-8")

        return note

    def list_episodic_notes(
        self,
        *,
        tenant_id: str = "default",
        include_consolidated: bool = False,
    ) -> list[EpisodicNote]:
        """List episodic notes for tenant_id, optionally including consolidated ones."""
        return [
            note
            for note in self._episodic.values()
            if note.tenant_id == tenant_id
            and (include_consolidated or not note.consolidated)
        ]

    def read_semantic_block(
        self,
        label: str,
        *,
        tenant_id: str = "default",
    ) -> SemanticMemoryBlock | None:
        """Read a consolidated semantic memory block by label and tenant_id."""
        return self._semantic.get((tenant_id, label))

    def list_semantic_blocks(self, *, tenant_id: str = "default") -> list[SemanticMemoryBlock]:
        """List all semantic memory blocks owned by tenant_id."""
        return [
            block
            for (blk_tenant, _), block in self._semantic.items()
            if blk_tenant == tenant_id
        ]

    def consolidate_sleep_time(
        self,
        *,
        tenant_id: str = "default",
        quarantine_manager: QuarantineManager | None = None,
    ) -> list[SemanticMemoryBlock]:
        """Promote eligible episodic staging notes into deduplicated semantic memory blocks."""
        grouped: dict[str, list[EpisodicNote]] = {}
        for note in self._episodic.values():
            if note.tenant_id != tenant_id or note.consolidated:
                continue
            if quarantine_manager is not None and note.quarantine_record_id is not None:
                rec = quarantine_manager.get_record(note.quarantine_record_id)
                if rec.stage != MemoryStage.CANONICAL:
                    continue
            grouped.setdefault(note.block_label, []).append(note)

        updated_blocks: list[SemanticMemoryBlock] = []
        for label, notes in grouped.items():
            key = (tenant_id, label)
            existing = self._semantic.get(key)
            existing_lines = (
                [line.strip() for line in existing.content.splitlines() if line.strip()]
                if existing
                else []
            )
            seen = set(existing_lines)
            merged_lines = list(existing_lines)
            source_ids = list(existing.source_note_ids) if existing else []

            for note in notes:
                for raw_line in note.content.splitlines():
                    line = raw_line.strip()
                    if line and line not in seen:
                        seen.add(line)
                        merged_lines.append(line)
                if note.note_id not in source_ids:
                    source_ids.append(note.note_id)
                self._episodic[note.note_id] = note.model_copy(update={"consolidated": True})

            block = SemanticMemoryBlock(
                block_id=existing.block_id if existing else _new_id(),
                tenant_id=tenant_id,
                label=label,
                content="\n".join(merged_lines),
                source_note_ids=source_ids,
                updated_at=_utc_now(),
            )
            self._semantic[key] = block
            updated_blocks.append(block)

            if self._base_dir is not None:
                sem_dir = self._base_dir / tenant_id / "semantic"
                sem_dir.mkdir(parents=True, exist_ok=True)
                (sem_dir / f"{label}.md").write_text(
                    f"# {label}\n\n{block.content}\n",
                    encoding="utf-8",
                )

        return updated_blocks

    def purge_tenant(self, tenant_id: str) -> int:
        """Delete all episodic notes and semantic blocks for tenant_id."""
        ep_ids = [nid for nid, note in self._episodic.items() if note.tenant_id == tenant_id]
        for nid in ep_ids:
            del self._episodic[nid]

        sem_keys = [key for key in self._semantic if key[0] == tenant_id]
        for key in sem_keys:
            del self._semantic[key]

        if self._base_dir is not None:
            tenant_dir = self._base_dir / tenant_id
            if tenant_dir.exists():
                for child in sorted(tenant_dir.rglob("*"), reverse=True):
                    if child.is_file():
                        child.unlink()
                    elif child.is_dir():
                        child.rmdir()
                if tenant_dir.exists():
                    tenant_dir.rmdir()

        return len(ep_ids) + len(sem_keys)

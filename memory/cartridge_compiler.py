"""Stanford Cartridges self-study KV-cache compiler for Mooncake NVMe SSD pools."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _new_id() -> str:
    """Generate a unique hex identifier for a compiled KV cartridge."""
    return uuid4().hex


class KVCartridge(BaseModel):
    """Pre-warmed KV-cache prefix cartridge pinned to a Mooncake NVMe SSD slot."""

    cartridge_id: str = Field(default_factory=_new_id)
    prefix_hash: str
    tenant_id: str
    token_count: int
    nvme_slot_path: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    self_study_qa_count: int = 0
    compression_ratio: float = 1.0
    created_at: datetime = Field(default_factory=_utc_now)
    valid: bool = True


class CartridgeCompiler:
    """Self-study KV-cache compiler emitting tenant-isolated Mooncake NVMe cartridges."""

    def __init__(
        self,
        nvme_pool_dir: Path | str | None = None,
        *,
        default_nvme_prefix: str = "/nvme/mooncake",
    ) -> None:
        self.nvme_pool_dir: Path | None = (
            Path(nvme_pool_dir) if nvme_pool_dir is not None else None
        )
        self.default_nvme_prefix = default_nvme_prefix.rstrip("/")
        self._by_id: dict[str, KVCartridge] = {}
        self._by_tenant_prefix: dict[tuple[str, str], str] = {}

    @staticmethod
    def _validate_tenant(tenant_id: str) -> str:
        """Validate and normalize tenant_id."""
        cleaned = tenant_id.strip()
        if not cleaned:
            raise ValueError("tenant_id must be a non-empty string")
        return cleaned

    @staticmethod
    def _canonicalize_corpus(corpus: str | Sequence[str]) -> str:
        """Normalize raw corpus string or chunk sequence into canonical prefix text."""
        if isinstance(corpus, str):
            text = corpus
        else:
            text = "\n\n".join(str(part) for part in corpus)
        lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
        canonical = "\n".join(lines).strip()
        if not canonical:
            raise ValueError("corpus must contain non-empty content")
        return canonical

    @staticmethod
    def _estimate_token_count(text: str) -> int:
        """Deterministically estimate token count from words and punctuation."""
        return len(re.findall(r"\w+|[^\w\s]", text))

    @staticmethod
    def compute_prefix_hash(tenant_id: str, canonical_text: str) -> str:
        """Compute a tenant-isolated SHA-256 prefix hash for Mooncake KV lookup."""
        digest_input = f"{tenant_id}\n{canonical_text}".encode()
        return hashlib.sha256(digest_input).hexdigest()

    def _synthesize_self_study(
        self,
        canonical_text: str,
        self_study_prompts: Sequence[str] | None,
    ) -> tuple[str, int, float]:
        """Distill corpus lines with self-study prompts into compacted KV prefix text."""
        sentences = [
            seg.strip()
            for seg in re.split(r"(?<=[.!?])\s+|\n+", canonical_text)
            if seg.strip()
        ]
        deduped = list(dict.fromkeys(sentences))
        prompts = [p.strip() for p in (self_study_prompts or ()) if p.strip()]
        qa_count = len(prompts) if prompts else max(1, min(len(deduped), 4))

        compacted_lines = deduped[: max(1, len(deduped))]
        if prompts:
            compacted_lines.extend(f"Q: {prompt}" for prompt in prompts)

        compacted_text = "\n".join(compacted_lines)
        raw_tokens = max(1, self._estimate_token_count(canonical_text))
        compacted_tokens = max(1, self._estimate_token_count(compacted_text))
        ratio = round(raw_tokens / compacted_tokens, 3)
        return compacted_text, qa_count, ratio

    def _resolve_slot_path(self, tenant_id: str, prefix_hash: str) -> str:
        """Return the Mooncake NVMe slot path scoped to tenant_id."""
        if self.nvme_pool_dir is not None:
            return str(self.nvme_pool_dir / tenant_id / f"{prefix_hash}.kv")
        return f"{self.default_nvme_prefix}/{tenant_id}/{prefix_hash}.kv"

    def compile_cartridge(
        self,
        corpus: str | Sequence[str],
        *,
        tenant_id: str,
        self_study_prompts: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> KVCartridge:
        """Compile a corpus into a pre-warmed Mooncake NVMe KV cartridge."""
        tenant = self._validate_tenant(tenant_id)
        canonical = self._canonicalize_corpus(corpus)
        prefix_hash = self.compute_prefix_hash(tenant, canonical)

        existing_id = self._by_tenant_prefix.get((tenant, prefix_hash))
        if existing_id is not None:
            existing = self._by_id.get(existing_id)
            if existing is not None and existing.valid:
                return existing

        compacted_text, qa_count, compression_ratio = self._synthesize_self_study(
            canonical,
            self_study_prompts,
        )
        token_count = self._estimate_token_count(compacted_text)
        slot_path = self._resolve_slot_path(tenant, prefix_hash)

        merged_meta: dict[str, Any] = {
            "pool_backend": "mooncake_nvme",
            "self_study": True,
            "source_token_count": self._estimate_token_count(canonical),
        }
        if metadata:
            merged_meta.update(metadata)

        cartridge = KVCartridge(
            prefix_hash=prefix_hash,
            tenant_id=tenant,
            token_count=token_count,
            nvme_slot_path=slot_path,
            metadata=merged_meta,
            self_study_qa_count=qa_count,
            compression_ratio=compression_ratio,
        )

        if self.nvme_pool_dir is not None:
            slot_file = Path(slot_path)
            slot_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "cartridge_id": cartridge.cartridge_id,
                "prefix_hash": cartridge.prefix_hash,
                "tenant_id": cartridge.tenant_id,
                "token_count": cartridge.token_count,
                "metadata": cartridge.metadata,
                "compacted_prefix": compacted_text,
            }
            slot_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        self._by_id[cartridge.cartridge_id] = cartridge
        self._by_tenant_prefix[(tenant, prefix_hash)] = cartridge.cartridge_id
        return cartridge

    def lookup_prefix(self, prefix_hash: str, *, tenant_id: str) -> KVCartridge | None:
        """Look up a valid pre-warmed cartridge strictly scoped to tenant_id."""
        tenant = self._validate_tenant(tenant_id)
        cid = self._by_tenant_prefix.get((tenant, prefix_hash))
        if cid is None:
            return None
        cartridge = self._by_id.get(cid)
        if cartridge is None or not cartridge.valid or cartridge.tenant_id != tenant:
            return None
        return cartridge

    def lookup_by_corpus(
        self,
        corpus: str | Sequence[str],
        *,
        tenant_id: str,
    ) -> KVCartridge | None:
        """Look up a cached cartridge by raw corpus content for tenant_id."""
        tenant = self._validate_tenant(tenant_id)
        canonical = self._canonicalize_corpus(corpus)
        prefix_hash = self.compute_prefix_hash(tenant, canonical)
        return self.lookup_prefix(prefix_hash, tenant_id=tenant)

    def list_cartridges(self, tenant_id: str) -> list[KVCartridge]:
        """List all valid KV cartridges belonging to tenant_id."""
        tenant = self._validate_tenant(tenant_id)
        return [
            cartridge
            for cartridge in self._by_id.values()
            if cartridge.tenant_id == tenant and cartridge.valid
        ]

    def invalidate_tenant(self, tenant_id: str) -> int:
        """Invalidate and remove all Mooncake NVMe cartridges for tenant_id."""
        tenant = self._validate_tenant(tenant_id)
        matching_ids = [
            cid
            for cid, cartridge in self._by_id.items()
            if cartridge.tenant_id == tenant
        ]
        for cid in matching_ids:
            cartridge = self._by_id.pop(cid)
            self._by_tenant_prefix.pop((tenant, cartridge.prefix_hash), None)
            if self.nvme_pool_dir is not None:
                slot_file = Path(cartridge.nvme_slot_path)
                if slot_file.is_file():
                    slot_file.unlink()

        if self.nvme_pool_dir is not None:
            tenant_dir = self.nvme_pool_dir / tenant
            if tenant_dir.exists():
                for child in sorted(tenant_dir.rglob("*"), reverse=True):
                    if child.is_file():
                        child.unlink()
                    elif child.is_dir():
                        child.rmdir()
                if tenant_dir.exists():
                    tenant_dir.rmdir()

        return len(matching_ids)

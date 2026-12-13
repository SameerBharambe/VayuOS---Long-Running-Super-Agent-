"""Wave 2 Track 2C test suite for quarantine, temporal, wiki, and KV cartridge memory."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memory.cartridge_compiler import CartridgeCompiler, KVCartridge
from memory.quarantine_manager import (
    MemoryStage,
    QuarantineError,
    QuarantineManager,
    StagingRecord,
    VerificationProof,
)
from memory.temporal_store import (
    GraphitiTemporalStore,
    LettaMemFS,
    SupermemoryStore,
)
from memory.wiki_compiler import KarpathyWikiCompiler, measure_ste100_compliance
from ontology.taint_tracker import TaintLevel


def test_quarantine_blocks_unverified_and_promotes_verified_canonical() -> None:
    """QuarantineManager must force STAGING first and require valid VerificationProof."""
    qm = QuarantineManager()

    with pytest.raises(QuarantineError):
        qm.write_canonical({"fact": "bypass"}, tenant_id="tenant-a")

    with pytest.raises(QuarantineError):
        qm.submit_record(
            StagingRecord(
                tenant_id="tenant-a",
                content={"fact": "sneak"},
                stage=MemoryStage.CANONICAL,
            )
        )

    staged = qm.stage_write(
        {"fact": "Pytest verifies memory invariants."},
        tenant_id="tenant-a",
        author_agent_id="worker-1",
    )
    assert staged.stage == MemoryStage.STAGING
    assert qm.get_canonical("tenant-a") == []

    with pytest.raises(QuarantineError):
        qm.promote_to_canonical(
            staged.record_id,
            VerificationProof(sandbox_passed=True, cross_family_judge_passed=False),
        )

    with pytest.raises(QuarantineError):
        qm.promote_to_canonical(
            staged.record_id,
            VerificationProof(sandbox_passed=False, cross_family_judge_passed=True),
        )

    assert qm.get_record(staged.record_id).stage == MemoryStage.STAGING

    promoted = qm.promote_to_canonical(
        staged.record_id,
        VerificationProof(sandbox_passed=True, cross_family_judge_passed=True),
    )
    assert promoted.stage == MemoryStage.CANONICAL
    assert promoted.proof is not None
    assert promoted.proof.is_verified() is True
    assert len(qm.get_canonical("tenant-a")) == 1


def test_quarantine_blocks_tainted_writes_rejects_and_purges_tenant() -> None:
    """Tainted writes require human approval and rejected records stay blocked."""
    qm = QuarantineManager()
    tainted = qm.stage_write(
        {"summary": "External web snippet"},
        tenant_id="tenant-a",
        taint_level=TaintLevel.UNTRUSTED_EXTERNAL,
    )
    other = qm.stage_write(
        {"summary": "Trusted internal fact"},
        tenant_id="tenant-b",
        taint_level=TaintLevel.TRUSTED_INTERNAL,
    )

    with pytest.raises(QuarantineError):
        qm.promote_to_canonical(
            tainted.record_id,
            VerificationProof(sandbox_passed=True, cross_family_judge_passed=True),
        )

    approved = qm.promote_to_canonical(
        tainted.record_id,
        VerificationProof(human_approved=True, verifier_id="alice"),
    )
    assert approved.stage == MemoryStage.CANONICAL

    bad = qm.stage_write({"summary": "hallucination"}, tenant_id="tenant-a")
    rejected = qm.reject(bad.record_id, reason="Failed cross-family check")
    assert rejected.stage == MemoryStage.REJECTED
    with pytest.raises(QuarantineError):
        qm.promote_to_canonical(bad.record_id, VerificationProof(human_approved=True))

    removed = qm.purge_tenant("tenant-a")
    assert removed == 2
    assert qm.get_canonical("tenant-a") == []
    assert len(qm.get_staging("tenant-b")) == 1
    assert qm.get_record(other.record_id).tenant_id == "tenant-b"


def test_graphiti_bitemporal_query_as_of_and_conflict_invalidation() -> None:
    """GraphitiTemporalStore supports point-in-time queries and automatic conflict invalidation."""
    store = GraphitiTemporalStore()
    t1 = datetime(2026, 1, 1, tzinfo=UTC)
    t2 = datetime(2026, 3, 1, tzinfo=UTC)
    t3 = datetime(2026, 6, 1, tzinfo=UTC)

    edge_old = store.add_edge(
        "Alice",
        "role",
        "Engineer",
        valid_at=t1,
        created_at=t1,
        tenant_id="acme",
    )
    edge_new = store.add_edge(
        "Alice",
        "role",
        "Staff Engineer",
        valid_at=t2,
        created_at=t2,
        tenant_id="acme",
    )

    as_of_feb = store.query_as_of(t1 + timedelta(days=30), tenant_id="acme", subject="Alice")
    assert [e.object for e in as_of_feb] == ["Engineer"]

    as_of_mar = store.query_as_of(t2, tenant_id="acme", subject="Alice")
    assert [e.object for e in as_of_mar] == ["Staff Engineer"]
    assert store.get_edge(edge_old.edge_id).invalid_at == t2

    tx_jan = store.query_as_of(
        t2,
        tenant_id="acme",
        subject="Alice",
        transaction_as_of=t1 + timedelta(days=5),
    )
    assert tx_jan == []

    store.invalidate_edge(edge_new.edge_id, invalid_at=t3, tenant_id="acme")
    assert store.query_as_of(t3, tenant_id="acme", subject="Alice") == []

    store.add_edge("Bob", "role", "Director", valid_at=t1, tenant_id="other")
    assert store.purge_tenant("acme") == 2
    assert len(store.query_as_of(t2, tenant_id="other")) == 1


def test_supermemory_container_tags_isolation_and_code_chunks() -> None:
    """SupermemoryStore enforces containerTags isolation across profiles and code-chunks."""
    sm = SupermemoryStore()
    profile_a = sm.upsert_profile(
        "tenant-a",
        static_facts={"language": "Python"},
        dynamic_facts={"current_sprint": "wave2"},
    )
    assert profile_a.container_tag == "tenant-a"
    assert profile_a.static_facts["language"] == "Python"

    sm.upsert_profile("tenant-b", static_facts={"language": "Rust"})
    chunk_a = sm.index_code_chunk(
        "tenant-a",
        "def verify_quarantine(record_id: str) -> bool:\n    return True",
        file_path="memory/quarantine_manager.py",
        symbol_name="verify_quarantine",
    )
    sm.index_code_chunk(
        "tenant-b",
        "def verify_quarantine_secret() -> bool:\n    return False",
        file_path="secret/module.py",
        symbol_name="verify_quarantine_secret",
    )
    assert chunk_a.kind == "code-chunk"

    hits_a = sm.search("verify_quarantine", container_tags=["tenant-a"], kind="code-chunk")
    assert len(hits_a) == 1
    assert hits_a[0].container_tag == "tenant-a"
    assert hits_a[0].file_path == "memory/quarantine_manager.py"

    with pytest.raises(ValueError):
        sm.search("verify_quarantine", container_tags=[])

    assert sm.purge_tenant("tenant-a") == 2
    assert sm.get_profile("tenant-a") is None
    assert len(sm.list_entries("tenant-b", kind="code-chunk")) == 1


def test_letta_memfs_sleep_time_consolidation(tmp_path: Path) -> None:
    """LettaMemFS promotes verified episodic notes into semantic memory blocks."""
    qm = QuarantineManager()
    staged_rec = qm.stage_write("Unverified episodic claim.", tenant_id="t1")
    verified_rec = qm.stage_write("Verified architecture invariant.", tenant_id="t1")
    qm.promote_to_canonical(
        verified_rec.record_id,
        VerificationProof(sandbox_passed=True, cross_family_judge_passed=True),
    )

    fs = LettaMemFS(base_dir=tmp_path)
    fs.write_episodic_note(
        "Unverified episodic claim.",
        tenant_id="t1",
        block_label="architecture",
        quarantine_record_id=staged_rec.record_id,
    )
    fs.write_episodic_note(
        "Verified architecture invariant.",
        tenant_id="t1",
        block_label="architecture",
        quarantine_record_id=verified_rec.record_id,
    )
    fs.write_episodic_note(
        "Use strict UTC timestamps.",
        tenant_id="t1",
        block_label="architecture",
    )

    blocks = fs.consolidate_sleep_time(tenant_id="t1", quarantine_manager=qm)
    assert len(blocks) == 1
    block = fs.read_semantic_block("architecture", tenant_id="t1")
    assert block is not None
    assert "Verified architecture invariant." in block.content
    assert "Use strict UTC timestamps." in block.content
    assert "Unverified episodic claim." not in block.content
    assert (tmp_path / "t1" / "semantic" / "architecture.md").exists()

    qm.promote_to_canonical(
        staged_rec.record_id,
        VerificationProof(sandbox_passed=True, cross_family_judge_passed=True),
    )
    fs.consolidate_sleep_time(tenant_id="t1", quarantine_manager=qm)
    updated_block = fs.read_semantic_block("architecture", tenant_id="t1")
    assert updated_block is not None
    assert "Unverified episodic claim." in updated_block.content

    assert fs.purge_tenant("t1") >= 4
    assert fs.read_semantic_block("architecture", tenant_id="t1") is None


def test_karpathy_wiki_compiler_ste100_and_purge(tmp_path: Path) -> None:
    """KarpathyWikiCompiler emits index.md, hot.md, concepts/ in STE-100 style and purges cleanly."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "zero_trust.md").write_text(
        "# Zero Trust Memory\n\n"
        "In order to protect canonical state, untrusted payloads are validated by the quarantine "
        "gate before any downstream consolidation step writes them into long-term storage, and "
        "this strict pipeline demonstrates reliable isolation across multi-tenant workloads.\n",
        encoding="utf-8",
    )

    compiler = KarpathyWikiCompiler(root_dir=tmp_path)
    compiler.add_raw_note(
        "Mooncake NVMe Pool",
        "The cartridge engine stores pre-warmed prefix blocks in Mooncake NVMe pools.",
        tenant_id="tenant-b",
        tags=["kv-cache"],
        hit_count=9,
    )
    docs = compiler.compile()
    assert len(docs) == 2

    index_md = (tmp_path / "wiki" / "index.md").read_text(encoding="utf-8")
    hot_md = (tmp_path / "wiki" / "hot.md").read_text(encoding="utf-8")
    concept_file = tmp_path / "wiki" / "concepts" / "zero-trust-memory.md"
    assert concept_file.exists()
    assert "[Zero Trust Memory](concepts/zero-trust-memory.md)" in index_md
    assert "[Mooncake NVMe Pool](concepts/mooncake-nvme-pool.md)" in hot_md
    assert hot_md.index("Mooncake NVMe Pool") < hot_md.index("Zero Trust Memory")

    zero_trust_doc = next(d for d in docs if d.slug == "zero-trust-memory")
    assert zero_trust_doc.ste100_compliance_ratio >= 0.80
    assert measure_ste100_compliance(zero_trust_doc.content) >= 0.80
    for sentence in re.split(r"(?<=[.!?])\s+", zero_trust_doc.content):
        if sentence.strip():
            assert len(sentence.rstrip(".!?").split()) <= 20

    purged = compiler.purge_tenant("default")
    assert purged == 1
    assert not concept_file.exists()
    refreshed_index = (tmp_path / "wiki" / "index.md").read_text(encoding="utf-8")
    assert "Zero Trust Memory" not in refreshed_index
    assert "Mooncake NVMe Pool" in refreshed_index


def test_cartridge_compiler_prefix_caching_and_tenant_invalidation(tmp_path: Path) -> None:
    """CartridgeCompiler isolates prefix hashes per tenant and invalidates Mooncake NVMe slots."""
    compiler = CartridgeCompiler(nvme_pool_dir=tmp_path / "mooncake")
    corpus = [
        "Verifiable Agent OS routes all untrusted inputs through IFC taint tracking.",
        "Durable execution replays deterministic checkpoints after crash recovery.",
    ]

    cart_a = compiler.compile_cartridge(
        corpus,
        tenant_id="tenant-a",
        self_study_prompts=["How does IFC track untrusted inputs?"],
        metadata={"model_family": "llama-3.3-70b"},
    )
    cart_b = compiler.compile_cartridge(corpus, tenant_id="tenant-b")

    assert isinstance(cart_a, KVCartridge)
    assert cart_a.prefix_hash != cart_b.prefix_hash
    assert cart_a.token_count > 0
    assert cart_a.metadata["pool_backend"] == "mooncake_nvme"
    assert Path(cart_a.nvme_slot_path).exists()
    assert Path(cart_b.nvme_slot_path).exists()

    assert compiler.lookup_prefix(cart_a.prefix_hash, tenant_id="tenant-a") is not None
    assert compiler.lookup_prefix(cart_a.prefix_hash, tenant_id="tenant-b") is None
    assert compiler.lookup_by_corpus(corpus, tenant_id="tenant-a") == cart_a

    invalidated = compiler.invalidate_tenant("tenant-a")
    assert invalidated == 1
    assert not Path(cart_a.nvme_slot_path).exists()
    assert compiler.lookup_prefix(cart_a.prefix_hash, tenant_id="tenant-a") is None
    assert compiler.lookup_prefix(cart_b.prefix_hash, tenant_id="tenant-b") is not None

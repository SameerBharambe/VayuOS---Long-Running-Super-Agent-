"""Zero-trust memory quarantine enforcing STAGING -> verified CANONICAL promotion."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from ontology.taint_tracker import TaintLevel


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _new_record_id() -> str:
    """Generate a unique identifier for a staging memory record."""
    return uuid4().hex


class MemoryStage(StrEnum):
    """Lifecycle stage of a memory record inside the quarantine pipeline."""

    STAGING = "STAGING"
    CANONICAL = "CANONICAL"
    REJECTED = "REJECTED"


class VerificationProof(BaseModel):
    """Multi-signal verification evidence required to promote staged memory."""

    sandbox_passed: bool = False
    cross_family_judge_passed: bool = False
    human_approved: bool = False
    verifier_id: str | None = None
    notes: str = ""
    verified_at: datetime | None = None

    def is_verified(self) -> bool:
        """Return True only when automated dual verification or human approval holds."""
        return (self.sandbox_passed and self.cross_family_judge_passed) or self.human_approved


class StagingRecord(BaseModel):
    """Quarantined memory payload tracked across STAGING, CANONICAL, and REJECTED."""

    record_id: str = Field(default_factory=_new_record_id)
    tenant_id: str = "default"
    author_agent_id: str = "subagent"
    content: dict[str, Any] | str
    taint_level: TaintLevel = TaintLevel.TRUSTED_INTERNAL
    stage: MemoryStage = MemoryStage.STAGING
    proof: VerificationProof | None = None
    rejection_reason: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class QuarantineError(Exception):
    """Raised when an unverified, tainted, or bypassed write targets canonical memory."""

    def __init__(
        self,
        message: str,
        *,
        record_id: str | None = None,
        stage: MemoryStage | None = None,
        taint_level: TaintLevel | None = None,
    ) -> None:
        super().__init__(message)
        self.record_id: str | None = record_id
        self.stage: MemoryStage | None = stage
        self.taint_level: TaintLevel | None = taint_level


class QuarantineManager:
    """Enforces that all subagent writes enter STAGING before verified CANONICAL promotion."""

    def __init__(self) -> None:
        self._records: dict[str, StagingRecord] = {}

    def stage_write(
        self,
        content: dict[str, Any] | str,
        *,
        record_id: str | None = None,
        tenant_id: str = "default",
        author_agent_id: str = "subagent",
        taint_level: TaintLevel = TaintLevel.TRUSTED_INTERNAL,
        metadata: dict[str, Any] | None = None,
    ) -> StagingRecord:
        """Store a new subagent write in the STAGING quarantine."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        rid = record_id or _new_record_id()
        if rid in self._records:
            raise QuarantineError(
                f"Record '{rid}' already exists in quarantine",
                record_id=rid,
                stage=self._records[rid].stage,
                taint_level=self._records[rid].taint_level,
            )
        record = StagingRecord(
            record_id=rid,
            tenant_id=tenant_id,
            author_agent_id=author_agent_id,
            content=content,
            taint_level=TaintLevel(taint_level),
            stage=MemoryStage.STAGING,
            metadata=dict(metadata) if metadata else {},
        )
        self._records[rid] = record
        return record

    def submit_record(self, record: StagingRecord) -> StagingRecord:
        """Accept a pre-constructed StagingRecord, rejecting non-STAGING bypass attempts."""
        if record.stage != MemoryStage.STAGING:
            raise QuarantineError(
                "All subagent writes must enter MemoryStage.STAGING first",
                record_id=record.record_id,
                stage=record.stage,
                taint_level=record.taint_level,
            )
        if not record.tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        if record.record_id in self._records:
            raise QuarantineError(
                f"Record '{record.record_id}' already exists in quarantine",
                record_id=record.record_id,
                stage=self._records[record.record_id].stage,
                taint_level=self._records[record.record_id].taint_level,
            )
        staged = record.model_copy(
            update={
                "stage": MemoryStage.STAGING,
                "taint_level": TaintLevel(record.taint_level),
            }
        )
        self._records[staged.record_id] = staged
        return staged

    def write_canonical(
        self,
        content: dict[str, Any] | str,
        *,
        tenant_id: str = "default",
    ) -> StagingRecord:
        """Block direct canonical writes that attempt to bypass STAGING."""
        raise QuarantineError(
            f"Direct canonical write blocked for tenant '{tenant_id}'; "
            "all writes must enter STAGING and pass verification first",
            stage=MemoryStage.CANONICAL,
        )

    def promote_to_canonical(
        self,
        record_id: str,
        proof: VerificationProof,
        *,
        reject_on_failure: bool = False,
    ) -> StagingRecord:
        """Promote a STAGING record to CANONICAL only with valid proof and clean taint."""
        record = self._records.get(record_id)
        if record is None:
            raise QuarantineError(
                f"Unknown staging record '{record_id}'",
                record_id=record_id,
            )
        if record.stage == MemoryStage.REJECTED:
            raise QuarantineError(
                f"Rejected record '{record_id}' cannot be promoted to CANONICAL",
                record_id=record_id,
                stage=record.stage,
                taint_level=record.taint_level,
            )
        if record.stage == MemoryStage.CANONICAL:
            return record

        if not proof.is_verified():
            reason = "VerificationProof.is_verified() returned False"
            if reject_on_failure:
                self.reject(record_id, reason=reason)
            raise QuarantineError(
                f"Blocked canonical promotion for '{record_id}': {reason}",
                record_id=record_id,
                stage=record.stage,
                taint_level=record.taint_level,
            )

        if record.taint_level != TaintLevel.TRUSTED_INTERNAL and not proof.human_approved:
            reason = (
                f"Tainted record ({record.taint_level.value}) requires human_approved=True "
                "for canonical promotion"
            )
            if reject_on_failure:
                self.reject(record_id, reason=reason)
            raise QuarantineError(
                f"Blocked canonical promotion for '{record_id}': {reason}",
                record_id=record_id,
                stage=record.stage,
                taint_level=record.taint_level,
            )

        updated_proof = proof.model_copy(
            update={"verified_at": proof.verified_at or _utc_now()}
        )
        promoted = record.model_copy(
            update={
                "stage": MemoryStage.CANONICAL,
                "proof": updated_proof,
                "rejection_reason": None,
                "updated_at": _utc_now(),
            }
        )
        self._records[record_id] = promoted
        return promoted

    def reject(self, record_id: str, *, reason: str = "Verification failed") -> StagingRecord:
        """Transition a staged record to REJECTED."""
        record = self._records.get(record_id)
        if record is None:
            raise QuarantineError(f"Unknown staging record '{record_id}'", record_id=record_id)
        if record.stage == MemoryStage.CANONICAL:
            raise QuarantineError(
                f"Canonical record '{record_id}' cannot be moved to REJECTED",
                record_id=record_id,
                stage=record.stage,
                taint_level=record.taint_level,
            )
        rejected = record.model_copy(
            update={
                "stage": MemoryStage.REJECTED,
                "rejection_reason": reason,
                "updated_at": _utc_now(),
            }
        )
        self._records[record_id] = rejected
        return rejected

    def get_record(self, record_id: str) -> StagingRecord:
        """Return a record by ID or raise QuarantineError if missing."""
        record = self._records.get(record_id)
        if record is None:
            raise QuarantineError(f"Unknown staging record '{record_id}'", record_id=record_id)
        return record

    def list_by_stage(
        self,
        stage: MemoryStage,
        *,
        tenant_id: str | None = None,
    ) -> list[StagingRecord]:
        """List all records in a given stage, optionally filtered by tenant_id."""
        return [
            rec
            for rec in self._records.values()
            if rec.stage == stage and (tenant_id is None or rec.tenant_id == tenant_id)
        ]

    def get_staging(self, tenant_id: str | None = None) -> list[StagingRecord]:
        """Return all STAGING records, optionally scoped to tenant_id."""
        return self.list_by_stage(MemoryStage.STAGING, tenant_id=tenant_id)

    def get_canonical(self, tenant_id: str | None = None) -> list[StagingRecord]:
        """Return all CANONICAL records, optionally scoped to tenant_id."""
        return self.list_by_stage(MemoryStage.CANONICAL, tenant_id=tenant_id)

    def get_rejected(self, tenant_id: str | None = None) -> list[StagingRecord]:
        """Return all REJECTED records, optionally scoped to tenant_id."""
        return self.list_by_stage(MemoryStage.REJECTED, tenant_id=tenant_id)

    def purge_tenant(self, tenant_id: str) -> int:
        """Delete all quarantine records belonging to tenant_id and return count removed."""
        to_delete = [rid for rid, rec in self._records.items() if rec.tenant_id == tenant_id]
        for rid in to_delete:
            del self._records[rid]
        return len(to_delete)

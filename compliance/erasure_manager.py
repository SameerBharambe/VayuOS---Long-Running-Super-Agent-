"""Cascading GDPR/CCPA tenant erasure across all 5 canonical Agent OS stores."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Literal, Protocol, runtime_checkable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

StoreName = Literal["supermemory", "graphiti", "wiki", "langfuse", "mooncake_kv"]
CANONICAL_STORES: tuple[StoreName, ...] = (
    "supermemory",
    "graphiti",
    "wiki",
    "langfuse",
    "mooncake_kv",
)
ErasureStatus = Literal["completed", "partial_failure", "failed"]


@runtime_checkable
class StorageAdapter(Protocol):
    """Protocol implemented by every canonical memory or telemetry store adapter."""

    @property
    def store_name(self) -> str:
        """Canonical store identifier."""
        ...

    def purge_tenant(self, tenant_id: str) -> int:
        """Delete all records belonging to ``tenant_id`` and return deleted count."""
        ...

    def count_tenant_records(self, tenant_id: str) -> int:
        """Return remaining record count for ``tenant_id`` to verify erasure."""
        ...


class InMemoryStoreAdapter:
    """In-memory ``StorageAdapter`` suitable for unit tests and local sandboxes."""

    def __init__(
        self,
        store_name: str,
        *,
        fail_on_purge: bool = False,
        simulate_residual_records: int = 0,
    ) -> None:
        if not store_name.strip():
            raise ValueError("store_name must be non-empty")
        if simulate_residual_records < 0:
            raise ValueError("simulate_residual_records must be >= 0")
        self._store_name = store_name
        self._fail_on_purge = fail_on_purge
        self._simulate_residual_records = simulate_residual_records
        self._records: dict[str, list[dict[str, object]]] = {}

    @property
    def store_name(self) -> str:
        return self._store_name

    def add_record(self, tenant_id: str, record: dict[str, object]) -> None:
        """Insert a tenant-scoped record into the in-memory store."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        self._records.setdefault(tenant_id, []).append(dict(record))

    def purge_tenant(self, tenant_id: str) -> int:
        """Remove all records for ``tenant_id`` unless configured to simulate failure."""
        if self._fail_on_purge:
            raise RuntimeError(f"Simulated purge failure in store '{self._store_name}'")
        existing = self._records.pop(tenant_id, [])
        if self._simulate_residual_records > 0 and existing:
            retained = existing[: self._simulate_residual_records]
            self._records[tenant_id] = retained
            return len(existing) - len(retained)
        return len(existing)

    def count_tenant_records(self, tenant_id: str) -> int:
        """Return the number of records currently retained for ``tenant_id``."""
        return len(self._records.get(tenant_id, ()))


class StoreErasureRecord(BaseModel):
    """Per-store purge and verification outcome."""

    model_config = ConfigDict(extra="forbid")

    store_name: str = Field(min_length=1)
    purged: bool
    records_deleted: int = Field(default=0, ge=0)
    remaining_records: int = Field(default=0, ge=0)
    verified_empty: bool
    error: str | None = None


class ErasureReceipt(BaseModel):
    """Auditable receipt summarizing a cascading tenant erasure run."""

    model_config = ConfigDict(extra="forbid")

    receipt_id: str = Field(default_factory=lambda: f"erase-{uuid4().hex[:12]}")
    tenant_id: str = Field(min_length=1)
    requested_at: datetime
    completed_at: datetime
    status: ErasureStatus
    expected_stores: list[str]
    stores_purged: list[str]
    failed_stores: list[str]
    total_records_deleted: int = Field(default=0, ge=0)
    verified_zero_remaining: bool
    store_results: dict[str, StoreErasureRecord]
    errors: dict[str, str] = Field(default_factory=dict)


class CascadingErasureManager:
    """Coordinates tenant data erasure and post-purge verification across all 5 stores."""

    def __init__(
        self,
        adapters: Mapping[str, StorageAdapter] | None = None,
        required_stores: tuple[str, ...] = CANONICAL_STORES,
    ) -> None:
        self._required_stores: tuple[str, ...] = required_stores
        if adapters is None:
            self._adapters: dict[str, StorageAdapter] = {
                name: InMemoryStoreAdapter(name) for name in required_stores
            }
        else:
            self._adapters = dict(adapters)
        self._receipts: list[ErasureReceipt] = []

    @property
    def adapters(self) -> Mapping[str, StorageAdapter]:
        """Read-only view of registered store adapters."""
        return self._adapters

    def register_adapter(self, adapter: StorageAdapter) -> None:
        """Register or replace an adapter for its canonical store name."""
        self._adapters[adapter.store_name] = adapter

    def purge_tenant(self, tenant_id: str) -> ErasureReceipt:
        """Purge ``tenant_id`` across all required stores with partial-failure tracking."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")

        requested_at = datetime.now(UTC)
        ordered_stores = list(self._required_stores)
        for extra_store in self._adapters:
            if extra_store not in ordered_stores:
                ordered_stores.append(extra_store)

        stores_purged: list[str] = []
        failed_stores: list[str] = []
        store_results: dict[str, StoreErasureRecord] = {}
        errors: dict[str, str] = {}
        total_deleted = 0

        for store_name in ordered_stores:
            adapter = self._adapters.get(store_name)
            if adapter is None:
                msg = f"Missing storage adapter for required store '{store_name}'"
                failed_stores.append(store_name)
                errors[store_name] = msg
                store_results[store_name] = StoreErasureRecord(
                    store_name=store_name,
                    purged=False,
                    records_deleted=0,
                    remaining_records=0,
                    verified_empty=False,
                    error=msg,
                )
                continue

            try:
                deleted = adapter.purge_tenant(tenant_id)
                remaining = adapter.count_tenant_records(tenant_id)
                total_deleted += deleted
                if remaining > 0:
                    msg = f"Post-purge verification failed: {remaining} records remain"
                    failed_stores.append(store_name)
                    errors[store_name] = msg
                    store_results[store_name] = StoreErasureRecord(
                        store_name=store_name,
                        purged=False,
                        records_deleted=deleted,
                        remaining_records=remaining,
                        verified_empty=False,
                        error=msg,
                    )
                else:
                    stores_purged.append(store_name)
                    store_results[store_name] = StoreErasureRecord(
                        store_name=store_name,
                        purged=True,
                        records_deleted=deleted,
                        remaining_records=0,
                        verified_empty=True,
                        error=None,
                    )
            except Exception as exc:  # noqa: BLE001
                msg = str(exc) or exc.__class__.__name__
                failed_stores.append(store_name)
                errors[store_name] = msg
                remaining_after_err = 0
                try:
                    remaining_after_err = adapter.count_tenant_records(tenant_id)
                except Exception:  # noqa: BLE001
                    remaining_after_err = 0
                store_results[store_name] = StoreErasureRecord(
                    store_name=store_name,
                    purged=False,
                    records_deleted=0,
                    remaining_records=remaining_after_err,
                    verified_empty=False,
                    error=msg,
                )

        verified_zero = len(failed_stores) == 0 and all(
            res.verified_empty and res.remaining_records == 0
            for res in store_results.values()
        )
        if verified_zero:
            status: ErasureStatus = "completed"
        elif stores_purged:
            status = "partial_failure"
        else:
            status = "failed"

        receipt = ErasureReceipt(
            tenant_id=tenant_id,
            requested_at=requested_at,
            completed_at=datetime.now(UTC),
            status=status,
            expected_stores=ordered_stores,
            stores_purged=stores_purged,
            failed_stores=failed_stores,
            total_records_deleted=total_deleted,
            verified_zero_remaining=verified_zero,
            store_results=store_results,
            errors=errors,
        )
        self._receipts.append(receipt)
        return receipt

    def verify_erasure(self, tenant_id: str) -> dict[str, int]:
        """Return remaining record counts per store for ``tenant_id``."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        counts: dict[str, int] = {}
        for store_name in self._required_stores:
            adapter = self._adapters.get(store_name)
            counts[store_name] = -1 if adapter is None else adapter.count_tenant_records(tenant_id)
        for store_name, adapter in self._adapters.items():
            if store_name not in counts:
                counts[store_name] = adapter.count_tenant_records(tenant_id)
        return counts

    def get_receipts(self, tenant_id: str | None = None) -> list[ErasureReceipt]:
        """Return historical erasure receipts, optionally filtered by tenant."""
        if tenant_id is None:
            return list(self._receipts)
        return [receipt for receipt in self._receipts if receipt.tenant_id == tenant_id]


__all__ = [
    "CANONICAL_STORES",
    "CascadingErasureManager",
    "ErasureReceipt",
    "ErasureStatus",
    "InMemoryStoreAdapter",
    "StorageAdapter",
    "StoreErasureRecord",
    "StoreName",
]

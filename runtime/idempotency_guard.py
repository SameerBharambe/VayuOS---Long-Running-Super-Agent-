"""Deterministic SHA-256 idempotency guard and distributed lock abstraction."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T")


class LockAcquisitionError(RuntimeError):
    """Raised when an idempotency lock cannot be acquired due to an active write."""

    def __init__(self, lock_key: str, message: str | None = None) -> None:
        self.lock_key = lock_key
        detail = message or f"Lock already held for idempotency key {lock_key}"
        super().__init__(detail)


@runtime_checkable
class LockBackend(Protocol):
    """Distributed lock backend contract supporting TTL-bounded mutual exclusion."""

    def acquire(self, key: str, owner_token: str, ttl_seconds: float) -> bool:
        """Attempt to acquire a lock for key with ttl_seconds; return True on success."""
        ...

    def release(self, key: str, owner_token: str) -> bool:
        """Release key only if held by owner_token; return True when released."""
        ...

    def is_locked(self, key: str) -> bool:
        """Return True if key currently holds an unexpired lock."""
        ...


@dataclass(slots=True)
class _LockEntry:
    owner_token: str
    expires_at: float


class InMemoryLockBackend:
    """Thread-safe in-memory LockBackend with monotonic TTL expiration."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock: Callable[[], float] = clock or time.monotonic
        self._mutex = threading.Lock()
        self._locks: dict[str, _LockEntry] = {}

    def _purge_if_expired(self, key: str, now: float) -> None:
        entry = self._locks.get(key)
        if entry is not None and now >= entry.expires_at:
            del self._locks[key]

    def acquire(self, key: str, owner_token: str, ttl_seconds: float) -> bool:
        """Acquire lock if absent or expired; return False if actively held."""
        if ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be positive, got {ttl_seconds}")
        if not owner_token:
            raise ValueError("owner_token must not be empty")

        now = self._clock()
        with self._mutex:
            self._purge_if_expired(key, now)
            if key in self._locks:
                return False
            self._locks[key] = _LockEntry(
                owner_token=owner_token,
                expires_at=now + ttl_seconds,
            )
            return True

    def release(self, key: str, owner_token: str) -> bool:
        """Release lock when key exists, has not expired, and matches owner_token."""
        now = self._clock()
        with self._mutex:
            self._purge_if_expired(key, now)
            entry = self._locks.get(key)
            if entry is None or entry.owner_token != owner_token:
                return False
            del self._locks[key]
            return True

    def is_locked(self, key: str) -> bool:
        """Return True when key holds a live, non-expired lock."""
        now = self._clock()
        with self._mutex:
            self._purge_if_expired(key, now)
            return key in self._locks


@dataclass(frozen=True, slots=True)
class LockHandle:
    """Handle returned upon successful idempotency lock acquisition."""

    lock_key: str
    owner_token: str
    ttl_seconds: float


def _normalize_for_json(value: Any) -> Any:
    """Convert models, dataclasses, sets, and mappings into JSON-canonicalizable structures."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, dict):
        return {str(k): _normalize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_for_json(item) for item in value]
    if isinstance(value, (set, frozenset)):
        normalized_items = [_normalize_for_json(item) for item in value]
        return sorted(normalized_items, key=lambda item: json.dumps(item, sort_keys=True))
    return value


class IdempotencyGuard:
    """Prevents duplicate external writes using deterministic SHA-256 TTL locks."""

    def __init__(
        self,
        backend: LockBackend | None = None,
        default_ttl_seconds: float = 60.0,
    ) -> None:
        if default_ttl_seconds <= 0:
            raise ValueError(
                f"default_ttl_seconds must be positive, got {default_ttl_seconds}"
            )
        self.backend: LockBackend = backend if backend is not None else InMemoryLockBackend()
        self.default_ttl_seconds = default_ttl_seconds

    @staticmethod
    def compute_lock_key(tenant_id: str, action_name: str, payload: Any) -> str:
        """Compute deterministic SHA-256 hex digest over (tenant_id, action_name, canonical_payload)."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must not be empty")
        if not action_name.strip():
            raise ValueError("action_name must not be empty")

        canonical_payload = _normalize_for_json(payload)
        encoded = json.dumps(
            [tenant_id, action_name, canonical_payload],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def acquire(
        self,
        tenant_id: str,
        action_name: str,
        payload: Any,
        *,
        ttl_seconds: float | None = None,
        owner_token: str | None = None,
    ) -> LockHandle:
        """Acquire a TTL lock for the action payload or raise LockAcquisitionError."""
        effective_ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        if effective_ttl <= 0:
            raise ValueError(f"ttl_seconds must be positive, got {effective_ttl}")
        lock_key = self.compute_lock_key(tenant_id, action_name, payload)
        token = owner_token or uuid.uuid4().hex
        if not self.backend.acquire(lock_key, token, effective_ttl):
            raise LockAcquisitionError(
                lock_key,
                f"Duplicate write blocked for tenant={tenant_id!r}, action={action_name!r}",
            )
        return LockHandle(lock_key=lock_key, owner_token=token, ttl_seconds=effective_ttl)

    def release(self, handle: LockHandle) -> bool:
        """Release a previously acquired LockHandle."""
        return self.backend.release(handle.lock_key, handle.owner_token)

    def is_locked(self, tenant_id: str, action_name: str, payload: Any) -> bool:
        """Check whether a lock currently exists for the given tenant, action, and payload."""
        lock_key = self.compute_lock_key(tenant_id, action_name, payload)
        return self.backend.is_locked(lock_key)

    @contextmanager
    def guard(
        self,
        tenant_id: str,
        action_name: str,
        payload: Any,
        *,
        ttl_seconds: float | None = None,
        release_on_exit: bool = True,
    ) -> Iterator[LockHandle]:
        """Context manager that acquires the lock and optionally releases it on exit."""
        handle = self.acquire(tenant_id, action_name, payload, ttl_seconds=ttl_seconds)
        try:
            yield handle
        finally:
            if release_on_exit:
                self.release(handle)

    def execute_once(
        self,
        tenant_id: str,
        action_name: str,
        payload: Any,
        fn: Callable[[], T],
        *,
        ttl_seconds: float | None = None,
        release_on_error: bool = True,
    ) -> T:
        """Run fn once within the idempotency TTL window, holding the lock after success."""
        handle = self.acquire(tenant_id, action_name, payload, ttl_seconds=ttl_seconds)
        try:
            return fn()
        except Exception:
            if release_on_error:
                self.release(handle)
            raise

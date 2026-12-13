"""Thread-safe backpressure queue with token-bucket limiting, deduplication, and DLQ."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field


class RedisStreamsClient(Protocol):
    """Minimal Redis-Streams-compatible interface for durable stream forwarding."""

    def xadd(
        self,
        name: str,
        fields: dict[str, str],
        maxlen: int | None = None,
    ) -> str:
        """Append an entry to a Redis stream and return its stream ID."""
        ...

    def xread(
        self,
        streams: dict[str, str],
        count: int | None = None,
        block: int | None = None,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
        """Read entries from one or more Redis streams."""
        ...

    def xlen(self, name: str) -> int:
        """Return the number of entries in a Redis stream."""
        ...


class EnqueueStatus(StrEnum):
    """Outcome status for an enqueue attempt."""

    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    RATE_LIMITED = "rate_limited"
    DLQ = "dlq"


class QueuedEvent(BaseModel):
    """Canonical event envelope stored in the backpressure queue or DLQ."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    stream_id: str = ""
    source: str
    tenant_id: str = "default"
    event_type: str
    dedup_key: str
    payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, str] = Field(default_factory=dict)
    enqueued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    attempts: int = 0
    error: str | None = None


class EnqueueResult(BaseModel):
    """Result returned by BackpressureQueue.enqueue."""

    model_config = ConfigDict(extra="forbid")

    status: EnqueueStatus
    event: QueuedEvent
    stream_id: str | None = None
    reason: str | None = None


class TokenBucketLimiter:
    """Thread-safe token bucket rate limiter."""

    def __init__(
        self,
        rate_per_second: float,
        capacity: float | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        resolved_capacity = capacity if capacity is not None else rate_per_second
        if resolved_capacity <= 0:
            raise ValueError("capacity must be positive")
        self._rate = float(rate_per_second)
        self._capacity = float(resolved_capacity)
        self._tokens = float(resolved_capacity)
        self._clock: Callable[[], float] = clock or time.monotonic
        self._last_refill = self._clock()
        self._lock = threading.Lock()

    def _refill_locked(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0.0:
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._last_refill = now

    def allow(self, tokens: float = 1.0) -> bool:
        """Attempt to consume `tokens` from the bucket."""
        if tokens <= 0:
            raise ValueError("tokens must be positive")
        with self._lock:
            self._refill_locked(self._clock())
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def available_tokens(self) -> float:
        """Return currently available tokens after refill."""
        with self._lock:
            self._refill_locked(self._clock())
            return self._tokens

    def reset(self) -> None:
        """Refill the bucket to full capacity."""
        with self._lock:
            self._tokens = self._capacity
            self._last_refill = self._clock()


class BackpressureQueue:
    """Thread-safe in-memory queue with Redis-Streams-compatible API, dedup, and DLQ."""

    def __init__(
        self,
        *,
        max_size: int = 1000,
        rate_per_second: float = 100.0,
        burst_capacity: float | None = None,
        dedup_ttl_seconds: float = 3600.0,
        stream_name: str = "verifiable:ingest:events",
        dlq_stream_name: str = "verifiable:ingest:dlq",
        redis_client: RedisStreamsClient | None = None,
        route_rate_limited_to_dlq: bool = True,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        if dedup_ttl_seconds < 0:
            raise ValueError("dedup_ttl_seconds must be non-negative")

        self._max_size = max_size
        self._dedup_ttl_seconds = dedup_ttl_seconds
        self._stream_name = stream_name
        self._dlq_stream_name = dlq_stream_name
        self._redis_client = redis_client
        self._route_rate_limited_to_dlq = route_rate_limited_to_dlq
        self._clock: Callable[[], float] = clock or time.monotonic
        self._limiter = TokenBucketLimiter(
            rate_per_second=rate_per_second,
            capacity=burst_capacity,
            clock=self._clock,
        )

        self._lock = threading.RLock()
        self._queue: deque[QueuedEvent] = deque()
        self._dlq: deque[QueuedEvent] = deque()
        self._dedup_seen: dict[str, float] = {}
        self._seq = 0
        self._accepted_total = 0
        self._rate_limited_total = 0
        self._deduplicated_total = 0
        self._dlq_total = 0

    @property
    def dlq(self) -> list[QueuedEvent]:
        """Return a thread-safe snapshot of the dead-letter queue."""
        with self._lock:
            return list(self._dlq)

    def _purge_expired_dedup_locked(self, now: float) -> None:
        expired = [key for key, expires_at in self._dedup_seen.items() if expires_at <= now]
        for key in expired:
            del self._dedup_seen[key]

    def _next_stream_id_locked(self) -> str:
        ts_ms = int(time.time() * 1000)
        stream_id = f"{ts_ms}-{self._seq}"
        self._seq += 1
        return stream_id

    def _push_dlq_locked(self, event: QueuedEvent, reason: str) -> QueuedEvent:
        dlq_event = event.model_copy(
            update={
                "attempts": event.attempts + 1,
                "error": reason,
            }
        )
        self._dlq.append(dlq_event)
        self._dlq_total += 1
        if self._redis_client is not None:
            self._redis_client.xadd(
                self._dlq_stream_name,
                {
                    "event_id": dlq_event.event_id,
                    "source": dlq_event.source,
                    "tenant_id": dlq_event.tenant_id,
                    "event_type": dlq_event.event_type,
                    "dedup_key": dlq_event.dedup_key,
                    "error": reason,
                },
            )
        return dlq_event

    def enqueue(self, event: QueuedEvent) -> EnqueueResult:
        """Enqueue an event subject to deduplication, rate limiting, and capacity."""
        with self._lock:
            now = self._clock()
            self._purge_expired_dedup_locked(now)

            if event.dedup_key in self._dedup_seen:
                self._deduplicated_total += 1
                return EnqueueResult(
                    status=EnqueueStatus.DUPLICATE,
                    event=event,
                    reason="duplicate_dedup_key",
                )

            if not self._limiter.allow():
                self._rate_limited_total += 1
                if self._route_rate_limited_to_dlq:
                    dlq_event = self._push_dlq_locked(event, "rate_limit_exceeded")
                    if self._dedup_ttl_seconds > 0:
                        self._dedup_seen[event.dedup_key] = now + self._dedup_ttl_seconds
                    return EnqueueResult(
                        status=EnqueueStatus.RATE_LIMITED,
                        event=dlq_event,
                        reason="rate_limit_exceeded",
                    )
                return EnqueueResult(
                    status=EnqueueStatus.RATE_LIMITED,
                    event=event,
                    reason="rate_limit_exceeded",
                )

            if len(self._queue) >= self._max_size:
                dlq_event = self._push_dlq_locked(event, "queue_full")
                if self._dedup_ttl_seconds > 0:
                    self._dedup_seen[event.dedup_key] = now + self._dedup_ttl_seconds
                return EnqueueResult(
                    status=EnqueueStatus.DLQ,
                    event=dlq_event,
                    reason="queue_full",
                )

            stream_id = self._next_stream_id_locked()
            if self._redis_client is not None:
                stream_id = self._redis_client.xadd(
                    self._stream_name,
                    {
                        "event_id": event.event_id,
                        "source": event.source,
                        "tenant_id": event.tenant_id,
                        "event_type": event.event_type,
                        "dedup_key": event.dedup_key,
                    },
                    maxlen=self._max_size,
                )

            stored = event.model_copy(update={"stream_id": stream_id})
            self._queue.append(stored)
            self._accepted_total += 1
            if self._dedup_ttl_seconds > 0:
                self._dedup_seen[event.dedup_key] = now + self._dedup_ttl_seconds

            return EnqueueResult(
                status=EnqueueStatus.ACCEPTED,
                event=stored,
                stream_id=stream_id,
            )

    def xadd(self, event: QueuedEvent) -> str | None:
        """Redis-Streams-compatible enqueue returning stream ID or None if rejected."""
        result = self.enqueue(event)
        return result.stream_id

    def xread(self, count: int = 10) -> list[QueuedEvent]:
        """Redis-Streams-compatible batch dequeue up to `count` items."""
        if count <= 0:
            return []
        with self._lock:
            items: list[QueuedEvent] = []
            for _ in range(min(count, len(self._queue))):
                items.append(self._queue.popleft())
            return items

    def xlen(self) -> int:
        """Redis-Streams-compatible current queue depth."""
        with self._lock:
            return len(self._queue)

    def dequeue(self) -> QueuedEvent | None:
        """Pop the oldest queued event, or return None if empty."""
        with self._lock:
            if not self._queue:
                return None
            return self._queue.popleft()

    def send_to_dlq(self, event: QueuedEvent, reason: str) -> QueuedEvent:
        """Explicitly route a failed event into the dead-letter queue."""
        with self._lock:
            return self._push_dlq_locked(event, reason)

    def drain_dlq(self) -> list[QueuedEvent]:
        """Remove and return all events currently in the dead-letter queue."""
        with self._lock:
            items = list(self._dlq)
            self._dlq.clear()
            return items

    def stats(self) -> dict[str, int]:
        """Return thread-safe queue and backpressure counters."""
        with self._lock:
            return {
                "queued": len(self._queue),
                "dlq": len(self._dlq),
                "dedup_keys": len(self._dedup_seen),
                "accepted_total": self._accepted_total,
                "rate_limited_total": self._rate_limited_total,
                "deduplicated_total": self._deduplicated_total,
                "dlq_total": self._dlq_total,
            }

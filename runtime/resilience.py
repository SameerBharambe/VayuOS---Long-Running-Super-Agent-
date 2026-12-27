"""Circuit breaker and per-step timeout primitives for plugin execution."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from enum import StrEnum

from pydantic import BaseModel


class BreakerState(StrEnum):
    """Circuit breaker state for one plugin."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class BreakerSnapshot(BaseModel):
    """Immutable inspection view of a plugin circuit breaker."""

    plugin_name: str
    state: BreakerState
    consecutive_failures: int
    failure_threshold: int
    cooldown_seconds: float
    opened_at_epoch: float | None = None
    retry_in_seconds: float | None = None


class StepTimeoutError(TimeoutError):
    """Raised when a plugin step exceeds its per-step timeout."""


class CircuitBreaker:
    """Trips OPEN after N consecutive failures and resets via HALF_OPEN after cooldown."""

    def __init__(
        self,
        plugin_name: str,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError(f"failure_threshold must be >= 1, got {failure_threshold}")
        if cooldown_seconds < 0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown_seconds}")
        self.plugin_name = plugin_name
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._lock = threading.Lock()
        self._state: BreakerState = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    def _refresh_locked(self) -> None:
        if (
            self._state is BreakerState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self.cooldown_seconds
        ):
            self._state = BreakerState.HALF_OPEN

    @property
    def state(self) -> BreakerState:
        """Return current state, lazily moving OPEN to HALF_OPEN after cooldown."""
        with self._lock:
            self._refresh_locked()
            return self._state

    def allow(self) -> bool:
        """Return False only while the breaker is OPEN."""
        return self.state is not BreakerState.OPEN

    def record_success(self) -> BreakerState:
        """Reset the breaker to CLOSED after a successful step."""
        with self._lock:
            self._state = BreakerState.CLOSED
            self._consecutive_failures = 0
            self._opened_at = None
            return self._state

    def record_failure(self) -> BreakerState:
        """Count a failure and trip to OPEN once the threshold is reached."""
        with self._lock:
            self._refresh_locked()
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._state = BreakerState.OPEN
                self._opened_at = self._clock()
            return self._state

    def snapshot(self) -> BreakerSnapshot:
        """Return a typed snapshot including retry timing for UI inspection."""
        with self._lock:
            self._refresh_locked()
            retry_in: float | None = None
            if self._state is BreakerState.OPEN and self._opened_at is not None:
                remaining = self.cooldown_seconds - (self._clock() - self._opened_at)
                retry_in = max(remaining, 0.0)
            return BreakerSnapshot(
                plugin_name=self.plugin_name,
                state=self._state,
                consecutive_failures=self._consecutive_failures,
                failure_threshold=self.failure_threshold,
                cooldown_seconds=self.cooldown_seconds,
                opened_at_epoch=self._opened_at,
                retry_in_seconds=retry_in,
            )


def run_with_timeout[T](func: Callable[[], T], timeout_seconds: float) -> T:
    """Run func in a worker thread and raise StepTimeoutError after timeout_seconds."""
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds}")
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(func)
    try:
        return future.result(timeout=timeout_seconds)
    except FuturesTimeoutError as exc:
        raise StepTimeoutError(
            f"Plugin step exceeded timeout of {timeout_seconds:.3f} seconds."
        ) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

"""Thread-safe in-memory circuit breaker.

The breaker implements the :class:`~app.core.interfaces.CircuitBreaker` Protocol
using a rolling failure window and a lock, so it can be shared by executor
threads without an event loop. Keys are provider names by default; passing a
model name uses an independent ``(provider, model)`` breaker instead.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from app.core.interfaces import CircuitState
from app.providers.errors import (
    AuthError,
    BadRequestError,
    ContentFilterError,
    NetworkError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
)

__all__ = ["CircuitBreaker", "InMemoryCircuitBreaker"]

_BreakerKey = str | tuple[str, str]


@dataclass
class _Bucket:
    """Mutable state for one breaker key."""

    state: CircuitState = "closed"
    failures: deque[float] = field(default_factory=deque)
    opened_at: float | None = None
    probes: int = 0


class InMemoryCircuitBreaker:
    """Per-provider (optionally per-model) breaker with half-open probes.

    Args:
        failure_threshold: counted failures within ``window_s`` that open the
            breaker.
        window_s: length of the rolling failure window, in seconds.
        cooldown_s: time the breaker stays open before a half-open probe.
        half_open_max_probes: concurrent probes allowed in half-open state.
        clock: monotonic clock used for every transition; injectable for tests.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        window_s: float = 60.0,
        cooldown_s: float = 30.0,
        half_open_max_probes: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        if cooldown_s < 0:
            raise ValueError("cooldown_s must be non-negative")
        if half_open_max_probes < 1:
            raise ValueError("half_open_max_probes must be at least 1")

        self._failure_threshold = failure_threshold
        self._window_s = window_s
        self._cooldown_s = cooldown_s
        self._half_open_max_probes = half_open_max_probes
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[_BreakerKey, _Bucket] = {}

    def allow(self, provider: str, model: str | None = None) -> bool:
        """Return whether a request may be attempted for this key."""
        with self._lock:
            bucket = self._bucket(provider, model)
            self._refresh(bucket, self._clock())
            if bucket.state == "closed":
                return True
            if bucket.state == "open":
                return False
            if bucket.probes < self._half_open_max_probes:
                bucket.probes += 1
                return True
            return False

    def record_success(self, provider: str, model: str | None = None) -> None:
        """Record a healthy call and close the breaker."""
        with self._lock:
            bucket = self._bucket(provider, model)
            bucket.state = "closed"
            bucket.failures.clear()
            bucket.opened_at = None
            bucket.probes = 0

    def record_failure(self, provider: str, model: str | None = None) -> None:
        """Record an unhealthy call and open the breaker at the threshold."""
        with self._lock:
            now = self._clock()
            bucket = self._bucket(provider, model)
            self._refresh(bucket, now)

            if bucket.state == "half_open":
                self._open(bucket, now)
                return
            if bucket.state == "open":
                return

            bucket.failures.append(now)
            self._prune(bucket, now)
            if len(bucket.failures) >= self._failure_threshold:
                self._open(bucket, now)

    def record_error(
        self,
        provider: str,
        model: str | None,
        error: Exception,
    ) -> None:
        """Record ``error`` only when it indicates a provider health problem.

        Request-level failures (400, content filtering, authentication) are not
        the provider's health and are ignored. Rate limiting, timeouts, network
        errors and 5xx responses count.
        """
        if _is_health_error(error):
            self.record_failure(provider, model)

    def state(self, provider: str, model: str | None = None) -> CircuitState:
        """Return the current state, lazily moving an expired open circuit."""
        with self._lock:
            bucket = self._bucket(provider, model)
            self._refresh(bucket, self._clock())
            return bucket.state

    def snapshot(self) -> dict[str, CircuitState]:
        """Return a ``key -> state`` snapshot for metrics gauges."""
        with self._lock:
            now = self._clock()
            result: dict[str, CircuitState] = {}
            for key, bucket in self._buckets.items():
                self._refresh(bucket, now)
                result[_key_name(key)] = bucket.state
            return result

    def states(self) -> dict[str, CircuitState]:
        """Alias for :meth:`snapshot`."""
        return self.snapshot()

    def _bucket(self, provider: str, model: str | None) -> _Bucket:
        key: _BreakerKey = provider if model is None else (provider, model)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket()
            self._buckets[key] = bucket
        return bucket

    def _refresh(self, bucket: _Bucket, now: float) -> None:
        if bucket.state != "open" or bucket.opened_at is None:
            return
        if now - bucket.opened_at >= self._cooldown_s:
            bucket.state = "half_open"
            bucket.probes = 0

    def _open(self, bucket: _Bucket, now: float) -> None:
        bucket.state = "open"
        bucket.opened_at = now
        bucket.probes = 0
        bucket.failures.clear()

    def _prune(self, bucket: _Bucket, now: float) -> None:
        cutoff = now - self._window_s
        while bucket.failures and bucket.failures[0] <= cutoff:
            bucket.failures.popleft()


def _is_health_error(error: Exception) -> bool:
    if isinstance(error, (BadRequestError, ContentFilterError, AuthError)):
        return False
    if isinstance(
        error,
        (
            RateLimitError,
            ProviderTimeoutError,
            NetworkError,
            ServerError,
            TimeoutError,
            httpx.TimeoutException,
            httpx.TransportError,
        ),
    ):
        return True

    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        if status == 429 or status >= 500:
            return True
        if 400 <= status < 500:
            return False

    # A provider error without a status is ambiguous; keep it out of the
    # health signal so business/validation failures do not trip the breaker.
    return not isinstance(error, ProviderError) and isinstance(error, OSError)


def _key_name(key: _BreakerKey) -> str:
    if isinstance(key, tuple):
        provider, model = key
        return f"{provider}:{model}"
    return key


# Convenience alias for callers that do not import the Protocol name.
CircuitBreaker = InMemoryCircuitBreaker

"""Redis-backed circuit breaker shared across workers and instances.

``RedisCircuitBreaker`` implements the same behaviour as
:class:`~app.routing.circuit_breaker.InMemoryCircuitBreaker` but keeps the
state in Redis, so every process sees the same failure window and half-open
probe gate. Each transition is one Lua script using Redis ``TIME`` for a
single clock, which makes counter updates atomic across instances.

A local :class:`~app.routing.circuit_breaker.InMemoryCircuitBreaker` is kept as
a fallback and receives every outcome. If Redis is missing or errors, calls
degrade to that in-memory breaker instead of failing traffic.

The executor adapts sync and async breakers: this class exposes async methods,
while the in-memory implementation stays synchronous.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from app.core.interfaces import CircuitState
from app.observability.logging import get_logger
from app.routing.circuit_breaker import InMemoryCircuitBreaker
from app.services.redis import RedisLike, redis_key

__all__ = ["AsyncCircuitBreaker", "RedisCircuitBreaker"]

logger = get_logger(__name__)

_ALLOW_SCRIPT = """
-- cb:allow
local state = redis.call('HGET', KEYS[1], 'state')
if not state or state == 'closed' then
    return 1
end
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
if state == 'open' then
    local opened = tonumber(redis.call('HGET', KEYS[1], 'opened_at') or '0')
    if now - opened >= tonumber(ARGV[1]) then
        redis.call('HSET', KEYS[1], 'state', 'half_open', 'probes', 1)
        redis.call('EXPIRE', KEYS[1], ARGV[3])
        return 1
    end
    return 0
end
local probes = tonumber(redis.call('HGET', KEYS[1], 'probes') or '0')
if probes < tonumber(ARGV[2]) then
    redis.call('HINCRBY', KEYS[1], 'probes', 1)
    redis.call('EXPIRE', KEYS[1], ARGV[3])
    return 1
end
return 0
"""

_FAILURE_SCRIPT = """
-- cb:failure
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local state = redis.call('HGET', KEYS[1], 'state')
if state == 'open' then
    return 'open'
end
if state == 'half_open' then
    redis.call('HSET', KEYS[1], 'state', 'open', 'opened_at', now, 'probes', 0, 'failures', '[]')
    redis.call('EXPIRE', KEYS[1], ARGV[3])
    return 'open'
end

local raw = redis.call('HGET', KEYS[1], 'failures')
local failures = {}
if raw then
    failures = cjson.decode(raw)
end
local cutoff = now - tonumber(ARGV[2])
local kept = {}
for _, ts in ipairs(failures) do
    if tonumber(ts) > cutoff then
        table.insert(kept, tonumber(ts))
    end
end
table.insert(kept, now)

if #kept >= tonumber(ARGV[1]) then
    redis.call('HSET', KEYS[1], 'state', 'open', 'opened_at', now, 'probes', 0, 'failures', '[]')
    redis.call('EXPIRE', KEYS[1], ARGV[3])
    return 'open'
end
redis.call('HSET', KEYS[1], 'state', 'closed', 'probes', 0, 'failures', cjson.encode(kept))
redis.call('EXPIRE', KEYS[1], ARGV[3])
return 'closed'
"""

_STATE_SCRIPT = """
-- cb:state
local state = redis.call('HGET', KEYS[1], 'state')
if not state then
    return 'closed'
end
if state == 'open' then
    local clock = redis.call('TIME')
    local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
    local opened = tonumber(redis.call('HGET', KEYS[1], 'opened_at') or '0')
    if now - opened >= tonumber(ARGV[1]) then
        redis.call('HSET', KEYS[1], 'state', 'half_open', 'probes', 0)
        redis.call('EXPIRE', KEYS[1], ARGV[2])
        return 'half_open'
    end
end
return state
"""


@runtime_checkable
class AsyncCircuitBreaker(Protocol):
    """Async counterpart of :class:`~app.core.interfaces.CircuitBreaker`."""

    async def allow(self, provider: str, model: str | None = None) -> bool:
        """Return ``True`` when a request may be attempted."""

    async def record_success(self, provider: str, model: str | None = None) -> None:
        """Record a healthy call."""

    async def record_failure(self, provider: str, model: str | None = None) -> None:
        """Record an unhealthy call."""

    async def state(self, provider: str, model: str | None = None) -> CircuitState:
        """Return ``closed``, ``open`` or ``half_open``."""


class RedisCircuitBreaker:
    """Circuit breaker shared through Redis, with an in-memory fallback.

    Args:
        client: Async Redis client, or ``None`` to use only the fallback.
        prefix: Key namespace.
        failure_threshold: counted failures within ``window_s`` that open the
            breaker.
        window_s: length of the rolling failure window, in seconds.
        cooldown_s: time the breaker stays open before a half-open probe.
        half_open_max_probes: concurrent probes allowed in half-open state.
        fallback: in-memory breaker used when Redis is unavailable; a matching
            one is created when omitted.
        key_ttl_s: Redis expiry for breaker hashes, refreshed on every write.
        clock: retained for interface parity with the in-memory breaker; Redis
            ``TIME`` is authoritative for shared state.
    """

    def __init__(
        self,
        client: RedisLike | None,
        *,
        prefix: str = "gateway:circuit",
        failure_threshold: int = 5,
        window_s: float = 60.0,
        cooldown_s: float = 30.0,
        half_open_max_probes: int = 1,
        fallback: InMemoryCircuitBreaker | None = None,
        key_ttl_s: int = 3600,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        if cooldown_s < 0:
            raise ValueError("cooldown_s must be non-negative")
        if half_open_max_probes < 1:
            raise ValueError("half_open_max_probes must be at least 1")
        if key_ttl_s <= 0:
            raise ValueError("key_ttl_s must be positive")

        self._client = client
        self._prefix = prefix
        self._failure_threshold = failure_threshold
        self._window_ms = int(window_s * 1000)
        self._cooldown_ms = int(cooldown_s * 1000)
        self._half_open_max_probes = half_open_max_probes
        self._key_ttl_s = key_ttl_s
        self._fallback = fallback or InMemoryCircuitBreaker(
            failure_threshold=failure_threshold,
            window_s=window_s,
            cooldown_s=cooldown_s,
            half_open_max_probes=half_open_max_probes,
            clock=clock or time.monotonic,
        )

    async def allow(self, provider: str, model: str | None = None) -> bool:
        """Return whether a request may be attempted for this key."""
        if self._client is None:
            return self._fallback.allow(provider, model)

        key = self._key(provider, model)
        try:
            result = await self._client.eval(
                _ALLOW_SCRIPT,
                1,
                key,
                self._cooldown_ms,
                self._half_open_max_probes,
                self._key_ttl_s,
            )
        except Exception as exc:
            logger.warning("circuit_allow_failed", error=type(exc).__name__)
            return self._fallback.allow(provider, model)
        return _as_bool(result)

    async def record_success(self, provider: str, model: str | None = None) -> None:
        """Record a healthy call and close the breaker."""
        if self._client is not None:
            try:
                await self._client.delete(self._key(provider, model))
            except Exception as exc:
                logger.warning("circuit_success_failed", error=type(exc).__name__)
        self._fallback.record_success(provider, model)

    async def record_failure(self, provider: str, model: str | None = None) -> None:
        """Record an unhealthy call and open the breaker at the threshold."""
        if self._client is not None:
            try:
                await self._client.eval(
                    _FAILURE_SCRIPT,
                    1,
                    self._key(provider, model),
                    self._failure_threshold,
                    self._window_ms,
                    self._key_ttl_s,
                )
            except Exception as exc:
                logger.warning("circuit_failure_failed", error=type(exc).__name__)
        self._fallback.record_failure(provider, model)

    async def state(self, provider: str, model: str | None = None) -> CircuitState:
        """Return the current state, lazily moving an expired open circuit."""
        if self._client is None:
            return self._fallback.state(provider, model)

        try:
            result = await self._client.eval(
                _STATE_SCRIPT,
                1,
                self._key(provider, model),
                self._cooldown_ms,
                self._key_ttl_s,
            )
        except Exception as exc:
            logger.warning("circuit_state_failed", error=type(exc).__name__)
            return self._fallback.state(provider, model)
        return _as_state(result)

    def _key(self, provider: str, model: str | None) -> str:
        parts: list[str] = [provider] if model is None else [provider, model]
        return redis_key(self._prefix, *parts)


def _as_bool(value: object) -> bool:
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str):
        return value == "1"
    return value == 1


def _as_state(value: object) -> CircuitState:
    if isinstance(value, bytes):
        value = value.decode()
    if value == "open":
        return "open"
    if value == "half_open":
        return "half_open"
    return "closed"

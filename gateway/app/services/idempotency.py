"""Idempotency keys for safe client retries.

A client may send an ``Idempotency-Key`` header with a request. The first call
claims the key, then stores the response; later calls with the same key and the
same body replay that response instead of calling a provider or billing again.
The same key with a different body is a conflict, while a duplicate that
arrives before the first call finishes is reported as in progress.

Redis stores one hash per ``(gateway key, idempotency key)`` pair so the body
hash, the state and the response move together. Every transition runs in a
single Lua script. Redis is an optimisation: when it is unavailable the store
fails open as ``new`` so traffic is never blocked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from app.observability.logging import get_logger
from app.services.redis import RedisLike, redis_key

__all__ = ["IdempotencyOutcome", "IdempotencyState", "IdempotencyStore"]

IdempotencyState = Literal["new", "replay", "conflict", "in_progress", "disabled"]

logger = get_logger(__name__)

_BEGIN_SCRIPT = """
-- idem:begin
local body = redis.call('HGET', KEYS[1], 'body_hash')
if not body then
    redis.call('HSET', KEYS[1], 'body_hash', ARGV[1], 'status', 'pending', 'response', '')
    redis.call('EXPIRE', KEYS[1], ARGV[2])
    return {1, ''}
end
if body ~= ARGV[1] then
    return {3, ''}
end
if redis.call('HGET', KEYS[1], 'status') == 'complete' then
    return {2, redis.call('HGET', KEYS[1], 'response')}
end
return {4, ''}
"""

_COMPLETE_SCRIPT = """
-- idem:complete
local body = redis.call('HGET', KEYS[1], 'body_hash')
if body and body ~= ARGV[1] then
    return 0
end
if not body then
    redis.call('HSET', KEYS[1], 'body_hash', ARGV[1])
end
redis.call('HSET', KEYS[1], 'status', 'complete', 'response', ARGV[2])
redis.call('EXPIRE', KEYS[1], ARGV[3])
return 1
"""

_ABANDON_SCRIPT = """
-- idem:abandon
if redis.call('HGET', KEYS[1], 'status') == 'pending' then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


@dataclass(frozen=True, slots=True)
class IdempotencyOutcome:
    """Result of claiming an idempotency key.

    ``state`` is ``new`` (the caller owns the key), ``replay`` (``response`` is
    the stored response), ``conflict`` (the key was used with another body),
    ``in_progress`` (another identical request is still running) or
    ``disabled`` (no Redis client is configured).
    """

    state: IdempotencyState
    response: dict[str, Any] | None = None


class IdempotencyStore:
    """Redis-backed idempotency store scoped by gateway key.

    Args:
        client: Async Redis client, or ``None`` to disable idempotency.
        prefix: Key namespace, configurable per deployment.
        ttl_s: Default lifetime of a claimed key, in seconds.
    """

    def __init__(
        self,
        client: RedisLike | None,
        *,
        prefix: str = "gateway:idempotency",
        ttl_s: int = 3600,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        self._client = client
        self._prefix = prefix
        self._ttl_s = ttl_s

    @property
    def enabled(self) -> bool:
        """Return whether a Redis client is configured."""
        return self._client is not None

    async def begin(
        self,
        key_id: str,
        idempotency_key: str,
        body_hash: str,
        ttl_s: int | None = None,
    ) -> IdempotencyOutcome:
        """Claim ``idempotency_key`` and report how the request should proceed."""
        if self._client is None:
            return IdempotencyOutcome(state="disabled")

        ttl = self._ttl_s if ttl_s is None else ttl_s
        key = self._key(key_id, idempotency_key)
        try:
            result = await self._client.eval(_BEGIN_SCRIPT, 1, key, body_hash, ttl)
        except Exception as exc:
            logger.warning("idempotency_begin_failed", error=type(exc).__name__)
            return IdempotencyOutcome(state="new")

        code, stored = _unpack(result)
        if code == 2:
            return IdempotencyOutcome(state="replay", response=_decode_response(stored))
        if code == 3:
            return IdempotencyOutcome(state="conflict")
        if code == 4:
            return IdempotencyOutcome(state="in_progress")
        return IdempotencyOutcome(state="new")

    async def complete(
        self,
        key_id: str,
        idempotency_key: str,
        body_hash: str,
        response: dict[str, Any],
        ttl_s: int | None = None,
    ) -> None:
        """Store ``response`` for a key claimed by :meth:`begin`."""
        if self._client is None:
            return

        ttl = self._ttl_s if ttl_s is None else ttl_s
        key = self._key(key_id, idempotency_key)
        try:
            payload = json.dumps(response, separators=(",", ":"), sort_keys=True)
            await self._client.eval(_COMPLETE_SCRIPT, 1, key, body_hash, payload, ttl)
        except Exception as exc:
            logger.warning("idempotency_complete_failed", error=type(exc).__name__)

    async def abandon(self, key_id: str, idempotency_key: str) -> None:
        """Release a pending key so a retry can claim it again."""
        if self._client is None:
            return

        key = self._key(key_id, idempotency_key)
        try:
            await self._client.eval(_ABANDON_SCRIPT, 1, key)
        except Exception as exc:
            logger.warning("idempotency_abandon_failed", error=type(exc).__name__)

    def _key(self, key_id: str, idempotency_key: str) -> str:
        return redis_key(self._prefix, key_id, idempotency_key)


def _unpack(result: object) -> tuple[int, object | None]:
    """Normalize a Lua return value to ``(code, payload)``."""
    if not isinstance(result, (list, tuple)) or not result:
        return 1, None
    try:
        code = int(result[0])
    except (TypeError, ValueError):
        return 1, None
    return code, result[1] if len(result) > 1 else None


def _decode_response(value: object | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode()
    if not isinstance(value, str) or not value:
        return None
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        logger.warning("idempotency_response_invalid")
        return None
    return decoded if isinstance(decoded, dict) else None

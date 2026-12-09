"""Opt-in exact-match response cache for deterministic requests.

Only requests with ``temperature == 0`` are cacheable. The key is a SHA-256
digest of the normalized request (``request_id`` removed), so prompts and
message contents never appear in Redis. Cached responses are marked
``cached=True`` and carry a zeroed :class:`~app.schemas.Cost`, because the
provider was not called again.

Redis is an optimisation: a missing client disables the cache and any Redis
error degrades to a miss/no-op.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable

from app.observability.logging import get_logger
from app.schemas import Cost, UnifiedRequest, UnifiedResponse
from app.services.redis import RedisLike, redis_key

__all__ = ["ResponseCache", "is_cacheable"]

logger = get_logger(__name__)


def is_cacheable(request: UnifiedRequest) -> bool:
    """Return whether ``request`` may be served from the exact-match cache."""
    return not request.stream and request.params.temperature == 0


class ResponseCache:
    """Redis-backed exact-match cache for deterministic responses.

    Args:
        client: Async Redis client, or ``None`` to disable caching.
        prefix: Key namespace.
        ttl_s: Default entry lifetime, in seconds.
        clock: Clock used for diagnostics; injectable for tests.
    """

    def __init__(
        self,
        client: RedisLike | None,
        *,
        prefix: str = "gateway:cache",
        ttl_s: int = 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        self._client = client
        self._prefix = prefix
        self._ttl_s = ttl_s
        self._clock = clock

    @property
    def enabled(self) -> bool:
        """Return whether a Redis client is configured."""
        return self._client is not None

    def cache_key(self, request: UnifiedRequest) -> str:
        """Return the Redis key for ``request`` without exposing its content."""
        return redis_key(self._prefix, request.model, self.request_hash(request))

    def request_hash(self, request: UnifiedRequest) -> str:
        """Return the SHA-256 digest of the normalized request."""
        payload = request.model_dump(mode="json")
        payload.pop("request_id", None)
        normalized = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    async def get(self, request: UnifiedRequest) -> UnifiedResponse | None:
        """Return the cached response for ``request``, or ``None``."""
        if self._client is None or not is_cacheable(request):
            return None

        key = self.cache_key(request)
        try:
            raw = await self._client.get(key)
        except Exception as exc:
            logger.warning("cache_get_failed", error=type(exc).__name__)
            return None
        if raw is None:
            return None

        try:
            if isinstance(raw, bytes):
                raw = raw.decode()
            payload = json.loads(raw)
            response = UnifiedResponse.model_validate(payload)
        except Exception as exc:
            logger.warning("cache_decode_failed", error=type(exc).__name__)
            return None

        # Exact-match semantics keep the stored id; only the cost and the
        # cache marker change.
        return response.model_copy(update={"cached": True, "cost": Cost()})

    async def set(
        self,
        request: UnifiedRequest,
        response: UnifiedResponse,
        ttl_s: int | None = None,
    ) -> None:
        """Store ``response`` for a cacheable ``request``."""
        if self._client is None or not is_cacheable(request):
            return

        ttl = self._ttl_s if ttl_s is None else ttl_s
        if ttl <= 0:
            return

        key = self.cache_key(request)
        payload = response.model_dump(mode="json")
        payload["cached"] = False
        try:
            await self._client.set(
                key,
                json.dumps(payload, separators=(",", ":"), sort_keys=True),
                ex=ttl,
            )
        except Exception as exc:
            logger.warning("cache_set_failed", error=type(exc).__name__)

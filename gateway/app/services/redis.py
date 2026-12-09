"""Shared Redis client helpers for the wave-4 services.

Redis is an optimisation, never a hard dependency: every caller may receive
``None`` and must keep working (fail open or fall back to memory).  The helpers
here only create, probe and close the client so rate limiting, budgets,
idempotency, response caching and the shared circuit breaker agree on one
connection pool.
"""

from __future__ import annotations

from typing import Any

from app.core.config import Settings
from app.observability.logging import get_logger

__all__ = [
    "RedisLike",
    "close_redis",
    "create_redis",
    "redis_key",
]

logger = get_logger(__name__)

# The concrete client comes from ``redis.asyncio``.  Typing it as ``Any`` keeps
# this module importable when the optional dependency is absent and lets tests
# inject lightweight doubles without subclassing the real client.
RedisLike = Any


def redis_key(prefix: str, *parts: object) -> str:
    """Build a namespaced key from ``prefix`` and ``parts``."""
    cleaned = [str(part).replace(" ", "_") for part in parts if str(part)]
    return ":".join([prefix.rstrip(":"), *cleaned]) if cleaned else prefix.rstrip(":")


async def create_redis(settings: Settings) -> RedisLike | None:
    """Create and probe an async Redis client, returning ``None`` on failure.

    Startup must never depend on Redis: a missing server, a bad URL or a slow
    probe only disables the Redis-backed features for this process.
    """
    if not settings.redis_enabled:
        return None

    try:
        from redis.asyncio import Redis
    except ImportError:  # pragma: no cover - dependency is declared
        logger.warning("redis_client_unavailable", reason="import_error")
        return None

    client = Redis.from_url(
        settings.redis_url,
        encoding="utf-8",
        decode_responses=True,
        socket_connect_timeout=settings.redis_socket_timeout_s,
        socket_timeout=settings.redis_socket_timeout_s,
        health_check_interval=30,
    )
    try:
        await client.ping()
    except Exception as exc:
        logger.warning("redis_unavailable", error=type(exc).__name__)
        await close_redis(client)
        return None

    logger.info("redis_connected")
    return client


async def close_redis(client: RedisLike | None) -> None:
    """Close ``client`` when present, swallowing shutdown errors."""
    if client is None:
        return
    try:
        await client.aclose()
    except Exception:  # pragma: no cover - shutdown best effort
        logger.warning("redis_close_failed", exc_info=True)

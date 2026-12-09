"""Tests for the exact-match response cache (GW-404)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.schemas import (
    Cost,
    GenerationParams,
    Message,
    TextPart,
    UnifiedRequest,
    UnifiedResponse,
    Usage,
)
from app.services.cache import ResponseCache, is_cacheable

TTL = 120


@dataclass
class FakeRedis:
    """Minimal async Redis double with string storage and TTLs."""

    now: float = 0.0
    fail: bool = False
    values: dict[str, str] = field(default_factory=dict)
    expires_at: dict[str, float] = field(default_factory=dict)
    sets: list[tuple[str, int | None]] = field(default_factory=list)

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def _purge(self, key: str) -> None:
        expires = self.expires_at.get(key)
        if expires is not None and expires <= self.now:
            self.values.pop(key, None)
            self.expires_at.pop(key, None)

    async def get(self, key: str) -> str | None:
        if self.fail:
            raise ConnectionError("redis down")
        self._purge(key)
        return self.values.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None) -> None:
        if self.fail:
            raise ConnectionError("redis down")
        self.values[key] = value
        self.sets.append((key, ex))
        if ex is not None:
            self.expires_at[key] = self.now + ex


def make_request(
    *,
    temperature: float | None = 0,
    request_id: str | None = None,
    stream: bool = False,
) -> UnifiedRequest:
    return UnifiedRequest(
        model="gpt-4o-mini",
        messages=[Message(role="user", content=[TextPart(text="private prompt text")])],
        params=GenerationParams(temperature=temperature),
        request_id=request_id,
        stream=stream,
    )


def make_response() -> UnifiedResponse:
    return UnifiedResponse(
        id="resp-stored",
        model_used="gpt-4o-mini",
        provider="openai",
        output=[TextPart(text="hello there")],
        usage=Usage(input_tokens=12, output_tokens=7),
        cost=Cost(
            input_usd=Decimal("0.00012"),
            output_usd=Decimal("0.00021"),
            total_usd=Decimal("0.00033"),
        ),
        latency_ms=42,
        finish_reason="stop",
    )


def make_cache(redis: FakeRedis | None) -> ResponseCache:
    return ResponseCache(redis, prefix="test:cache", ttl_s=TTL, clock=time.monotonic)


def test_cacheable_only_for_temperature_zero() -> None:
    assert is_cacheable(make_request(temperature=0)) is True
    assert is_cacheable(make_request(temperature=0.7)) is False
    assert is_cacheable(make_request(temperature=None)) is False
    assert is_cacheable(make_request(temperature=0, stream=True)) is False


def test_request_hash_ignores_request_id_and_prompt() -> None:
    cache = make_cache(FakeRedis())
    first = make_request(temperature=0, request_id="req-a")
    second = make_request(temperature=0, request_id="req-b")

    assert cache.request_hash(first) == cache.request_hash(second)
    key = cache.cache_key(first)
    assert key == cache.cache_key(second)
    assert "private" not in key
    assert "prompt" not in key.lower()
    assert cache.request_hash(first) in key


def test_request_hash_tracks_meaningful_fields() -> None:
    cache = make_cache(FakeRedis())
    first = make_request(temperature=0)
    second = first.model_copy(update={"model": "other-model"})

    assert cache.request_hash(first) != cache.request_hash(second)


async def test_hit_returns_cached_zero_cost_response() -> None:
    redis = FakeRedis()
    cache = make_cache(redis)
    request = make_request()
    response = make_response()

    await cache.set(request, response)
    hit = await cache.get(request)

    assert hit is not None
    assert hit.cached is True
    assert hit.id == response.id
    assert hit.output == response.output
    assert hit.usage == response.usage
    assert hit.finish_reason == response.finish_reason
    assert hit.cost.total_usd == Decimal("0")
    assert hit.cost.input_usd == Decimal("0")
    assert hit.cost.output_usd == Decimal("0")


async def test_miss_returns_none() -> None:
    cache = make_cache(FakeRedis())
    assert await cache.get(make_request()) is None


async def test_set_uses_configured_ttl() -> None:
    redis = FakeRedis()
    cache = make_cache(redis)
    await cache.set(make_request(), make_response())

    key, ex = redis.sets[0]
    assert ex == TTL
    assert key == cache.cache_key(make_request())


async def test_entries_expire_after_ttl() -> None:
    redis = FakeRedis()
    cache = make_cache(redis)
    request = make_request()

    await cache.set(request, make_response())
    redis.advance(TTL - 1)
    assert await cache.get(request) is not None

    redis.advance(2)
    assert await cache.get(request) is None


async def test_non_deterministic_requests_are_never_stored() -> None:
    redis = FakeRedis()
    cache = make_cache(redis)
    request = make_request(temperature=0.5)

    await cache.set(request, make_response())
    assert redis.sets == []
    assert await cache.get(request) is None


async def test_disabled_cache_is_a_noop() -> None:
    cache = make_cache(None)
    assert cache.enabled is False
    assert await cache.get(make_request()) is None
    await cache.set(make_request(), make_response())


async def test_redis_outage_fails_open() -> None:
    cache = make_cache(FakeRedis(fail=True))
    request = make_request()

    assert await cache.get(request) is None
    await cache.set(request, make_response())


async def test_invalid_payload_degrades_to_miss() -> None:
    redis = FakeRedis()
    cache = make_cache(redis)
    request = make_request()
    redis.values[cache.cache_key(request)] = "not-json"

    assert await cache.get(request) is None


async def test_stored_payload_marks_cached_false() -> None:
    redis = FakeRedis()
    cache = make_cache(redis)
    await cache.set(make_request(), make_response())

    raw: Any = redis.values[next(iter(redis.values))]
    assert '"cached":false' in raw

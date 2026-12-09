"""Tests for the Redis circuit breaker and rolling latency stats (GW-405)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from app.core.interfaces import LatencyStats
from app.routing.circuit_breaker import InMemoryCircuitBreaker
from app.routing.circuit_breaker_redis import AsyncCircuitBreaker, RedisCircuitBreaker
from app.routing.latency import RollingLatencyStats


@dataclass
class FakeRedis:
    """Minimal async Redis double emulating the breaker Lua scripts."""

    now_ms: int = 1_000_000
    fail: bool = False
    hashes: dict[str, dict[str, str]] = field(default_factory=dict)

    def advance(self, seconds: float) -> None:
        self.now_ms += int(seconds * 1000)

    async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
        assert numkeys == 1
        if self.fail:
            raise ConnectionError("redis down")

        key = args[0]
        state = self.hashes.setdefault(key, {})

        if "-- cb:allow" in script:
            cooldown_ms, max_probes = int(args[1]), int(args[2])
            current = state.get("state", "closed")
            if current == "closed":
                return 1
            if current == "open":
                opened_at = int(state.get("opened_at", "0"))
                if self.now_ms - opened_at >= cooldown_ms:
                    state["state"] = "half_open"
                    state["probes"] = "1"
                    return 1
                return 0
            probes = int(state.get("probes", "0"))
            if probes < max_probes:
                state["probes"] = str(probes + 1)
                return 1
            return 0

        if "-- cb:failure" in script:
            threshold, window_ms = int(args[1]), int(args[2])
            current = state.get("state", "closed")
            if current == "open":
                return "open"
            if current == "half_open":
                state.update(
                    state="open",
                    opened_at=str(self.now_ms),
                    probes="0",
                    failures="[]",
                )
                return "open"

            cutoff = self.now_ms - window_ms
            kept = [int(ts) for ts in json.loads(state.get("failures", "[]")) if int(ts) > cutoff]
            kept.append(self.now_ms)
            if len(kept) >= threshold:
                state.update(
                    state="open",
                    opened_at=str(self.now_ms),
                    probes="0",
                    failures="[]",
                )
                return "open"
            state.update(state="closed", probes="0", failures=json.dumps(kept))
            return "closed"

        if "-- cb:state" in script:
            cooldown_ms = int(args[1])
            current = state.get("state", "closed")
            if current == "open":
                opened_at = int(state.get("opened_at", "0"))
                if self.now_ms - opened_at >= cooldown_ms:
                    state.update(state="half_open", probes="0")
                    return "half_open"
            return current

        raise AssertionError(f"unexpected script: {script[:40]}")

    async def delete(self, key: str) -> None:
        if self.fail:
            raise ConnectionError("redis down")
        self.hashes.pop(key, None)


def make_breaker(
    redis: FakeRedis | None,
    *,
    failure_threshold: int = 3,
    cooldown_s: float = 30,
) -> RedisCircuitBreaker:
    return RedisCircuitBreaker(
        redis,
        prefix="test:circuit",
        failure_threshold=failure_threshold,
        window_s=60,
        cooldown_s=cooldown_s,
    )


async def test_implements_async_protocol() -> None:
    assert isinstance(make_breaker(FakeRedis()), AsyncCircuitBreaker)


async def test_two_instances_share_state() -> None:
    redis = FakeRedis()
    first = make_breaker(redis, failure_threshold=1)
    second = make_breaker(redis, failure_threshold=1)

    await first.record_failure("openai")
    assert await second.state("openai") == "open"
    assert await second.allow("openai") is False

    await second.record_success("openai")
    assert await first.state("openai") == "closed"
    assert await first.allow("openai") is True


async def test_failure_threshold_opens_breaker() -> None:
    redis = FakeRedis()
    breaker = make_breaker(redis, failure_threshold=3)

    await breaker.record_failure("openai")
    await breaker.record_failure("openai")
    assert await breaker.state("openai") == "closed"
    assert await breaker.allow("openai") is True

    await breaker.record_failure("openai")
    assert await breaker.state("openai") == "open"
    assert await breaker.allow("openai") is False


async def test_failures_outside_window_do_not_accumulate() -> None:
    redis = FakeRedis()
    breaker = make_breaker(redis, failure_threshold=2)

    await breaker.record_failure("openai")
    redis.advance(61)
    await breaker.record_failure("openai")
    assert await breaker.state("openai") == "closed"

    await breaker.record_failure("openai")
    assert await breaker.state("openai") == "open"


async def test_cooldown_allows_a_single_half_open_probe() -> None:
    redis = FakeRedis()
    breaker = make_breaker(redis, failure_threshold=1, cooldown_s=30)

    await breaker.record_failure("openai")
    assert await breaker.allow("openai") is False

    redis.advance(29)
    assert await breaker.allow("openai") is False

    redis.advance(2)
    assert await breaker.state("openai") == "half_open"
    assert await breaker.allow("openai") is True
    assert await breaker.allow("openai") is False


async def test_failure_in_half_open_reopens() -> None:
    redis = FakeRedis()
    breaker = make_breaker(redis, failure_threshold=1, cooldown_s=30)

    await breaker.record_failure("openai")
    redis.advance(31)
    assert await breaker.allow("openai") is True

    await breaker.record_failure("openai")
    assert await breaker.state("openai") == "open"
    assert await breaker.allow("openai") is False


async def test_per_model_isolation() -> None:
    redis = FakeRedis()
    breaker = make_breaker(redis, failure_threshold=1)

    await breaker.record_failure("openai", "gpt-4o")
    assert await breaker.state("openai", "gpt-4o") == "open"
    assert await breaker.state("openai") == "closed"
    assert await breaker.state("openai", "gpt-4o-mini") == "closed"
    assert await breaker.allow("openai", "gpt-4o-mini") is True


async def test_redis_outage_falls_back_to_memory() -> None:
    redis = FakeRedis(fail=True)
    fallback = InMemoryCircuitBreaker(failure_threshold=1, cooldown_s=30)
    breaker = RedisCircuitBreaker(
        redis,
        failure_threshold=1,
        cooldown_s=30,
        fallback=fallback,
    )

    assert await breaker.allow("openai") is True
    await breaker.record_failure("openai")

    assert await breaker.state("openai") == "open"
    assert await breaker.allow("openai") is False
    assert fallback.state("openai") == "open"


async def test_no_redis_uses_memory_only() -> None:
    breaker = make_breaker(None, failure_threshold=1)

    await breaker.record_failure("openai")
    assert await breaker.state("openai") == "open"
    assert await breaker.allow("openai") is False


def test_latency_implements_protocol() -> None:
    assert isinstance(RollingLatencyStats(), LatencyStats)


def test_latency_percentiles() -> None:
    stats = RollingLatencyStats(window_size=10)
    for latency in (10, 20, 30, 40, 50):
        stats.record("model-a", latency)

    assert stats.p50("model-a") == 30.0
    assert stats.p95("model-a") == 50.0


def test_latency_window_eviction() -> None:
    stats = RollingLatencyStats(window_size=3)
    for latency in (100, 200, 300, 1, 2, 3):
        stats.record("model-a", latency)

    assert stats.p50("model-a") == 2.0
    assert stats.p95("model-a") == 3.0


def test_latency_unknown_model_returns_none() -> None:
    stats = RollingLatencyStats()
    assert stats.p50("missing") is None
    assert stats.p95("missing") is None


def test_latency_rejects_negative_samples() -> None:
    stats = RollingLatencyStats()
    with pytest.raises(ValueError):
        stats.record("model-a", -1)

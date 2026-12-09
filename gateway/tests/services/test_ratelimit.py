"""Tests for Redis-backed rate limiting (GW-402).

The backend double mirrors the Lua script's sliding window and token bucket
under an ``asyncio.Lock``; that lock is what makes the parallel test meaningful.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field

import pytest

from app.services.ratelimit import (
    _RATE_LIMIT_CHECKS,
    _RATE_LIMIT_DEGRADED,
    _RATE_LIMIT_DENIALS,
    RateLimiter,
    rate_limit_headers,
)


@dataclass
class FakeClock:
    """Epoch-seconds clock advanced explicitly by tests."""

    now: float = 1_700_000_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class FakeRedis:
    """In-memory implementation of the single rate limit script."""

    fail: bool = False
    requests: dict[str, dict[str, float]] = field(default_factory=dict)
    tokens: dict[str, tuple[float, float]] = field(default_factory=dict)
    calls: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def eval(self, script: str, numkeys: int, *args: object) -> list[int]:
        del script
        if self.fail:
            raise ConnectionError("redis is down")

        self.calls += 1
        # Force interleaving between the gathered checks below.  The lock keeps
        # each check's read/commit pair atomic, exactly like Redis serialises
        # Lua scripts.
        await asyncio.sleep(0)

        keys = [str(key) for key in args[:numkeys]]
        raw = args[numkeys:]
        now_ms, window_ms, rpm, tpm, estimated = (int(str(value)) for value in raw[:5])
        member = str(raw[5])

        async with self._lock:
            request_key, token_key = keys

            requests_allowed = True
            requests_remaining = 0
            requests_reset = 0

            if rpm > 0:
                window = self.requests.setdefault(request_key, {})
                cutoff = now_ms - window_ms
                for old_member, score in list(window.items()):
                    if score <= cutoff:
                        del window[old_member]

                used = len(window)
                oldest = min(window.values()) if window else None
                if used >= rpm:
                    requests_allowed = False
                    requests_reset = (
                        max(0, int(oldest + window_ms - now_ms))
                        if oldest is not None
                        else window_ms
                    )
                else:
                    requests_remaining = rpm - used - 1
                    requests_reset = (
                        max(0, int(oldest + window_ms - now_ms))
                        if oldest is not None
                        else window_ms
                    )

            tokens_allowed = True
            tokens_remaining = 0
            tokens_reset = 0
            tokens_retry = 0
            final_tokens = 0.0

            if tpm > 0:
                tokens, timestamp = self.tokens.get(token_key, (float(tpm), float(now_ms)))
                tokens = min(tpm, tokens + max(0, now_ms - timestamp) * tpm / window_ms)

                if tokens < estimated:
                    tokens_allowed = False
                    tokens_remaining = math.floor(tokens)
                    tokens_retry = max(1, math.ceil((estimated - tokens) * window_ms / tpm))
                    tokens_reset = tokens_retry
                else:
                    final_tokens = tokens - estimated
                    tokens_remaining = math.floor(final_tokens)
                    tokens_reset = max(
                        0,
                        math.ceil((tpm - final_tokens) * window_ms / tpm),
                    )

            if requests_allowed and tokens_allowed:
                if rpm > 0:
                    self.requests[request_key][member] = float(now_ms)
                if tpm > 0:
                    self.tokens[token_key] = (final_tokens, float(now_ms))

            if not requests_allowed:
                return [
                    0,
                    rpm,
                    requests_remaining,
                    requests_reset,
                    requests_reset,
                    1,
                ]
            if not tokens_allowed:
                return [0, tpm, tokens_remaining, tokens_reset, tokens_retry, 2]
            if rpm > 0 and tpm > 0:
                if requests_remaining / rpm <= tokens_remaining / tpm:
                    return [1, rpm, requests_remaining, requests_reset, 0, 0]
                return [1, tpm, tokens_remaining, tokens_reset, 0, 0]
            if rpm > 0:
                return [1, rpm, requests_remaining, requests_reset, 0, 0]
            return [1, tpm, tokens_remaining, tokens_reset, 0, 0]


def _limiter(
    backend: FakeRedis | None,
    clock: FakeClock,
    *,
    fail_open: bool = True,
) -> RateLimiter:
    return RateLimiter(backend, fail_open=fail_open, clock=clock)


async def test_no_limit_short_circuits_without_redis() -> None:
    backend = FakeRedis()
    decision = await _limiter(backend, FakeClock()).check(
        "key",
        requests_per_minute=None,
        tokens_per_minute=None,
    )

    assert decision.allowed is True
    assert decision.limit is None
    assert decision.degraded is False
    assert backend.calls == 0


async def test_sliding_window_counts_and_expires() -> None:
    clock = FakeClock()
    backend = FakeRedis()
    limiter = _limiter(backend, clock)

    first = await limiter.check("key", requests_per_minute=2, tokens_per_minute=None)
    second = await limiter.check("key", requests_per_minute=2, tokens_per_minute=None)
    denied = await limiter.check("key", requests_per_minute=2, tokens_per_minute=None)

    assert first.allowed is True
    assert (first.limit, first.remaining) == (2, 1)
    assert 59 <= first.reset_after_s <= 60
    assert second.allowed is True
    assert second.remaining == 0
    assert denied.allowed is False
    assert denied.reason == "requests"
    assert denied.remaining == 0
    assert denied.retry_after_s == 60
    assert denied.degraded is False

    clock.advance(61)
    recovered = await limiter.check("key", requests_per_minute=2, tokens_per_minute=None)
    assert recovered.allowed is True
    assert recovered.remaining == 1


async def test_request_denial_headers() -> None:
    clock = FakeClock()
    limiter = _limiter(FakeRedis(), clock)

    allowed = await limiter.check("key", requests_per_minute=1, tokens_per_minute=None)
    denied = await limiter.check("key", requests_per_minute=1, tokens_per_minute=None)

    allowed_headers = rate_limit_headers(allowed)
    assert allowed_headers["X-RateLimit-Limit"] == "1"
    assert allowed_headers["X-RateLimit-Remaining"] == "0"
    assert allowed_headers["X-RateLimit-Reset"] == "60"
    assert "Retry-After" not in allowed_headers

    denied_headers = rate_limit_headers(denied)
    assert denied_headers["X-RateLimit-Limit"] == "1"
    assert denied_headers["X-RateLimit-Remaining"] == "0"
    assert denied_headers["X-RateLimit-Reset"] == "60"
    assert denied_headers["Retry-After"] == "60"


async def test_token_bucket_denial_and_refill() -> None:
    clock = FakeClock()
    limiter = _limiter(FakeRedis(), clock)

    first = await limiter.check(
        "key",
        requests_per_minute=None,
        tokens_per_minute=100,
        estimated_tokens=60,
    )
    denied = await limiter.check(
        "key",
        requests_per_minute=None,
        tokens_per_minute=100,
        estimated_tokens=60,
    )

    assert first.allowed is True
    assert (first.limit, first.remaining) == (100, 40)
    assert first.reset_after_s == 36
    assert denied.allowed is False
    assert denied.reason == "tokens"
    assert denied.remaining == 40
    assert denied.retry_after_s == 12
    assert rate_limit_headers(denied)["Retry-After"] == "12"

    clock.advance(12)
    recovered = await limiter.check(
        "key",
        requests_per_minute=None,
        tokens_per_minute=100,
        estimated_tokens=60,
    )
    assert recovered.allowed is True
    assert recovered.remaining == 0


async def test_both_limits_report_the_tighter_dimension() -> None:
    limiter = _limiter(FakeRedis(), FakeClock())

    decision = await limiter.check(
        "key",
        requests_per_minute=100,
        tokens_per_minute=1_000,
        estimated_tokens=500,
    )

    assert decision.allowed is True
    assert decision.limit == 1_000
    assert decision.remaining == 500


async def test_denied_request_does_not_consume_a_request_slot() -> None:
    clock = FakeClock()
    limiter = _limiter(FakeRedis(), clock)

    # Too many tokens for the bucket: nothing is charged, including the
    # request slot, because the script commits only when both dimensions pass.
    denied = await limiter.check(
        "key",
        requests_per_minute=1,
        tokens_per_minute=1_000,
        estimated_tokens=1_500,
    )
    assert denied.allowed is False
    assert denied.reason == "tokens"

    recovered = await limiter.check(
        "key",
        requests_per_minute=1,
        tokens_per_minute=1_000,
        estimated_tokens=100,
    )
    assert recovered.allowed is True
    assert recovered.reason is None
    assert recovered.remaining == 0


async def test_redis_failure_fails_open_by_default() -> None:
    degraded_before = _RATE_LIMIT_DEGRADED._value.get()
    backend = FakeRedis(fail=True)
    limiter = _limiter(backend, FakeClock())

    decision = await limiter.check(
        "key",
        requests_per_minute=10,
        tokens_per_minute=None,
        estimated_tokens=5,
    )

    assert decision.allowed is True
    assert decision.degraded is True
    assert decision.reason is None
    assert _RATE_LIMIT_DEGRADED._value.get() == degraded_before + 1


async def test_redis_failure_fails_closed_when_configured() -> None:
    backend = FakeRedis(fail=True)
    decision = await _limiter(backend, FakeClock(), fail_open=False).check(
        "key",
        requests_per_minute=10,
        tokens_per_minute=None,
    )

    assert decision.allowed is False
    assert decision.degraded is True
    assert decision.reason is None


async def test_missing_redis_is_reported_as_degraded() -> None:
    open_decision = await RateLimiter(None).check(
        "key",
        requests_per_minute=10,
        tokens_per_minute=None,
    )
    closed_decision = await RateLimiter(None, fail_open=False).check(
        "key",
        requests_per_minute=10,
        tokens_per_minute=None,
    )

    assert open_decision.allowed is True
    assert open_decision.degraded is True
    assert closed_decision.allowed is False
    assert closed_decision.degraded is True


async def test_parallel_checks_hold_the_limit() -> None:
    clock = FakeClock()
    backend = FakeRedis()
    limiter = _limiter(backend, clock)

    decisions = await asyncio.gather(
        *(limiter.check("key", requests_per_minute=5, tokens_per_minute=None) for _ in range(20))
    )

    allowed = [decision for decision in decisions if decision.allowed]
    assert len(allowed) == 5
    assert all(decision.degraded is False for decision in decisions)
    assert len(backend.requests) == 1
    assert len(next(iter(backend.requests.values()))) == 5


async def test_metrics_track_checks_and_denials() -> None:
    limiter = _limiter(FakeRedis(), FakeClock())
    checks_before = _RATE_LIMIT_CHECKS.labels(result="denied")._value.get()
    denials_before = _RATE_LIMIT_DENIALS.labels(reason="requests")._value.get()

    await limiter.check("key", requests_per_minute=1, tokens_per_minute=None)
    denied = await limiter.check("key", requests_per_minute=1, tokens_per_minute=None)

    assert denied.allowed is False
    assert _RATE_LIMIT_CHECKS.labels(result="denied")._value.get() == checks_before + 1
    assert _RATE_LIMIT_DENIALS.labels(reason="requests")._value.get() == denials_before + 1


@pytest.mark.parametrize(
    ("requests_per_minute", "tokens_per_minute"),
    [(0, None), (-1, None), (None, 0), (None, -5)],
)
async def test_limits_must_be_positive(
    requests_per_minute: int | None,
    tokens_per_minute: int | None,
) -> None:
    limiter = _limiter(FakeRedis(), FakeClock())

    with pytest.raises(ValueError):
        await limiter.check(
            "key",
            requests_per_minute=requests_per_minute,
            tokens_per_minute=tokens_per_minute,
        )


async def test_estimated_tokens_must_not_be_negative() -> None:
    limiter = _limiter(FakeRedis(), FakeClock())

    with pytest.raises(ValueError):
        await limiter.check(
            "key",
            requests_per_minute=None,
            tokens_per_minute=10,
            estimated_tokens=-1,
        )

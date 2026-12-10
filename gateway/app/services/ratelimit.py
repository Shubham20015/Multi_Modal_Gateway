"""Per-key request and token rate limiting on top of Redis (GW-402).

A single Lua script performs one atomic check per request: a sorted-set
sliding window for requests per minute and a token bucket for tokens per
minute.  Nothing is consumed unless *both* limits admit the request, so a
request rejected for tokens does not burn a request slot.

Redis is optional.  ``redis=None`` (or any Redis error) marks the decision as
``degraded`` and either allows or denies according to ``fail_open``.  The
default is fail open: a Redis outage must not take the gateway down.

Callers build the HTTP response from :func:`rate_limit_headers`::

    decision = await limiter.check(
        principal.key_id,
        requests_per_minute=principal.requests_per_minute,
        tokens_per_minute=estimated_tokens_per_minute,
        estimated_tokens=estimate_prompt_tokens(request),
    )
    headers = rate_limit_headers(decision)
    if not decision.allowed:
        raise HTTPException(status_code=429, headers=headers, ...)
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast
from uuid import uuid4

from prometheus_client import REGISTRY, Counter

from app.observability.logging import get_logger
from app.services.redis import RedisLike, redis_key

__all__ = [
    "RateLimitDecision",
    "RateLimiter",
    "rate_limit_headers",
]

logger = get_logger(__name__)

Reason = Literal["requests", "tokens"]


def _counter(name: str, documentation: str, labels: Sequence[str] = ()) -> Counter:
    """Return a counter, reusing it when this module is imported twice.

    Prometheus raises ``ValueError`` on duplicate collector names.  The same
    guard as :mod:`app.services.logging` keeps repeated imports (tests that
    load a module under two names) from crashing at import time.
    """
    try:
        return Counter(name, documentation, list(labels))
    except ValueError:  # pragma: no cover - defensive, depends on import topology
        return cast(Counter, REGISTRY._names_to_collectors[name])


_RATE_LIMIT_CHECKS: Final = _counter(
    "llm_rate_limit_checks_total",
    "Rate limit checks, by outcome.",
    ("result",),
)
_RATE_LIMIT_DENIALS: Final = _counter(
    "llm_rate_limit_denials_total",
    "Requests denied by a rate limit, by dimension.",
    ("reason",),
)
_RATE_LIMIT_DEGRADED: Final = _counter(
    "llm_rate_limit_degraded_total",
    "Rate limit checks that ran without a Redis backend.",
)

# Keys: 1 = request sorted set, 2 = token bucket hash.
# Args: 1 = now (epoch ms), 2 = window (ms), 3 = requests/min (0 = disabled),
#       4 = tokens/min (0 = disabled), 5 = estimated tokens, 6 = unique member.
#
# Reply: {allowed, limit, remaining, reset_ms, retry_ms, reason}
#        reason: 0 = none, 1 = requests, 2 = tokens.
_SLIDING_WINDOW_AND_BUCKET: Final = """
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local rpm = tonumber(ARGV[3])
local tpm = tonumber(ARGV[4])
local estimated = tonumber(ARGV[5])
local member = ARGV[6]

-- Sliding window for requests.  Prune first so expired slots never count.
local requests_allowed = true
local requests_remaining = 0
local requests_reset = 0

if rpm > 0 then
  redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - window)
  local used = redis.call('ZCARD', KEYS[1])
  local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
  if used >= rpm then
    requests_allowed = false
    requests_remaining = 0
    requests_reset = window
    if oldest and oldest[2] then
      requests_reset = tonumber(oldest[2]) + window - now
    end
    if requests_reset < 0 then requests_reset = 0 end
  else
    requests_remaining = rpm - used - 1
    if oldest and oldest[2] then
      requests_reset = tonumber(oldest[2]) + window - now
    else
      requests_reset = window
    end
    if requests_reset < 0 then requests_reset = 0 end
  end
end

-- Token bucket for estimated completion + prompt tokens.
local tokens_allowed = true
local tokens_remaining = 0
local tokens_reset = 0
local tokens_retry = 0
local final_tokens = 0

if tpm > 0 then
  local data = redis.call('HMGET', KEYS[2], 'tokens', 'ts')
  local tokens = tonumber(data[1])
  local ts = tonumber(data[2])
  if tokens == nil or ts == nil then
    tokens = tpm
    ts = now
  else
    local elapsed = now - ts
    if elapsed < 0 then elapsed = 0 end
    tokens = math.min(tpm, tokens + elapsed * tpm / window)
  end

  if tokens < estimated then
    tokens_allowed = false
    tokens_remaining = math.floor(tokens)
    tokens_retry = math.ceil((estimated - tokens) * window / tpm)
    if tokens_retry < 1 then tokens_retry = 1 end
    tokens_reset = tokens_retry
  else
    final_tokens = tokens - estimated
    tokens_remaining = math.floor(final_tokens)
    tokens_reset = math.ceil((tpm - final_tokens) * window / tpm)
    if tokens_reset < 0 then tokens_reset = 0 end
  end
end

-- Commit both dimensions only when both admit the request.  This keeps the
-- check atomic and avoids charging a request that was rejected for tokens.
if requests_allowed and tokens_allowed then
  if rpm > 0 then
    redis.call('ZADD', KEYS[1], now, member)
    redis.call('PEXPIRE', KEYS[1], window)
  end
  if tpm > 0 then
    redis.call('HSET', KEYS[2], 'tokens', final_tokens, 'ts', now)
    redis.call('PEXPIRE', KEYS[2], window * 2)
  end
end

if not requests_allowed then
  return {0, rpm, requests_remaining, requests_reset, requests_reset, 1}
end
if not tokens_allowed then
  return {0, tpm, tokens_remaining, tokens_reset, tokens_retry, 2}
end

-- Report the dimension closest to exhaustion so X-RateLimit-* reflects the
-- limit the caller is most likely to hit next.
if rpm > 0 and tpm > 0 then
  local request_ratio = requests_remaining / rpm
  local token_ratio = tokens_remaining / tpm
  if request_ratio <= token_ratio then
    return {1, rpm, requests_remaining, requests_reset, 0, 0}
  end
  return {1, tpm, tokens_remaining, tokens_reset, 0, 0}
end
if rpm > 0 then
  return {1, rpm, requests_remaining, requests_reset, 0, 0}
end
return {1, tpm, tokens_remaining, tokens_reset, 0, 0}
"""


@dataclass(slots=True)
class RateLimitDecision:
    """Outcome of one rate limit check.

    ``limit`` and ``remaining`` describe the controlling dimension (the one
    that denied the request, or the one closest to exhaustion when allowed).
    ``reset_after_s`` is the number of seconds until that dimension frees
    capacity; ``retry_after_s`` is set only for denials.  ``degraded`` is true
    when Redis was unavailable and ``fail_open`` decided the outcome.
    """

    allowed: bool
    limit: int | None = None
    remaining: int | None = None
    reset_after_s: float | None = None
    retry_after_s: float | None = None
    reason: Reason | None = None
    degraded: bool = False


def rate_limit_headers(decision: RateLimitDecision) -> dict[str, str]:
    """Build ``X-RateLimit-*`` and ``Retry-After`` headers for ``decision``.

    Values are whole seconds, as required by HTTP.  When no limit applies the
    headers are omitted rather than advertising a meaningless limit of zero.
    """
    headers: dict[str, str] = {}

    if decision.limit is not None:
        headers["X-RateLimit-Limit"] = str(decision.limit)
    if decision.remaining is not None:
        headers["X-RateLimit-Remaining"] = str(max(0, decision.remaining))
    if decision.reset_after_s is not None:
        headers["X-RateLimit-Reset"] = str(max(0, math.ceil(decision.reset_after_s)))

    if not decision.allowed and decision.retry_after_s is not None:
        headers["Retry-After"] = str(max(0, math.ceil(decision.retry_after_s)))

    return headers


def _validate_limit(name: str, value: int | None) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{name} must be positive when provided")


class RateLimiter:
    """Atomic per-key request and token limits backed by Redis.

    ``clock`` returns epoch seconds and is injectable for deterministic tests.
    ``None`` for ``redis`` means "no backend": the limiter fails according to
    ``fail_open`` and marks every limited decision as degraded.
    """

    def __init__(
        self,
        redis: RedisLike | None,
        *,
        prefix: str = "gw:rl",
        fail_open: bool = True,
        clock: Callable[[], float] = time.time,
        window_s: float = 60.0,
    ) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be positive")

        self._redis = redis
        self._prefix = prefix.rstrip(":")
        self._fail_open = fail_open
        self._clock = clock
        self._window_s = window_s

    async def check(
        self,
        key_id: str,
        *,
        requests_per_minute: int | None,
        tokens_per_minute: int | None,
        estimated_tokens: int = 0,
    ) -> RateLimitDecision:
        """Check and consume one request's allowance.

        The request and token dimensions are checked and charged atomically.
        When neither limit is configured the call returns immediately without
        touching Redis.
        """
        _validate_limit("requests_per_minute", requests_per_minute)
        _validate_limit("tokens_per_minute", tokens_per_minute)
        if estimated_tokens < 0:
            raise ValueError("estimated_tokens must not be negative")

        if requests_per_minute is None and tokens_per_minute is None:
            _RATE_LIMIT_CHECKS.labels(result="allowed").inc()
            return RateLimitDecision(allowed=True)

        if self._redis is None:
            return self._degraded("redis_unavailable")

        now_ms = int(self._clock() * 1000)
        window_ms = int(self._window_s * 1000)
        request_key = redis_key(self._prefix, "req", key_id)
        token_key = redis_key(self._prefix, "tok", key_id)

        try:
            reply = await self._redis.eval(
                _SLIDING_WINDOW_AND_BUCKET,
                2,
                request_key,
                token_key,
                str(now_ms),
                str(window_ms),
                str(requests_per_minute or 0),
                str(tokens_per_minute or 0),
                str(estimated_tokens),
                f"{now_ms}-{uuid4().hex}",
            )
        except Exception as exc:
            return self._degraded(type(exc).__name__)

        return self._from_reply(reply)

    def _from_reply(self, reply: Sequence[object]) -> RateLimitDecision:
        """Translate the Lua reply into a decision and update metrics."""
        values = [int(cast(int, value)) for value in reply]
        allowed = values[0] == 1
        limit = values[1]
        remaining = values[2]
        reset_after_s = values[3] / 1000.0
        retry_after_s = values[4] / 1000.0 if not allowed else None
        reason: Reason | None = None
        if values[5] == 1:
            reason = "requests"
        elif values[5] == 2:
            reason = "tokens"

        _RATE_LIMIT_CHECKS.labels(result="allowed" if allowed else "denied").inc()
        if not allowed and reason is not None:
            _RATE_LIMIT_DENIALS.labels(reason=reason).inc()

        return RateLimitDecision(
            allowed=allowed,
            limit=limit,
            remaining=remaining,
            reset_after_s=reset_after_s,
            retry_after_s=retry_after_s,
            reason=reason,
            degraded=False,
        )

    def _degraded(self, error: str) -> RateLimitDecision:
        """Decide without Redis, honouring ``fail_open``, and record metrics."""
        allowed = self._fail_open
        _RATE_LIMIT_DEGRADED.inc()
        _RATE_LIMIT_CHECKS.labels(result="allowed" if allowed else "denied").inc()
        logger.warning(
            "rate_limit_degraded",
            error=error,
            fail_open=self._fail_open,
        )
        return RateLimitDecision(allowed=allowed, degraded=True)

"""Daily and monthly per-key spend caps in Redis (GW-403).

A request reserves its estimated cost before the provider call, then applies
the difference between the actual and estimated cost afterwards::

    decision = await budgets.reserve(key_id, estimate, monthly_usd=key.budget_usd)
    if not decision.allowed:
        raise BudgetExceeded(decision)
    try:
        response = await call_provider()
    except Exception:
        await budgets.release(key_id, estimate)
        raise
    await budgets.adjust(key_id, response.cost.total_usd - estimate)

The reserve check and both counter increments run in one Lua script, so two
workers cannot both observe the same remaining budget.  Only one in-flight
estimate can pass the cap by construction: every accepted reservation is
already counted when the next one checks.

Money is handled as :class:`~decimal.Decimal` and persisted as integer
1e-8 USD units, matching the gateway's cost precision.  Counters expire at the
end of the UTC day/month; a scheduled reconciliation against ``request_logs``
restores them after a Redis restart.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from typing import Final, Literal, cast

from prometheus_client import REGISTRY, Counter

from app.observability.logging import get_logger
from app.services.redis import RedisLike, redis_key

__all__ = [
    "BudgetDecision",
    "BudgetManager",
    "resolve_budget_limits",
]

logger = get_logger(__name__)

Period = Literal["day", "month"]

_USD_SCALE: Final = Decimal(100_000_000)  # 1e-8 USD per unit


def _counter(name: str, documentation: str, labels: Sequence[str] = ()) -> Counter:
    """Return a counter, reusing it when this module is imported twice.

    Mirrors the duplicate-registration guard in :mod:`app.services.logging`:
    Prometheus rejects a second collector with the same name.
    """
    try:
        return Counter(name, documentation, list(labels))
    except ValueError:  # pragma: no cover - defensive, depends on import topology
        return cast(Counter, REGISTRY._names_to_collectors[name])


_BUDGET_DENIALS: Final = _counter(
    "llm_budget_denials_total",
    "Requests denied because a spend cap would be exceeded, by period.",
    ("period",),
)
_BUDGET_ALERTS: Final = _counter(
    "llm_budget_alerts_total",
    "Budget alert thresholds crossed, by period.",
    ("period",),
)
_BUDGET_DEGRADED: Final = _counter(
    "llm_budget_degraded_total",
    "Budget operations that ran without a Redis backend.",
)

# Keys: 1 = daily counter, 2 = monthly counter.
# Args: 1 = estimate units, 2 = daily limit units (-1 = none),
#       3 = monthly limit units (-1 = none), 4 = daily TTL ms,
#       5 = monthly TTL ms.
#
# Reply (nine integers):
#   allowed, period(0/1/2), limit, spent, remaining,
#   day_before, day_after, month_before, month_after
# The *_before/*_after pair lets Python emit the alert only on the crossing.
_RESERVE_SCRIPT: Final = """
local estimate = tonumber(ARGV[1])
local day_limit = tonumber(ARGV[2])
local month_limit = tonumber(ARGV[3])
local day_ttl = tonumber(ARGV[4])
local month_ttl = tonumber(ARGV[5])

local day_before = tonumber(redis.call('GET', KEYS[1]) or '0')
local month_before = tonumber(redis.call('GET', KEYS[2]) or '0')

local day_ok = day_limit < 0 or day_before + estimate <= day_limit
local month_ok = month_limit < 0 or month_before + estimate <= month_limit

if not (day_ok and month_ok) then
  if not day_ok then
    return {0, 1, day_limit, day_before, math.max(0, day_limit - day_before),
            day_before, day_before, month_before, month_before}
  end
  return {0, 2, month_limit, month_before, math.max(0, month_limit - month_before),
          day_before, day_before, month_before, month_before}
end

-- Both fit: charge both periods atomically.
local day_after = redis.call('INCRBY', KEYS[1], estimate)
redis.call('PEXPIRE', KEYS[1], day_ttl)
local month_after = redis.call('INCRBY', KEYS[2], estimate)
redis.call('PEXPIRE', KEYS[2], month_ttl)

-- Report the configured period closest to its cap.
local period = 0
local limit = 0
local spent = 0
local remaining = 0

if day_limit >= 0 then
  local day_remaining = day_limit - day_after
  if day_remaining < 0 then day_remaining = 0 end
  local day_ratio = 0
  if day_limit > 0 then day_ratio = day_remaining / day_limit end
  period = 1
  limit = day_limit
  spent = day_after
  remaining = day_remaining

  if month_limit >= 0 then
    local month_remaining = month_limit - month_after
    if month_remaining < 0 then month_remaining = 0 end
    local month_ratio = 0
    if month_limit > 0 then month_ratio = month_remaining / month_limit end
    if month_ratio < day_ratio then
      period = 2
      limit = month_limit
      spent = month_after
      remaining = month_remaining
    end
  end
elseif month_limit >= 0 then
  local month_remaining = month_limit - month_after
  if month_remaining < 0 then month_remaining = 0 end
  period = 2
  limit = month_limit
  spent = month_after
  remaining = month_remaining
end

return {1, period, limit, spent, remaining,
        day_before, day_after, month_before, month_after}
"""

# Keys: 1 = daily counter, 2 = monthly counter.
# Args: 1 = signed delta units, 2 = daily TTL ms, 3 = monthly TTL ms.
_ADJUST_SCRIPT: Final = """
local delta = tonumber(ARGV[1])
local day_ttl = tonumber(ARGV[2])
local month_ttl = tonumber(ARGV[3])

local day = redis.call('INCRBY', KEYS[1], delta)
if day < 0 then
  day = 0
  redis.call('SET', KEYS[1], 0)
end
redis.call('PEXPIRE', KEYS[1], day_ttl)

local month = redis.call('INCRBY', KEYS[2], delta)
if month < 0 then
  month = 0
  redis.call('SET', KEYS[2], 0)
end
redis.call('PEXPIRE', KEYS[2], month_ttl)

return {day, month}
"""


@dataclass(slots=True)
class BudgetDecision:
    """Outcome of one reservation check.

    ``period`` identifies the controlling cap: the cap that denied the
    reservation, or the configured cap closest to exhaustion when allowed.
    ``limit_usd``, ``spent_usd`` and ``remaining_usd`` describe that period.
    ``degraded`` is true when Redis was unavailable.
    """

    allowed: bool
    period: Period | None = None
    limit_usd: Decimal | None = None
    spent_usd: Decimal | None = None
    remaining_usd: Decimal | None = None
    reason: Literal["budget_exceeded"] | None = None
    degraded: bool = False


def resolve_budget_limits(
    budget_usd: Decimal | None,
    *,
    default_daily_usd: Decimal | None,
    default_monthly_usd: Decimal | None = None,
) -> tuple[Decimal | None, Decimal | None]:
    """Map a gateway API key's ``budget_usd`` to ``(daily, monthly)`` caps.

    The per-key ``budget_usd`` column is the **monthly** cap.  It replaces the
    configured default monthly cap; when it is ``None`` the default applies.
    The daily cap always comes from the defaults, because the key row has no
    separate daily column.  Both values are validated as non-negative money.
    """
    daily = _coerce_money(default_daily_usd, name="default_daily_usd")
    monthly = _coerce_money(
        budget_usd if budget_usd is not None else default_monthly_usd,
        name="monthly_usd",
    )
    return daily, monthly


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _as_utc(moment: datetime) -> datetime:
    """Normalise an injected clock value to an aware UTC datetime."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _coerce_money(
    value: Decimal | int | float | None,
    *,
    name: str,
    allow_negative: bool = False,
) -> Decimal | None:
    """Convert ``value`` to a finite ``Decimal`` with an optional sign check."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must not be a boolean")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, (int, float)):
        result = Decimal(str(value))
    else:
        raise TypeError(f"{name} must be a Decimal, int, float or None")

    if not result.is_finite():
        raise ValueError(f"{name} must be finite")
    if not allow_negative and result < 0:
        raise ValueError(f"{name} must not be negative")
    return result


def _to_units(value: Decimal) -> int:
    """Convert USD to integer 1e-8 units, rounding half up."""
    return int((value * _USD_SCALE).to_integral_value(rounding=ROUND_HALF_UP))


def _from_units(units: int) -> Decimal:
    """Convert integer 1e-8 units back to an exact USD Decimal."""
    return (Decimal(units) / _USD_SCALE).quantize(Decimal("0.00000001"))


def _alert_units(limit_units: int, fraction: Decimal) -> int:
    """Return the integer unit threshold at which an alert fires."""
    return int((Decimal(limit_units) * fraction).to_integral_value(rounding=ROUND_CEILING))


def _end_of_day(now: datetime) -> datetime:
    return datetime(now.year, now.month, now.day, tzinfo=UTC) + timedelta(days=1)


def _end_of_month(now: datetime) -> datetime:
    if now.month == 12:
        return datetime(now.year + 1, 1, 1, tzinfo=UTC)
    return datetime(now.year, now.month + 1, 1, tzinfo=UTC)


def _ttl_ms(target: datetime, now: datetime) -> int:
    """Milliseconds from ``now`` until ``target``, never zero."""
    return max(1, int((target - now).total_seconds() * 1000))


class BudgetManager:
    """Atomic daily/monthly spend caps with reservation support.

    ``clock`` returns an aware datetime and is injectable for deterministic
    TTLs.  ``redis=None`` means "no backend"; limited operations then fail
    according to ``fail_open`` and are marked degraded.
    """

    def __init__(
        self,
        redis: RedisLike | None,
        *,
        prefix: str = "gw:budget",
        default_daily_usd: Decimal | None = None,
        default_monthly_usd: Decimal | None = None,
        alert_fraction: float = 0.8,
        fail_open: bool = True,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        if not 0 < alert_fraction <= 1:
            raise ValueError("alert_fraction must be in (0, 1]")

        self._redis = redis
        self._prefix = prefix.rstrip(":")
        self._default_daily_usd = _coerce_money(default_daily_usd, name="default_daily_usd")
        self._default_monthly_usd = _coerce_money(
            default_monthly_usd,
            name="default_monthly_usd",
        )
        self._alert_fraction = Decimal(str(alert_fraction))
        self._fail_open = fail_open
        self._clock = clock

    async def reserve(
        self,
        key_id: str,
        estimated_usd: Decimal,
        *,
        daily_usd: Decimal | None = None,
        monthly_usd: Decimal | None = None,
    ) -> BudgetDecision:
        """Atomically check both caps and reserve ``estimated_usd`` if both fit.

        Explicit ``daily_usd``/``monthly_usd`` override the defaults for this
        call; the chat endpoint passes ``monthly_usd=principal.budget_usd``.
        When neither cap is configured nothing is reserved and the call never
        touches Redis.
        """
        estimate = _coerce_money(estimated_usd, name="estimated_usd")
        if estimate is None:  # pragma: no cover - the argument is not optional
            estimate = Decimal("0")

        day_limit = _coerce_money(
            daily_usd if daily_usd is not None else self._default_daily_usd,
            name="daily_usd",
        )
        month_limit = _coerce_money(
            monthly_usd if monthly_usd is not None else self._default_monthly_usd,
            name="monthly_usd",
        )

        if day_limit is None and month_limit is None:
            return BudgetDecision(allowed=True)

        if self._redis is None:
            return self._degraded("redis_unavailable")

        now = _as_utc(self._clock())
        day_key, month_key = self._period_keys(key_id, now)
        estimate_units = _to_units(estimate)
        day_limit_units = _to_units(day_limit) if day_limit is not None else -1
        month_limit_units = _to_units(month_limit) if month_limit is not None else -1

        try:
            reply = await self._redis.eval(
                _RESERVE_SCRIPT,
                2,
                day_key,
                month_key,
                str(estimate_units),
                str(day_limit_units),
                str(month_limit_units),
                str(_ttl_ms(_end_of_day(now), now)),
                str(_ttl_ms(_end_of_month(now), now)),
            )
        except Exception as exc:
            return self._degraded(type(exc).__name__)

        values = [int(cast(int, value)) for value in reply]
        allowed = values[0] == 1
        period_code = values[1]
        limit_units = values[2]
        spent_units = values[3]
        remaining_units = values[4]

        if not allowed:
            period: Period | None = "day" if period_code == 1 else "month"
            _BUDGET_DENIALS.labels(period=period).inc()
            return BudgetDecision(
                allowed=False,
                period=period,
                limit_usd=_from_units(limit_units),
                spent_usd=_from_units(spent_units),
                remaining_usd=_from_units(max(0, remaining_units)),
                reason="budget_exceeded",
            )

        self._record_alerts(
            day_limit_units,
            month_limit_units,
            day_before=values[5],
            day_after=values[6],
            month_before=values[7],
            month_after=values[8],
        )

        period = None
        if period_code == 1:
            period = "day"
        elif period_code == 2:
            period = "month"

        return BudgetDecision(
            allowed=True,
            period=period,
            limit_usd=_from_units(limit_units) if period is not None else None,
            spent_usd=_from_units(spent_units) if period is not None else None,
            remaining_usd=_from_units(max(0, remaining_units)) if period is not None else None,
        )

    async def adjust(self, key_id: str, delta_usd: Decimal) -> None:
        """Apply ``actual - estimated`` to both counters after a call.

        The delta may be negative.  Counters are clamped at zero so a release
        racing with another adjustment cannot drive spend below zero.
        """
        delta = _coerce_money(delta_usd, name="delta_usd", allow_negative=True)
        if delta is None or delta == 0:
            return
        if self._redis is None:
            self._note_degraded("redis_unavailable")
            return

        now = _as_utc(self._clock())
        day_key, month_key = self._period_keys(key_id, now)
        try:
            await self._redis.eval(
                _ADJUST_SCRIPT,
                2,
                day_key,
                month_key,
                str(_to_units(delta)),
                str(_ttl_ms(_end_of_day(now), now)),
                str(_ttl_ms(_end_of_month(now), now)),
            )
        except Exception as exc:
            self._note_degraded(type(exc).__name__)

    async def release(self, key_id: str, estimated_usd: Decimal) -> None:
        """Refund ``estimated_usd`` after a failed provider call."""
        estimate = _coerce_money(estimated_usd, name="estimated_usd")
        if estimate is None or estimate == 0:
            return
        await self.adjust(key_id, -estimate)

    async def reconcile(
        self,
        key_id: str,
        actual_spend_usd: Decimal,
        *,
        period: Period = "day",
    ) -> None:
        """Overwrite one period's counter with the authoritative spend.

        A scheduled job sums ``request_logs`` for the key and calls this so
        counters recover after a Redis restart or a dropped adjustment.
        """
        if period not in ("day", "month"):
            raise ValueError("period must be 'day' or 'month'")

        actual = _coerce_money(actual_spend_usd, name="actual_spend_usd")
        if actual is None:
            return
        if self._redis is None:
            self._note_degraded("redis_unavailable")
            return

        now = _as_utc(self._clock())
        key = self._period_key(key_id, now, period)
        target = _end_of_day(now) if period == "day" else _end_of_month(now)
        try:
            await self._redis.set(key, str(_to_units(actual)), px=_ttl_ms(target, now))
        except Exception as exc:
            self._note_degraded(type(exc).__name__)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _period_keys(self, key_id: str, now: datetime) -> tuple[str, str]:
        return (
            self._period_key(key_id, now, "day"),
            self._period_key(key_id, now, "month"),
        )

    def _period_key(self, key_id: str, now: datetime, period: Period) -> str:
        suffix = now.strftime("%Y%m%d") if period == "day" else now.strftime("%Y%m")
        return redis_key(self._prefix, key_id, period, suffix)

    def _record_alerts(
        self,
        day_limit_units: int,
        month_limit_units: int,
        *,
        day_before: int,
        day_after: int,
        month_before: int,
        month_after: int,
    ) -> None:
        """Emit one alert per period only when the threshold is first crossed."""
        if day_limit_units > 0:
            threshold = _alert_units(day_limit_units, self._alert_fraction)
            if day_before < threshold <= day_after:
                _BUDGET_ALERTS.labels(period="day").inc()
        if month_limit_units > 0:
            threshold = _alert_units(month_limit_units, self._alert_fraction)
            if month_before < threshold <= month_after:
                _BUDGET_ALERTS.labels(period="month").inc()

    def _degraded(self, error: str) -> BudgetDecision:
        """Decide without Redis, honouring ``fail_open``, and record metrics."""
        self._note_degraded(error)
        return BudgetDecision(allowed=self._fail_open, degraded=True)

    def _note_degraded(self, error: str) -> None:
        _BUDGET_DEGRADED.inc()
        logger.warning(
            "budget_degraded",
            error=error,
            fail_open=self._fail_open,
        )

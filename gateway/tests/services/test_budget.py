"""Tests for daily and monthly budget caps (GW-403)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from app.services.budget import (
    _BUDGET_ALERTS,
    _BUDGET_DEGRADED,
    _BUDGET_DENIALS,
    BudgetManager,
    resolve_budget_limits,
)

_USD = 100_000_000  # integer 1e-8 USD units per dollar


@dataclass
class FakeClock:
    """Fixed UTC clock; tests keep it constant unless they need TTL checks."""

    now: datetime = datetime(2026, 5, 15, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


@dataclass
class FakeRedis:
    """In-memory implementation of the reserve and adjust scripts."""

    fail: bool = False
    counters: dict[str, int] = field(default_factory=dict)
    expiry_ms: dict[str, int] = field(default_factory=dict)
    calls: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def eval(self, script: str, numkeys: int, *args: object) -> list[int]:
        del script
        if self.fail:
            raise ConnectionError("redis is down")

        self.calls += 1
        await asyncio.sleep(0)  # allow gathered reservations to interleave

        keys = [str(key) for key in args[:numkeys]]
        values = [int(str(value)) for value in args[numkeys:]]

        async with self._lock:
            if len(values) == 5:
                return self._reserve(keys, values)
            if len(values) == 3:
                return self._adjust(keys, values)
            raise AssertionError(f"unexpected script arguments: {values}")

    async def set(self, key: str, value: object, *, px: int | None = None) -> None:
        if self.fail:
            raise ConnectionError("redis is down")
        self.calls += 1
        await asyncio.sleep(0)
        async with self._lock:
            self.counters[str(key)] = int(str(value))
            if px is not None:
                self.expiry_ms[str(key)] = int(px)

    def _reserve(self, keys: list[str], values: list[int]) -> list[int]:
        estimate, day_limit, month_limit, day_ttl, month_ttl = values
        day_key, month_key = keys

        day_before = self.counters.get(day_key, 0)
        month_before = self.counters.get(month_key, 0)
        day_ok = day_limit < 0 or day_before + estimate <= day_limit
        month_ok = month_limit < 0 or month_before + estimate <= month_limit

        if not (day_ok and month_ok):
            if not day_ok:
                return [
                    0,
                    1,
                    day_limit,
                    day_before,
                    max(0, day_limit - day_before),
                    day_before,
                    day_before,
                    month_before,
                    month_before,
                ]
            return [
                0,
                2,
                month_limit,
                month_before,
                max(0, month_limit - month_before),
                day_before,
                day_before,
                month_before,
                month_before,
            ]

        day_after = day_before + estimate
        month_after = month_before + estimate
        self.counters[day_key] = day_after
        self.counters[month_key] = month_after
        self.expiry_ms[day_key] = day_ttl
        self.expiry_ms[month_key] = month_ttl

        period = 0
        limit = 0
        spent = 0
        remaining = 0

        if day_limit >= 0:
            day_remaining = max(0, day_limit - day_after)
            day_ratio = day_remaining / day_limit if day_limit > 0 else 0
            period = 1
            limit = day_limit
            spent = day_after
            remaining = day_remaining

            if month_limit >= 0:
                month_remaining = max(0, month_limit - month_after)
                month_ratio = month_remaining / month_limit if month_limit > 0 else 0
                if month_ratio < day_ratio:
                    period = 2
                    limit = month_limit
                    spent = month_after
                    remaining = month_remaining
        elif month_limit >= 0:
            month_remaining = max(0, month_limit - month_after)
            period = 2
            limit = month_limit
            spent = month_after
            remaining = month_remaining

        return [
            1,
            period,
            limit,
            spent,
            remaining,
            day_before,
            day_after,
            month_before,
            month_after,
        ]

    def _adjust(self, keys: list[str], values: list[int]) -> list[int]:
        delta, day_ttl, month_ttl = values
        day_key, month_key = keys

        day = max(0, self.counters.get(day_key, 0) + delta)
        month = max(0, self.counters.get(month_key, 0) + delta)
        self.counters[day_key] = day
        self.counters[month_key] = month
        self.expiry_ms[day_key] = day_ttl
        self.expiry_ms[month_key] = month_ttl
        return [day, month]


def _manager(
    backend: FakeRedis | None,
    *,
    clock: FakeClock | None = None,
    daily: Decimal | None = None,
    monthly: Decimal | None = None,
    alert_fraction: float = 0.8,
    fail_open: bool = True,
) -> BudgetManager:
    return BudgetManager(
        backend,
        default_daily_usd=daily,
        default_monthly_usd=monthly,
        alert_fraction=alert_fraction,
        fail_open=fail_open,
        clock=clock or FakeClock(),
    )


async def test_reserve_charges_both_counters() -> None:
    backend = FakeRedis()
    manager = _manager(backend, daily=Decimal("5"), monthly=Decimal("100"))

    decision = await manager.reserve("key", Decimal("1"))

    assert decision.allowed is True
    assert decision.period == "day"
    assert decision.limit_usd == Decimal("5")
    assert decision.spent_usd == Decimal("1")
    assert decision.remaining_usd == Decimal("4")
    assert decision.reason is None
    assert decision.degraded is False
    assert set(backend.counters.values()) == {_USD}


async def test_daily_cap_denies() -> None:
    backend = FakeRedis()
    manager = _manager(backend, daily=Decimal("1"))

    first = await manager.reserve("key", Decimal("0.6"))
    denied = await manager.reserve("key", Decimal("0.6"))

    assert first.allowed is True
    assert first.period == "day"
    assert denied.allowed is False
    assert denied.period == "day"
    assert denied.reason == "budget_exceeded"
    assert denied.limit_usd == Decimal("1")
    assert denied.spent_usd == Decimal("0.6")
    assert denied.remaining_usd == Decimal("0.4")


async def test_monthly_cap_denies() -> None:
    backend = FakeRedis()
    manager = _manager(backend, monthly=Decimal("1"))

    first = await manager.reserve("key", Decimal("0.5"))
    denied = await manager.reserve("key", Decimal("0.6"))

    assert first.allowed is True
    assert first.period == "month"
    assert denied.allowed is False
    assert denied.period == "month"
    assert denied.reason == "budget_exceeded"


async def test_no_configured_limit_skips_redis() -> None:
    backend = FakeRedis()
    manager = _manager(backend)

    decision = await manager.reserve("key", Decimal("10"))

    assert decision.allowed is True
    assert decision.period is None
    assert decision.limit_usd is None
    assert backend.calls == 0


async def test_parallel_reservations_cannot_overshoot() -> None:
    backend = FakeRedis()
    manager = _manager(backend, daily=Decimal("1"))

    decisions = await asyncio.gather(*(manager.reserve("key", Decimal("0.15")) for _ in range(20)))

    allowed = [decision for decision in decisions if decision.allowed]
    assert len(allowed) == 6  # 6 * 0.15 = 0.90; the seventh would exceed 1.00
    assert all(value <= _USD for value in backend.counters.values())
    assert max(backend.counters.values()) == 90_000_000


async def test_adjust_and_release_move_the_counters() -> None:
    backend = FakeRedis()
    manager = _manager(backend, daily=Decimal("5"), monthly=Decimal("100"))

    await manager.reserve("key", Decimal("0.5"))
    assert set(backend.counters.values()) == {50_000_000}

    # Actual cost was lower than the estimate.
    await manager.adjust("key", Decimal("-0.2"))
    assert set(backend.counters.values()) == {30_000_000}

    # A failed call refunds the whole estimate.
    await manager.release("key", Decimal("0.3"))
    assert set(backend.counters.values()) == {0}

    # A larger refund is clamped at zero instead of going negative.
    await manager.adjust("key", Decimal("-1"))
    assert set(backend.counters.values()) == {0}


async def test_reconcile_sets_the_authoritative_spend() -> None:
    backend = FakeRedis()
    manager = _manager(backend, daily=Decimal("1"))

    await manager.reconcile("key", Decimal("0.95"), period="day")

    assert len(backend.counters) == 1
    assert list(backend.counters.values()) == [95_000_000]
    assert backend.expiry_ms  # reconciliation keeps the period TTL

    denied = await manager.reserve("key", Decimal("0.1"))
    assert denied.allowed is False
    assert denied.period == "day"
    assert denied.spent_usd == Decimal("0.95")


async def test_reconcile_month_period() -> None:
    backend = FakeRedis()
    manager = _manager(backend, monthly=Decimal("1"))

    await manager.reconcile("key", Decimal("1.5"), period="month")
    denied = await manager.reserve("key", Decimal("0.1"))

    assert denied.allowed is False
    assert denied.period == "month"
    assert denied.spent_usd == Decimal("1.5")


async def test_alert_fires_once_on_threshold_crossing() -> None:
    backend = FakeRedis()
    manager = _manager(backend, daily=Decimal("1"), alert_fraction=0.8)
    before = _BUDGET_ALERTS.labels(period="day")._value.get()

    await manager.reserve("key", Decimal("0.5"))
    assert _BUDGET_ALERTS.labels(period="day")._value.get() == before

    await manager.reserve("key", Decimal("0.35"))  # 0.85 crosses 80%
    assert _BUDGET_ALERTS.labels(period="day")._value.get() == before + 1

    await manager.reserve("key", Decimal("0.10"))  # already above the threshold
    assert _BUDGET_ALERTS.labels(period="day")._value.get() == before + 1


async def test_denial_metric_is_emitted() -> None:
    backend = FakeRedis()
    manager = _manager(backend, daily=Decimal("1"))
    before = _BUDGET_DENIALS.labels(period="day")._value.get()

    await manager.reserve("key", Decimal("0.6"))
    denied = await manager.reserve("key", Decimal("0.6"))

    assert denied.allowed is False
    assert _BUDGET_DENIALS.labels(period="day")._value.get() == before + 1


async def test_redis_failure_fails_open_by_default() -> None:
    backend = FakeRedis(fail=True)
    degraded_before = _BUDGET_DEGRADED._value.get()
    manager = _manager(backend, daily=Decimal("1"))

    decision = await manager.reserve("key", Decimal("1"))

    assert decision.allowed is True
    assert decision.degraded is True
    assert decision.period is None
    assert _BUDGET_DEGRADED._value.get() == degraded_before + 1


async def test_redis_failure_fails_closed_when_configured() -> None:
    backend = FakeRedis(fail=True)
    manager = _manager(backend, daily=Decimal("1"), fail_open=False)

    decision = await manager.reserve("key", Decimal("1"))

    assert decision.allowed is False
    assert decision.degraded is True
    assert decision.reason is None


async def test_missing_redis_is_degraded() -> None:
    open_decision = await _manager(None, daily=Decimal("1")).reserve("key", Decimal("1"))
    closed_decision = await _manager(
        None,
        daily=Decimal("1"),
        fail_open=False,
    ).reserve("key", Decimal("1"))

    assert open_decision.allowed is True
    assert open_decision.degraded is True
    assert closed_decision.allowed is False
    assert closed_decision.degraded is True


async def test_reserve_uses_end_of_period_ttls() -> None:
    backend = FakeRedis()
    manager = _manager(
        backend,
        clock=FakeClock(),
        daily=Decimal("5"),
        monthly=Decimal("100"),
    )

    await manager.reserve("key", Decimal("1"))

    # 2026-05-15 12:00 UTC -> 12 hours to end of day, 16.5 days to June 1.
    assert sorted(backend.expiry_ms.values()) == [43_200_000, 1_425_600_000]


def test_resolve_budget_limits_maps_budget_usd_to_monthly() -> None:
    daily, monthly = resolve_budget_limits(
        Decimal("25"),
        default_daily_usd=Decimal("2"),
        default_monthly_usd=Decimal("100"),
    )
    assert (daily, monthly) == (Decimal("2"), Decimal("25"))

    daily, monthly = resolve_budget_limits(
        None,
        default_daily_usd=Decimal("2"),
        default_monthly_usd=Decimal("100"),
    )
    assert (daily, monthly) == (Decimal("2"), Decimal("100"))

    daily, monthly = resolve_budget_limits(None, default_daily_usd=Decimal("2"))
    assert daily == Decimal("2")
    assert monthly is None


@pytest.mark.parametrize("fraction", [0, -0.1, 1.5])
def test_alert_fraction_is_validated(fraction: float) -> None:
    with pytest.raises(ValueError):
        BudgetManager(None, alert_fraction=fraction)


async def test_negative_estimate_is_rejected() -> None:
    manager = _manager(FakeRedis(), daily=Decimal("1"))

    with pytest.raises(ValueError):
        await manager.reserve("key", Decimal("-0.01"))


async def test_negative_limit_is_rejected() -> None:
    manager = _manager(FakeRedis())

    with pytest.raises(ValueError):
        await manager.reserve("key", Decimal("1"), daily_usd=Decimal("-1"))


async def test_reconcile_period_is_validated() -> None:
    manager = _manager(FakeRedis())

    with pytest.raises(ValueError):
        await manager.reconcile("key", Decimal("1"), period="week")  # type: ignore[arg-type]

"""Tests for the database-backed pricing table (GW-205)."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.db.models import Model, ModelPricing
from app.db.repositories import (
    DatabasePricingTable,
    PricingNotLoadedError,
    seed_from_yaml,
)


def make_table(engine: AsyncEngine, *, ttl_s: float = 30.0) -> DatabasePricingTable:
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    return DatabasePricingTable(factory, ttl_s=ttl_s)


async def test_seed_pricing_is_idempotent_and_stores_decimals(
    session: AsyncSession,
) -> None:
    first = await seed_from_yaml(session)
    assert first.prices == 6

    second = await seed_from_yaml(session)
    assert second.prices == 0

    rows = (
        await session.execute(
            select(ModelPricing, Model)
            .join(Model, ModelPricing.model_id == Model.id)
            .where(Model.model_name == "gpt-4o")
            .order_by(ModelPricing.effective_from)
        )
    ).all()
    assert len(rows) == 2

    historical, current = rows[0][0], rows[1][0]
    assert isinstance(historical.input_price_per_1m, Decimal)
    assert historical.input_price_per_1m == Decimal("5.00")
    assert historical.output_price_per_1m == Decimal("15.00")
    assert historical.cached_input_price_per_1m == Decimal("2.50")
    assert current.input_price_per_1m == Decimal("2.50")
    assert current.output_price_per_1m == Decimal("10.00")


async def test_historical_price_lookup_by_id_and_alias(
    session: AsyncSession, engine: AsyncEngine
) -> None:
    await seed_from_yaml(session)
    table = make_table(engine)
    await table.refresh()

    before_any_price = datetime(2024, 1, 1, tzinfo=UTC)
    between = datetime(2024, 6, 1, tzinfo=UTC)
    on_change = datetime(2024, 8, 12, tzinfo=UTC)
    after = datetime(2024, 9, 1, tzinfo=UTC)

    assert table.price_for("gpt-4o", before_any_price) is None

    old = table.price_for("gpt-4o", between)
    assert old is not None
    assert old.input_per_1m == Decimal("5.00")
    assert old.output_per_1m == Decimal("15.00")

    boundary = table.price_for("gpt-4o", on_change)
    assert boundary is not None
    assert boundary.input_per_1m == Decimal("2.50")

    new = table.price_for("gpt-4o", after)
    assert new is not None
    assert new.input_per_1m == Decimal("2.50")
    assert new.output_per_1m == Decimal("10.00")
    assert new.effective_from == datetime(2024, 8, 12, tzinfo=UTC)

    alias_old = table.price_for("gpt-4o-latest", between)
    assert alias_old is not None
    assert alias_old.input_per_1m == Decimal("5.00")

    naive = table.price_for("gpt-4o", datetime(2024, 6, 1))
    assert naive is not None
    assert naive.input_per_1m == Decimal("5.00")

    assert table.price_for("does-not-exist", after) is None


async def test_sync_lookup_requires_a_snapshot(engine: AsyncEngine) -> None:
    table = make_table(engine)

    try:
        table.price_for("gpt-4o", datetime.now(UTC))
    except PricingNotLoadedError:
        pass
    else:  # pragma: no cover - failure path
        raise AssertionError("price lookup before refresh must raise")

    table.invalidate()
    try:
        table.price_for("gpt-4o", datetime.now(UTC))
    except PricingNotLoadedError:
        pass
    else:  # pragma: no cover - failure path
        raise AssertionError("invalidate must drop the snapshot")


async def test_invalidate_reloads_new_prices(session: AsyncSession, engine: AsyncEngine) -> None:
    await seed_from_yaml(session)
    table = make_table(engine)
    await table.refresh()

    model = await session.scalar(select(Model).where(Model.model_name == "gpt-4o-mini"))
    assert model is not None
    session.add(
        ModelPricing(
            model_id=model.id,
            input_price_per_1m=Decimal("0.20"),
            output_price_per_1m=Decimal("0.80"),
            effective_from=datetime(2025, 1, 1, tzinfo=UTC),
        )
    )
    await session.commit()

    moment = datetime(2025, 6, 1, tzinfo=UTC)
    cached = table.price_for("gpt-4o-mini", moment)
    assert cached is not None
    assert cached.input_per_1m == Decimal("0.15")

    table.invalidate()
    try:
        table.price_for("gpt-4o-mini", moment)
    except PricingNotLoadedError:
        pass
    else:  # pragma: no cover - failure path
        raise AssertionError("invalidate must drop the snapshot")

    await table.refresh()
    reloaded = table.price_for("gpt-4o-mini", moment)
    assert reloaded is not None
    assert reloaded.input_per_1m == Decimal("0.20")
    assert reloaded.output_per_1m == Decimal("0.80")


async def test_ensure_loaded_refreshes_after_ttl(
    session: AsyncSession, engine: AsyncEngine
) -> None:
    await seed_from_yaml(session)
    clock = [1_000.0]
    table = DatabasePricingTable(
        async_sessionmaker(engine, expire_on_commit=False, autoflush=False),
        ttl_s=10.0,
        clock=lambda: clock[0],
    )

    moment = datetime(2025, 6, 1, tzinfo=UTC)
    await table.ensure_loaded()
    initial = table.price_for("gemini-2.0-flash", moment)
    assert initial is not None
    assert initial.input_per_1m == Decimal("0.10")

    model = await session.scalar(select(Model).where(Model.model_name == "gemini-2.0-flash"))
    assert model is not None
    session.add(
        ModelPricing(
            model_id=model.id,
            input_price_per_1m=Decimal("0.30"),
            output_price_per_1m=Decimal("1.20"),
            effective_from=datetime(2025, 1, 1, tzinfo=UTC),
        )
    )
    await session.commit()

    clock[0] += 5.0
    await table.ensure_loaded()
    stale = table.price_for("gemini-2.0-flash", moment)
    assert stale is not None
    assert stale.input_per_1m == Decimal("0.10")

    clock[0] += 6.0
    await table.ensure_loaded()
    refreshed = table.price_for("gemini-2.0-flash", moment)
    assert refreshed is not None
    assert refreshed.input_per_1m == Decimal("0.30")

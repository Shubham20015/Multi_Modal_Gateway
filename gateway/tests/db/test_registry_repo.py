"""Tests for the database-backed model registry (GW-205)."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.db.models import Model, ModelPricing, Provider
from app.db.repositories import (
    DatabaseModelRegistry,
    RegistryNotLoadedError,
    SeedResult,
    seed_from_yaml,
)


def make_registry(engine: AsyncEngine, *, ttl_s: float = 30.0) -> DatabaseModelRegistry:
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    return DatabaseModelRegistry(factory, ttl_s=ttl_s)


async def test_seed_from_yaml_is_idempotent(session: AsyncSession) -> None:
    first = await seed_from_yaml(session)
    assert first == SeedResult(providers=3, models=5, prices=6)

    second = await seed_from_yaml(session)
    assert second == SeedResult(providers=0, models=0, prices=0)

    providers = (await session.scalars(select(Provider))).all()
    models = (await session.scalars(select(Model))).all()
    prices = await session.scalar(select(func.count()).select_from(ModelPricing))
    assert {provider.name for provider in providers} == {"openai", "anthropic", "gemini"}
    assert {model.model_name for model in models} == {
        "gpt-4o",
        "gpt-4o-mini",
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        "gemini-2.0-flash",
    }
    assert prices == 6


async def test_registry_resolves_aliases_and_filters(
    session: AsyncSession, engine: AsyncEngine
) -> None:
    await seed_from_yaml(session)
    registry = make_registry(engine)
    await registry.refresh()

    assert len(registry.list()) == 5

    gpt = registry.get("gpt-4o")
    assert gpt.id == "gpt-4o"
    assert gpt.alias == "gpt-4o-latest"
    assert gpt.provider == "openai"
    assert gpt.upstream_name == "gpt-4o"
    assert gpt.capabilities == frozenset({"vision", "tools", "json_mode", "streaming"})

    claude = registry.get("claude-sonnet")
    assert claude.id == "claude-3-5-sonnet-20241022"
    assert claude.alias == "claude-sonnet"
    assert claude.provider == "anthropic"
    assert claude.context_window == 200_000

    assert {model.id for model in registry.filter(capability="vision")} == {
        "gpt-4o",
        "claude-3-5-sonnet-20241022",
        "gemini-2.0-flash",
    }
    assert [model.id for model in registry.filter(modality="audio")] == ["gemini-2.0-flash"]
    assert {model.id for model in registry.filter(provider="openai")} == {
        "gpt-4o",
        "gpt-4o-mini",
    }
    assert {model.id for model in registry.filter(min_context=200_000)} == {
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        "gemini-2.0-flash",
    }

    assert registry.filter(capability="vision", provider="anthropic")[0].id == (
        "claude-3-5-sonnet-20241022"
    )


async def test_disabled_models_and_providers_disappear(
    session: AsyncSession, engine: AsyncEngine
) -> None:
    await seed_from_yaml(session)
    registry = make_registry(engine)
    await registry.refresh()

    model = await session.scalar(select(Model).where(Model.model_name == "gpt-4o-mini"))
    assert model is not None
    model.enabled = False
    await session.commit()

    await registry.refresh()
    assert len(registry.list()) == 4
    assert "gpt-4o-mini" not in {info.id for info in registry.list()}
    try:
        registry.get("gpt-4o-mini")
    except KeyError as exc:
        assert exc.args == ("gpt-4o-mini",)
    else:  # pragma: no cover - failure path
        raise AssertionError("disabled model must not resolve")

    provider = await session.scalar(select(Provider).where(Provider.name == "anthropic"))
    assert provider is not None
    provider.enabled = False
    await session.commit()

    await registry.refresh()
    assert {info.provider for info in registry.list()} == {"openai", "gemini"}
    assert not registry.filter(provider="anthropic")


async def test_sync_methods_require_a_snapshot(session: AsyncSession, engine: AsyncEngine) -> None:
    await seed_from_yaml(session)
    registry = make_registry(engine)

    for call in (
        lambda: registry.list(),
        lambda: registry.get("gpt-4o"),
        lambda: registry.filter(capability="vision"),
    ):
        try:
            call()
        except RegistryNotLoadedError:
            pass
        else:  # pragma: no cover - failure path
            raise AssertionError("sync access before refresh must raise")

    await registry.refresh()
    assert registry.list()
    registry.invalidate()
    try:
        registry.list()
    except RegistryNotLoadedError:
        pass
    else:  # pragma: no cover - failure path
        raise AssertionError("invalidate must drop the snapshot")


async def test_ensure_loaded_respects_ttl_and_invalidate(
    session: AsyncSession, engine: AsyncEngine
) -> None:
    await seed_from_yaml(session)
    clock = [1_000.0]
    registry = DatabaseModelRegistry(
        async_sessionmaker(engine, expire_on_commit=False, autoflush=False),
        ttl_s=10.0,
        clock=lambda: clock[0],
    )

    await registry.ensure_loaded()
    assert len(registry.list()) == 5

    model = await session.scalar(select(Model).where(Model.model_name == "gpt-4o"))
    assert model is not None
    model.enabled = False
    await session.commit()

    clock[0] += 5.0
    await registry.ensure_loaded()
    assert len(registry.list()) == 5

    clock[0] += 6.0
    await registry.ensure_loaded()
    assert len(registry.list()) == 4

    registry.invalidate()
    try:
        registry.list()
    except RegistryNotLoadedError:
        pass
    else:  # pragma: no cover - failure path
        raise AssertionError("invalidate must drop the snapshot")

    await registry.ensure_loaded()
    assert "gpt-4o" not in {info.id for info in registry.list()}

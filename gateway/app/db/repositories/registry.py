"""Database-backed model registry (GW-205).

The :class:`~app.core.interfaces.ModelRegistry` protocol is synchronous, so
:class:`DatabaseModelRegistry` serves reads from a cached snapshot that is
refreshed asynchronously from Postgres. The router never awaits in its hot
path; wiring code calls ``ensure_loaded`` at startup or before planning.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.interfaces import ModelInfo, ModelRegistry
from app.db.models import Model, Provider
from app.db.repositories.pricing import DEFAULT_PRICING_PATH, seed_pricing
from app.routing.registry_static import DEFAULT_MODELS_PATH, StaticModelRegistry

__all__ = [
    "DEFAULT_MODELS_PATH",
    "DatabaseModelRegistry",
    "RegistryNotLoadedError",
    "SeedResult",
    "seed_from_yaml",
]


class RegistryNotLoadedError(RuntimeError):
    """Raised when a synchronous registry read runs before a snapshot loads."""

    def __init__(self) -> None:
        super().__init__(
            "Model registry is not loaded; call ``await ensure_loaded()`` or "
            "``await refresh()`` first."
        )


@dataclass(frozen=True)
class SeedResult:
    """Rows created by :func:`seed_from_yaml`."""

    providers: int
    models: int
    prices: int


class DatabaseModelRegistry(ModelRegistry):
    """An async-refreshed, in-memory view of enabled models in Postgres.

    ``refresh`` joins models to providers so a disabled provider immediately
    hides all of its models. The synchronous protocol methods only read the
    snapshot and raise :class:`RegistryNotLoadedError` when it is empty.
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        ttl_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_s < 0:
            raise ValueError("ttl_s must be non-negative")
        self._session_factory = session_factory
        self._ttl_s = ttl_s
        self._clock = clock
        self._snapshot: tuple[ModelInfo, ...] | None = None
        self._by_id: dict[str, ModelInfo] = {}
        self._by_alias: dict[str, ModelInfo] = {}
        self._loaded_at = 0.0

    def __repr__(self) -> str:
        state = "loaded" if self._snapshot is not None else "empty"
        return f"{type(self).__name__}(state={state}, ttl_s={self._ttl_s!r})"

    async def refresh(self) -> None:
        """Rebuild the snapshot from enabled models on enabled providers."""
        statement = (
            select(Model, Provider)
            .join(Provider, Model.provider_id == Provider.id)
            .where(Model.enabled.is_(True), Provider.enabled.is_(True))
            .order_by(Provider.name, Model.model_name)
        )
        async with self._session_factory() as session:
            rows = (await session.execute(statement)).all()

        models: list[ModelInfo] = []
        by_id: dict[str, ModelInfo] = {}
        by_alias: dict[str, ModelInfo] = {}
        for model, provider in rows:
            info = ModelInfo(
                id=model.model_name,
                alias=model.alias or model.model_name,
                provider=provider.name,
                upstream_name=model.model_name,
                capabilities=frozenset(model.capabilities),
                input_modalities=frozenset(model.input_modalities),
                context_window=model.context_window,
                max_output_tokens=model.max_output_tokens,
                enabled=model.enabled,
            )
            models.append(info)
            by_id.setdefault(info.id, info)
            if info.alias != info.id:
                by_alias.setdefault(info.alias, info)

        self._snapshot = tuple(models)
        self._by_id = by_id
        self._by_alias = by_alias
        self._loaded_at = self._clock()

    async def ensure_loaded(self) -> None:
        """Refresh the snapshot when it is missing or older than ``ttl_s``."""
        if self._snapshot is None or self._clock() - self._loaded_at >= self._ttl_s:
            await self.refresh()

    def get(self, model: str) -> ModelInfo:
        """Resolve an id or alias; raise ``KeyError`` when unknown."""
        self._require_snapshot()
        info = self._by_id.get(model)
        if info is not None:
            return info
        alias_match = self._by_alias.get(model)
        if alias_match is None:
            raise KeyError(model)
        return alias_match

    def list(self) -> Sequence[ModelInfo]:
        """Return every enabled model in provider/name order."""
        return self._require_snapshot()

    def filter(
        self,
        *,
        capability: str | None = None,
        modality: str | None = None,
        min_context: int | None = None,
        provider: str | None = None,
    ) -> Sequence[ModelInfo]:
        """Return enabled models matching every provided constraint."""
        result = list(self._require_snapshot())
        if capability is not None:
            result = [model for model in result if model.supports(capability)]
        if modality is not None:
            result = [model for model in result if modality in model.input_modalities]
        if min_context is not None:
            result = [model for model in result if model.context_window >= min_context]
        if provider is not None:
            result = [model for model in result if model.provider == provider]
        return result

    def invalidate(self) -> None:
        """Drop the snapshot so the next ``ensure_loaded`` reloads from the DB."""
        self._snapshot = None
        self._by_id = {}
        self._by_alias = {}
        self._loaded_at = 0.0

    def _require_snapshot(self) -> tuple[ModelInfo, ...]:
        if self._snapshot is None:
            raise RegistryNotLoadedError()
        return self._snapshot


async def seed_from_yaml(
    session: AsyncSession,
    *,
    models_path: str | Path = DEFAULT_MODELS_PATH,
    pricing_path: str | Path = DEFAULT_PRICING_PATH,
) -> SeedResult:
    """Seed providers, models and prices from the YAML catalogues.

    The seed is idempotent: existing providers are reused, models are matched on
    ``(provider, upstream name)`` and prices on ``(model, effective_from)``.
    Returns the number of rows created per table and commits the session.
    """
    entries = StaticModelRegistry(models_path).list()

    providers = {provider.name: provider for provider in (await session.scalars(select(Provider)))}
    providers_created = 0
    for entry in entries:
        if entry.provider in providers:
            continue
        provider = Provider(name=entry.provider, type=entry.provider, enabled=True)
        session.add(provider)
        await session.flush()
        providers[entry.provider] = provider
        providers_created += 1

    existing = {
        (model.provider_id, model.model_name) for model in (await session.scalars(select(Model)))
    }
    models_created = 0
    for entry in entries:
        provider = providers[entry.provider]
        if (provider.id, entry.upstream_name) in existing:
            continue
        alias = entry.alias if entry.alias != entry.upstream_name else None
        session.add(
            Model(
                provider_id=provider.id,
                model_name=entry.upstream_name,
                alias=alias,
                capabilities=sorted(entry.capabilities),
                input_modalities=sorted(entry.input_modalities),
                context_window=entry.context_window,
                max_output_tokens=entry.max_output_tokens,
                enabled=entry.enabled,
            )
        )
        existing.add((provider.id, entry.upstream_name))
        models_created += 1

    await session.flush()
    prices_created = await seed_pricing(session, pricing_path=pricing_path)
    await session.commit()

    return SeedResult(
        providers=providers_created,
        models=models_created,
        prices=prices_created,
    )

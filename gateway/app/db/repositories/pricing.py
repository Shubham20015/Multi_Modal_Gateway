"""Database-backed pricing (GW-205).

:class:`DatabasePricingTable` keeps an in-memory snapshot of ``model_pricing``
rows so the synchronous :class:`~app.core.interfaces.PricingTable` protocol can
be served without touching the event loop. Callers refresh explicitly (via
``ensure_loaded``/``refresh``) and admin writes call ``invalidate``.

The module also seeds the YAML price list from ``config/pricing.yaml`` into the
database; seeding is idempotent on ``(model, effective_from)``.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Final

import yaml  # type: ignore[import-untyped]
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.interfaces import Price, PricingTable
from app.db.models import Model, ModelPricing

__all__ = [
    "DEFAULT_PRICING_PATH",
    "DatabasePricingTable",
    "PricingNotLoadedError",
    "load_pricing_yaml",
    "seed_pricing",
]

DEFAULT_PRICING_PATH: Final[Path] = Path(__file__).resolve().parents[3] / "config" / "pricing.yaml"

_EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)


class PricingNotLoadedError(RuntimeError):
    """Raised when a synchronous price lookup runs before the snapshot loads."""

    def __init__(self) -> None:
        super().__init__(
            "Pricing table is not loaded; call ``await ensure_loaded()`` or "
            "``await refresh()`` first."
        )


def _as_utc(value: datetime) -> datetime:
    """Return a timezone-aware UTC datetime, assuming UTC when naive."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _effective(price: Price) -> datetime:
    return _as_utc(price.effective_from) if price.effective_from is not None else _EPOCH


def _to_price(row: ModelPricing) -> Price:
    """Convert one ORM pricing row into the frozen interface ``Price``."""
    return Price(
        input_per_1m=row.input_price_per_1m,
        output_per_1m=row.output_price_per_1m,
        cached_input_per_1m=row.cached_input_price_per_1m,
        per_image_usd=row.per_image_usd,
        per_audio_second_usd=row.per_audio_second_usd,
        effective_from=_as_utc(row.effective_from),
    )


class DatabasePricingTable(PricingTable):
    """An async-refreshed, in-memory view of time-versioned database prices.

    The synchronous protocol methods only read the snapshot. They raise
    :class:`PricingNotLoadedError` until ``refresh()`` or ``ensure_loaded()``
    has populated it, so a missing startup refresh fails loudly instead of
    silently pricing every request as free.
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
        self._prices: dict[str, tuple[Price, ...]] | None = None
        self._loaded_at = 0.0

    def __repr__(self) -> str:
        state = "loaded" if self._prices is not None else "empty"
        return f"{type(self).__name__}(state={state}, ttl_s={self._ttl_s!r})"

    async def refresh(self) -> None:
        """Reload every price row from the database and rebuild the snapshot."""
        statement = select(ModelPricing, Model).join(Model, ModelPricing.model_id == Model.id)
        async with self._session_factory() as session:
            rows = (await session.execute(statement)).all()

        grouped: dict[str, list[Price]] = {}
        for pricing_row, model in rows:
            price = _to_price(pricing_row)
            keys = {model.model_name}
            if model.alias:
                keys.add(model.alias)
            for key in keys:
                grouped.setdefault(key, []).append(price)

        self._prices = {
            key: tuple(sorted(entries, key=_effective)) for key, entries in grouped.items()
        }
        self._loaded_at = self._clock()

    async def ensure_loaded(self) -> None:
        """Refresh the snapshot when it is missing or older than ``ttl_s``."""
        if self._prices is None or self._clock() - self._loaded_at >= self._ttl_s:
            await self.refresh()

    def invalidate(self) -> None:
        """Drop the snapshot so the next ``ensure_loaded`` reloads from the DB."""
        self._prices = None
        self._loaded_at = 0.0

    def price_for(self, model_id: str, at: datetime) -> Price | None:
        """Return the latest price whose ``effective_from`` is not after ``at``."""
        prices = self._require_prices()
        entries = prices.get(model_id)
        if not entries:
            return None

        moment = _as_utc(at)
        chosen: Price | None = None
        for price in entries:
            if _effective(price) <= moment:
                chosen = price
            else:
                break
        return chosen

    def _require_prices(self) -> dict[str, tuple[Price, ...]]:
        if self._prices is None:
            raise PricingNotLoadedError()
        return self._prices


def _as_mapping(value: object, *, context: str) -> dict[object, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{context}: expected a mapping, got {type(value).__name__}")
    result: dict[object, object] = {}
    for key, item in value.items():
        result[key] = item
    return result


def _to_decimal(value: object, *, name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name}: booleans are not valid decimals")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, float):
        result = Decimal(str(value))
    elif isinstance(value, str):
        try:
            result = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{name}: invalid decimal {value!r}") from exc
    else:
        raise ValueError(f"{name}: expected a number, got {type(value).__name__}")
    if not result.is_finite() or result < 0:
        raise ValueError(f"{name}: expected a finite non-negative decimal")
    return result


def _to_datetime(value: object, *, name: str) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, date):
        result = datetime(value.year, value.month, value.day, tzinfo=UTC)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{name}: effective_from must not be blank")
        try:
            result = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{name}: invalid ISO-8601 datetime {value!r}") from exc
    else:
        raise ValueError(
            f"{name}: expected an ISO-8601 datetime string, got {type(value).__name__}"
        )
    return _as_utc(result)


def _parse_price(value: object, *, context: str) -> Price:
    fields = _as_mapping(value, context=context)
    required = ("input_per_1m", "output_per_1m")
    for key in required:
        if key not in fields:
            raise ValueError(f"{context}: missing required field {key!r}")

    def optional_decimal(key: str) -> Decimal | None:
        raw = fields.get(key)
        if raw is None:
            return None
        return _to_decimal(raw, name=f"{context}.{key}")

    effective_raw = fields.get("effective_from")
    effective_from = (
        None
        if effective_raw is None
        else _to_datetime(effective_raw, name=f"{context}.effective_from")
    )
    return Price(
        input_per_1m=_to_decimal(fields["input_per_1m"], name=f"{context}.input_per_1m"),
        output_per_1m=_to_decimal(fields["output_per_1m"], name=f"{context}.output_per_1m"),
        cached_input_per_1m=optional_decimal("cached_input_per_1m"),
        per_image_usd=optional_decimal("per_image_usd"),
        per_audio_second_usd=optional_decimal("per_audio_second_usd"),
        effective_from=effective_from,
    )


def load_pricing_yaml(path: str | Path) -> dict[str, tuple[Price, ...]]:
    """Parse and validate a pricing YAML file into ``Price`` entries per model."""
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read pricing config {config_path}: {exc}") from exc

    try:
        document: object = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {config_path}: {exc}") from exc

    root = _as_mapping(document, context=f"{config_path}: top level")
    raw_models = root.get("models", root)
    models = _as_mapping(raw_models, context=f"{config_path}: 'models'")
    if not models:
        raise ValueError(f"{config_path}: no models defined")

    parsed: dict[str, tuple[Price, ...]] = {}
    for model_key, entry in models.items():
        if not isinstance(model_key, str) or not model_key.strip():
            raise ValueError(f"{config_path}: model ids must be non-empty strings")
        entries = entry if isinstance(entry, list) else [entry]
        if not entries:
            raise ValueError(f"{config_path}: model {model_key!r} has no prices")
        prices = tuple(
            _parse_price(item, context=f"{config_path}: model {model_key!r} price #{index + 1}")
            for index, item in enumerate(entries)
        )
        parsed[model_key] = tuple(sorted(prices, key=_effective))
    return parsed


def _model_lookup(models: Sequence[Model]) -> dict[str, Model]:
    lookup: dict[str, Model] = {}
    for model in models:
        lookup[model.model_name] = model
        if model.alias and model.alias != model.model_name:
            lookup.setdefault(model.alias, model)
    return lookup


async def seed_pricing(
    session: AsyncSession,
    *,
    pricing_path: str | Path = DEFAULT_PRICING_PATH,
) -> int:
    """Insert missing YAML prices for models that already exist in the database.

    Prices are keyed by the model's canonical name and alias. Rows are matched
    on ``(model_id, effective_from)`` so running the seed twice inserts nothing.
    Returns the number of rows created and commits the session.
    """
    parsed = load_pricing_yaml(pricing_path)
    models = (await session.scalars(select(Model))).all()
    lookup = _model_lookup(models)

    rows = (await session.execute(select(ModelPricing.model_id, ModelPricing.effective_from))).all()
    existing: set[tuple[uuid.UUID, datetime]] = {
        (model_id, _as_utc(effective_from)) for model_id, effective_from in rows
    }

    created = 0
    for model_key, prices in parsed.items():
        model = lookup.get(model_key)
        if model is None:
            continue
        for price in prices:
            effective_from = _effective(price)
            marker = (model.id, effective_from)
            if marker in existing:
                continue
            session.add(
                ModelPricing(
                    model_id=model.id,
                    input_price_per_1m=price.input_per_1m,
                    output_price_per_1m=price.output_per_1m,
                    cached_input_price_per_1m=price.cached_input_per_1m,
                    per_image_usd=price.per_image_usd,
                    per_audio_second_usd=price.per_audio_second_usd,
                    effective_from=effective_from,
                )
            )
            existing.add(marker)
            created += 1

    await session.commit()
    return created

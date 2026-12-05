"""Cost calculation, pre-call estimation and the static pricing table.

All money is handled as :class:`~decimal.Decimal`. Components are quantized to
eight decimal places internally; callers may round further for display.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from app.core.interfaces import ModelInfo, Price
from app.schemas import Cost, UnifiedRequest, Usage
from app.services.tokens import estimate_prompt_tokens

__all__ = [
    "PricingConfigError",
    "StaticPricingTable",
    "calculate_cost",
    "estimate_cost",
]

_ZERO = Decimal("0")
_ONE_MILLION = Decimal(1_000_000)
_USD_QUANTUM = Decimal("0.00000001")
_EPOCH = datetime.min.replace(tzinfo=UTC)


class PricingConfigError(ValueError):
    """Raised when a pricing YAML file is missing, malformed or inconsistent."""


def _coerce_decimal(value: object, *, name: str) -> Decimal:
    """Convert a numeric value to a finite, non-negative ``Decimal``."""
    if isinstance(value, bool):
        raise ValueError(f"{name}: booleans are not valid decimals")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, float):
        # Never do arithmetic in binary float; stringify first so 0.1 stays 0.1.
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


def _money(value: Decimal) -> Decimal:
    """Quantize a monetary value to the gateway's eight-decimal precision."""
    return value.quantize(_USD_QUANTUM, rounding=ROUND_HALF_UP)


def calculate_cost(
    usage: Usage,
    price: Price,
    *,
    image_count: int = 0,
    audio_seconds: Decimal | int | float = _ZERO,
) -> Cost:
    """Return the cost of ``usage`` under ``price``.

    Token prices are USD per one million tokens. When ``usage`` reports cached
    input tokens, those tokens are charged at ``cached_input_per_1m`` (or the
    normal input price when no cached price is configured) and reported
    separately in ``cached_input_usd``. ``image_count`` and ``audio_seconds``
    add modality costs when the price defines them.
    """
    if image_count < 0:
        raise ValueError("image_count must be non-negative")
    seconds = _coerce_decimal(audio_seconds, name="audio_seconds")

    input_price = _coerce_decimal(price.input_per_1m, name="price.input_per_1m")
    output_price = _coerce_decimal(price.output_per_1m, name="price.output_per_1m")

    cached_tokens = usage.cached_input_tokens or 0
    cached_usd: Decimal | None = None
    if cached_tokens > 0:
        uncached_tokens = max(usage.input_tokens - cached_tokens, 0)
        cached_price = (
            _coerce_decimal(price.cached_input_per_1m, name="price.cached_input_per_1m")
            if price.cached_input_per_1m is not None
            else input_price
        )
        input_usd = _money(Decimal(uncached_tokens) * input_price / _ONE_MILLION)
        cached_usd = _money(Decimal(cached_tokens) * cached_price / _ONE_MILLION)
    else:
        input_usd = _money(Decimal(usage.input_tokens) * input_price / _ONE_MILLION)

    output_usd = _money(Decimal(usage.output_tokens) * output_price / _ONE_MILLION)

    image_usd: Decimal | None = None
    if image_count > 0 and price.per_image_usd is not None:
        image_price = _coerce_decimal(price.per_image_usd, name="price.per_image_usd")
        image_usd = _money(Decimal(image_count) * image_price)

    audio_usd: Decimal | None = None
    if seconds > 0 and price.per_audio_second_usd is not None:
        audio_price = _coerce_decimal(price.per_audio_second_usd, name="price.per_audio_second_usd")
        audio_usd = _money(seconds * audio_price)

    components = [input_usd, output_usd]
    if cached_usd is not None:
        components.append(cached_usd)
    if image_usd is not None:
        components.append(image_usd)
    if audio_usd is not None:
        components.append(audio_usd)
    total_usd = _money(sum(components, _ZERO))

    return Cost(
        input_usd=input_usd,
        output_usd=output_usd,
        total_usd=total_usd,
        cached_input_usd=cached_usd,
        image_usd=image_usd,
        audio_usd=audio_usd,
    )


def estimate_cost(
    request: UnifiedRequest,
    model_info: ModelInfo,
    price: Price,
    *,
    default_output_tokens: int = 512,
) -> Decimal:
    """Estimate a request's token cost before calling a provider.

    Input tokens come from :func:`app.services.tokens.estimate_prompt_tokens`.
    Output tokens are ``request.params.max_tokens`` when set, otherwise
    ``default_output_tokens``. ``model_info`` is accepted for symmetry with the
    routing call; the estimate itself is token based.
    """
    if default_output_tokens <= 0:
        raise ValueError("default_output_tokens must be positive")

    input_tokens = estimate_prompt_tokens(request)
    output_tokens = request.params.max_tokens or default_output_tokens
    input_price = _coerce_decimal(price.input_per_1m, name="price.input_per_1m")
    output_price = _coerce_decimal(price.output_per_1m, name="price.output_per_1m")

    total = (
        Decimal(input_tokens) * input_price + Decimal(output_tokens) * output_price
    ) / _ONE_MILLION
    return _money(total)


def _as_mapping(value: object, *, context: str) -> dict[object, object]:
    """Validate that ``value`` is a mapping and return a shallow copy."""
    if not isinstance(value, dict):
        raise PricingConfigError(f"{context}: expected a mapping, got {type(value).__name__}")
    result: dict[object, object] = {}
    for key, item in value.items():
        result[key] = item
    return result


def _required_decimal(fields: Mapping[object, object], key: str, context: str) -> Decimal:
    if key not in fields:
        raise PricingConfigError(f"{context}: missing required field {key!r}")
    try:
        return _coerce_decimal(fields[key], name=f"{context}.{key}")
    except ValueError as exc:
        raise PricingConfigError(str(exc)) from exc


def _optional_decimal(fields: Mapping[object, object], key: str, context: str) -> Decimal | None:
    value = fields.get(key)
    if value is None:
        return None
    try:
        return _coerce_decimal(value, name=f"{context}.{key}")
    except ValueError as exc:
        raise PricingConfigError(str(exc)) from exc


def _to_datetime(value: object, *, context: str) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, date):
        result = datetime(value.year, value.month, value.day, tzinfo=UTC)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise PricingConfigError(f"{context}: effective_from must not be blank")
        try:
            result = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise PricingConfigError(f"{context}: invalid ISO-8601 datetime {value!r}") from exc
    else:
        raise PricingConfigError(
            f"{context}: expected an ISO-8601 datetime string, got {type(value).__name__}"
        )

    if result.tzinfo is None:
        result = result.replace(tzinfo=UTC)
    return result.astimezone(UTC)


def _optional_datetime(fields: Mapping[object, object], key: str, context: str) -> datetime | None:
    value = fields.get(key)
    if value is None:
        return None
    return _to_datetime(value, context=f"{context}.{key}")


def _parse_price(value: object, *, context: str) -> Price:
    fields = _as_mapping(value, context=context)
    return Price(
        input_per_1m=_required_decimal(fields, "input_per_1m", context),
        output_per_1m=_required_decimal(fields, "output_per_1m", context),
        cached_input_per_1m=_optional_decimal(fields, "cached_input_per_1m", context),
        per_image_usd=_optional_decimal(fields, "per_image_usd", context),
        per_audio_second_usd=_optional_decimal(fields, "per_audio_second_usd", context),
        effective_from=_optional_datetime(fields, "effective_from", context),
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _price_sort_key(price: Price) -> datetime:
    if price.effective_from is None:
        return _EPOCH
    return _as_utc(price.effective_from)


def _load_yaml(path: Path) -> object:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PricingConfigError(f"cannot read pricing config {path}: {exc}") from exc

    try:
        data: object = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PricingConfigError(f"invalid YAML in {path}: {exc}") from exc
    return data


class StaticPricingTable:
    """In-memory :class:`~app.core.interfaces.PricingTable` loaded from YAML.

    The file is a mapping of model id to one price mapping or a list of price
    mappings. A top-level ``models:`` wrapper is also accepted. Every price
    needs ``input_per_1m`` and ``output_per_1m``; ``cached_input_per_1m``,
    ``per_image_usd``, ``per_audio_second_usd`` and ``effective_from`` are
    optional.
    """

    def __init__(
        self,
        prices: Mapping[str, Sequence[Price]],
        *,
        source: str | Path | None = None,
    ) -> None:
        self._source = Path(source) if source is not None else None
        self._prices: dict[str, tuple[Price, ...]] = {
            model_id: tuple(sorted(entries, key=_price_sort_key))
            for model_id, entries in prices.items()
        }

    def invalidate(self) -> None:
        """Reload the source YAML, when the table was loaded from a file."""
        if self._source is None:
            return
        self._prices = StaticPricingTable.load(self._source)._prices

    @classmethod
    def load(cls, path: str | Path) -> StaticPricingTable:
        """Load and validate a pricing YAML file."""
        config_path = Path(path)
        data = _load_yaml(config_path)
        root = _as_mapping(data, context=f"{config_path}: top level")
        models = _as_mapping(root.get("models", root), context=f"{config_path}: 'models'")
        if not models:
            raise PricingConfigError(f"{config_path}: no models defined")

        parsed: dict[str, list[Price]] = {}
        for model_key, entry in models.items():
            if not isinstance(model_key, str) or not model_key.strip():
                raise PricingConfigError(f"{config_path}: model ids must be non-empty strings")
            entries = entry if isinstance(entry, list) else [entry]
            if not entries:
                raise PricingConfigError(f"{config_path}: model {model_key!r} has no prices")
            parsed[model_key] = [
                _parse_price(
                    item,
                    context=f"{config_path}: model {model_key!r} price #{index + 1}",
                )
                for index, item in enumerate(entries)
            ]
        return cls(parsed, source=config_path)

    def price_for(self, model_id: str, at: datetime) -> Price | None:
        """Return the latest price whose ``effective_from`` is not after ``at``."""
        entries = self._prices.get(model_id)
        if entries is None:
            return None

        moment = _as_utc(at)
        chosen: Price | None = None
        for price in entries:
            if _price_sort_key(price) <= moment:
                chosen = price
            else:
                break
        return chosen

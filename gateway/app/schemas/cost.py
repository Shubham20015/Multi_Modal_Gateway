"""Cost model for a completed request."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field, PlainSerializer


def _zero() -> Decimal:
    return Decimal("0")


def _coerce_decimal(value: object) -> object:
    """Round float inputs to 8 decimal places to avoid binary noise."""
    if isinstance(value, float):
        return Decimal(str(round(value, 8)))
    return value


# Decimal internally (money math never uses float); serialized as a JSON number
# with 8-decimal internal precision.
Money = Annotated[
    Decimal,
    BeforeValidator(_coerce_decimal),
    Field(ge=0),
    PlainSerializer(lambda value: float(value), return_type=float, when_used="json"),
]


class Cost(BaseModel):
    """Monetary cost breakdown for a request, in US dollars.

    ``total_usd`` is expected to equal the sum of the components. The schema
    does not enforce the invariant so callers can round components for display.
    """

    input_usd: Money = Field(default_factory=_zero)
    output_usd: Money = Field(default_factory=_zero)
    total_usd: Money = Field(default_factory=_zero)
    cached_input_usd: Money | None = None
    image_usd: Money | None = None
    audio_usd: Money | None = None

"""Routing options for a unified request."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RoutingStrategy = Literal["explicit", "cheapest", "lowest_latency", "priority"]

ModelName = Annotated[str, Field(min_length=1)]


class RoutingOptions(BaseModel):
    """Controls how the gateway selects a provider/model for a request."""

    model_config = ConfigDict(extra="forbid")

    strategy: RoutingStrategy = "explicit"
    fallbacks: list[ModelName] = Field(default_factory=list)
    max_cost_usd: Decimal | None = None
    timeout_s: float | None = None
    allow_providers: list[ModelName] = Field(default_factory=list)
    deny_providers: list[ModelName] = Field(default_factory=list)

    @field_validator("max_cost_usd")
    @classmethod
    def _validate_max_cost(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and value <= 0:
            raise ValueError("max_cost_usd must be greater than 0")
        return value

    @field_validator("timeout_s")
    @classmethod
    def _validate_timeout(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError("timeout_s must be greater than 0")
        return value

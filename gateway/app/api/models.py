"""Model catalogue API (GW-302)."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.api.deps import ModelRegistryDep, PricingTableDep, PrincipalDep
from app.core.interfaces import ModelInfo
from app.db.repositories.pricing import PricingNotLoadedError
from app.db.repositories.registry import RegistryNotLoadedError

__all__ = ["ModelPriceView", "ModelView", "router"]

router = APIRouter(tags=["models"])


class ModelPriceView(BaseModel):
    """The price currently in effect for a model, in USD."""

    input_per_1m: Decimal
    output_per_1m: Decimal
    cached_input_per_1m: Decimal | None = None
    per_image_usd: Decimal | None = None
    per_audio_second_usd: Decimal | None = None
    effective_from: datetime | None = None


class ModelView(BaseModel):
    """A routable model the caller is allowed to use."""

    id: str
    alias: str
    provider: str
    capabilities: list[str] = Field(default_factory=list)
    input_modalities: list[str] = Field(default_factory=list)
    context_window: int = 0
    max_output_tokens: int = 0
    price: ModelPriceView | None = None


def _is_allowed(model: ModelInfo, allowed: frozenset[str] | None) -> bool:
    if allowed is None:
        return True
    return model.id in allowed or model.alias in allowed


def _price_view(price: Any) -> ModelPriceView | None:
    if price is None:
        return None
    return ModelPriceView(
        input_per_1m=price.input_per_1m,
        output_per_1m=price.output_per_1m,
        cached_input_per_1m=price.cached_input_per_1m,
        per_image_usd=price.per_image_usd,
        per_audio_second_usd=price.per_audio_second_usd,
        effective_from=price.effective_from,
    )


@router.get("/v1/models", response_model=list[ModelView], summary="List available models")
async def list_models(
    principal: PrincipalDep,
    registry: ModelRegistryDep,
    pricing: PricingTableDep,
    capability: str | None = None,
    provider: str | None = None,
) -> list[ModelView]:
    """List enabled models the caller may use, with their current price."""
    ensure_loaded = getattr(registry, "ensure_loaded", None)
    if ensure_loaded is not None:
        try:
            await ensure_loaded()
        except RegistryNotLoadedError:
            return []

    ensure_pricing = getattr(pricing, "ensure_loaded", None)
    if ensure_pricing is not None:
        try:
            await ensure_pricing()
        except PricingNotLoadedError:
            pass

    models = registry.filter(capability=capability, provider=provider)
    now = datetime.now(UTC)
    result: list[ModelView] = []
    for model in models:
        if not _is_allowed(model, principal.allowed_models):
            continue
        try:
            price = pricing.price_for(model.id, now)
        except PricingNotLoadedError:
            price = None
        result.append(
            ModelView(
                id=model.id,
                alias=model.alias,
                provider=model.provider,
                capabilities=sorted(model.capabilities),
                input_modalities=sorted(model.input_modalities),
                context_window=model.context_window,
                max_output_tokens=model.max_output_tokens,
                price=_price_view(price),
            )
        )
    return result

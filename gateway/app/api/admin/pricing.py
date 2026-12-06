"""Admin pricing API (GW-306).

Prices are append-only: adding a row never rewrites history, and the read
endpoint exposes the versions for one model ordered by ``effective_from``.
Write requests invalidate the shared pricing snapshot immediately.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.admin.common import audit, refresh_pricing
from app.api.deps import AdminDep, SessionDep
from app.api.deps_auth import require_admin
from app.db.models import Model, ModelPricing

__all__ = ["PriceCreate", "PriceList", "PriceView", "router"]

router = APIRouter(
    prefix="/admin/pricing",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
)


class PriceCreate(BaseModel):
    """A new append-only price version for one model."""

    model: str = Field(min_length=1, description="Model id, model_name or alias.")
    input_price_per_1m: Decimal = Field(ge=0)
    output_price_per_1m: Decimal = Field(ge=0)
    cached_input_price_per_1m: Decimal | None = Field(default=None, ge=0)
    per_image_usd: Decimal | None = Field(default=None, ge=0)
    per_audio_second_usd: Decimal | None = Field(default=None, ge=0)
    effective_from: datetime | None = Field(
        default=None,
        description="When the price takes effect; defaults to now (UTC).",
    )


class PriceView(BaseModel):
    """One stored price row."""

    id: UUID
    model_id: UUID
    model: str
    alias: str | None = None
    input_price_per_1m: Decimal
    output_price_per_1m: Decimal
    cached_input_price_per_1m: Decimal | None = None
    per_image_usd: Decimal | None = None
    per_audio_second_usd: Decimal | None = None
    effective_from: datetime
    created_at: datetime


class PriceList(BaseModel):
    """A page of price rows across models."""

    items: list[PriceView]
    total: int
    limit: int
    offset: int


def _as_utc(value: datetime) -> datetime:
    """Return a timezone-aware UTC datetime, assuming UTC when naive."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


async def _resolve_model(session: AsyncSession, identifier: str) -> Model:
    """Resolve a model id, canonical name or alias; raise 404 when unknown."""
    statement = (
        select(Model)
        .where(or_(Model.model_name == identifier, Model.alias == identifier))
        .order_by(Model.created_at.asc(), Model.id.asc())
        .limit(1)
    )
    model: Model | None = await session.scalar(statement)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "model_not_found", "message": f"Unknown model: {identifier}"},
        )
    return model


def _price_view(row: ModelPricing, model: Model) -> PriceView:
    return PriceView(
        id=row.id,
        model_id=row.model_id,
        model=model.model_name,
        alias=model.alias,
        input_price_per_1m=row.input_price_per_1m,
        output_price_per_1m=row.output_price_per_1m,
        cached_input_price_per_1m=row.cached_input_price_per_1m,
        per_image_usd=row.per_image_usd,
        per_audio_second_usd=row.per_audio_second_usd,
        effective_from=row.effective_from,
        created_at=row.created_at,
    )


@router.post(
    "",
    response_model=PriceView,
    status_code=status.HTTP_201_CREATED,
    summary="Add a model price version",
)
async def add_price(
    payload: PriceCreate,
    request: Request,
    principal: AdminDep,
    session: SessionDep,
) -> PriceView:
    """Append a price row and refresh the in-process pricing snapshot."""
    model = await _resolve_model(session, payload.model)
    effective_from = (
        _as_utc(payload.effective_from) if payload.effective_from is not None else datetime.now(UTC)
    )

    duplicate = await session.scalar(
        select(ModelPricing.id).where(
            ModelPricing.model_id == model.id,
            ModelPricing.effective_from == effective_from,
        )
    )
    if duplicate is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "price_exists",
                "message": ("A price for this model with the same effective_from already exists."),
            },
        )

    row = ModelPricing(
        model_id=model.id,
        input_price_per_1m=payload.input_price_per_1m,
        output_price_per_1m=payload.output_price_per_1m,
        cached_input_price_per_1m=payload.cached_input_price_per_1m,
        per_image_usd=payload.per_image_usd,
        per_audio_second_usd=payload.per_audio_second_usd,
        effective_from=effective_from,
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)

    await refresh_pricing(request)
    audit(
        "admin.pricing.created",
        actor=principal.key_id,
        model_id=str(model.id),
        model=model.model_name,
        effective_from=effective_from.isoformat(),
    )
    return _price_view(row, model)


@router.get("", response_model=None, summary="Read model price history")
async def list_prices(
    session: SessionDep,
    model: str | None = Query(
        default=None,
        description="Model id, model_name or alias; omit to list every row.",
    ),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[PriceView] | PriceList:
    """Return one model's full price history, or a page across all models."""
    if model is not None:
        resolved = await _resolve_model(session, model)
        statement = (
            select(ModelPricing, Model)
            .join(Model, ModelPricing.model_id == Model.id)
            .where(ModelPricing.model_id == resolved.id)
            .order_by(ModelPricing.effective_from.asc())
        )
        rows = (await session.execute(statement)).all()
        return [_price_view(pricing_row, pricing_model) for pricing_row, pricing_model in rows]

    total = await session.scalar(select(func.count()).select_from(ModelPricing))
    statement = (
        select(ModelPricing, Model)
        .join(Model, ModelPricing.model_id == Model.id)
        .order_by(Model.model_name.asc(), ModelPricing.effective_from.asc())
        .limit(limit)
        .offset(offset)
    )
    rows = (await session.execute(statement)).all()
    return PriceList(
        items=[_price_view(pricing_row, pricing_model) for pricing_row, pricing_model in rows],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )

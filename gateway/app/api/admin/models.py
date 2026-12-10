"""Admin model-catalogue CRUD (GW-305).

Models belong to a provider and carry the routing metadata the registry
exposes: upstream name, optional global alias, capabilities, input modalities
and token limits.  A model may only be enabled when a pricing row exists, so
routing never sends traffic to an unpriced model.  Every successful write
invalidates the registry snapshot (and the pricing snapshot, because prices are
keyed by model name and alias) and emits an audit log line.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.admin.common import audit, refresh_pricing, refresh_registry
from app.api.deps import AdminDep, SessionDep
from app.db.models import Model, ModelPricing, Provider

__all__ = ["router"]

router = APIRouter(prefix="/admin/models", tags=["admin"])


class ModelCreate(BaseModel):
    """Body for creating a model.

    New models start disabled by default; enabling one requires a price row to
    exist for it first (see ``PATCH`` and the pricing admin API).
    """

    provider: str = Field(min_length=1, max_length=64)
    model_name: str = Field(min_length=1, max_length=255)
    alias: str | None = Field(default=None, min_length=1, max_length=255)
    capabilities: list[str] = Field(default_factory=list)
    input_modalities: list[str] = Field(default_factory=list)
    context_window: int = Field(default=0, ge=0)
    max_output_tokens: int = Field(default=0, ge=0)
    enabled: bool = False


class ModelUpdate(BaseModel):
    """Body for patching a model; omitted fields are left unchanged."""

    provider: str | None = Field(default=None, min_length=1, max_length=64)
    model_name: str | None = Field(default=None, min_length=1, max_length=255)
    alias: str | None = Field(default=None, min_length=1, max_length=255)
    capabilities: list[str] | None = None
    input_modalities: list[str] | None = None
    context_window: int | None = Field(default=None, ge=0)
    max_output_tokens: int | None = Field(default=None, ge=0)
    enabled: bool | None = None


class ModelView(BaseModel):
    """A model as returned by the admin API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    provider: str
    model_name: str
    alias: str | None
    capabilities: list[str]
    input_modalities: list[str]
    context_window: int
    max_output_tokens: int
    enabled: bool
    created_at: datetime
    updated_at: datetime


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _view(model: Model, provider_name: str) -> ModelView:
    return ModelView(
        id=model.id,
        provider=provider_name,
        model_name=model.model_name,
        alias=model.alias,
        capabilities=list(model.capabilities),
        input_modalities=list(model.input_modalities),
        context_window=model.context_window,
        max_output_tokens=model.max_output_tokens,
        enabled=model.enabled,
        created_at=model.created_at,
        updated_at=model.updated_at,
    )


async def _provider_by_name(session: AsyncSession, name: str) -> Provider:
    provider = await session.scalar(select(Provider).where(Provider.name == name))
    if provider is None:
        raise _error(404, "provider_not_found", f"Provider {name!r} does not exist.")
    return provider


async def _load_model(session: AsyncSession, model_id: UUID) -> tuple[Model, Provider]:
    row = (
        await session.execute(
            select(Model, Provider)
            .join(Provider, Model.provider_id == Provider.id)
            .where(Model.id == model_id)
        )
    ).first()
    if row is None:
        raise _error(404, "model_not_found", f"Model {model_id} does not exist.")
    return row[0], row[1]


async def _alias_taken(
    session: AsyncSession, alias: str, *, exclude_id: UUID | None = None
) -> bool:
    statement = select(Model.id).where(Model.alias == alias)
    if exclude_id is not None:
        statement = statement.where(Model.id != exclude_id)
    return await session.scalar(statement) is not None


async def _name_taken(
    session: AsyncSession,
    provider_id: UUID,
    model_name: str,
    *,
    exclude_id: UUID | None = None,
) -> bool:
    statement = select(Model.id).where(
        Model.provider_id == provider_id, Model.model_name == model_name
    )
    if exclude_id is not None:
        statement = statement.where(Model.id != exclude_id)
    return await session.scalar(statement) is not None


async def _has_price(session: AsyncSession, model_id: UUID) -> bool:
    statement = select(ModelPricing.id).where(ModelPricing.model_id == model_id).limit(1)
    return await session.scalar(statement) is not None


def _price_required(model_name: str) -> HTTPException:
    return _error(
        409,
        "price_required",
        f"Model {model_name!r} cannot be enabled without a price; add a price row first.",
    )


def _audit(
    event: str, *, principal_key: str, model: Model, provider_name: str, **extra: Any
) -> None:
    audit(
        event,
        actor=principal_key,
        model_id=str(model.id),
        provider=provider_name,
        model_name=model.model_name,
        alias=model.alias,
        enabled=model.enabled,
        **extra,
    )


@router.get("", response_model=list[ModelView], summary="List models")
async def list_models(
    principal: AdminDep,
    session: SessionDep,
    provider: str | None = None,
) -> list[ModelView]:
    """Return every model, optionally filtered by provider name."""
    del principal
    statement = select(Model, Provider).join(Provider, Model.provider_id == Provider.id)
    if provider is not None:
        statement = statement.where(Provider.name == provider)
    statement = statement.order_by(Provider.name, Model.model_name)
    rows = (await session.execute(statement)).all()
    return [_view(model, provider_row.name) for model, provider_row in rows]


@router.post("", response_model=ModelView, status_code=201, summary="Create a model")
async def create_model(
    body: ModelCreate,
    principal: AdminDep,
    session: SessionDep,
    request: Request,
) -> ModelView:
    """Create a model; enabling it requires a price that cannot exist yet."""
    provider = await _provider_by_name(session, body.provider)

    if body.enabled:
        # A brand-new model has no pricing row, so enabling it up front always
        # fails the pricing invariant rather than silently routing it free.
        raise _price_required(body.model_name)

    if body.alias is not None and await _alias_taken(session, body.alias):
        raise _error(409, "model_alias_exists", f"Model alias {body.alias!r} is already in use.")

    if await _name_taken(session, provider.id, body.model_name):
        raise _error(
            409,
            "model_exists",
            f"Provider {provider.name!r} already has a model named {body.model_name!r}.",
        )

    model = Model(
        provider_id=provider.id,
        model_name=body.model_name,
        alias=body.alias,
        capabilities=body.capabilities,
        input_modalities=body.input_modalities,
        context_window=body.context_window,
        max_output_tokens=body.max_output_tokens,
        enabled=False,
    )
    session.add(model)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise _error(409, "model_exists", "Model name or alias is already in use.") from None
    await session.refresh(model)

    _audit(
        "admin.model_created",
        principal_key=principal.key_id,
        model=model,
        provider_name=provider.name,
    )
    await refresh_registry(request)
    await refresh_pricing(request)

    return _view(model, provider.name)


@router.get("/{model_id}", response_model=ModelView, summary="Get a model")
async def get_model(model_id: UUID, principal: AdminDep, session: SessionDep) -> ModelView:
    """Return one model or 404."""
    del principal
    model, provider = await _load_model(session, model_id)
    return _view(model, provider.name)


@router.patch("/{model_id}", response_model=ModelView, summary="Update a model")
async def update_model(
    model_id: UUID,
    body: ModelUpdate,
    principal: AdminDep,
    session: SessionDep,
    request: Request,
) -> ModelView:
    """Patch a model; enabling one without a price is rejected."""
    model, provider = await _load_model(session, model_id)
    changes = body.model_dump(exclude_unset=True)

    provider_id = model.provider_id
    provider_name = provider.name
    new_provider = changes.get("provider")
    if new_provider is not None and new_provider != provider.name:
        provider = await _provider_by_name(session, new_provider)
        provider_id = provider.id
        provider_name = provider.name

    model_name = changes.get("model_name")
    if model_name is None:
        model_name = model.model_name

    alias = model.alias
    if "alias" in changes:
        alias = body.alias

    if (
        alias is not None
        and alias != model.alias
        and await _alias_taken(session, alias, exclude_id=model.id)
    ):
        raise _error(409, "model_alias_exists", f"Model alias {alias!r} is already in use.")

    if (provider_id != model.provider_id or model_name != model.model_name) and await _name_taken(
        session, provider_id, model_name, exclude_id=model.id
    ):
        raise _error(
            409,
            "model_exists",
            f"Provider {provider_name!r} already has a model named {model_name!r}.",
        )

    if body.enabled is True and not model.enabled and not await _has_price(session, model.id):
        raise _price_required(model_name)

    model.provider_id = provider_id
    model.model_name = model_name
    model.alias = alias
    if "capabilities" in changes and body.capabilities is not None:
        model.capabilities = body.capabilities
    if "input_modalities" in changes and body.input_modalities is not None:
        model.input_modalities = body.input_modalities
    if "context_window" in changes and body.context_window is not None:
        model.context_window = body.context_window
    if "max_output_tokens" in changes and body.max_output_tokens is not None:
        model.max_output_tokens = body.max_output_tokens
    if body.enabled is not None:
        model.enabled = body.enabled

    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise _error(409, "model_exists", "Model name or alias is already in use.") from None
    await session.refresh(model)

    _audit(
        "admin.model_updated",
        principal_key=principal.key_id,
        model=model,
        provider_name=provider_name,
    )
    await refresh_registry(request)
    await refresh_pricing(request)

    return _view(model, provider_name)


@router.delete("/{model_id}", status_code=204, summary="Delete a model")
async def delete_model(
    model_id: UUID,
    principal: AdminDep,
    session: SessionDep,
    request: Request,
) -> Response:
    """Delete a model and its price history."""
    model, provider = await _load_model(session, model_id)

    _audit(
        "admin.model_deleted",
        principal_key=principal.key_id,
        model=model,
        provider_name=provider.name,
    )
    await session.delete(model)
    await session.commit()

    await refresh_registry(request)
    await refresh_pricing(request)
    return Response(status_code=204)

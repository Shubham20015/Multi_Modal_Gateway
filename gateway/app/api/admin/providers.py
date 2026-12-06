"""Admin provider CRUD (GW-303).

Providers are the upstream LLM integrations.  Each row names a registered
adapter ``type``; the admin surface validates that name against
:mod:`app.providers.registry` before persisting it.  Every successful write
emits an audit log line and invalidates the routing registry snapshot so a
disabled provider stops serving models immediately.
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

from app.api.admin.common import audit, refresh_registry
from app.api.deps import AdminDep, SessionDep
from app.db.models import Provider
from app.providers.registry import (
    available_providers,
    get_provider_class,
    load_builtin_providers,
)

__all__ = ["router"]

router = APIRouter(prefix="/admin/providers", tags=["admin"])


class ProviderCreate(BaseModel):
    """Body for creating a provider."""

    name: str = Field(min_length=1, max_length=64)
    type: str = Field(min_length=1, max_length=64)
    base_url: str | None = Field(default=None, max_length=2048)
    enabled: bool = True


class ProviderUpdate(BaseModel):
    """Body for patching a provider; omitted fields are left unchanged."""

    name: str | None = Field(default=None, min_length=1, max_length=64)
    type: str | None = Field(default=None, min_length=1, max_length=64)
    base_url: str | None = Field(default=None, max_length=2048)
    enabled: bool | None = None


class ProviderView(BaseModel):
    """A provider as returned by the admin API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    type: str
    base_url: str | None
    enabled: bool
    created_at: datetime
    updated_at: datetime


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _validate_type(provider_type: str) -> None:
    """Reject names that no registered adapter implements."""
    load_builtin_providers()
    try:
        get_provider_class(provider_type)
    except KeyError:
        known = ", ".join(available_providers()) or "none"
        raise _error(
            400,
            "invalid_provider_type",
            f"Unknown provider type {provider_type!r}; expected one of: {known}.",
        ) from None


def _view(provider: Provider) -> ProviderView:
    return ProviderView(
        id=provider.id,
        name=provider.name,
        type=provider.type,
        base_url=provider.base_url,
        enabled=provider.enabled,
        created_at=provider.created_at,
        updated_at=provider.updated_at,
    )


async def _get_provider(session: AsyncSession, provider_id: UUID) -> Provider:
    provider = await session.get(Provider, provider_id)
    if provider is None:
        raise _error(404, "provider_not_found", f"Provider {provider_id} does not exist.")
    return provider


async def _find_by_name(
    session: AsyncSession, name: str, *, exclude_id: UUID | None = None
) -> Provider | None:
    statement = select(Provider).where(Provider.name == name)
    if exclude_id is not None:
        statement = statement.where(Provider.id != exclude_id)
    return await session.scalar(statement)


def _audit(event: str, *, principal_key: str, provider: Provider, **extra: Any) -> None:
    audit(
        event,
        actor=principal_key,
        provider_id=str(provider.id),
        name=provider.name,
        type=provider.type,
        enabled=provider.enabled,
        **extra,
    )


@router.get("", response_model=list[ProviderView], summary="List providers")
async def list_providers(principal: AdminDep, session: SessionDep) -> list[ProviderView]:
    """Return every configured provider ordered by name."""
    del principal
    providers = (await session.scalars(select(Provider).order_by(Provider.name))).all()
    return [_view(provider) for provider in providers]


@router.post("", response_model=ProviderView, status_code=201, summary="Create a provider")
async def create_provider(
    body: ProviderCreate,
    principal: AdminDep,
    session: SessionDep,
    request: Request,
) -> ProviderView:
    """Create a provider after validating its adapter type and unique name."""
    _validate_type(body.type)

    if await _find_by_name(session, body.name) is not None:
        raise _error(409, "provider_exists", f"Provider name {body.name!r} is already in use.")

    provider = Provider(
        name=body.name,
        type=body.type,
        base_url=body.base_url,
        enabled=body.enabled,
    )
    session.add(provider)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise _error(
            409, "provider_exists", f"Provider name {body.name!r} is already in use."
        ) from None
    await session.refresh(provider)

    _audit("admin.provider_created", principal_key=principal.key_id, provider=provider)
    await refresh_registry(request)

    return _view(provider)


@router.get("/{provider_id}", response_model=ProviderView, summary="Get a provider")
async def get_provider(provider_id: UUID, principal: AdminDep, session: SessionDep) -> ProviderView:
    """Return one provider or 404."""
    del principal
    return _view(await _get_provider(session, provider_id))


@router.patch("/{provider_id}", response_model=ProviderView, summary="Update a provider")
async def update_provider(
    provider_id: UUID,
    body: ProviderUpdate,
    principal: AdminDep,
    session: SessionDep,
    request: Request,
) -> ProviderView:
    """Patch provider fields; name, type and base_url/enabled changes refresh routing."""
    provider = await _get_provider(session, provider_id)

    changes = body.model_dump(exclude_unset=True)
    new_name = changes.get("name")
    if new_name is not None and new_name != provider.name:
        if await _find_by_name(session, new_name, exclude_id=provider.id) is not None:
            raise _error(409, "provider_exists", f"Provider name {new_name!r} is already in use.")
        provider.name = new_name

    new_type = changes.get("type")
    if new_type is not None and new_type != provider.type:
        _validate_type(new_type)
        provider.type = new_type

    if "base_url" in changes:
        provider.base_url = body.base_url

    if "enabled" in changes and body.enabled is not None:
        provider.enabled = body.enabled

    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise _error(409, "provider_exists", "Provider name is already in use.") from None
    await session.refresh(provider)

    _audit("admin.provider_updated", principal_key=principal.key_id, provider=provider)
    await refresh_registry(request)

    return _view(provider)


@router.delete("/{provider_id}", status_code=204, summary="Delete a provider")
async def delete_provider(
    provider_id: UUID,
    principal: AdminDep,
    session: SessionDep,
    request: Request,
) -> Response:
    """Delete a provider and cascade its models and credentials."""
    provider = await _get_provider(session, provider_id)

    _audit("admin.provider_deleted", principal_key=principal.key_id, provider=provider)
    await session.delete(provider)
    await session.commit()

    await refresh_registry(request)
    return Response(status_code=204)

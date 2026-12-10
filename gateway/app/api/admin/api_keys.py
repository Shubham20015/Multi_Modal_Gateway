"""Admin gateway API-key management (GW-307).

Only the prefix and an HMAC hash are persisted. The plaintext token is returned
exactly once at creation or rotation time and is never included in list or read
responses.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.admin.common import audit
from app.api.deps import AdminDep, SessionDep, SettingsDep
from app.core.security import generate_api_key
from app.db.models import GatewayApiKey

router = APIRouter(prefix="/admin/api-keys", tags=["admin"])

__all__ = ["router"]


class ApiKeyCreate(BaseModel):
    """Request body for minting a gateway API key."""

    name: str = Field(min_length=1, max_length=255)
    user_id: UUID | None = None
    org_id: UUID | None = None
    requests_per_minute: int | None = Field(default=None, ge=1)
    tokens_per_minute: int | None = Field(default=None, ge=1)
    budget_usd: Decimal | None = Field(default=None, ge=0)
    allowed_models: list[str] | None = None
    expires_at: datetime | None = None


class ApiKeyView(BaseModel):
    """Non-secret API-key metadata."""

    id: UUID
    name: str
    user_id: UUID | None
    org_id: UUID | None
    prefix: str
    requests_per_minute: int | None
    tokens_per_minute: int | None
    budget_usd: Decimal | None
    allowed_models: list[str] | None
    expires_at: datetime | None
    revoked: bool
    last_used_at: datetime | None
    created_at: datetime
    updated_at: datetime


class ApiKeyCreated(ApiKeyView):
    """Creation/rotation response; the only view that carries the plaintext."""

    key: str


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _not_found() -> HTTPException:
    return _error(404, "api_key_not_found", "API key not found.")


def _view(row: GatewayApiKey) -> ApiKeyView:
    return ApiKeyView(
        id=row.id,
        name=row.name,
        user_id=row.user_id,
        org_id=row.org_id,
        prefix=row.prefix,
        requests_per_minute=row.requests_per_minute,
        tokens_per_minute=row.tokens_per_minute,
        budget_usd=row.budget_usd,
        allowed_models=row.allowed_models,
        expires_at=row.expires_at,
        revoked=row.revoked,
        last_used_at=row.last_used_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _created(row: GatewayApiKey, plaintext: str) -> ApiKeyCreated:
    return ApiKeyCreated(**{**_view(row).model_dump(), "key": plaintext})


@router.post("", response_model=ApiKeyCreated, status_code=201)
async def create_api_key(
    payload: ApiKeyCreate,
    principal: AdminDep,
    session: SessionDep,
    settings: SettingsDep,
) -> ApiKeyCreated:
    """Mint a key and return its plaintext exactly once."""
    plaintext, prefix, hashed = generate_api_key(
        secret=settings.master_encryption_key.get_secret_value()
    )
    row = GatewayApiKey(
        name=payload.name,
        prefix=prefix,
        hashed_key=hashed,
        user_id=payload.user_id,
        org_id=payload.org_id,
        requests_per_minute=payload.requests_per_minute,
        tokens_per_minute=payload.tokens_per_minute,
        budget_usd=payload.budget_usd,
        allowed_models=payload.allowed_models,
        expires_at=payload.expires_at,
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)

    audit(
        "api_key.created",
        actor=principal.key_id,
        api_key_id=str(row.id),
        name=row.name,
    )
    return _created(row, plaintext)


@router.get("", response_model=list[ApiKeyView])
async def list_api_keys(
    principal: AdminDep,
    session: SessionDep,
) -> list[ApiKeyView]:
    """List key metadata without plaintext or hashes."""
    del principal
    rows = (
        await session.scalars(
            select(GatewayApiKey).order_by(GatewayApiKey.created_at.desc(), GatewayApiKey.id.desc())
        )
    ).all()
    return [_view(row) for row in rows]


@router.get("/{api_key_id}", response_model=ApiKeyView)
async def get_api_key(
    api_key_id: UUID,
    principal: AdminDep,
    session: SessionDep,
) -> ApiKeyView:
    """Return one key's metadata."""
    del principal
    row = await session.get(GatewayApiKey, api_key_id)
    if row is None:
        raise _not_found()
    return _view(row)


@router.post("/{api_key_id}/revoke", response_model=ApiKeyView)
async def revoke_api_key(
    api_key_id: UUID,
    principal: AdminDep,
    session: SessionDep,
) -> ApiKeyView:
    """Revoke a key; authentication rejects it from then on."""
    row = await session.get(GatewayApiKey, api_key_id)
    if row is None:
        raise _not_found()

    row.revoked = True
    await session.commit()
    await session.refresh(row)

    audit(
        "api_key.revoked",
        actor=principal.key_id,
        api_key_id=str(row.id),
        name=row.name,
    )
    return _view(row)


@router.post("/{api_key_id}/rotate", response_model=ApiKeyCreated)
async def rotate_api_key(
    api_key_id: UUID,
    principal: AdminDep,
    session: SessionDep,
    settings: SettingsDep,
) -> ApiKeyCreated:
    """Replace a key's secret and return the new plaintext once."""
    row = await session.get(GatewayApiKey, api_key_id)
    if row is None:
        raise _not_found()

    plaintext, prefix, hashed = generate_api_key(
        secret=settings.master_encryption_key.get_secret_value()
    )
    row.prefix = prefix
    row.hashed_key = hashed
    await session.commit()
    await session.refresh(row)

    audit(
        "api_key.rotated",
        actor=principal.key_id,
        api_key_id=str(row.id),
        name=row.name,
    )
    return _created(row, plaintext)


@router.delete("/{api_key_id}", status_code=204)
async def delete_api_key(
    api_key_id: UUID,
    principal: AdminDep,
    session: SessionDep,
) -> Response:
    """Delete a key record."""
    row = await session.get(GatewayApiKey, api_key_id)
    if row is None:
        raise _not_found()

    await session.delete(row)
    await session.commit()

    audit(
        "api_key.deleted",
        actor=principal.key_id,
        api_key_id=str(api_key_id),
        name=row.name,
    )
    return Response(status_code=204)

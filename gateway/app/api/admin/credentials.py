"""Admin provider credential management (GW-304).

Credentials are validated against the provider adapter before anything is
persisted, then stored encrypted. The plaintext key and its ciphertext are
never returned by any endpoint; responses expose only a ``last4`` fingerprint.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import cast
from uuid import UUID

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.admin.common import audit
from app.api.deps import AdminPrincipalDep, HttpClientDep, SessionDep, SettingsDep
from app.core.crypto import decrypt, encrypt
from app.core.interfaces import CredentialResolver, Principal
from app.db.models import CredentialScope, Provider, ProviderCredential
from app.providers.base import Credentials
from app.providers.registry import get_provider_class, load_builtin_providers

router = APIRouter(prefix="/admin/credentials", tags=["admin"])

__all__ = ["router"]


class CredentialCreate(BaseModel):
    """Request body for storing a new provider credential."""

    provider: str = Field(min_length=1, max_length=64)
    scope: CredentialScope
    key: str = Field(min_length=4)
    org_id: UUID | None = None
    user_id: UUID | None = None
    expires_at: datetime | None = None


class CredentialUpdate(BaseModel):
    """Partial update; only supplied fields are applied."""

    key: str | None = Field(default=None, min_length=4)
    active: bool | None = None
    expires_at: datetime | None = None


class CredentialView(BaseModel):
    """Masked credential metadata; never contains the key or ciphertext."""

    id: UUID
    provider: str
    scope: CredentialScope
    last4: str
    active: bool
    validation_status: str | None
    last_validated_at: datetime | None
    expires_at: datetime | None
    org_id: UUID | None
    user_id: UUID | None
    created_at: datetime


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _forbidden(message: str = "Insufficient permissions.") -> HTTPException:
    return _error(403, "forbidden", message)


def _not_found(entity: str) -> HTTPException:
    label = entity.replace("_", " ")
    return _error(404, f"{entity}_not_found", f"{label.capitalize()} not found.")


def _validation_failed() -> HTTPException:
    return _error(400, "credential_validation_failed", "Credential validation failed.")


def _scope_error(message: str) -> HTTPException:
    return _error(422, "invalid_credential_scope", message)


def _parse_uuid(value: str | None) -> UUID | None:
    if not value:
        return None
    try:
        return uuid.UUID(value)
    except (AttributeError, TypeError, ValueError):
        return None


def _resolve_owner(payload: CredentialCreate, principal: Principal) -> UUID | None:
    """Enforce scope/owner rules and return the effective ``user_id``."""
    user_id = payload.user_id
    if principal.role != "admin":
        if payload.scope != CredentialScope.USER:
            raise _forbidden("Non-admin callers may only manage user-scope credentials.")
        if principal.user_id is None:
            raise _forbidden("A user-scope credential requires an authenticated user.")
        if user_id is None:
            user_id = _parse_uuid(principal.user_id)
            if user_id is None:
                raise _forbidden("A user-scope credential requires an authenticated user.")
        elif str(user_id) != principal.user_id:
            raise _forbidden("Non-admin callers may only manage their own credentials.")

    if payload.scope == CredentialScope.GLOBAL:
        if payload.org_id is not None or user_id is not None:
            raise _scope_error("Global credentials must not have an owner.")
    elif payload.scope == CredentialScope.ORG:
        if payload.org_id is None or user_id is not None:
            raise _scope_error("Org credentials require org_id and must not have user_id.")
    elif user_id is None:
        raise _scope_error("User credentials require user_id.")
    return user_id


def _can_manage(principal: Principal, credential: ProviderCredential) -> bool:
    if principal.role == "admin":
        return True
    return (
        principal.user_id is not None
        and credential.owner_scope == CredentialScope.USER
        and credential.user_id is not None
        and str(credential.user_id) == principal.user_id
    )


def _view(credential: ProviderCredential, provider_name: str) -> CredentialView:
    return CredentialView(
        id=credential.id,
        provider=provider_name,
        scope=credential.owner_scope,
        last4=credential.last4,
        active=credential.active,
        validation_status=credential.validation_status,
        last_validated_at=credential.last_validated_at,
        expires_at=credential.expires_at,
        org_id=credential.org_id,
        user_id=credential.user_id,
        created_at=credential.created_at,
    )


def _invalidate(request: Request, provider_name: str) -> None:
    resolver = getattr(request.app.state, "credential_resolver", None)
    if resolver is not None:
        cast(CredentialResolver, resolver).invalidate(provider_name)


async def _load_credential(
    session: AsyncSession, credential_id: UUID
) -> tuple[ProviderCredential, Provider]:
    row = (
        await session.execute(
            select(ProviderCredential, Provider)
            .join(Provider, ProviderCredential.provider_id == Provider.id)
            .where(ProviderCredential.id == credential_id)
        )
    ).first()
    if row is None:
        raise _not_found("credential")
    return row[0], row[1]


async def _run_validation(provider: Provider, key: str, http_client: httpx.AsyncClient) -> bool:
    """Validate ``key`` with the provider adapter, sanitising every failure."""
    load_builtin_providers()
    try:
        adapter = get_provider_class(provider.type)(http_client)
    except KeyError:
        raise _validation_failed() from None

    credentials = Credentials(
        api_key=key,
        base_url=provider.base_url,
        extras={"provider_type": provider.type},
    )
    try:
        return await adapter.validate_credentials(credentials)
    except Exception:
        # Provider errors can carry response bodies; never surface them.
        raise _validation_failed() from None


async def _require_valid(provider: Provider, key: str, http_client: httpx.AsyncClient) -> None:
    if not await _run_validation(provider, key, http_client):
        raise _validation_failed()


@router.post("", response_model=CredentialView, status_code=201)
async def create_credential(
    payload: CredentialCreate,
    request: Request,
    principal: AdminPrincipalDep,
    session: SessionDep,
    settings: SettingsDep,
    http_client: HttpClientDep,
) -> CredentialView:
    """Validate, encrypt and store a provider credential."""
    owner_user_id = _resolve_owner(payload, principal)

    provider = await session.scalar(select(Provider).where(Provider.name == payload.provider))
    if provider is None:
        raise _not_found("provider")

    await _require_valid(provider, payload.key, http_client)

    now = datetime.now(UTC)
    credential = ProviderCredential(
        provider_id=provider.id,
        owner_scope=payload.scope,
        org_id=payload.org_id,
        user_id=owner_user_id,
        ciphertext=encrypt(payload.key, settings.master_encryption_key.get_secret_value()),
        last4=payload.key[-4:],
        active=True,
        expires_at=payload.expires_at,
        validation_status="valid",
        last_validated_at=now,
    )
    session.add(credential)
    await session.commit()
    await session.refresh(credential)

    _invalidate(request, provider.name)
    audit(
        "credential.created",
        actor=principal.key_id,
        credential_id=str(credential.id),
        provider=provider.name,
        scope=payload.scope.value,
    )
    return _view(credential, provider.name)


@router.get("", response_model=list[CredentialView])
async def list_credentials(
    principal: AdminPrincipalDep,
    session: SessionDep,
) -> list[CredentialView]:
    """List masked credentials; non-admins only see their own user rows."""
    statement = (
        select(ProviderCredential, Provider.name)
        .join(Provider, ProviderCredential.provider_id == Provider.id)
        .order_by(ProviderCredential.created_at.desc(), ProviderCredential.id.desc())
    )
    if principal.role != "admin":
        user_uuid = _parse_uuid(principal.user_id)
        if user_uuid is None:
            return []
        statement = statement.where(
            ProviderCredential.owner_scope == CredentialScope.USER,
            ProviderCredential.user_id == user_uuid,
        )

    rows = (await session.execute(statement)).all()
    return [_view(row[0], row[1]) for row in rows]


@router.patch("/{credential_id}", response_model=CredentialView)
async def update_credential(
    credential_id: UUID,
    payload: CredentialUpdate,
    request: Request,
    principal: AdminPrincipalDep,
    session: SessionDep,
    settings: SettingsDep,
    http_client: HttpClientDep,
) -> CredentialView:
    """Rotate the key and/or change the active flag or expiry."""
    credential, provider = await _load_credential(session, credential_id)
    if not _can_manage(principal, credential):
        raise _forbidden()

    fields = payload.model_fields_set
    changed = False

    if "key" in fields and payload.key is not None:
        await _require_valid(provider, payload.key, http_client)
        credential.ciphertext = encrypt(
            payload.key, settings.master_encryption_key.get_secret_value()
        )
        credential.last4 = payload.key[-4:]
        credential.validation_status = "valid"
        credential.last_validated_at = datetime.now(UTC)
        changed = True

    if "active" in fields and payload.active is not None:
        credential.active = payload.active
        changed = True

    if "expires_at" in fields:
        credential.expires_at = payload.expires_at
        changed = True

    if changed:
        await session.commit()
        await session.refresh(credential)
        _invalidate(request, provider.name)
        audit(
            "credential.updated",
            actor=principal.key_id,
            credential_id=str(credential.id),
            provider=provider.name,
            scope=credential.owner_scope.value,
        )

    return _view(credential, provider.name)


@router.delete("/{credential_id}", status_code=204)
async def delete_credential(
    credential_id: UUID,
    request: Request,
    principal: AdminPrincipalDep,
    session: SessionDep,
) -> Response:
    """Delete a credential."""
    credential, provider = await _load_credential(session, credential_id)
    if not _can_manage(principal, credential):
        raise _forbidden()

    await session.delete(credential)
    await session.commit()

    _invalidate(request, provider.name)
    audit(
        "credential.deleted",
        actor=principal.key_id,
        credential_id=str(credential_id),
        provider=provider.name,
        scope=credential.owner_scope.value,
    )
    return Response(status_code=204)


@router.post("/{credential_id}/test", response_model=CredentialView)
async def test_credential(
    credential_id: UUID,
    request: Request,
    principal: AdminPrincipalDep,
    session: SessionDep,
    settings: SettingsDep,
    http_client: HttpClientDep,
) -> CredentialView:
    """Re-validate a stored key and record the outcome."""
    credential, provider = await _load_credential(session, credential_id)
    if not _can_manage(principal, credential):
        raise _forbidden()

    try:
        key = decrypt(credential.ciphertext, settings.master_encryption_key.get_secret_value())
    except ValueError:
        raise _validation_failed() from None

    valid = await _run_validation(provider, key, http_client)

    credential.validation_status = "valid" if valid else "invalid"
    credential.last_validated_at = datetime.now(UTC)
    await session.commit()
    await session.refresh(credential)

    _invalidate(request, provider.name)
    audit(
        "credential.tested",
        actor=principal.key_id,
        credential_id=str(credential.id),
        provider=provider.name,
        scope=credential.owner_scope.value,
        valid=valid,
    )
    return _view(credential, provider.name)

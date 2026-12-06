"""Tests for the admin provider-credential API (GW-304)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.deps_auth import get_principal
from app.core.config import get_settings
from app.core.crypto import decrypt
from app.core.interfaces import Principal
from app.db.models import Org, Provider, ProviderCredential, User, UserRole
from app.providers.base import Credentials
from app.providers.openai import OpenAIProvider
from tests.db import conftest as db_conftest

# Re-export the real-Postgres fixtures into this module so pytest discovers
# them; ``tests/api/admin`` is not a child of ``tests/db``.
clean_database = db_conftest.clean_database
database_url = db_conftest.database_url
engine = db_conftest.engine
schema = db_conftest.schema
session = db_conftest.session


class _Validator:
    """Programmable stand-in for the provider adapter validation call."""

    def __init__(self) -> None:
        self.result = True
        self.error: Exception | None = None
        self.calls: list[Credentials] = []

    async def __call__(self, creds: Credentials) -> bool:
        self.calls.append(creds)
        if self.error is not None:
            raise self.error
        return self.result


class _InvalidatingResolver:
    """Credential resolver that records invalidation calls."""

    def __init__(self) -> None:
        self.invalidated: list[str | None] = []

    async def resolve(self, principal: Principal, provider: str) -> Credentials | None:
        del principal, provider
        return None

    def invalidate(self, provider: str | None = None) -> None:
        self.invalidated.append(provider)


@pytest.fixture(autouse=True)
def provider_validation(monkeypatch: pytest.MonkeyPatch) -> _Validator:
    """Replace the OpenAI validation call so tests never hit the network."""
    validator = _Validator()

    async def fake_validate(self: OpenAIProvider, creds: Credentials) -> bool:
        del self
        return await validator(creds)

    monkeypatch.setattr(OpenAIProvider, "validate_credentials", fake_validate)
    return validator


@pytest_asyncio.fixture
async def api_client(
    app: FastAPI, engine: AsyncEngine
) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver]]:
    """An ASGI client wired to the test engine and a fake resolver."""
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    app.state.session_factory = factory
    resolver = _InvalidatingResolver()
    app.state.credential_resolver = resolver

    upstream = httpx.AsyncClient()
    app.state.http_client = upstream
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client, app, resolver
    finally:
        app.dependency_overrides.clear()
        await upstream.aclose()


def _login(
    app: FastAPI,
    *,
    role: Literal["admin", "user"] = "admin",
    user_id: str | None = None,
) -> None:
    app.dependency_overrides[get_principal] = lambda: Principal(
        key_id=f"{role}-key", role=role, user_id=user_id
    )


async def _make_provider(
    session: AsyncSession,
    *,
    name: str = "openai",
    type_: str = "openai",
) -> Provider:
    provider = Provider(
        name=name,
        type=type_,
        base_url="https://api.openai.com/v1",
        enabled=True,
    )
    session.add(provider)
    await session.commit()
    return provider


async def _make_org(session: AsyncSession) -> Org:
    org = Org(name=f"org-{uuid.uuid4().hex}", slug=f"org-{uuid.uuid4().hex}")
    session.add(org)
    await session.commit()
    return org


async def _make_user(
    session: AsyncSession,
    *,
    role: UserRole = UserRole.USER,
    org_id: uuid.UUID | None = None,
) -> User:
    user = User(
        email=f"user-{uuid.uuid4().hex}@example.test",
        full_name="Test User",
        role=role,
        is_active=True,
        org_id=org_id,
    )
    session.add(user)
    await session.commit()
    return user


def _create_body(
    provider: str,
    *,
    scope: str = "global",
    key: str = "sk-test-secret-1234",
    **extra: Any,
) -> dict[str, Any]:
    return {"provider": provider, "scope": scope, "key": key, **extra}


async def test_create_encrypts_and_list_is_masked(
    api_client: tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver],
    session: AsyncSession,
    provider_validation: _Validator,
) -> None:
    client, app, resolver = api_client
    _login(app)
    provider = await _make_provider(session)
    secret = "sk-test-secret-1234"

    response = await client.post("/admin/credentials", json=_create_body(provider.name))

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["provider"] == provider.name
    assert body["scope"] == "global"
    assert body["last4"] == "1234"
    assert body["active"] is True
    assert body["validation_status"] == "valid"
    assert body["last_validated_at"] is not None
    assert body["org_id"] is None
    assert body["user_id"] is None
    assert "ciphertext" not in body
    assert secret not in response.text
    assert resolver.invalidated == [provider.name]

    assert provider_validation.calls[0].api_key == secret
    assert provider_validation.calls[0].base_url == provider.base_url
    assert provider_validation.calls[0].extras["provider_type"] == provider.type

    stored = await session.scalar(
        select(ProviderCredential).where(ProviderCredential.id == uuid.UUID(body["id"]))
    )
    assert stored is not None
    assert stored.ciphertext != secret
    assert (
        decrypt(
            stored.ciphertext,
            get_settings().master_encryption_key.get_secret_value(),
        )
        == secret
    )

    listing = await client.get("/admin/credentials")
    assert listing.status_code == 200
    items = listing.json()
    assert len(items) == 1
    assert items[0]["last4"] == "1234"
    assert secret not in listing.text
    assert "ciphertext" not in listing.text


async def test_validation_failure_stores_nothing(
    api_client: tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver],
    session: AsyncSession,
    provider_validation: _Validator,
) -> None:
    client, app, resolver = api_client
    _login(app)
    await _make_provider(session)
    provider_validation.result = False
    secret = "sk-invalid-secret-9999"

    response = await client.post("/admin/credentials", json=_create_body("openai", key=secret))

    assert response.status_code == 400
    assert response.json()["code"] == "credential_validation_failed"
    assert secret not in response.text
    assert await session.scalar(select(ProviderCredential)) is None
    assert resolver.invalidated == []


async def test_adapter_error_is_sanitised(
    api_client: tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver],
    session: AsyncSession,
    provider_validation: _Validator,
) -> None:
    client, app, _ = api_client
    _login(app)
    await _make_provider(session)
    provider_validation.error = RuntimeError("upstream body sk-live-secret")

    response = await client.post(
        "/admin/credentials", json=_create_body("openai", key="sk-bad-secret-0000")
    )

    assert response.status_code == 400
    assert response.json()["code"] == "credential_validation_failed"
    assert "sk-bad-secret-0000" not in response.text
    assert "sk-live-secret" not in response.text
    assert "upstream body" not in response.text
    assert await session.scalar(select(ProviderCredential)) is None


async def test_scope_owner_validation(
    api_client: tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver],
    session: AsyncSession,
) -> None:
    client, app, _ = api_client
    _login(app)
    await _make_provider(session)
    org = await _make_org(session)
    user = await _make_user(session)

    global_with_owner = await client.post(
        "/admin/credentials",
        json=_create_body("openai", scope="global", org_id=str(org.id)),
    )
    assert global_with_owner.status_code == 422

    org_without_owner = await client.post(
        "/admin/credentials", json=_create_body("openai", scope="org")
    )
    assert org_without_owner.status_code == 422

    user_without_owner = await client.post(
        "/admin/credentials", json=_create_body("openai", scope="user")
    )
    assert user_without_owner.status_code == 422

    org_ok = await client.post(
        "/admin/credentials",
        json=_create_body("openai", scope="org", org_id=str(org.id)),
    )
    assert org_ok.status_code == 201

    user_ok = await client.post(
        "/admin/credentials",
        json=_create_body("openai", scope="user", user_id=str(user.id)),
    )
    assert user_ok.status_code == 201


async def test_rotate_key_revalidates_and_reencrypts(
    api_client: tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver],
    session: AsyncSession,
    provider_validation: _Validator,
) -> None:
    client, app, resolver = api_client
    _login(app)
    provider = await _make_provider(session)
    created = await client.post("/admin/credentials", json=_create_body(provider.name))
    credential_id = created.json()["id"]
    new_secret = "sk-rotated-secret-5678"

    response = await client.patch(f"/admin/credentials/{credential_id}", json={"key": new_secret})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["last4"] == "5678"
    assert body["validation_status"] == "valid"
    assert new_secret not in response.text
    assert provider_validation.calls[-1].api_key == new_secret
    assert resolver.invalidated == [provider.name, provider.name]

    stored = await session.get(ProviderCredential, uuid.UUID(credential_id))
    assert stored is not None
    await session.refresh(stored)
    assert (
        decrypt(
            stored.ciphertext,
            get_settings().master_encryption_key.get_secret_value(),
        )
        == new_secret
    )


async def test_deactivate_and_expiry_update(
    api_client: tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver],
    session: AsyncSession,
) -> None:
    client, app, _ = api_client
    _login(app)
    provider = await _make_provider(session)
    created = await client.post("/admin/credentials", json=_create_body(provider.name))
    credential_id = created.json()["id"]

    deactivated = await client.patch(f"/admin/credentials/{credential_id}", json={"active": False})
    assert deactivated.status_code == 200
    assert deactivated.json()["active"] is False

    expires_at = datetime.now(UTC) + timedelta(days=30)
    updated = await client.patch(
        f"/admin/credentials/{credential_id}",
        json={"expires_at": expires_at.isoformat()},
    )
    assert updated.status_code == 200
    assert updated.json()["expires_at"] is not None

    cleared = await client.patch(f"/admin/credentials/{credential_id}", json={"expires_at": None})
    assert cleared.status_code == 200
    assert cleared.json()["expires_at"] is None


async def test_revalidate_endpoint(
    api_client: tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver],
    session: AsyncSession,
    provider_validation: _Validator,
) -> None:
    client, app, _ = api_client
    _login(app)
    await _make_provider(session)
    created = await client.post(
        "/admin/credentials", json=_create_body("openai", key="sk-live-secret-1111")
    )
    credential_id = created.json()["id"]

    provider_validation.result = True
    valid = await client.post(f"/admin/credentials/{credential_id}/test")
    assert valid.status_code == 200
    assert valid.json()["validation_status"] == "valid"
    assert provider_validation.calls[-1].api_key == "sk-live-secret-1111"

    provider_validation.result = False
    invalid = await client.post(f"/admin/credentials/{credential_id}/test")
    assert invalid.status_code == 200
    assert invalid.json()["validation_status"] == "invalid"

    provider_validation.error = RuntimeError("boom sk-secret-body")
    failed = await client.post(f"/admin/credentials/{credential_id}/test")
    assert failed.status_code == 400
    assert failed.json()["code"] == "credential_validation_failed"
    assert "sk-secret-body" not in failed.text


async def test_non_admin_create_scope_rules(
    api_client: tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver],
    session: AsyncSession,
) -> None:
    client, app, _ = api_client
    await _make_provider(session)
    owner = await _make_user(session)
    other = await _make_user(session)
    _login(app, role="user", user_id=str(owner.id))

    global_attempt = await client.post(
        "/admin/credentials", json=_create_body("openai", scope="global")
    )
    assert global_attempt.status_code == 403

    other_attempt = await client.post(
        "/admin/credentials",
        json=_create_body("openai", scope="user", user_id=str(other.id)),
    )
    assert other_attempt.status_code == 403

    own = await client.post(
        "/admin/credentials",
        json=_create_body("openai", scope="user", user_id=str(owner.id)),
    )
    assert own.status_code == 201
    assert own.json()["user_id"] == str(owner.id)

    implicit_owner = await client.post(
        "/admin/credentials", json=_create_body("openai", scope="user")
    )
    assert implicit_owner.status_code == 201, implicit_owner.text
    assert implicit_owner.json()["user_id"] == str(owner.id)


async def test_ownership_blocks_other_users(
    api_client: tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver],
    session: AsyncSession,
) -> None:
    client, app, _ = api_client
    _login(app)
    await _make_provider(session)
    owner = await _make_user(session)
    other = await _make_user(session)
    created = await client.post(
        "/admin/credentials",
        json=_create_body("openai", scope="user", user_id=str(owner.id)),
    )
    credential_id = created.json()["id"]

    _login(app, role="user", user_id=str(other.id))
    assert (
        await client.patch(f"/admin/credentials/{credential_id}", json={"active": False})
    ).status_code == 403
    assert (await client.delete(f"/admin/credentials/{credential_id}")).status_code == 403
    assert (await client.post(f"/admin/credentials/{credential_id}/test")).status_code == 403
    assert (await client.get("/admin/credentials")).json() == []

    _login(app, role="user", user_id=str(owner.id))
    own_update = await client.patch(f"/admin/credentials/{credential_id}", json={"active": False})
    assert own_update.status_code == 200
    listing = await client.get("/admin/credentials")
    assert len(listing.json()) == 1
    assert listing.json()[0]["user_id"] == str(owner.id)


async def test_unknown_ids_and_providers(
    api_client: tuple[httpx.AsyncClient, FastAPI, _InvalidatingResolver],
    session: AsyncSession,
) -> None:
    client, app, _ = api_client
    _login(app)
    await _make_provider(session)
    missing = uuid.uuid4()

    unknown_provider = await client.post("/admin/credentials", json=_create_body("does-not-exist"))
    assert unknown_provider.status_code == 404
    assert unknown_provider.json()["code"] == "provider_not_found"

    patch_missing = await client.patch(f"/admin/credentials/{missing}", json={"active": False})
    assert patch_missing.status_code == 404
    assert patch_missing.json()["code"] == "credential_not_found"

    delete_missing = await client.delete(f"/admin/credentials/{missing}")
    assert delete_missing.status_code == 404

    test_missing = await client.post(f"/admin/credentials/{missing}/test")
    assert test_missing.status_code == 404

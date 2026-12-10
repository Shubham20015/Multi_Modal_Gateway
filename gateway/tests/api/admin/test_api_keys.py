"""Tests for the admin gateway API-key API (GW-307)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any, Literal

import httpx
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.deps_auth import get_principal
from app.core.config import get_settings
from app.core.interfaces import Principal
from app.core.security import verify_api_key
from app.db.models import GatewayApiKey
from tests.db import conftest as db_conftest

# Re-export the real-Postgres fixtures into this module so pytest discovers
# them; ``tests/api/admin`` is not a child of ``tests/db``.
clean_database = db_conftest.clean_database
database_url = db_conftest.database_url
engine = db_conftest.engine
schema = db_conftest.schema
session = db_conftest.session


@pytest_asyncio.fixture
async def api_client(app: FastAPI, engine: AsyncEngine) -> AsyncIterator[httpx.AsyncClient]:
    """An ASGI client wired to the test engine."""
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    app.state.session_factory = factory
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def _login(
    app: FastAPI,
    *,
    role: Literal["admin", "user"] = "admin",
    user_id: str | None = None,
) -> None:
    app.dependency_overrides[get_principal] = lambda: Principal(
        key_id=f"{role}-key", role=role, user_id=user_id
    )


def _secret() -> str:
    return get_settings().master_encryption_key.get_secret_value()


def _create_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"name": "ci-key"}
    body.update(overrides)
    return body


async def test_create_returns_plaintext_once_and_list_hides_it(
    api_client: httpx.AsyncClient,
    app: FastAPI,
    session: AsyncSession,
) -> None:
    _login(app)

    response = await api_client.post(
        "/admin/api-keys",
        json=_create_body(
            requests_per_minute=30,
            tokens_per_minute=10_000,
            budget_usd="12.50",
            allowed_models=["gpt-4o", "gpt-4o-mini"],
        ),
    )

    assert response.status_code == 201, response.text
    body = response.json()
    token = body["key"]
    assert token.startswith("gw_")
    assert body["prefix"] == token[:12]
    assert body["name"] == "ci-key"
    assert body["requests_per_minute"] == 30
    assert body["tokens_per_minute"] == 10_000
    assert Decimal(body["budget_usd"]) == Decimal("12.50")
    assert body["allowed_models"] == ["gpt-4o", "gpt-4o-mini"]
    assert body["revoked"] is False
    assert "hashed_key" not in response.text

    stored = await session.scalar(select(GatewayApiKey))
    assert stored is not None
    assert stored.hashed_key != token
    assert verify_api_key(token, stored.hashed_key, _secret())

    listing = await api_client.get("/admin/api-keys")
    assert listing.status_code == 200
    items = listing.json()
    assert len(items) == 1
    assert items[0]["prefix"] == body["prefix"]
    assert "key" not in items[0]
    assert "hashed_key" not in items[0]
    assert token not in listing.text
    assert "hashed_key" not in listing.text

    single = await api_client.get(f"/admin/api-keys/{body['id']}")
    assert single.status_code == 200
    assert single.json()["prefix"] == body["prefix"]
    assert "key" not in single.json()
    assert token not in single.text


async def test_revoke_hides_and_marks_key(
    api_client: httpx.AsyncClient,
    app: FastAPI,
) -> None:
    _login(app)
    created = await api_client.post("/admin/api-keys", json=_create_body())
    key_id = created.json()["id"]

    revoked = await api_client.post(f"/admin/api-keys/{key_id}/revoke")

    assert revoked.status_code == 200
    assert revoked.json()["revoked"] is True
    assert "key" not in revoked.json()
    fetched = await api_client.get(f"/admin/api-keys/{key_id}")
    assert fetched.json()["revoked"] is True


async def test_rotate_returns_new_plaintext_and_updates_hash(
    api_client: httpx.AsyncClient,
    app: FastAPI,
    session: AsyncSession,
) -> None:
    _login(app)
    created = await api_client.post("/admin/api-keys", json=_create_body())
    key_id = created.json()["id"]
    old_token = created.json()["key"]
    old_prefix = created.json()["prefix"]

    rotated = await api_client.post(f"/admin/api-keys/{key_id}/rotate")

    assert rotated.status_code == 200, rotated.text
    payload = rotated.json()
    new_token = payload["key"]
    assert new_token.startswith("gw_")
    assert new_token != old_token
    assert payload["prefix"] == new_token[:12]
    assert payload["prefix"] != old_prefix
    assert old_token not in rotated.text
    assert "hashed_key" not in rotated.text

    stored = await session.get(GatewayApiKey, uuid.UUID(key_id))
    assert stored is not None
    await session.refresh(stored)
    assert stored.prefix == payload["prefix"]
    assert verify_api_key(new_token, stored.hashed_key, _secret())
    assert not verify_api_key(old_token, stored.hashed_key, _secret())

    listing = await api_client.get("/admin/api-keys")
    assert new_token not in listing.text


async def test_non_admin_is_forbidden(api_client: httpx.AsyncClient, app: FastAPI) -> None:
    _login(app, role="user", user_id=str(uuid.uuid4()))

    create = await api_client.post("/admin/api-keys", json=_create_body())
    assert create.status_code == 403
    assert create.json()["code"] == "forbidden"

    listing = await api_client.get("/admin/api-keys")
    assert listing.status_code == 403


async def test_unknown_ids_return_404(api_client: httpx.AsyncClient, app: FastAPI) -> None:
    _login(app)
    missing = uuid.uuid4()

    fetched = await api_client.get(f"/admin/api-keys/{missing}")
    assert fetched.status_code == 404
    assert fetched.json()["code"] == "api_key_not_found"

    revoked = await api_client.post(f"/admin/api-keys/{missing}/revoke")
    assert revoked.status_code == 404

    rotated = await api_client.post(f"/admin/api-keys/{missing}/rotate")
    assert rotated.status_code == 404

    deleted = await api_client.delete(f"/admin/api-keys/{missing}")
    assert deleted.status_code == 404


async def test_delete_removes_key(api_client: httpx.AsyncClient, app: FastAPI) -> None:
    _login(app)
    created = await api_client.post("/admin/api-keys", json=_create_body())
    key_id = created.json()["id"]

    deleted = await api_client.delete(f"/admin/api-keys/{key_id}")

    assert deleted.status_code == 204
    assert (await api_client.get(f"/admin/api-keys/{key_id}")).status_code == 404
    assert (await api_client.get("/admin/api-keys")).json() == []

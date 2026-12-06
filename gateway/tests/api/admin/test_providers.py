"""Tests for the admin providers API (GW-303)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Callable
from typing import Literal

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from app.api.deps_auth import get_principal
from app.core.interfaces import Principal
from tests.db import conftest as db_conftest
from tests.fakes.services import FakeModelRegistry, FakePricingTable

# Re-export the real-Postgres fixtures into this module so pytest discovers
# them; ``tests/api`` is a sibling of ``tests/db``, not a child.
clean_database = db_conftest.clean_database
database_url = db_conftest.database_url
engine = db_conftest.engine
schema = db_conftest.schema
session = db_conftest.session


@pytest.fixture
async def api(app: FastAPI, engine: AsyncEngine) -> AsyncIterator[httpx.AsyncClient]:
    """An ASGI client wired to the test database and fake snapshots."""
    app.state.session_factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    app.state.model_registry = FakeModelRegistry()
    app.state.pricing_table = FakePricingTable()

    async with httpx.AsyncClient() as upstream:
        app.state.http_client = upstream
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client

    app.dependency_overrides.clear()


@pytest.fixture
def login(app: FastAPI) -> Callable[[Literal["admin", "user"]], Principal]:
    """Install a principal for the caller role used by the request."""

    def _login(role: Literal["admin", "user"] = "admin") -> Principal:
        principal = Principal(key_id=f"{role}-key", role=role, user_id=str(uuid.uuid4()))
        app.dependency_overrides[get_principal] = lambda: principal
        return principal

    return _login


def _payload(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "name": f"provider-{uuid.uuid4().hex[:8]}",
        "type": "openai",
        "base_url": None,
        "enabled": True,
    }
    body.update(overrides)
    return body


async def test_provider_crud_happy_path(
    api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("admin")

    created = await api.post("/admin/providers", json=_payload(name="acme"))
    assert created.status_code == 201
    body = created.json()
    assert body["name"] == "acme"
    assert body["type"] == "openai"
    assert body["enabled"] is True
    provider_id = body["id"]

    listed = await api.get("/admin/providers")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [provider_id]

    fetched = await api.get(f"/admin/providers/{provider_id}")
    assert fetched.status_code == 200
    assert fetched.json()["name"] == "acme"

    updated = await api.patch(
        f"/admin/providers/{provider_id}",
        json={"base_url": "https://upstream.test/v1", "enabled": False},
    )
    assert updated.status_code == 200
    assert updated.json()["base_url"] == "https://upstream.test/v1"
    assert updated.json()["enabled"] is False

    deleted = await api.delete(f"/admin/providers/{provider_id}")
    assert deleted.status_code == 204

    missing = await api.get(f"/admin/providers/{provider_id}")
    assert missing.status_code == 404
    assert missing.json()["code"] == "provider_not_found"


async def test_unknown_provider_type_is_rejected(
    api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("admin")

    response = await api.post("/admin/providers", json=_payload(type="not-an-adapter"))

    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "invalid_provider_type"
    assert "not-an-adapter" in body["message"]


async def test_unknown_type_on_patch_is_rejected(
    api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("admin")
    created = await api.post("/admin/providers", json=_payload())
    provider_id = created.json()["id"]

    response = await api.patch(f"/admin/providers/{provider_id}", json={"type": "not-an-adapter"})

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_provider_type"


async def test_duplicate_provider_name_conflicts(
    api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("admin")

    first = await api.post("/admin/providers", json=_payload(name="duplicate"))
    assert first.status_code == 201

    second = await api.post("/admin/providers", json=_payload(name="duplicate"))
    assert second.status_code == 409
    assert second.json()["code"] == "provider_exists"


async def test_duplicate_name_on_patch_conflicts(
    api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("admin")
    first = (await api.post("/admin/providers", json=_payload(name="first"))).json()
    second = (await api.post("/admin/providers", json=_payload(name="second"))).json()

    response = await api.patch(f"/admin/providers/{second['id']}", json={"name": "first"})

    assert response.status_code == 409
    assert response.json()["code"] == "provider_exists"
    assert first["name"] == "first"


async def test_missing_provider_is_404(
    api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("admin")
    missing_id = uuid.uuid4()

    for method, path, payload in (
        ("get", f"/admin/providers/{missing_id}", None),
        ("patch", f"/admin/providers/{missing_id}", {"enabled": False}),
        ("delete", f"/admin/providers/{missing_id}", None),
    ):
        response = await api.request(method.upper(), path, json=payload)
        assert response.status_code == 404
        assert response.json()["code"] == "provider_not_found"


async def test_disabling_provider_invalidates_registry(
    app: FastAPI, api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("admin")
    registry = app.state.model_registry
    assert isinstance(registry, FakeModelRegistry)

    created = await api.post("/admin/providers", json=_payload())
    assert created.status_code == 201
    after_create = registry.invalidations
    assert after_create >= 1

    disabled = await api.patch(f"/admin/providers/{created.json()['id']}", json={"enabled": False})
    assert disabled.status_code == 200
    assert registry.invalidations > after_create


async def test_non_admin_is_forbidden(
    api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("user")

    response = await api.get("/admin/providers")

    assert response.status_code == 403
    assert response.json()["code"] == "forbidden"

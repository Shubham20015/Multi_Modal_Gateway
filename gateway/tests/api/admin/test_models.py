"""Tests for the admin models API (GW-305)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Callable
from decimal import Decimal
from typing import Literal

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.deps_auth import get_principal
from app.core.interfaces import Principal
from app.db.models import ModelPricing, Provider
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


async def _make_provider(session: AsyncSession, name: str = "openai") -> Provider:
    provider = Provider(name=name, type="openai", enabled=True)
    session.add(provider)
    await session.commit()
    return provider


def _payload(provider: str, **overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "provider": provider,
        "model_name": "gpt-test",
        "alias": None,
        "capabilities": ["text"],
        "input_modalities": ["text"],
        "context_window": 128_000,
        "max_output_tokens": 4096,
        "enabled": False,
    }
    body.update(overrides)
    return body


async def test_model_crud_happy_path(
    api: httpx.AsyncClient, session: AsyncSession, login: Callable[..., Principal]
) -> None:
    login("admin")
    provider = await _make_provider(session, "alpha")

    created = await api.post(
        "/admin/models",
        json=_payload(
            "alpha",
            model_name="alpha-large",
            capabilities=["vision", "tools"],
            input_modalities=["text", "image"],
        ),
    )
    assert created.status_code == 201
    body = created.json()
    assert body["provider"] == "alpha"
    assert body["model_name"] == "alpha-large"
    assert body["alias"] is None
    assert body["capabilities"] == ["vision", "tools"]
    assert body["input_modalities"] == ["text", "image"]
    assert body["enabled"] is False
    assert body["id"]
    assert provider.name == "alpha"

    listed = await api.get("/admin/models")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [body["id"]]

    filtered = await api.get("/admin/models", params={"provider": "alpha"})
    assert [item["id"] for item in filtered.json()] == [body["id"]]

    empty = await api.get("/admin/models", params={"provider": "other"})
    assert empty.json() == []

    fetched = await api.get(f"/admin/models/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["model_name"] == "alpha-large"

    updated = await api.patch(
        f"/admin/models/{body['id']}",
        json={"alias": "alpha-alias", "capabilities": ["vision"]},
    )
    assert updated.status_code == 200
    assert updated.json()["alias"] == "alpha-alias"
    assert updated.json()["capabilities"] == ["vision"]

    deleted = await api.delete(f"/admin/models/{body['id']}")
    assert deleted.status_code == 204

    missing = await api.get(f"/admin/models/{body['id']}")
    assert missing.status_code == 404
    assert missing.json()["code"] == "model_not_found"


async def test_duplicate_alias_conflicts(
    api: httpx.AsyncClient, session: AsyncSession, login: Callable[..., Principal]
) -> None:
    login("admin")
    await _make_provider(session, "alpha")
    await _make_provider(session, "beta")

    first = await api.post("/admin/models", json=_payload("alpha", alias="shared"))
    assert first.status_code == 201

    second = await api.post("/admin/models", json=_payload("beta", alias="shared"))
    assert second.status_code == 409
    assert second.json()["code"] == "model_alias_exists"


async def test_duplicate_provider_and_name_conflicts(
    api: httpx.AsyncClient, session: AsyncSession, login: Callable[..., Principal]
) -> None:
    login("admin")
    await _make_provider(session, "alpha")

    first = await api.post("/admin/models", json=_payload("alpha", model_name="same"))
    assert first.status_code == 201

    second = await api.post("/admin/models", json=_payload("alpha", model_name="same"))
    assert second.status_code == 409
    assert second.json()["code"] == "model_exists"


async def test_create_enabled_without_price_is_rejected(
    api: httpx.AsyncClient, session: AsyncSession, login: Callable[..., Principal]
) -> None:
    login("admin")
    await _make_provider(session, "alpha")

    response = await api.post("/admin/models", json=_payload("alpha", enabled=True))

    assert response.status_code == 409
    body = response.json()
    assert body["code"] == "price_required"
    assert "price" in body["message"].lower()


async def test_patch_enable_without_price_is_rejected(
    api: httpx.AsyncClient, session: AsyncSession, login: Callable[..., Principal]
) -> None:
    login("admin")
    await _make_provider(session, "alpha")
    created = await api.post("/admin/models", json=_payload("alpha"))
    model_id = created.json()["id"]

    rejected = await api.patch(f"/admin/models/{model_id}", json={"enabled": True})
    assert rejected.status_code == 409
    assert rejected.json()["code"] == "price_required"

    session.add(
        ModelPricing(
            model_id=uuid.UUID(model_id),
            input_price_per_1m=Decimal("1.00000000"),
            output_price_per_1m=Decimal("2.00000000"),
        )
    )
    await session.commit()

    enabled = await api.patch(f"/admin/models/{model_id}", json={"enabled": True})
    assert enabled.status_code == 200
    assert enabled.json()["enabled"] is True


async def test_unknown_provider_is_404(
    api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("admin")

    response = await api.post("/admin/models", json=_payload("does-not-exist"))

    assert response.status_code == 404
    assert response.json()["code"] == "provider_not_found"


async def test_unknown_model_is_404(
    api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("admin")
    missing_id = uuid.uuid4()

    for method, payload in (
        ("get", None),
        ("patch", {"alias": "nope"}),
        ("delete", None),
    ):
        response = await api.request(method.upper(), f"/admin/models/{missing_id}", json=payload)
        assert response.status_code == 404
        assert response.json()["code"] == "model_not_found"


async def test_model_writes_invalidate_registry(
    app: FastAPI, api: httpx.AsyncClient, session: AsyncSession, login: Callable[..., Principal]
) -> None:
    login("admin")
    await _make_provider(session, "alpha")
    registry = app.state.model_registry
    pricing = app.state.pricing_table
    assert isinstance(registry, FakeModelRegistry)
    assert isinstance(pricing, FakePricingTable)

    created = await api.post("/admin/models", json=_payload("alpha"))
    assert created.status_code == 201
    assert registry.invalidations >= 1
    assert pricing.invalidations >= 1

    before_registry = registry.invalidations
    before_pricing = pricing.invalidations
    deleted = await api.delete(f"/admin/models/{created.json()['id']}")
    assert deleted.status_code == 204
    assert registry.invalidations > before_registry
    assert pricing.invalidations > before_pricing


async def test_non_admin_is_forbidden(
    api: httpx.AsyncClient, login: Callable[..., Principal]
) -> None:
    login("user")

    response = await api.get("/admin/models")

    assert response.status_code == 403
    assert response.json()["code"] == "forbidden"

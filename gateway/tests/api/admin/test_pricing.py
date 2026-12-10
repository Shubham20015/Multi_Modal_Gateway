"""API tests for the admin pricing router (GW-306)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.deps_auth import get_principal
from app.core.interfaces import Principal
from app.db.models import Model, ModelPricing, Provider
from tests.db import conftest as db_conftest
from tests.fakes.services import FakePricingTable

# Re-export the real-Postgres fixtures into this module so pytest discovers
# them; ``tests/api/admin`` is not a child of ``tests/db``.
clean_database = db_conftest.clean_database
database_url = db_conftest.database_url
engine = db_conftest.engine
schema = db_conftest.schema
session = db_conftest.session


@pytest.fixture
def pricing_table() -> FakePricingTable:
    """The fake snapshot installed on ``app.state`` for invalidation assertions."""
    return FakePricingTable()


@pytest_asyncio.fixture
async def api_client(
    app: FastAPI,
    engine: AsyncEngine,
    pricing_table: FakePricingTable,
) -> AsyncIterator[httpx.AsyncClient]:
    app.state.session_factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    app.state.pricing_table = pricing_table
    app.dependency_overrides[get_principal] = lambda: Principal(
        key_id="admin-test-key", role="admin"
    )
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def _body(
    model: str,
    *,
    effective_from: str = "2026-01-01T00:00:00Z",
    input_price: str = "1.5",
    output_price: str = "2.5",
) -> dict[str, Any]:
    return {
        "model": model,
        "input_price_per_1m": input_price,
        "output_price_per_1m": output_price,
        "effective_from": effective_from,
    }


async def _seed_model(
    session: AsyncSession,
    *,
    model_name: str = "gpt-test",
    alias: str | None = "test-alias",
) -> Model:
    provider = Provider(name=f"provider-{uuid.uuid4().hex}", type="openai")
    session.add(provider)
    await session.flush()
    model = Model(
        provider_id=provider.id,
        model_name=model_name,
        alias=alias,
        capabilities=[],
        input_modalities=["text"],
        context_window=128_000,
        max_output_tokens=4_096,
        enabled=True,
    )
    session.add(model)
    await session.commit()
    return model


async def test_add_price_creates_row_and_invalidates(
    api_client: httpx.AsyncClient,
    pricing_table: FakePricingTable,
    session: AsyncSession,
) -> None:
    model = await _seed_model(session)

    response = await api_client.post("/admin/pricing", json=_body("gpt-test"))

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["model_id"] == str(model.id)
    assert body["model"] == "gpt-test"
    assert Decimal(body["input_price_per_1m"]) == Decimal("1.5")
    assert Decimal(body["output_price_per_1m"]) == Decimal("2.5")
    assert body["effective_from"].startswith("2026-01-01")
    assert pricing_table.invalidations == 1

    stored = (await session.scalars(select(ModelPricing))).all()
    assert len(stored) == 1
    assert stored[0].model_id == model.id


async def test_price_history_is_append_only_and_ordered(
    api_client: httpx.AsyncClient,
    pricing_table: FakePricingTable,
    session: AsyncSession,
) -> None:
    await _seed_model(session)

    first = await api_client.post(
        "/admin/pricing",
        json=_body("test-alias", effective_from="2026-02-01T00:00:00Z", input_price="1.0"),
    )
    second = await api_client.post(
        "/admin/pricing",
        json=_body("gpt-test", effective_from="2026-01-01T00:00:00Z", input_price="2.0"),
    )
    assert first.status_code == 201, first.text
    assert second.status_code == 201, second.text

    history = await api_client.get("/admin/pricing", params={"model": "test-alias"})
    assert history.status_code == 200, history.text
    rows = history.json()
    assert [Decimal(row["input_price_per_1m"]) for row in rows] == [
        Decimal("2.0"),
        Decimal("1.0"),
    ]
    assert [row["effective_from"][:10] for row in rows] == ["2026-01-01", "2026-02-01"]

    by_name = await api_client.get("/admin/pricing", params={"model": "gpt-test"})
    assert by_name.status_code == 200
    assert len(by_name.json()) == 2
    assert pricing_table.invalidations == 2


async def test_history_reads_directly_seeded_rows(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    model = await _seed_model(session)
    session.add_all(
        [
            ModelPricing(
                model_id=model.id,
                input_price_per_1m=Decimal("3"),
                output_price_per_1m=Decimal("4"),
                effective_from=datetime(2026, 3, 1, tzinfo=UTC),
            ),
            ModelPricing(
                model_id=model.id,
                input_price_per_1m=Decimal("1"),
                output_price_per_1m=Decimal("2"),
                effective_from=datetime(2026, 1, 1, tzinfo=UTC),
            ),
        ]
    )
    await session.commit()

    response = await api_client.get("/admin/pricing", params={"model": "test-alias"})

    assert response.status_code == 200, response.text
    rows = response.json()
    assert [row["effective_from"][:10] for row in rows] == ["2026-01-01", "2026-03-01"]
    assert [Decimal(row["input_price_per_1m"]) for row in rows] == [
        Decimal("1"),
        Decimal("3"),
    ]


async def test_non_admin_is_forbidden(
    api_client: httpx.AsyncClient,
    app: FastAPI,
) -> None:
    app.dependency_overrides[get_principal] = lambda: Principal(key_id="user-key", role="user")

    response = await api_client.post("/admin/pricing", json=_body("gpt-test"))

    assert response.status_code == 403
    assert response.json()["code"] == "forbidden"


async def test_duplicate_effective_from_returns_409(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    await _seed_model(session)
    body = _body("gpt-test")

    assert (await api_client.post("/admin/pricing", json=body)).status_code == 201
    duplicate = await api_client.post("/admin/pricing", json=body)

    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "price_exists"
    stored = (await session.scalars(select(ModelPricing))).all()
    assert len(stored) == 1


async def test_unknown_model_returns_404(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    await _seed_model(session)

    created = await api_client.post("/admin/pricing", json=_body("does-not-exist"))
    history = await api_client.get("/admin/pricing", params={"model": "does-not-exist"})

    assert created.status_code == 404
    assert created.json()["code"] == "model_not_found"
    assert history.status_code == 404
    assert history.json()["code"] == "model_not_found"


async def test_negative_price_is_rejected_by_validation(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    await _seed_model(session)

    response = await api_client.post("/admin/pricing", json=_body("gpt-test", input_price="-0.01"))

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    stored = (await session.scalars(select(ModelPricing))).all()
    assert stored == []


async def test_list_all_prices_paginates(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    await _seed_model(session, model_name="model-a", alias="alias-a")
    await _seed_model(session, model_name="model-b", alias="alias-b")
    assert (
        await api_client.post(
            "/admin/pricing",
            json=_body("alias-a", effective_from="2026-01-01T00:00:00Z"),
        )
    ).status_code == 201
    assert (
        await api_client.post(
            "/admin/pricing",
            json=_body("alias-b", effective_from="2026-01-01T00:00:00Z"),
        )
    ).status_code == 201

    first_page = await api_client.get("/admin/pricing", params={"limit": 1, "offset": 0})
    second_page = await api_client.get("/admin/pricing", params={"limit": 1, "offset": 1})

    assert first_page.status_code == 200, first_page.text
    assert first_page.json()["total"] == 2
    assert first_page.json()["limit"] == 1
    assert first_page.json()["offset"] == 0
    assert [row["model"] for row in first_page.json()["items"]] == ["model-a"]
    assert [row["model"] for row in second_page.json()["items"]] == ["model-b"]

    capped = await api_client.get("/admin/pricing", params={"limit": 201})
    assert capped.status_code == 422

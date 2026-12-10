"""API tests for GET /v1/models (GW-302)."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from fastapi import FastAPI

from app.api.deps import get_model_registry, get_pricing_table
from app.api.deps_auth import get_principal
from app.core.interfaces import Price, Principal
from tests.fakes.services import FakeModelRegistry, FakePricingTable, model_info


def _install(
    app: FastAPI,
    *,
    principal: Principal | None = None,
    pricing: FakePricingTable | None = None,
) -> FakeModelRegistry:
    registry = FakeModelRegistry(
        models=[
            model_info(
                "vision-model",
                provider="fake",
                alias="vision",
                capabilities=("vision", "streaming"),
                modalities=("text", "image"),
            ),
            model_info("text-model", provider="other"),
            model_info("disabled-model", provider="fake", enabled=False),
            model_info("restricted", provider="fake"),
        ]
    )
    app.dependency_overrides[get_principal] = lambda: principal or Principal(key_id="key-1")
    app.dependency_overrides[get_model_registry] = lambda: registry
    app.dependency_overrides[get_pricing_table] = lambda: pricing or FakePricingTable()
    return registry


def _price() -> Price:
    return Price(
        input_per_1m=Decimal("0.15"),
        output_per_1m=Decimal("0.60"),
        cached_input_per_1m=Decimal("0.075"),
        effective_from=datetime.now(UTC),
    )


async def test_lists_enabled_models_with_price(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    pricing.add("vision-model", _price())
    _install(app, pricing=pricing)

    response = await client.get("/v1/models")

    assert response.status_code == 200
    models = response.json()
    ids = [model["id"] for model in models]
    assert ids == ["vision-model", "text-model", "restricted"]
    assert "disabled-model" not in ids
    vision = next(model for model in models if model["id"] == "vision-model")
    assert vision["alias"] == "vision"
    assert vision["capabilities"] == ["streaming", "vision"]
    assert vision["price"]["input_per_1m"] == "0.15"
    text = next(model for model in models if model["id"] == "text-model")
    assert text["price"] is None


async def test_filters_by_capability_and_provider(app: FastAPI, client: Any) -> None:
    _install(app)

    vision = await client.get("/v1/models", params={"capability": "vision"})
    fake = await client.get("/v1/models", params={"provider": "fake"})

    assert [model["id"] for model in vision.json()] == ["vision-model"]
    assert [model["id"] for model in fake.json()] == ["vision-model", "restricted"]


async def test_hides_models_the_key_may_not_use(app: FastAPI, client: Any) -> None:
    _install(
        app,
        principal=Principal(key_id="key-1", allowed_models=frozenset({"vision", "restricted"})),
    )

    response = await client.get("/v1/models")

    assert [model["id"] for model in response.json()] == ["vision-model", "restricted"]


async def test_unknown_capability_returns_empty_list(app: FastAPI, client: Any) -> None:
    _install(app)

    response = await client.get("/v1/models", params={"capability": "audio"})

    assert response.status_code == 200
    assert response.json() == []

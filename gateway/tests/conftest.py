"""Shared test environment and cross-cutting fixtures.

Settings are loaded from the environment at import time, so required secrets
must be present before any application module is imported. The ``setdefault``
calls below therefore run before the application is imported.

Database tests use the real-Postgres fixtures in ``tests/db/conftest.py``
(``schema``, ``clean_database``, ``engine``, ``session``). Nothing here starts
a database: the factory helpers return plain dictionaries that later waves can
hand to an ORM model or an API request without a live connection.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import httpx
import pytest
import respx
from cryptography.fernet import Fernet
from fastapi import FastAPI

os.environ.setdefault("ENVIRONMENT", "test")
os.environ.setdefault("MASTER_ENCRYPTION_KEY", Fernet.generate_key().decode())
os.environ.setdefault("ADMIN_BOOTSTRAP_KEY", "gw_test_bootstrap_key")


@pytest.fixture
def app() -> FastAPI:
    """A fresh ASGI application using the test settings."""
    from app.main import create_app

    return create_app()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """An in-process HTTP client for the FastAPI app.

    ``httpx.ASGITransport`` does not run the lifespan, so the shared upstream
    client is attached explicitly. This keeps the fixture fast and free of DB
    or Redis connections.
    """
    async with httpx.AsyncClient() as upstream:
        app.state.http_client = upstream
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as http_client:
            yield http_client


@pytest.fixture
def respx_router() -> Iterator[respx.Router]:
    """A respx router shared by the test; no request leaves the process."""
    with respx.mock(assert_all_called=False) as router:
        yield router


def _merge(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    values = dict(defaults)
    values.update(overrides)
    return values


@pytest.fixture
def user_factory() -> Callable[..., dict[str, Any]]:
    """Build user rows as dictionaries (no DB required)."""

    def make(**overrides: Any) -> dict[str, Any]:
        suffix = uuid.uuid4().hex[:12]
        return _merge(
            {
                "id": uuid.uuid4(),
                "email": f"user-{suffix}@example.test",
                "full_name": "Test User",
                "role": "user",
                "is_active": True,
                "org_id": None,
            },
            overrides,
        )

    return make


@pytest.fixture
def api_key_factory() -> Callable[..., dict[str, Any]]:
    """Build gateway API-key rows with a unique prefix and safe defaults."""

    def make(**overrides: Any) -> dict[str, Any]:
        suffix = uuid.uuid4().hex[:12]
        return _merge(
            {
                "id": uuid.uuid4(),
                "name": "test-key",
                "prefix": f"gw_{suffix}",
                "hashed_key": uuid.uuid4().hex * 2,
                "user_id": None,
                "org_id": None,
                "requests_per_minute": 60,
                "tokens_per_minute": None,
                "budget_usd": Decimal("10.00"),
                "allowed_models": None,
                "expires_at": None,
                "revoked": False,
            },
            overrides,
        )

    return make


@pytest.fixture
def model_factory() -> Callable[..., dict[str, Any]]:
    """Build model rows as dictionaries, vision-capable by default."""

    def make(**overrides: Any) -> dict[str, Any]:
        return _merge(
            {
                "id": uuid.uuid4(),
                "provider_id": uuid.uuid4(),
                "model_name": "gpt-4o-mini",
                "alias": None,
                "capabilities": ["vision", "tools", "streaming"],
                "input_modalities": ["text", "image"],
                "context_window": 128_000,
                "max_output_tokens": 4_096,
                "enabled": True,
            },
            overrides,
        )

    return make


@pytest.fixture
def price_factory() -> Callable[..., dict[str, Any]]:
    """Build time-versioned price rows using ``Decimal`` for money."""

    def make(**overrides: Any) -> dict[str, Any]:
        return _merge(
            {
                "id": uuid.uuid4(),
                "model_id": uuid.uuid4(),
                "input_price_per_1m": Decimal("0.15000000"),
                "output_price_per_1m": Decimal("0.60000000"),
                "cached_input_price_per_1m": None,
                "per_image_usd": None,
                "per_audio_second_usd": None,
                "effective_from": datetime.now(UTC),
            },
            overrides,
        )

    return make

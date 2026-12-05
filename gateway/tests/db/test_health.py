"""Readiness probe tests against the real database and an unreachable target."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

from app.db.health import database_ready, router

UNREACHABLE_URL = "postgresql+asyncpg://gateway:gateway@127.0.0.1:1/gateway_test"


def _app(engine: AsyncEngine) -> FastAPI:
    application = FastAPI(
        telemetry={"tracing": False, "logs": False, "metrics": False},
    )
    application.include_router(router)
    application.state.engine = engine
    return application


@pytest_asyncio.fixture
async def app(engine: AsyncEngine) -> AsyncIterator[FastAPI]:
    yield _app(engine)


async def test_database_ready_true(engine: AsyncEngine) -> None:
    assert await database_ready(engine) is True


async def test_ready_endpoint_returns_200(app: FastAPI) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


async def test_unreachable_database_returns_503() -> None:
    bad_engine = create_async_engine(
        UNREACHABLE_URL,
        poolclass=NullPool,
        connect_args={"timeout": 1},
    )
    try:
        assert await database_ready(bad_engine) is False

        application = _app(bad_engine)

        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/ready")

        assert response.status_code == 503
        assert response.json() == {"status": "not_ready"}
    finally:
        await bad_engine.dispose()

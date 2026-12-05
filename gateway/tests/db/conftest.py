"""Fixtures for the real-Postgres database tests.

The schema is created once per session and dropped afterwards. Every test gets
a clean set of tables; when the configured database is unreachable the whole
directory is skipped with an actionable message instead of hanging.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

import app.db.models  # noqa: F401  # registers all tables on the metadata
from app.db.base import Base

DEFAULT_TEST_DATABASE_URL = "postgresql+asyncpg://gateway:gateway@127.0.0.1:55432/gateway_test"
CONNECT_TIMEOUT_S = 5.0


def _database_url() -> str:
    return os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)


def _new_engine(url: str) -> AsyncEngine:
    return create_async_engine(
        url,
        poolclass=NullPool,
        connect_args={"timeout": CONNECT_TIMEOUT_S},
    )


def _truncate(url: str) -> None:
    async def run() -> None:
        engine = _new_engine(url)
        try:
            tables = ", ".join(f'"{table.name}"' for table in Base.metadata.sorted_tables)
            async with engine.begin() as connection:
                await connection.execute(text(f"TRUNCATE TABLE {tables} RESTART IDENTITY CASCADE"))
        finally:
            await engine.dispose()

    asyncio.run(run())


@pytest.fixture(scope="session")
def database_url() -> str:
    return _database_url()


@pytest.fixture(scope="session")
def schema(database_url: str) -> Iterator[None]:
    async def create() -> None:
        engine = _new_engine(database_url)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(Base.metadata.drop_all)
                await connection.run_sync(Base.metadata.create_all)
        finally:
            await engine.dispose()

    try:
        asyncio.run(create())
    except Exception as exc:  # pragma: no cover - environment guard
        pytest.skip(
            f"PostgreSQL is unreachable at {database_url!r}: {exc}. "
            "Start the test container or set TEST_DATABASE_URL."
        )

    yield

    async def drop() -> None:
        engine = _new_engine(database_url)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(Base.metadata.drop_all)
        finally:
            await engine.dispose()

    asyncio.run(drop())


@pytest.fixture
def clean_database(schema: None, database_url: str) -> Iterator[None]:
    """Truncate every table before and after a test."""
    _truncate(database_url)
    yield
    _truncate(database_url)


@pytest_asyncio.fixture
async def engine(clean_database: None, database_url: str) -> AsyncIterator[AsyncEngine]:
    engine = _new_engine(database_url)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def session(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with factory() as db_session:
        yield db_session

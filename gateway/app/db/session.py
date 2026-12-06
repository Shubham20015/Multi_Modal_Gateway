"""Async engine and session management for the gateway."""

from __future__ import annotations

from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any

from fastapi import Request
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings


def create_engine(database_url: str | None = None, **kwargs: Any) -> AsyncEngine:
    """Build a new async engine for ``database_url``.

    ``pool_pre_ping`` avoids handing out stale connections after a database
    restart or a network blip.
    """
    url = database_url or get_settings().database_url
    return create_async_engine(url, pool_pre_ping=True, **kwargs)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Return a session factory that leaves objects usable after commit."""
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


@lru_cache(maxsize=1)
def get_engine() -> AsyncEngine:
    """Return the process-wide engine built from application settings."""
    return create_engine()


@lru_cache(maxsize=1)
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the process-wide session factory."""
    return create_session_factory(get_engine())


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding one session per request.

    The application lifespan installs a session factory on ``app.state`` so the
    dependency uses the same engine as the rest of the wiring. Tests that never
    run the lifespan fall back to the process-wide factory.
    """
    factory = getattr(request.app.state, "session_factory", None) or get_session_factory()
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise

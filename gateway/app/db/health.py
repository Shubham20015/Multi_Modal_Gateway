"""Readiness probe for database connectivity.

The router is intentionally not mounted here; ``app.main`` (owned by the
orchestrator) decides where ``/ready`` lives.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.db.session import get_engine

router = APIRouter(tags=["ops"])


async def database_ready(engine: AsyncEngine) -> bool:
    """Return ``True`` when a trivial query succeeds against ``engine``."""
    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@router.get("/ready", response_model=None)
async def readiness(request: Request) -> JSONResponse:
    """Report readiness, preferring an engine supplied by the application."""
    engine: AsyncEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        engine = get_engine()

    if await database_ready(engine):
        return JSONResponse({"status": "ready"}, status_code=200)
    return JSONResponse({"status": "not_ready"}, status_code=503)

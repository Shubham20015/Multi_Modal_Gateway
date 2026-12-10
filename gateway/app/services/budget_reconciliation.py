"""Scheduled reconciliation of Redis budget counters from ``request_logs``.

Redis reservations protect the hot request path, while Postgres request logs
are the durable source of truth.  This module periodically rewrites the
current UTC day and month counters from those logs so a Redis restart or a
missed settlement cannot permanently under- or over-count a key's spend.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import RequestLog
from app.observability.logging import get_logger
from app.services.budget import BudgetManager, Period

__all__ = ["reconcile_budgets", "run_budget_reconciliation_loop"]

logger = get_logger(__name__)


def _period_start(now: datetime, period: Period) -> datetime:
    if period == "day":
        return datetime(now.year, now.month, now.day, tzinfo=UTC)
    return datetime(now.year, now.month, 1, tzinfo=UTC)


async def _reconcile_period(
    session: AsyncSession,
    budgets: BudgetManager,
    *,
    start: datetime,
    period: Period,
) -> int:
    statement = (
        select(
            RequestLog.api_key_id,
            func.coalesce(func.sum(RequestLog.cost_usd), Decimal("0")),
        )
        .where(RequestLog.api_key_id.is_not(None), RequestLog.created_at >= start)
        .group_by(RequestLog.api_key_id)
    )
    rows = (await session.execute(statement)).all()
    for key_id, spend in rows:
        if key_id is None:  # Narrowed by SQL, retained for type safety.
            continue
        await budgets.reconcile(str(key_id), Decimal(str(spend)), period=period)
    return len(rows)


async def reconcile_budgets(
    session_factory: async_sessionmaker[AsyncSession],
    budgets: BudgetManager,
    *,
    now: datetime | None = None,
) -> tuple[int, int]:
    """Rewrite daily and monthly counters from durable request-log totals."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    async with session_factory() as session:
        day = await _reconcile_period(
            session,
            budgets,
            start=_period_start(moment, "day"),
            period="day",
        )
        month = await _reconcile_period(
            session,
            budgets,
            start=_period_start(moment, "month"),
            period="month",
        )
    logger.info("budget_reconciled", daily_keys=day, monthly_keys=month)
    return day, month


async def run_budget_reconciliation_loop(
    session_factory: async_sessionmaker[AsyncSession],
    budgets: BudgetManager,
    interval_s: float,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Reconcile forever without allowing a transient database fault to stop it."""
    while True:
        try:
            await reconcile_budgets(session_factory, budgets)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # The next scheduled run can repair it.
            logger.warning("budget_reconciliation_failed", error=type(exc).__name__)
        await sleep(interval_s)


async def stop_budget_reconciliation(task: asyncio.Task[None] | None) -> None:
    """Cancel a reconciliation task cleanly during application shutdown."""
    if task is None:
        return
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task

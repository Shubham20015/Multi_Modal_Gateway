"""Admin usage and log query API (GW-308).

Both endpoints filter in SQL and never load the full table into Python. The
log query pages through ``request_logs`` with the indexed ``created_at`` and
``api_key_id`` predicates; the usage query aggregates in the database and
computes rates there as well.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import Float, func, or_, select

from app.api.deps import SessionDep
from app.api.deps_auth import require_admin
from app.db.models import RequestLog

__all__ = ["LogItem", "LogList", "UsageRow", "router"]

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
)

GroupBy = Literal["model", "provider", "key", "day"]

MAX_WINDOW = timedelta(days=90)
DEFAULT_WINDOW = timedelta(days=7)


class LogItem(BaseModel):
    """One request-log row exposed to administrators."""

    request_id: str
    api_key_id: UUID | None = None
    model_requested: str
    model_used: str | None = None
    provider: str | None = None
    status: str
    error_code: str | None = None
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    latency_ms: int | None = None
    fallback_trace: list[dict[str, Any]]
    created_at: datetime


class LogList(BaseModel):
    """A page of request logs plus the total matching row count."""

    items: list[LogItem]
    total: int
    limit: int
    offset: int


class UsageRow(BaseModel):
    """One aggregate row for a usage group."""

    key: str | None
    requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    avg_latency_ms: float
    error_rate: float
    fallback_rate: float


def _as_utc(value: datetime) -> datetime:
    """Return a timezone-aware UTC datetime, assuming UTC when naive."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _window_error(message: str) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={"code": "validation_error", "message": message},
    )


def _validate_range(start: datetime, end: datetime) -> None:
    if end < start:
        raise _window_error("'to' must not be earlier than 'from'.")
    if end - start > MAX_WINDOW:
        raise _window_error("Time window must not exceed 90 days.")


def _resolve_window(
    from_: datetime | None,
    to: datetime | None,
) -> tuple[datetime, datetime]:
    """Apply the usage defaults (last 7 days) and enforce the 90-day cap."""
    end = _as_utc(to) if to is not None else datetime.now(UTC)
    start = _as_utc(from_) if from_ is not None else end - DEFAULT_WINDOW
    _validate_range(start, end)
    return start, end


def _log_item(row: RequestLog) -> LogItem:
    return LogItem(
        request_id=row.request_id,
        api_key_id=row.api_key_id,
        model_requested=row.model_requested,
        model_used=row.model_used,
        provider=row.provider,
        status=row.status,
        error_code=row.error_code,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        cost_usd=row.cost_usd,
        latency_ms=row.latency_ms,
        fallback_trace=row.fallback_trace,
        created_at=row.created_at,
    )


def _group_column(group_by: GroupBy) -> Any:
    if group_by == "model":
        return func.coalesce(RequestLog.model_used, RequestLog.model_requested)
    if group_by == "provider":
        return RequestLog.provider
    if group_by == "key":
        return RequestLog.api_key_id
    return func.date_trunc("day", RequestLog.created_at)


def _format_key(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return _as_utc(value).isoformat()
    return str(value)


@router.get("/logs", response_model=LogList, summary="Query request logs")
async def list_logs(
    session: SessionDep,
    api_key_id: UUID | None = None,
    model: str | None = None,
    provider: str | None = None,
    status: str | None = None,
    from_: datetime | None = Query(default=None, alias="from"),
    to: datetime | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> LogList:
    """Return a filtered, paginated page of request logs (newest first)."""
    conditions: list[Any] = []
    if api_key_id is not None:
        conditions.append(RequestLog.api_key_id == api_key_id)
    if model is not None:
        conditions.append(or_(RequestLog.model_requested == model, RequestLog.model_used == model))
    if provider is not None:
        conditions.append(RequestLog.provider == provider)
    if status is not None:
        conditions.append(RequestLog.status == status)
    if from_ is not None:
        conditions.append(RequestLog.created_at >= _as_utc(from_))
    if to is not None:
        conditions.append(RequestLog.created_at <= _as_utc(to))
    if from_ is not None and to is not None:
        _validate_range(_as_utc(from_), _as_utc(to))

    total = await session.scalar(select(func.count()).select_from(RequestLog).where(*conditions))
    statement = (
        select(RequestLog)
        .where(*conditions)
        .order_by(RequestLog.created_at.desc(), RequestLog.id.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = (await session.scalars(statement)).all()
    return LogList(
        items=[_log_item(row) for row in rows],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )


@router.get("/usage", response_model=list[UsageRow], summary="Aggregate request usage")
async def usage_summary(
    session: SessionDep,
    group_by: GroupBy = Query(default="model"),
    from_: datetime | None = Query(default=None, alias="from"),
    to: datetime | None = None,
) -> list[UsageRow]:
    """Aggregate the window by model, provider, API key or day."""
    start, end = _resolve_window(from_, to)
    group_col = _group_column(group_by)

    count_expr = func.count()
    error_count = func.count().filter(RequestLog.status != "success")
    fallback_count = func.count().filter(func.jsonb_array_length(RequestLog.fallback_trace) > 1)

    statement = (
        select(
            group_col.label("key"),
            count_expr.label("requests"),
            func.coalesce(func.sum(RequestLog.input_tokens), 0).label("input_tokens"),
            func.coalesce(func.sum(RequestLog.output_tokens), 0).label("output_tokens"),
            func.coalesce(func.sum(RequestLog.cost_usd), 0).label("cost_usd"),
            func.coalesce(func.avg(RequestLog.latency_ms), 0).cast(Float).label("avg_latency_ms"),
            (error_count.cast(Float) / count_expr).label("error_rate"),
            (fallback_count.cast(Float) / count_expr).label("fallback_rate"),
        )
        .where(RequestLog.created_at >= start, RequestLog.created_at <= end)
        .group_by(group_col)
        .order_by(group_col)
    )
    rows = (await session.execute(statement)).all()
    return [
        UsageRow(
            key=_format_key(row.key),
            requests=int(row.requests),
            input_tokens=int(row.input_tokens),
            output_tokens=int(row.output_tokens),
            cost_usd=row.cost_usd,
            avg_latency_ms=float(row.avg_latency_ms),
            error_rate=float(row.error_rate),
            fallback_rate=float(row.fallback_rate),
        )
        for row in rows
    ]

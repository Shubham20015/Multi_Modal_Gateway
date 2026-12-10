"""Tests for the batched request logging service (GW-206).

The database tests use the real-Postgres fixtures from ``tests.db.conftest``;
the fixtures are imported explicitly because this directory is a sibling of
``tests/db`` rather than a child of it.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.db.models import RequestLog
from app.db.session import create_session_factory
from app.schemas import (
    Cost,
    FallbackAttempt,
    Message,
    TextPart,
    UnifiedRequest,
    UnifiedResponse,
    Usage,
)
from app.services.logging import RequestLogRecord, RequestLogService, _dropped_total
from tests.db import conftest as db_conftest

# Re-export the real-Postgres fixtures into this module so pytest discovers
# them; ``tests/services`` is a sibling of ``tests/db``, not a child.
clean_database = db_conftest.clean_database
database_url = db_conftest.database_url
engine = db_conftest.engine
schema = db_conftest.schema
session = db_conftest.session


def _record(request_id: str, **overrides: Any) -> RequestLogRecord:
    values: dict[str, Any] = {
        "request_id": request_id,
        "api_key_id": None,
        "model_requested": "gpt-4o-mini",
        "model_used": "gpt-4o-mini",
        "provider": "openai",
        "status": "success",
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": Decimal("0.0001"),
        "latency_ms": 12,
        "created_at": datetime.now(UTC),
    }
    values.update(overrides)
    return RequestLogRecord(**values)


class _FailingSession:
    async def __aenter__(self) -> None:
        await asyncio.sleep(0.05)
        raise RuntimeError("database unavailable")

    async def __aexit__(self, *args: object) -> None:
        return None


class _FailingFactory:
    def __call__(self) -> _FailingSession:
        return _FailingSession()


def test_enqueue_does_not_block_and_drops_oldest() -> None:
    service = RequestLogService(None, max_queue=2)
    before = _dropped_total._value.get()

    service.enqueue(_record("req-1"))
    service.enqueue(_record("req-2"))
    service.enqueue(_record("req-3"))

    assert service._queue.qsize() == 2
    assert _dropped_total._value.get() == before + 1

    remaining = [service._queue.get_nowait(), service._queue.get_nowait()]
    assert [record.request_id for record in remaining] == ["req-2", "req-3"]


def test_record_builder_serializes_response_fields() -> None:
    request = UnifiedRequest(
        model="gpt-4o",
        messages=[Message(role="user", content=[TextPart(text="hello")])],
        request_id="req-builder",
    )
    response = UnifiedResponse(
        id="resp-builder",
        model_used="gpt-4o-mini",
        provider="openai",
        output=[TextPart(text="hi there")],
        usage=Usage(input_tokens=3, output_tokens=2),
        cost=Cost(total_usd=Decimal("0.00020000")),
        latency_ms=15,
        fallback_trace=[
            FallbackAttempt(
                model="gpt-4o",
                provider="openai",
                status="failed",
                error_code="rate_limit",
                latency_ms=4,
            )
        ],
        finish_reason="stop",
    )

    record = RequestLogRecord.from_exchange(request, response)

    assert record.request_id == "req-builder"
    assert record.model_requested == "gpt-4o"
    assert record.model_used == "gpt-4o-mini"
    assert record.provider == "openai"
    assert record.input_tokens == 3
    assert record.output_tokens == 2
    assert record.cost_usd == Decimal("0.00020000")
    assert record.latency_ms == 15
    assert record.fallback_trace == [
        {
            "model": "gpt-4o",
            "provider": "openai",
            "status": "failed",
            "error_code": "rate_limit",
            "latency_ms": 4,
        }
    ]
    assert record.created_at is not None
    assert record.prompt is not None and "hello" in record.prompt
    assert record.response is not None and "hi there" in record.response


def test_store_prompts_false_nulls_bodies() -> None:
    service = RequestLogService(None, store_prompts=False)
    prepared = service.prepare(
        _record("no-bodies", prompt="prompt sk-abcdef123456", response="reply gw_abcdef123456")
    )

    assert prepared.prompt is None
    assert prepared.response is None


def test_store_prompts_true_redacts_secrets() -> None:
    service = RequestLogService(None, store_prompts=True)
    prepared = service.prepare(
        _record(
            "redacted",
            prompt="prompt with sk-abcdef123456 in it",
            response="reply with gw_abcdef123456 in it",
        )
    )

    assert prepared.prompt is not None
    assert prepared.response is not None
    assert "sk-" not in prepared.prompt
    assert "gw_" not in prepared.response
    assert "***" in prepared.prompt
    assert "***" in prepared.response


async def test_worker_writes_batch_to_database(engine: AsyncEngine, session: AsyncSession) -> None:
    service = RequestLogService(create_session_factory(engine), batch_size=10, flush_interval_s=5.0)
    service.start()
    try:
        for index in range(3):
            service.enqueue(_record(f"batch-{index}"))
        await service.flush()

        rows = (await session.scalars(select(RequestLog).order_by(RequestLog.request_id))).all()

        assert [row.request_id for row in rows] == ["batch-0", "batch-1", "batch-2"]
        assert rows[0].model_requested == "gpt-4o-mini"
        assert rows[0].cost_usd == Decimal("0.0001")
        assert rows[0].fallback_trace == []
        assert rows[0].prompt is None
        assert rows[0].response is None
    finally:
        await service.stop()


async def test_worker_persists_redacted_bodies_when_store_prompts_enabled(
    engine: AsyncEngine, session: AsyncSession
) -> None:
    service = RequestLogService(
        create_session_factory(engine),
        store_prompts=True,
        batch_size=10,
        flush_interval_s=5.0,
    )
    service.start()
    try:
        service.enqueue(
            _record(
                "with-bodies",
                prompt="ask with sk-abcdef123456",
                response="answer with gw_abcdef123456",
            )
        )
        await service.flush()

        row = await session.scalar(select(RequestLog).where(RequestLog.request_id == "with-bodies"))

        assert row is not None
        assert row.prompt is not None and "sk-" not in row.prompt and "***" in row.prompt
        assert row.response is not None and "gw_" not in row.response and "***" in row.response
    finally:
        await service.stop()


async def test_stop_flushes_pending_records(engine: AsyncEngine, session: AsyncSession) -> None:
    service = RequestLogService(
        create_session_factory(engine), batch_size=1_000, flush_interval_s=5.0
    )
    service.start()
    service.enqueue(_record("stop-flush"))

    await service.stop()

    row = await session.scalar(select(RequestLog).where(RequestLog.request_id == "stop-flush"))
    assert row is not None


async def test_slow_or_failing_session_factory_does_not_raise_from_enqueue() -> None:
    service = RequestLogService(
        _FailingFactory(),  # type: ignore[arg-type]
        batch_size=2,
        flush_interval_s=0.01,
    )
    service.start()
    try:
        for index in range(10):
            service.enqueue(_record(f"failing-{index}"))
        await service.flush()

        assert service._task is not None
        assert not service._task.done()
        assert service._queue.empty()
    finally:
        await service.stop()

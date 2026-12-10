"""Off-hot-path request logging with a bounded queue and batch writer (GW-206).

The request handler builds a :class:`RequestLogRecord` and calls
:meth:`RequestLogService.enqueue`; that call only touches an ``asyncio.Queue``
and never awaits the database.  A background worker drains the queue in
batches, so a slow or unavailable database cannot add latency to a request.

The queue is bounded.  When it is full the oldest record is discarded and the
``llm_request_logs_dropped_total`` counter is incremented; the request path is
never blocked.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Final, cast
from uuid import UUID

from prometheus_client import REGISTRY, Counter
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import RequestLog
from app.observability.logging import get_logger
from app.providers.errors import redact_text
from app.schemas import UnifiedRequest, UnifiedResponse

__all__ = ["RequestLogRecord", "RequestLogService", "RequestLogger"]

logger = get_logger(__name__)

_DROPPED_COUNTER_NAME: Final = "llm_request_logs_dropped_total"

# Importing this module twice (for example through two different module names
# in a test run) must not register the same time series twice: Prometheus
# raises ``ValueError`` on duplicate collectors, so reuse the existing one.
try:
    _dropped_total = Counter(
        _DROPPED_COUNTER_NAME,
        "Request log records dropped because the log queue was full.",
    )
except ValueError:  # pragma: no cover - defensive, depends on import topology
    _dropped_total = cast(
        Counter,
        REGISTRY._names_to_collectors[_DROPPED_COUNTER_NAME],
    )


class _Stop:
    """Queue sentinel telling the worker to drain and exit."""

    __slots__ = ()


class _Flush:
    """Internal signal asking the worker to write its current batch."""

    __slots__ = ()


_STOP: Final = _Stop()
_FLUSH: Final = _Flush()


@dataclass(slots=True)
class RequestLogRecord:
    """One gateway request as it will be persisted in ``request_logs``."""

    request_id: str
    api_key_id: UUID | None
    model_requested: str
    model_used: str | None = None
    provider: str | None = None
    status: str = "success"
    error_code: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: Decimal = Decimal("0")
    latency_ms: int | None = None
    fallback_trace: list[dict[str, Any]] = field(default_factory=list)
    prompt: str | None = None
    response: str | None = None
    created_at: datetime | None = None

    @classmethod
    def from_exchange(
        cls,
        request: UnifiedRequest,
        response: UnifiedResponse,
        *,
        api_key_id: UUID | None = None,
        status: str = "success",
        error_code: str | None = None,
        created_at: datetime | None = None,
    ) -> RequestLogRecord:
        """Build a record from a unified request and its successful response.

        ``fallback_trace`` is serialized to JSON-compatible dictionaries so it
        can be stored in the ``JSONB`` column without a custom encoder.  The
        prompt and response bodies are populated here; whether they reach the
        database is decided by the service's ``store_prompts`` setting.
        """
        return cls(
            request_id=request.request_id or response.id,
            api_key_id=api_key_id,
            model_requested=request.model,
            model_used=response.model_used,
            provider=response.provider,
            status=status,
            error_code=error_code,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=response.cost.total_usd,
            latency_ms=response.latency_ms,
            fallback_trace=[attempt.model_dump(mode="json") for attempt in response.fallback_trace],
            prompt=request.model_dump_json(),
            response=response.model_dump_json(),
            created_at=created_at or datetime.now(UTC),
        )


class RequestLogService:
    """Queue records and write them to the database in the background.

    ``session_factory`` may be ``None``; the worker then drains records
    without touching a database, which keeps unit tests hermetic.
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
        *,
        store_prompts: bool = False,
        max_queue: int = 1000,
        batch_size: int = 100,
        flush_interval_s: float = 0.5,
    ) -> None:
        if max_queue < 1:
            raise ValueError("max_queue must be at least 1")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if flush_interval_s <= 0:
            raise ValueError("flush_interval_s must be positive")

        self._session_factory = session_factory
        self._store_prompts = store_prompts
        self._batch_size = batch_size
        self._flush_interval_s = flush_interval_s

        self._queue: asyncio.Queue[RequestLogRecord | _Stop] = asyncio.Queue(maxsize=max_queue)
        self._pending = 0
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._flush_requested = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._stopping = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start the background writer, unless it is already running."""
        if self._task is not None and not self._task.done():
            return
        self._stopping = False
        self._flush_requested.clear()
        self._task = asyncio.create_task(self._run(), name="request-log-writer")
        self._task.add_done_callback(self._on_worker_done)

    async def stop(self) -> None:
        """Flush everything queued, then join the worker gracefully."""
        self._stopping = True
        await self.flush()

        task = self._task
        if task is None or task.done():
            self._task = None
            return

        try:
            self._queue.put_nowait(_STOP)
        except asyncio.QueueFull:  # pragma: no cover - flush emptied the queue
            await self._queue.put(_STOP)

        await task
        self._task = None

    async def flush(self) -> None:
        """Wait until every record enqueued before this call is written.

        The worker signals ``_idle_event`` when no pending records remain, so
        this awaits an event instead of polling the queue.
        """
        if self._task is None or self._task.done():
            await self._drain_without_worker()
            return

        if self._pending == 0:
            return

        self._flush_requested.set()
        self._idle_event.clear()
        # No await between clearing and re-checking, so the worker cannot set
        # the event in between (single event loop).
        if self._pending == 0:  # pragma: no cover - defensive
            self._idle_event.set()
            return
        await self._idle_event.wait()

    # ------------------------------------------------------------------
    # Hot path
    # ------------------------------------------------------------------
    def enqueue(self, record: RequestLogRecord) -> None:
        """Queue a record without awaiting; drop the oldest record when full."""
        if self._stopping:
            _dropped_total.inc()
            return

        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            dropped = False
            try:
                self._queue.get_nowait()
                dropped = True
                self._pending -= 1
            except asyncio.QueueEmpty:  # pragma: no cover - defensive
                pass

            try:
                self._queue.put_nowait(record)
            except asyncio.QueueFull:  # pragma: no cover - defensive
                _dropped_total.inc()
                self._signal_if_idle()
                return

            self._pending += 1
            _dropped_total.inc()
            if dropped:
                self._signal_if_idle()
            return

        self._pending += 1

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def prepare(self, record: RequestLogRecord) -> RequestLogRecord:
        """Apply the prompt-storage policy and redact stored bodies.

        With ``store_prompts`` disabled both bodies become ``None``.  When it
        is enabled every body passes through the provider-layer redaction
        helper before it can be persisted.
        """
        if not self._store_prompts:
            return replace(record, prompt=None, response=None)

        prompt = redact_text(record.prompt) if record.prompt is not None else None
        response = redact_text(record.response) if record.response is not None else None
        return replace(record, prompt=prompt, response=response)

    async def _write(self, batch: list[RequestLogRecord]) -> None:
        """Write one batch, swallowing database failures.

        A failed batch is logged and discarded: the worker must survive a
        database outage and keep serving later batches.
        """
        if not batch:
            return

        try:
            rows = [self._to_row(record) for record in batch]
            if self._session_factory is not None:
                async with self._session_factory() as session:
                    session.add_all(rows)
                    await session.commit()
        except Exception:
            logger.warning(
                "request_log_batch_failed",
                count=len(batch),
                exc_info=True,
            )
        finally:
            self._pending = max(0, self._pending - len(batch))
            self._signal_if_idle()

    def _to_row(self, record: RequestLogRecord) -> RequestLog:
        prepared = self.prepare(record)
        row = RequestLog(
            request_id=prepared.request_id,
            api_key_id=prepared.api_key_id,
            model_requested=prepared.model_requested,
            model_used=prepared.model_used,
            provider=prepared.provider,
            status=prepared.status,
            error_code=prepared.error_code,
            input_tokens=prepared.input_tokens,
            output_tokens=prepared.output_tokens,
            cost_usd=prepared.cost_usd,
            latency_ms=prepared.latency_ms,
            fallback_trace=prepared.fallback_trace,
            prompt=prepared.prompt,
            response=prepared.response,
        )
        if prepared.created_at is not None:
            row.created_at = prepared.created_at
        return row

    # ------------------------------------------------------------------
    # Worker internals
    # ------------------------------------------------------------------
    async def _run(self) -> None:
        batch: list[RequestLogRecord] = []
        try:
            while True:
                item = await self._next_item()
                if item is None:
                    if batch:
                        await self._write(batch)
                        batch.clear()
                    continue

                if item is _STOP:
                    # Drain anything still queued even though we are stopping.
                    batch.extend(self._drain())
                    await self._write(batch)
                    batch.clear()
                    return

                if item is _FLUSH:
                    if batch:
                        await self._write(batch)
                        batch.clear()
                    else:
                        self._signal_if_idle()
                    continue

                if not isinstance(item, RequestLogRecord):  # pragma: no cover - defensive
                    continue
                batch.append(item)
                if len(batch) >= self._batch_size:
                    await self._write(batch)
                    batch.clear()
        except asyncio.CancelledError:
            raise
        except Exception:  # pragma: no cover - bug guard, keep the worker alive
            logger.warning("request_log_worker_failed", exc_info=True)
        finally:
            self._signal_if_idle()

    async def _next_item(self) -> RequestLogRecord | _Stop | _Flush | None:
        """Wait for a record, a flush request, the stop sentinel or a timeout."""
        get_task: asyncio.Task[RequestLogRecord | _Stop] = asyncio.create_task(self._queue.get())
        flush_task: asyncio.Task[bool] = asyncio.create_task(self._flush_requested.wait())
        try:
            done, _ = await asyncio.wait(
                {get_task, flush_task},
                timeout=self._flush_interval_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if get_task in done:
                return get_task.result()
            if flush_task in done:
                self._flush_requested.clear()
                return _FLUSH
            return None
        finally:
            for pending in (get_task, flush_task):
                if not pending.done():
                    pending.cancel()
            await asyncio.gather(get_task, flush_task, return_exceptions=True)

    def _drain(self) -> list[RequestLogRecord]:
        records: list[RequestLogRecord] = []
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return records
            if isinstance(item, RequestLogRecord):
                records.append(item)

    async def _drain_without_worker(self) -> None:
        records = self._drain()
        if records:
            await self._write(records)

    def _on_worker_done(self, _task: asyncio.Task[None]) -> None:
        self._signal_if_idle()

    def _signal_if_idle(self) -> None:
        if self._pending <= 0:
            self._pending = 0
            self._idle_event.set()


# Readable alias for wiring code that calls the service a logger.
RequestLogger = RequestLogService

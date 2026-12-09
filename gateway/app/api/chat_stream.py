"""Streaming chat completions over Server-Sent Events (GW-401).

The non-streaming handler in :mod:`app.api.chat` delegates here when a request
sets ``stream: true``. Planning and validation still happen before any bytes
are written, so unknown models, ineligible routes and pre-stream executor
failures keep returning the normal JSON error envelope.

Once the first frame is sent the response is ``text/event-stream``:

* ``event: chunk`` carries one :class:`~app.schemas.StreamChunk`.
* ``event: error`` carries one :class:`~app.schemas.ErrorResponse`; the stream
  then ends. An upstream failure after the first chunk never triggers a
  fallback because the client already saw bytes.
* ``event: done`` carries the terminal :class:`~app.schemas.StreamChunk` with
  ``usage``, ``cost``, ``model_used``, ``provider`` and ``fallback_trace``.
  A final ``data: [DONE]`` marker follows it.
* ``: keep-alive`` comment frames are interleaved while the stream is idle.

Exactly one :class:`~app.services.logging.RequestLogRecord` is enqueued when
the stream closes: success, failure, or an estimated record when the client
disconnects early. Cost comes from provider-reported usage on the last chunk;
a disconnect falls back to a token estimate and is flagged with
``error_code="client_disconnect_estimated"``.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from decimal import Decimal
from typing import Final
from uuid import UUID

from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.api.errors import error_response
from app.core.config import get_settings
from app.core.interfaces import ModelRegistry, Principal
from app.db.repositories.pricing import PricingNotLoadedError
from app.db.repositories.registry import RegistryNotLoadedError
from app.providers.errors import ContentFilterError, ProviderError, RateLimitError
from app.routing.router import NoEligibleModelError, Router
from app.routing.strategies import Candidate
from app.schemas import (
    ErrorResponse,
    FallbackAttempt,
    ImageBase64Part,
    ImageUrlPart,
    StreamChunk,
    TextPart,
    UnifiedRequest,
    Usage,
)
from app.services.budget import BudgetManager
from app.services.cost import calculate_cost
from app.services.executor import (
    AllCandidatesFailedError,
    DeadlineExceededError,
    Executor,
    error_code_for,
)
from app.services.logging import RequestLogRecord, RequestLogService
from app.services.tokens import estimate_prompt_tokens, get_token_backend

__all__ = ["stream_chat_completion", "stream_frames"]

_KEEPALIVE: Final = ": keep-alive\n\n"
_DONE_MARKER: Final = "data: [DONE]\n\n"

_STREAM_MESSAGES: Final[dict[str, str]] = {
    "rate_limited": "The upstream provider rate limited the request.",
    "content_filtered": "The provider filtered the request or response.",
    "deadline_exceeded": "The stream ended because the request deadline expired.",
    "provider_error": "The upstream provider failed mid-stream.",
    "stream_error": "The upstream stream ended unexpectedly.",
}


def _sse(event: str, payload: BaseModel) -> str:
    """Frame one SSE event with compact JSON data."""
    return f"event: {event}\ndata: {payload.model_dump_json()}\n\n"


def _key_uuid(value: str | None) -> UUID | None:
    """Convert a principal key id to a UUID when it is a database key."""
    if not value:
        return None
    try:
        return UUID(value)
    except ValueError:
        return None


def _stream_error_code(exc: BaseException) -> str:
    """Map an executor failure to the code used in an SSE error event."""
    if isinstance(exc, DeadlineExceededError):
        return "deadline_exceeded"
    if isinstance(exc, RateLimitError):
        return "rate_limited"
    if isinstance(exc, ContentFilterError):
        return "content_filtered"
    if isinstance(exc, ProviderError):
        return "provider_error"
    return "stream_error"


def _candidate_for(
    candidates: Sequence[Candidate],
    model_used: str | None,
) -> Candidate | None:
    """Return the candidate that produced ``model_used``, else the first one."""
    if model_used:
        for candidate in candidates:
            if candidate.model.id == model_used:
                return candidate
    return candidates[0] if candidates else None


def _image_count(request: UnifiedRequest) -> int:
    count = 0
    for message in request.messages:
        for part in message.content:
            if isinstance(part, (ImageUrlPart, ImageBase64Part)):
                count += 1
    return count


def _estimated_usage(request: UnifiedRequest, text: str) -> Usage:
    """Approximate usage when a provider never reported final usage."""
    return Usage(
        input_tokens=estimate_prompt_tokens(request),
        output_tokens=get_token_backend().count_text(text),
    )


def _estimated_cost(
    request: UnifiedRequest,
    candidates: Sequence[Candidate],
    model_used: str | None,
    usage: Usage,
) -> Decimal:
    """Price a best-effort usage estimate against the candidate's price."""
    candidate = _candidate_for(candidates, model_used)
    if candidate is None or candidate.price is None:
        return Decimal("0")
    return calculate_cost(
        usage,
        candidate.price,
        image_count=_image_count(request),
    ).total_usd


def _record(
    logs: RequestLogService,
    *,
    request: UnifiedRequest,
    request_id: str,
    api_key_id: UUID | None,
    status: str,
    error_code: str | None,
    model_used: str | None,
    provider: str | None,
    usage: Usage | None,
    cost_usd: Decimal,
    latency_ms: int,
    trace: Sequence[dict[str, object]],
    response: str | None,
) -> None:
    """Enqueue the single request log record for a stream, never blocking."""
    logs.enqueue(
        RequestLogRecord(
            request_id=request_id,
            api_key_id=api_key_id,
            model_requested=request.model,
            model_used=model_used,
            provider=provider,
            status=status,
            error_code=error_code,
            input_tokens=usage.input_tokens if usage is not None else 0,
            output_tokens=usage.output_tokens if usage is not None else 0,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            fallback_trace=[dict(attempt) for attempt in trace],
            prompt=request.model_dump_json(),
            response=response,
            created_at=datetime.now(UTC),
        )
    )


def _rejection_log(
    logs: RequestLogService,
    *,
    request: UnifiedRequest,
    request_id: str,
    api_key_id: UUID | None,
    error_code: str,
) -> None:
    """Log a request rejected before any streaming happened."""
    _record(
        logs,
        request=request,
        request_id=request_id,
        api_key_id=api_key_id,
        status="error",
        error_code=error_code,
        model_used=None,
        provider=None,
        usage=None,
        cost_usd=Decimal("0"),
        latency_ms=0,
        trace=[],
        response=None,
    )


async def stream_frames(
    *,
    request: UnifiedRequest,
    request_id: str,
    candidates: Sequence[Candidate],
    principal: Principal,
    executor: Executor,
    logs: RequestLogService,
    api_key_id: UUID | None,
    heartbeat_s: float,
    budgets: BudgetManager | None = None,
    budget_estimate: Decimal | None = None,
) -> AsyncGenerator[str, None]:
    """Yield SSE frames for one planned request.

    While no frame has been sent yet, executor failures propagate so the HTTP
    handler can still answer with a JSON error. After the first frame they
    become an ``event: error`` frame and the stream ends.

    Closing this generator cancels the upstream stream and enqueues exactly one
    log record, marked as an estimate when the client disconnected early.
    """
    started = time.monotonic()
    upstream = executor.stream(request, candidates, principal)
    next_task: asyncio.Task[StreamChunk] | None = None

    sent = False
    finished = False
    disconnected = False
    failure: BaseException | None = None
    usage: Usage | None = None
    final: StreamChunk | None = None
    model_used: str | None = None
    provider: str | None = None
    chunks: list[str] = []
    status = "success"
    error_code: str | None = None

    def _text() -> str:
        return "".join(chunks)

    try:
        while True:
            if next_task is None:
                next_task = asyncio.ensure_future(anext(upstream))
            done, _ = await asyncio.wait(
                {next_task},
                timeout=heartbeat_s if sent else None,
            )
            if not done:
                yield _KEEPALIVE
                continue

            task, next_task = next_task, None
            try:
                chunk = task.result()
            except StopAsyncIteration:
                break

            sent = True
            model_used = chunk.model_used or model_used
            provider = chunk.provider or provider
            if chunk.usage is not None:
                usage = chunk.usage
            for part in chunk.delta:
                if isinstance(part, TextPart):
                    chunks.append(part.text)

            if chunk.finish_reason is not None:
                final = chunk
                yield _sse("done", chunk)
                yield _DONE_MARKER
                finished = True
                break

            yield _sse("chunk", chunk)

        if final is None:
            # Defensive: the executor always ends a successful stream with a
            # terminal chunk. If it did not, still close the stream cleanly.
            final = StreamChunk(
                id=request_id,
                model_used=model_used or "",
                provider=provider or "",
                finish_reason="stop",
                usage=usage or Usage(input_tokens=0, output_tokens=0),
            )
            yield _sse("done", final)
            yield _DONE_MARKER
            finished = True
    except (asyncio.CancelledError, GeneratorExit):
        disconnected = True
        raise
    except ProviderError as exc:
        failure = exc
        status = "error"
        error_code = _stream_error_code(exc)
        if not sent:
            raise
        yield _sse(
            "error",
            ErrorResponse(
                code=error_code,
                message=_STREAM_MESSAGES.get(error_code, _STREAM_MESSAGES["stream_error"]),
                request_id=request_id,
            ),
        )
    except AllCandidatesFailedError as exc:
        failure = exc
        status = "timeout" if isinstance(exc, DeadlineExceededError) else "error"
        error_code = _stream_error_code(exc)
        if not sent:
            raise
        yield _sse(
            "error",
            ErrorResponse(
                code=error_code,
                message=_STREAM_MESSAGES.get(error_code, _STREAM_MESSAGES["stream_error"]),
                request_id=request_id,
                fallback_trace=exc.trace,
            ),
        )
    finally:
        if next_task is not None and not next_task.done():
            next_task.cancel()
            with suppress(asyncio.CancelledError):
                await next_task
        with suppress(asyncio.CancelledError, RuntimeError, StopAsyncIteration):
            await upstream.aclose()

        latency_ms = max(0, int((time.monotonic() - started) * 1000))
        trace = (
            [attempt.model_dump(mode="json") for attempt in final.fallback_trace]
            if final is not None
            else []
        )
        actual_cost = Decimal("0")
        if finished and final is not None:
            actual_cost = final.cost.total_usd if final.cost is not None else Decimal("0")
            _record(
                logs,
                request=request,
                request_id=request_id,
                api_key_id=api_key_id,
                status="success",
                error_code=None,
                model_used=final.model_used,
                provider=final.provider,
                usage=final.usage or Usage(input_tokens=0, output_tokens=0),
                cost_usd=actual_cost,
                latency_ms=latency_ms,
                trace=trace,
                response=_text(),
            )
        elif disconnected:
            estimate = usage or _estimated_usage(request, _text())
            actual_cost = _estimated_cost(request, candidates, model_used, estimate)
            _record(
                logs,
                request=request,
                request_id=request_id,
                api_key_id=api_key_id,
                status="success",
                error_code="client_disconnect_estimated",
                model_used=model_used,
                provider=provider,
                usage=estimate,
                cost_usd=actual_cost,
                latency_ms=latency_ms,
                trace=trace,
                response=_text(),
            )

        elif failure is not None:
            _record(
                logs,
                request=request,
                request_id=request_id,
                api_key_id=api_key_id,
                status=status,
                error_code=_pre_stream_error_code(failure),
                model_used=model_used,
                provider=provider,
                usage=usage,
                cost_usd=Decimal("0"),
                latency_ms=latency_ms,
                trace=[attempt.model_dump(mode="json") for attempt in _trace_of(failure)],
                response=_text(),
            )
        else:
            # Defensive: an unexpected exception still produces one record.
            _record(
                logs,
                request=request,
                request_id=request_id,
                api_key_id=api_key_id,
                status="error",
                error_code="stream_error",
                model_used=model_used,
                provider=provider,
                usage=usage,
                cost_usd=Decimal("0"),
                latency_ms=latency_ms,
                trace=trace,
                response=_text(),
            )

        # A reservation is held before streaming begins.  Settle it in the
        # generator's finally block so normal completion, provider failure,
        # and a client disconnect all release the unused portion.
        if budgets is not None and budget_estimate is not None and budget_estimate > 0:
            await budgets.adjust(principal.key_id, actual_cost - budget_estimate)


def _trace_of(exc: BaseException) -> list[FallbackAttempt]:
    """Return the executor fallback trace carried by a failure, if any."""
    trace = getattr(exc, "trace", None)
    return trace if isinstance(trace, list) else []


def _pre_stream_error_code(exc: BaseException) -> str:
    """Error code recorded for a stream that failed before the first frame."""
    if isinstance(exc, DeadlineExceededError):
        return "deadline_exceeded"
    if isinstance(exc, AllCandidatesFailedError):
        last = exc.last_error
        if isinstance(last, RateLimitError):
            return "rate_limited"
        if isinstance(last, ContentFilterError):
            return "content_filtered"
        return "all_candidates_failed"
    if isinstance(exc, ContentFilterError):
        return "content_filtered"
    if isinstance(exc, ProviderError):
        return "provider_error"
    return error_code_for(exc)


def _failure_response(exc: BaseException, request_id: str) -> JSONResponse:
    """Map a pre-stream executor failure onto the existing JSON error contract."""
    if isinstance(exc, DeadlineExceededError):
        return error_response(
            status_code=504,
            code="deadline_exceeded",
            message="The request deadline expired before a model answered.",
            request_id=request_id,
            fallback_trace=exc.trace,
        )
    if isinstance(exc, AllCandidatesFailedError):
        last = exc.last_error
        if isinstance(last, RateLimitError):
            headers: dict[str, str] = {}
            if last.retry_after is not None:
                headers["Retry-After"] = str(max(1, int(last.retry_after)))
            return error_response(
                status_code=429,
                code="rate_limited",
                message="The upstream provider rate limited the request.",
                request_id=request_id,
                fallback_trace=exc.trace,
                headers=headers or None,
            )
        return error_response(
            status_code=502,
            code="all_candidates_failed",
            message="Every candidate model failed.",
            request_id=request_id,
            fallback_trace=exc.trace,
        )
    if isinstance(exc, ContentFilterError):
        return error_response(
            status_code=400,
            code="content_filtered",
            message="The provider filtered the request or response.",
            request_id=request_id,
        )
    return error_response(
        status_code=502,
        code="provider_error",
        message="The upstream provider failed.",
        request_id=request_id,
    )


async def _prepend(first: str, frames: AsyncGenerator[str, None]) -> AsyncGenerator[str, None]:
    """Yield a primed first frame, then the rest, closing ``frames`` on exit."""
    try:
        yield first
        async for frame in frames:
            yield frame
    finally:
        with suppress(asyncio.CancelledError, RuntimeError, StopAsyncIteration):
            await frames.aclose()


async def stream_chat_completion(
    payload: UnifiedRequest,
    principal: Principal,
    registry: ModelRegistry,
    model_router: Router,
    executor: Executor,
    logs: RequestLogService,
    request_id: str,
    *,
    heartbeat_s: float | None = None,
    rate_limit_headers: dict[str, str] | None = None,
    budgets: BudgetManager | None = None,
) -> JSONResponse | StreamingResponse:
    """Plan, then stream ``payload`` as SSE; return JSON for pre-stream errors."""
    if payload.model != "auto":
        try:
            registry.get(payload.model)
        except KeyError:
            _rejection_log(
                logs,
                request=payload,
                request_id=request_id,
                api_key_id=_key_uuid(principal.key_id),
                error_code="unknown_model",
            )
            return error_response(
                status_code=404,
                code="unknown_model",
                message=f"Unknown model or alias {payload.model!r}.",
                request_id=request_id,
            )

    try:
        candidates = model_router.plan(payload, principal)
    except NoEligibleModelError as exc:
        reasons = "; ".join(f"{model}: {reason}" for model, reason in sorted(exc.reasons.items()))
        _rejection_log(
            logs,
            request=payload,
            request_id=request_id,
            api_key_id=_key_uuid(principal.key_id),
            error_code="no_eligible_model",
        )
        return error_response(
            status_code=422,
            code="no_eligible_model",
            message=f"No eligible model: {reasons}" if reasons else "No eligible model.",
            request_id=request_id,
        )
    except (RegistryNotLoadedError, PricingNotLoadedError):
        return error_response(
            status_code=503,
            code="service_unavailable",
            message="Routing data is not available yet.",
            request_id=request_id,
        )

    budget_estimate = candidates[0].estimated_cost_usd or Decimal("0")
    if budgets is not None and budget_estimate > 0:
        decision = await budgets.reserve(
            principal.key_id,
            budget_estimate,
            monthly_usd=principal.budget_usd,
        )
        if not decision.allowed:
            _rejection_log(
                logs,
                request=payload,
                request_id=request_id,
                api_key_id=_key_uuid(principal.key_id),
                error_code="budget_exceeded",
            )
            return error_response(
                status_code=429,
                code="budget_exceeded",
                message="The API key budget would be exceeded by this request.",
                request_id=request_id,
            )

    interval = heartbeat_s if heartbeat_s is not None else get_settings().stream_heartbeat_s
    frames = stream_frames(
        request=payload,
        request_id=request_id,
        candidates=candidates,
        principal=principal,
        executor=executor,
        logs=logs,
        api_key_id=_key_uuid(principal.key_id),
        heartbeat_s=interval,
        budgets=budgets,
        budget_estimate=budget_estimate,
    )

    try:
        first = await anext(frames)
    except StopAsyncIteration:  # pragma: no cover - defensive, always emits a frame
        first = _DONE_MARKER
    except (AllCandidatesFailedError, ContentFilterError, ProviderError) as exc:
        return _failure_response(exc, request_id)

    headers = {
        "X-Request-ID": request_id,
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    headers.update(rate_limit_headers or {})
    return StreamingResponse(
        _prepend(first, frames),
        media_type="text/event-stream",
        headers=headers,
    )

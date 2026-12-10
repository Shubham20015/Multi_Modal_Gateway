"""Chat completion API (GW-301).

The endpoint is the integration seam: authenticate, validate, plan, execute,
respond and enqueue a request log. It maps executor failures onto the public
HTTP contract and always returns the unified :class:`ErrorResponse` body.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Body, Response
from fastapi.responses import JSONResponse

from app.api.deps import (
    ExecutorDep,
    ModelRegistryDep,
    PrincipalDep,
    RequestLogServiceDep,
    RouterDep,
)
from app.api.errors import error_response
from app.db.repositories.pricing import PricingNotLoadedError
from app.db.repositories.registry import RegistryNotLoadedError
from app.observability.logging import get_request_id
from app.providers.errors import ContentFilterError, ProviderError, RateLimitError
from app.routing.router import NoEligibleModelError
from app.schemas import FallbackAttempt, UnifiedRequest, UnifiedResponse
from app.services.executor import (
    AllCandidatesFailedError,
    DeadlineExceededError,
)
from app.services.logging import RequestLogRecord, RequestLogService

__all__ = ["router"]

router = APIRouter(tags=["chat"])

_TEXT_EXAMPLE: dict[str, Any] = {
    "summary": "Text completion with automatic routing",
    "value": {
        "model": "auto",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello!"}]}],
        "routing": {"strategy": "cheapest"},
    },
}

_MULTIMODAL_EXAMPLE: dict[str, Any] = {
    "summary": "Vision request routed to a vision-capable model",
    "value": {
        "model": "auto",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "url": "https://example.test/cat.png",
                        "detail": "auto",
                    },
                ],
            }
        ],
    },
}

_FALLBACK_EXAMPLE: dict[str, Any] = {
    "summary": "Explicit model with ordered fallbacks",
    "value": {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Summarize: ..."}]}],
        "routing": {"strategy": "explicit", "fallbacks": ["claude-3-5-haiku", "gemini-1.5-flash"]},
    },
}

_CHAT_BODY = Annotated[
    UnifiedRequest,
    Body(
        openapi_examples={
            "text": _TEXT_EXAMPLE,
            "multimodal": _MULTIMODAL_EXAMPLE,
            "fallback": _FALLBACK_EXAMPLE,
        }
    ),
]


def _key_uuid(value: str | None) -> UUID | None:
    """Convert a principal key id to a UUID when it is a database key."""
    if not value:
        return None
    try:
        return UUID(value)
    except ValueError:
        return None


def _failure_log(
    logs: RequestLogService,
    *,
    request_id: str,
    principal_key: str | None,
    request: UnifiedRequest,
    status: str,
    error_code: str,
    trace: list[FallbackAttempt] | None = None,
    latency_ms: int | None = None,
) -> None:
    """Enqueue a log record for a failed request without blocking."""
    record = RequestLogRecord(
        request_id=request_id,
        api_key_id=_key_uuid(principal_key),
        model_requested=request.model,
        status=status,
        error_code=error_code,
        latency_ms=latency_ms,
        fallback_trace=[attempt.model_dump(mode="json") for attempt in (trace or [])],
        created_at=datetime.now(UTC),
    )
    logs.enqueue(record)


@router.post(
    "/v1/chat",
    response_model=UnifiedResponse,
    summary="Create a chat completion",
    responses={
        400: {"model": None, "description": "Invalid input or filtered content"},
        401: {"model": None, "description": "Missing or invalid API key"},
        403: {"model": None, "description": "Caller may not use this resource"},
        404: {"model": None, "description": "Unknown model"},
        422: {"model": None, "description": "No eligible model or invalid request"},
        429: {"model": None, "description": "Rate limited"},
        502: {"model": None, "description": "All candidates failed"},
        504: {"model": None, "description": "Total deadline exceeded"},
    },
)
async def create_chat_completion(
    payload: _CHAT_BODY,
    response: Response,
    principal: PrincipalDep,
    registry: ModelRegistryDep,
    model_router: RouterDep,
    executor: ExecutorDep,
    logs: RequestLogServiceDep,
) -> UnifiedResponse | JSONResponse:
    """Run a unified chat request through the configured routing pipeline."""
    request_id = get_request_id() or uuid4().hex
    payload = payload.model_copy(update={"request_id": request_id})
    response.headers["X-Request-ID"] = request_id

    if payload.model != "auto":
        try:
            registry.get(payload.model)
        except KeyError:
            _failure_log(
                logs,
                request_id=request_id,
                principal_key=principal.key_id,
                request=payload,
                status="error",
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
        _failure_log(
            logs,
            request_id=request_id,
            principal_key=principal.key_id,
            request=payload,
            status="error",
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

    try:
        result = await executor.run(payload, candidates, principal)
    except DeadlineExceededError as exc:
        _failure_log(
            logs,
            request_id=request_id,
            principal_key=principal.key_id,
            request=payload,
            status="timeout",
            error_code="deadline_exceeded",
            trace=exc.trace,
        )
        return error_response(
            status_code=504,
            code="deadline_exceeded",
            message="The request deadline expired before a model answered.",
            request_id=request_id,
            fallback_trace=exc.trace,
        )
    except AllCandidatesFailedError as exc:
        last = exc.last_error
        if isinstance(last, RateLimitError):
            headers: dict[str, str] = {}
            if last.retry_after is not None:
                headers["Retry-After"] = str(max(1, int(last.retry_after)))
            _failure_log(
                logs,
                request_id=request_id,
                principal_key=principal.key_id,
                request=payload,
                status="rate_limited",
                error_code="rate_limited",
                trace=exc.trace,
            )
            return error_response(
                status_code=429,
                code="rate_limited",
                message="The upstream provider rate limited the request.",
                request_id=request_id,
                fallback_trace=exc.trace,
                headers=headers or None,
            )

        _failure_log(
            logs,
            request_id=request_id,
            principal_key=principal.key_id,
            request=payload,
            status="error",
            error_code="all_candidates_failed",
            trace=exc.trace,
        )
        return error_response(
            status_code=502,
            code="all_candidates_failed",
            message="Every candidate model failed.",
            request_id=request_id,
            fallback_trace=exc.trace,
        )
    except ContentFilterError:
        _failure_log(
            logs,
            request_id=request_id,
            principal_key=principal.key_id,
            request=payload,
            status="error",
            error_code="content_filtered",
        )
        return error_response(
            status_code=400,
            code="content_filtered",
            message="The provider filtered the request or response.",
            request_id=request_id,
        )
    except ProviderError:
        _failure_log(
            logs,
            request_id=request_id,
            principal_key=principal.key_id,
            request=payload,
            status="error",
            error_code="provider_error",
        )
        return error_response(
            status_code=502,
            code="provider_error",
            message="The upstream provider failed.",
            request_id=request_id,
        )

    record = RequestLogRecord.from_exchange(
        payload,
        result,
        api_key_id=_key_uuid(principal.key_id),
    )
    logs.enqueue(record)

    response.headers["X-Model-Used"] = result.model_used
    response.headers["X-Gateway-Cost-USD"] = f"{result.cost.total_usd:.8f}"
    return result


# Re-exported for tests that build the dependency explicitly.
__all__ += ["create_chat_completion"]

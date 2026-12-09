"""Chat completion API (GW-301).

The endpoint is the integration seam: authenticate, validate, plan, execute,
respond and enqueue a request log. It maps executor failures onto the public
HTTP contract and always returns the unified :class:`ErrorResponse` body.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Body, Header, Response
from fastapi.responses import JSONResponse

from app.api.chat_stream import stream_chat_completion
from app.api.deps import (
    BudgetManagerDep,
    ExecutorDep,
    IdempotencyStoreDep,
    ModelRegistryDep,
    PrincipalDep,
    RateLimiterDep,
    RequestLogServiceDep,
    ResponseCacheDep,
    RouterDep,
)
from app.api.errors import error_response
from app.db.repositories.pricing import PricingNotLoadedError
from app.db.repositories.registry import RegistryNotLoadedError
from app.observability.logging import get_request_id
from app.providers.errors import ContentFilterError, ProviderError, RateLimitError
from app.routing.router import NoEligibleModelError
from app.schemas import FallbackAttempt, UnifiedRequest, UnifiedResponse
from app.services.budget import BudgetManager
from app.services.cache import is_cacheable
from app.services.executor import (
    AllCandidatesFailedError,
    DeadlineExceededError,
)
from app.services.idempotency import IdempotencyStore
from app.services.logging import RequestLogRecord, RequestLogService
from app.services.ratelimit import rate_limit_headers
from app.services.tokens import estimate_prompt_tokens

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


def _body_hash(payload: UnifiedRequest) -> str:
    """Hash the request body without its per-call request id."""
    body = payload.model_dump_json(exclude={"request_id"})
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


async def _rollback(
    *,
    budgets: BudgetManager | None,
    principal_key: str,
    estimate: Decimal | None,
    idempotency: IdempotencyStore | None,
    idempotency_key: str | None,
) -> None:
    """Refund a budget reservation and release an unfinished idempotency key."""
    if budgets is not None and estimate is not None and estimate > 0:
        await budgets.release(principal_key, estimate)
    if idempotency is not None and idempotency_key:
        await idempotency.abandon(principal_key, idempotency_key)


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
    rate_limiter: RateLimiterDep,
    budgets: BudgetManagerDep,
    idempotency: IdempotencyStoreDep,
    cache: ResponseCacheDep,
    idempotency_key: Annotated[str | None, Header()] = None,
) -> UnifiedResponse | JSONResponse | Response:
    """Run a unified chat request through the configured routing pipeline."""
    request_id = get_request_id() or uuid4().hex
    payload = payload.model_copy(update={"request_id": request_id})
    response.headers["X-Request-ID"] = request_id

    # --- rate limits (GW-402) ------------------------------------------
    limit_headers: dict[str, str] = {}
    if rate_limiter is not None:
        decision = await rate_limiter.check(
            principal.key_id,
            requests_per_minute=principal.requests_per_minute,
            tokens_per_minute=principal.tokens_per_minute,
            estimated_tokens=estimate_prompt_tokens(payload),
        )
        limit_headers = rate_limit_headers(decision)
        for name, value in limit_headers.items():
            response.headers[name] = value
        if not decision.allowed:
            _failure_log(
                logs,
                request_id=request_id,
                principal_key=principal.key_id,
                request=payload,
                status="rate_limited",
                error_code="rate_limited",
            )
            return error_response(
                status_code=429,
                code="rate_limited",
                message=f"Rate limit exceeded ({decision.reason or 'requests'}).",
                request_id=request_id,
                headers=limit_headers or None,
            )

    # --- streaming (GW-401) --------------------------------------------
    if payload.stream:
        if idempotency_key:
            return error_response(
                status_code=400,
                code="idempotency_not_supported",
                message="Idempotency-Key is not supported for streaming requests.",
                request_id=request_id,
            )
        return await stream_chat_completion(
            payload,
            principal,
            registry,
            model_router,
            executor,
            logs,
            request_id,
            rate_limit_headers=limit_headers or None,
            budgets=budgets,
        )

    claimed_idempotency = False
    body_hash = _body_hash(payload)
    if idempotency is not None and idempotency_key:
        outcome = await idempotency.begin(principal.key_id, idempotency_key, body_hash)
        if outcome.state == "conflict":
            return error_response(
                status_code=409,
                code="idempotency_conflict",
                message="Idempotency-Key was already used with a different request body.",
                request_id=request_id,
            )
        if outcome.state == "in_progress":
            return error_response(
                status_code=409,
                code="idempotency_in_progress",
                message="A request with this Idempotency-Key is still in progress.",
                request_id=request_id,
                headers={"Retry-After": "1"},
            )
        if outcome.state == "replay" and outcome.response is not None:
            try:
                replayed = UnifiedResponse.model_validate(outcome.response)
            except Exception:
                await idempotency.abandon(principal.key_id, idempotency_key)
            else:
                _failure_log(
                    logs,
                    request_id=request_id,
                    principal_key=principal.key_id,
                    request=payload,
                    status="success",
                    error_code="idempotency_replay",
                )
                response.headers["X-Idempotency-Replayed"] = "true"
                return replayed
        if outcome.state in ("new", "disabled"):
            claimed_idempotency = outcome.state == "new"

    # --- exact-match cache (GW-404) ------------------------------------
    if cache is not None and cache.enabled and is_cacheable(payload):
        cached = await cache.get(payload)
        if cached is not None:
            if claimed_idempotency and idempotency_key and idempotency is not None:
                await idempotency.complete(
                    principal.key_id,
                    idempotency_key,
                    body_hash,
                    cached.model_dump(mode="json"),
                )
            _failure_log(
                logs,
                request_id=request_id,
                principal_key=principal.key_id,
                request=payload,
                status="success",
                error_code="cache_hit",
            )
            response.headers["X-Gateway-Cached"] = "true"
            response.headers["X-Model-Used"] = cached.model_used
            response.headers["X-Gateway-Cost-USD"] = f"{cached.cost.total_usd:.8f}"
            return cached

    if payload.model != "auto":
        try:
            registry.get(payload.model)
        except KeyError:
            await _rollback(
                budgets=None,
                principal_key=principal.key_id,
                estimate=None,
                idempotency=idempotency if claimed_idempotency else None,
                idempotency_key=idempotency_key if claimed_idempotency else None,
            )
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
        await _rollback(
            budgets=None,
            principal_key=principal.key_id,
            estimate=None,
            idempotency=idempotency if claimed_idempotency else None,
            idempotency_key=idempotency_key if claimed_idempotency else None,
        )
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
        await _rollback(
            budgets=None,
            principal_key=principal.key_id,
            estimate=None,
            idempotency=idempotency if claimed_idempotency else None,
            idempotency_key=idempotency_key if claimed_idempotency else None,
        )
        return error_response(
            status_code=503,
            code="service_unavailable",
            message="Routing data is not available yet.",
            request_id=request_id,
        )

    budget_estimate = candidates[0].estimated_cost_usd or Decimal("0")
    if budgets is not None and budget_estimate > 0:
        budget = await budgets.reserve(
            principal.key_id,
            budget_estimate,
            monthly_usd=principal.budget_usd,
        )
        if not budget.allowed:
            await _rollback(
                budgets=None,
                principal_key=principal.key_id,
                estimate=None,
                idempotency=idempotency if claimed_idempotency else None,
                idempotency_key=idempotency_key if claimed_idempotency else None,
            )
            _failure_log(
                logs,
                request_id=request_id,
                principal_key=principal.key_id,
                request=payload,
                status="error",
                error_code="budget_exceeded",
            )
            return error_response(
                status_code=429,
                code="budget_exceeded",
                message="The API key budget would be exceeded by this request.",
                request_id=request_id,
            )

    try:
        result = await executor.run(payload, candidates, principal)
    except DeadlineExceededError as exc:
        await _rollback(
            budgets=budgets,
            principal_key=principal.key_id,
            estimate=budget_estimate,
            idempotency=idempotency if claimed_idempotency else None,
            idempotency_key=idempotency_key if claimed_idempotency else None,
        )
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
        await _rollback(
            budgets=budgets,
            principal_key=principal.key_id,
            estimate=budget_estimate,
            idempotency=idempotency if claimed_idempotency else None,
            idempotency_key=idempotency_key if claimed_idempotency else None,
        )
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
        await _rollback(
            budgets=budgets,
            principal_key=principal.key_id,
            estimate=budget_estimate,
            idempotency=idempotency if claimed_idempotency else None,
            idempotency_key=idempotency_key if claimed_idempotency else None,
        )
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
        await _rollback(
            budgets=budgets,
            principal_key=principal.key_id,
            estimate=budget_estimate,
            idempotency=idempotency if claimed_idempotency else None,
            idempotency_key=idempotency_key if claimed_idempotency else None,
        )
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

    if budgets is not None and budget_estimate > 0:
        await budgets.adjust(principal.key_id, result.cost.total_usd - budget_estimate)
    if claimed_idempotency and idempotency_key and idempotency is not None:
        await idempotency.complete(
            principal.key_id,
            idempotency_key,
            body_hash,
            result.model_dump(mode="json"),
        )
    if cache is not None and cache.enabled and is_cacheable(payload):
        await cache.set(payload, result)

    response.headers["X-Model-Used"] = result.model_used
    response.headers["X-Gateway-Cost-USD"] = f"{result.cost.total_usd:.8f}"
    return result


# Re-exported for tests that build the dependency explicitly.
__all__ += ["create_chat_completion"]

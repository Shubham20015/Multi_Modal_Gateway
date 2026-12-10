"""Execution engine: total deadline, retry, fallback and event emission.

The executor walks the router's :class:`~app.routing.strategies.Candidate` list
in order. For each candidate it asks the circuit breaker, resolves credentials
and calls the adapter under a total request deadline. Retryable provider
failures are retried on the same candidate with exponential backoff and full
jitter; everything else follows the fallback rules from the build plan.

The executor never depends on metrics or logging directly: it emits
:class:`~app.core.interfaces.AttemptEvent` objects to the injected
:class:`~app.core.interfaces.EventSink` implementations.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from app.core.interfaces import (
    AttemptEvent,
    CircuitBreaker,
    CredentialResolver,
    EventSink,
    LatencyStats,
    Price,
    PricingTable,
    Principal,
)
from app.providers.base import Credentials, LLMProvider, ProviderResult
from app.providers.errors import (
    AuthError,
    BadRequestError,
    ContentFilterError,
    NetworkError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
)
from app.routing.strategies import Candidate
from app.schemas import (
    Cost,
    FallbackAttempt,
    ImageBase64Part,
    ImageUrlPart,
    UnifiedRequest,
    UnifiedResponse,
    Usage,
)
from app.services.cost import calculate_cost

__all__ = [
    "AllCandidatesFailedError",
    "DeadlineExceededError",
    "Executor",
    "error_code_for",
]


class AllCandidatesFailedError(Exception):
    """Every candidate was skipped or exhausted without a success.

    ``trace`` holds one :class:`~app.schemas.FallbackAttempt` per upstream
    attempt (and skipped candidate), so the API layer can return the full
    fallback history. ``last_error`` keeps the final provider error for logs.
    """

    def __init__(
        self,
        trace: Sequence[FallbackAttempt],
        last_error: BaseException | None = None,
        *,
        message: str | None = None,
    ) -> None:
        self.trace: list[FallbackAttempt] = list(trace)
        self.last_error = last_error
        if message is None:
            count = len(self.trace)
            message = f"all {count} candidate attempt(s) failed" if count else "no candidates"
        super().__init__(message)


class DeadlineExceededError(AllCandidatesFailedError):
    """The total request deadline expired before a candidate succeeded."""

    def __init__(
        self,
        trace: Sequence[FallbackAttempt],
        last_error: BaseException | None = None,
        *,
        message: str = "request deadline exceeded",
    ) -> None:
        super().__init__(trace, last_error, message=message)


def error_code_for(exc: BaseException) -> str:
    """Map an exception to the bounded error-code string used in events."""
    if isinstance(exc, RateLimitError):
        return "rate_limit"
    if isinstance(exc, ProviderTimeoutError):
        return "timeout"
    if isinstance(exc, AuthError):
        return "auth"
    if isinstance(exc, BadRequestError):
        return "bad_request"
    if isinstance(exc, ContentFilterError):
        return "content_filter"
    if isinstance(exc, ServerError):
        return "server_error"
    if isinstance(exc, NetworkError):
        return "network_error"
    if isinstance(exc, ProviderError):
        return "provider_error"
    if isinstance(exc, TimeoutError):
        return "timeout"
    return "unknown"


async def _default_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


class Executor:
    """Run a request through an ordered list of candidates."""

    def __init__(
        self,
        providers: Mapping[str, LLMProvider],
        credentials: CredentialResolver,
        *,
        pricing: PricingTable | None = None,
        breaker: CircuitBreaker | None = None,
        latency_stats: LatencyStats | None = None,
        event_sinks: Sequence[EventSink] = (),
        default_timeout_s: float = 30.0,
        max_attempts: int = 3,
        backoff_base_s: float = 0.25,
        backoff_cap_s: float = 4.0,
        max_retry_after_s: float = 30.0,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        jitter: Callable[[], float] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if default_timeout_s <= 0:
            raise ValueError("default_timeout_s must be positive")
        self._providers = providers
        self._credentials = credentials
        self._pricing = pricing
        self._breaker = breaker
        self._latency_stats = latency_stats
        self._event_sinks: tuple[EventSink, ...] = tuple(event_sinks)
        self._default_timeout_s = default_timeout_s
        self._max_attempts = max_attempts
        self._backoff_base_s = backoff_base_s
        self._backoff_cap_s = backoff_cap_s
        self._max_retry_after_s = max_retry_after_s
        self._sleep: Callable[[float], Awaitable[None]] = sleep or _default_sleep
        self._jitter: Callable[[], float] = jitter or random.random
        self._clock: Callable[[], float] = clock or time.monotonic

    async def run(
        self,
        request: UnifiedRequest,
        candidates: Sequence[Candidate],
        principal: Principal,
    ) -> UnifiedResponse:
        """Execute ``request`` against ``candidates`` in order."""
        if not candidates:
            raise AllCandidatesFailedError([], message="no candidates to execute")

        request_id = request.request_id or uuid4().hex
        trace: list[FallbackAttempt] = []
        started = self._clock()
        timeout_s = request.routing.timeout_s or self._default_timeout_s
        deadline = started + timeout_s

        last_error: BaseException | None = None
        last_candidate: Candidate | None = None

        for index, candidate in enumerate(candidates):
            last_candidate = candidate
            model_id = candidate.model.id
            provider = candidate.provider

            if self._breaker is not None and not self._breaker.allow(provider, model_id):
                self._record_skip(request_id, candidate, index, trace, "circuit_open")
                continue

            creds = await self._credentials.resolve(principal, provider)
            if creds is None:
                self._record_skip(request_id, candidate, index, trace, "credentials_missing")
                continue

            adapter = self._providers.get(provider)
            if adapter is None:
                self._record_adapter_missing(request_id, candidate, index, trace)
                self._emit_fallback(request_id, candidates, index)
                continue

            result, error = await self._run_candidate(
                request=request,
                request_id=request_id,
                candidate=candidate,
                creds=creds,
                adapter=adapter,
                index=index,
                trace=trace,
                deadline=deadline,
                started=started,
            )
            if result is not None:
                return self._build_response(
                    request=request,
                    request_id=request_id,
                    candidate=candidate,
                    result=result,
                    trace=trace,
                    request_started=started,
                )

            last_error = error
            self._emit_fallback(request_id, candidates, index)

        self._emit_completed(
            request_id=request_id,
            candidate=last_candidate,
            status="failed",
            latency_ms=self._elapsed_ms(started),
            error_code=error_code_for(last_error) if last_error is not None else "all_failed",
        )
        raise AllCandidatesFailedError(trace, last_error)

    # -- one candidate, with retries -------------------------------------

    async def _run_candidate(
        self,
        *,
        request: UnifiedRequest,
        request_id: str,
        candidate: Candidate,
        creds: Credentials,
        adapter: LLMProvider,
        index: int,
        trace: list[FallbackAttempt],
        deadline: float,
        started: float,
    ) -> tuple[ProviderResult | None, ProviderError | None]:
        """Try one candidate up to ``max_attempts`` times.

        Returns the successful result and ``None`` for the error, or ``None``
        and the final provider error when the candidate is exhausted and the
        caller should fall back. Raises for content filters and deadline
        exhaustion, which are terminal.
        """
        model_id = candidate.model.id
        provider = candidate.provider
        last_error: ProviderError | None = None

        for attempt in range(1, self._max_attempts + 1):
            remaining = deadline - self._clock()
            if remaining <= 0:
                self._emit_completed(
                    request_id=request_id,
                    candidate=candidate,
                    status="failed",
                    latency_ms=self._elapsed_ms(started),
                    error_code="timeout",
                )
                raise DeadlineExceededError(trace, last_error)

            attempt_started = self._clock()
            self._emit_started(request_id, candidate, index)
            try:
                async with asyncio.timeout(remaining):
                    result = await adapter.complete(request, creds, candidate.model.upstream_name)
            except ProviderError as exc:
                last_error = exc
                latency_ms = self._elapsed_ms(attempt_started)
                code = error_code_for(exc)
                trace.append(
                    FallbackAttempt(
                        model=model_id,
                        provider=provider,
                        status="failed",
                        error_code=code,
                        latency_ms=latency_ms,
                    )
                )
                self._emit_failed(request_id, candidate, index, latency_ms, code)

                if isinstance(exc, ContentFilterError):
                    self._emit_completed(
                        request_id=request_id,
                        candidate=candidate,
                        status="failed",
                        latency_ms=self._elapsed_ms(started),
                        error_code=code,
                    )
                    raise

                if exc.retryable and self._breaker is not None:
                    self._breaker.record_failure(provider, model_id)

                if deadline - self._clock() <= 0:
                    self._emit_completed(
                        request_id=request_id,
                        candidate=candidate,
                        status="failed",
                        latency_ms=self._elapsed_ms(started),
                        error_code="timeout",
                    )
                    raise DeadlineExceededError(trace, exc) from exc

                if exc.retryable and attempt < self._max_attempts:
                    delay = self._retry_delay(exc, attempt)
                    if deadline - self._clock() <= delay:
                        self._emit_completed(
                            request_id=request_id,
                            candidate=candidate,
                            status="failed",
                            latency_ms=self._elapsed_ms(started),
                            error_code="timeout",
                        )
                        raise DeadlineExceededError(trace, exc) from exc
                    await self._sleep(delay)
                    continue

                return None, exc
            except TimeoutError as exc:
                latency_ms = self._elapsed_ms(attempt_started)
                trace.append(
                    FallbackAttempt(
                        model=model_id,
                        provider=provider,
                        status="failed",
                        error_code="timeout",
                        latency_ms=latency_ms,
                    )
                )
                self._emit_failed(request_id, candidate, index, latency_ms, "timeout")
                self._emit_completed(
                    request_id=request_id,
                    candidate=candidate,
                    status="failed",
                    latency_ms=self._elapsed_ms(started),
                    error_code="timeout",
                )
                raise DeadlineExceededError(trace, exc) from exc

            return result, None

        return None, last_error

    # -- helpers ---------------------------------------------------------

    def _retry_delay(self, exc: ProviderError, attempt: int) -> float:
        if isinstance(exc, RateLimitError) and exc.retry_after is not None:
            return min(exc.retry_after, self._max_retry_after_s)
        computed = float(
            min(
                self._backoff_cap_s,
                self._backoff_base_s * (2 ** (attempt - 1)),
            )
        )
        return self._jitter() * computed

    def _price_for(self, candidate: Candidate) -> Price | None:
        if candidate.price is not None:
            return candidate.price
        if self._pricing is None:
            return None
        return self._pricing.price_for(candidate.model.id, datetime.now(UTC))

    def _cost_for(self, request: UnifiedRequest, candidate: Candidate, usage: Usage) -> Cost:
        price = self._price_for(candidate)
        if price is None:
            return Cost()
        return calculate_cost(usage, price, image_count=_count_images(request))

    def _build_response(
        self,
        *,
        request: UnifiedRequest,
        request_id: str,
        candidate: Candidate,
        result: ProviderResult,
        trace: list[FallbackAttempt],
        request_started: float,
    ) -> UnifiedResponse:
        model_id = candidate.model.id
        provider = candidate.provider
        latency_ms = self._elapsed_ms(request_started)
        cost = self._cost_for(request, candidate, result.usage)

        if self._breaker is not None:
            self._breaker.record_success(provider, model_id)
        if self._latency_stats is not None:
            self._latency_stats.record(model_id, latency_ms)

        trace.append(
            FallbackAttempt(
                model=model_id,
                provider=provider,
                status="success",
                latency_ms=latency_ms,
            )
        )

        event = AttemptEvent(
            request_id=request_id,
            model=model_id,
            provider=provider,
            status="succeeded",
            latency_ms=latency_ms,
            attempt_index=len(trace) - 1,
            provider_response_id=result.provider_response_id,
            usage=result.usage,
            cost_usd=cost.total_usd,
        )
        for sink in self._event_sinks:
            sink.attempt_succeeded(event)
            sink.request_completed(event)

        return UnifiedResponse(
            id=request_id,
            model_used=model_id,
            provider=provider,
            output=result.output,
            usage=result.usage,
            cost=cost,
            latency_ms=latency_ms,
            fallback_trace=trace,
            finish_reason=result.finish_reason,
        )

    def _record_skip(
        self,
        request_id: str,
        candidate: Candidate,
        index: int,
        trace: list[FallbackAttempt],
        reason: str,
    ) -> None:
        trace.append(
            FallbackAttempt(
                model=candidate.model.id,
                provider=candidate.provider,
                status="skipped",
                error_code=reason,
            )
        )
        event = AttemptEvent(
            request_id=request_id,
            model=candidate.model.id,
            provider=candidate.provider,
            status="skipped",
            error_code=reason,
            attempt_index=index,
        )
        for sink in self._event_sinks:
            sink.attempt_skipped(event)

    def _record_adapter_missing(
        self,
        request_id: str,
        candidate: Candidate,
        index: int,
        trace: list[FallbackAttempt],
    ) -> None:
        trace.append(
            FallbackAttempt(
                model=candidate.model.id,
                provider=candidate.provider,
                status="failed",
                error_code="provider_unavailable",
                latency_ms=0,
            )
        )
        self._emit_started(request_id, candidate, index)
        self._emit_failed(request_id, candidate, index, 0, "provider_unavailable")

    def _emit_started(self, request_id: str, candidate: Candidate, index: int) -> None:
        event = AttemptEvent(
            request_id=request_id,
            model=candidate.model.id,
            provider=candidate.provider,
            status="started",
            attempt_index=index,
        )
        for sink in self._event_sinks:
            sink.attempt_started(event)

    def _emit_failed(
        self,
        request_id: str,
        candidate: Candidate,
        index: int,
        latency_ms: int,
        error_code: str,
    ) -> None:
        event = AttemptEvent(
            request_id=request_id,
            model=candidate.model.id,
            provider=candidate.provider,
            status="failed",
            latency_ms=latency_ms,
            error_code=error_code,
            attempt_index=index,
        )
        for sink in self._event_sinks:
            sink.attempt_failed(event)

    def _emit_fallback(self, request_id: str, candidates: Sequence[Candidate], index: int) -> None:
        if index + 1 >= len(candidates):
            return
        from_model = candidates[index].model.id
        to_model = candidates[index + 1].model.id
        for sink in self._event_sinks:
            sink.fallback_taken(request_id, from_model, to_model)

    def _emit_completed(
        self,
        *,
        request_id: str,
        candidate: Candidate | None,
        status: Literal["succeeded", "failed"],
        latency_ms: int,
        error_code: str | None,
    ) -> None:
        event = AttemptEvent(
            request_id=request_id,
            model=candidate.model.id if candidate is not None else "",
            provider=candidate.provider if candidate is not None else "",
            status=status,
            latency_ms=latency_ms,
            error_code=error_code,
        )
        for sink in self._event_sinks:
            sink.request_completed(event)

    def _elapsed_ms(self, started: float) -> int:
        return max(0, int((self._clock() - started) * 1000))


def _count_images(request: UnifiedRequest) -> int:
    count = 0
    for message in request.messages:
        for part in message.content:
            if isinstance(part, (ImageUrlPart, ImageBase64Part)):
                count += 1
    return count

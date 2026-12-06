"""Tests for the executor's timeout, retry and fallback behaviour (GW-202)."""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest

from app.core.interfaces import Price, Principal
from app.providers.base import Credentials
from app.providers.errors import (
    AuthError,
    BadRequestError,
    ContentFilterError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
)
from app.routing.strategies import Candidate
from app.schemas import (
    ImageUrlPart,
    Message,
    RoutingOptions,
    TextPart,
    UnifiedRequest,
)
from app.services.cost import calculate_cost
from app.services.executor import (
    AllCandidatesFailedError,
    DeadlineExceededError,
    Executor,
)
from tests.fakes.provider import FakeProvider, make_result
from tests.fakes.services import (
    FakeCircuitBreaker,
    FakeCredentialResolver,
    FakeEventSink,
    FakeLatencyStats,
    FakePricingTable,
    model_info,
)

PRINCIPAL = Principal(key_id="key-1")


class FakeClock:
    """A monotonic clock that only advances when the injected sleep is called."""

    def __init__(self) -> None:
        self.now = 0.0
        self.delays: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.delays.append(delay)
        self.now += delay


def _request(
    *,
    request_id: str | None = "req-1",
    timeout_s: float | None = None,
    image: bool = False,
) -> UnifiedRequest:
    content: list[TextPart | ImageUrlPart] = [TextPart(text="hello")]
    if image:
        content.append(ImageUrlPart(url="https://example.test/cat.png"))
    routing = RoutingOptions(timeout_s=timeout_s) if timeout_s is not None else RoutingOptions()
    return UnifiedRequest(
        model="m1",
        messages=[Message(role="user", content=content)],
        routing=routing,
        request_id=request_id,
    )


def _candidate(
    model_id: str,
    *,
    provider: str = "fake",
    price: Price | None = None,
) -> Candidate:
    return Candidate(model=model_info(model_id, provider=provider), provider=provider, price=price)


def _credentials(*providers: str) -> FakeCredentialResolver:
    return FakeCredentialResolver(
        platform={name: Credentials(api_key=f"sk-{name}") for name in providers}
    )


async def test_success_on_first_try_records_cost_usage_and_events() -> None:
    price = Price(input_per_1m=Decimal("1"), output_per_1m=Decimal("2"))
    result = make_result("hi", input_tokens=1000, output_tokens=500)
    provider = FakeProvider(results=[result])
    clock = FakeClock()
    breaker = FakeCircuitBreaker()
    sink = FakeEventSink()
    latency_stats = FakeLatencyStats()
    executor = Executor(
        {"fake": provider},
        _credentials("fake"),
        breaker=breaker,
        latency_stats=latency_stats,
        event_sinks=[sink],
        clock=clock,
        sleep=clock.sleep,
    )

    response = await executor.run(_request(), [_candidate("m1", price=price)], PRINCIPAL)

    expected = calculate_cost(result.usage, price)
    assert response.id == "req-1"
    assert response.model_used == "m1"
    assert response.provider == "fake"
    assert response.output == result.output
    assert response.usage == result.usage
    assert response.cost.total_usd == expected.total_usd == Decimal("0.002")
    assert response.finish_reason == "stop"
    assert len(response.fallback_trace) == 1
    assert response.fallback_trace[0].status == "success"

    assert len(provider.calls) == 1
    assert provider.calls[0][1] == "m1"
    assert breaker.successes["fake"] == 1
    assert latency_stats.samples["m1"] == [float(response.latency_ms)]

    assert [event.status for event in sink.events] == ["started", "succeeded"]
    assert [event.status for event in sink.completed] == ["succeeded"]
    assert sink.events[-1].cost_usd == expected.total_usd


async def test_rate_limit_retries_same_model_without_real_sleep() -> None:
    clock = FakeClock()
    result = make_result("done")
    provider = FakeProvider(results=[RateLimitError(retry_after=0.5), result])
    executor = Executor(
        {"fake": provider},
        _credentials("fake"),
        max_attempts=3,
        jitter=lambda: 1.0,
        clock=clock,
        sleep=clock.sleep,
    )

    response = await executor.run(_request(), [_candidate("m1")], PRINCIPAL)

    assert response.output == result.output
    assert len(provider.calls) == 2
    assert clock.delays == [0.5]
    trace = response.fallback_trace
    assert [attempt.status for attempt in trace] == ["failed", "success"]
    assert trace[0].error_code == "rate_limit"


async def test_retry_after_is_capped() -> None:
    clock = FakeClock()
    provider = FakeProvider(results=[RateLimitError(retry_after=100.0), make_result()])
    executor = Executor(
        {"fake": provider},
        _credentials("fake"),
        max_attempts=2,
        max_retry_after_s=30.0,
        default_timeout_s=120.0,
        clock=clock,
        sleep=clock.sleep,
    )

    await executor.run(_request(), [_candidate("m1")], PRINCIPAL)

    assert clock.delays == [30.0]


async def test_provider_timeout_retries_then_falls_back() -> None:
    clock = FakeClock()
    first = FakeProvider(
        results=[ProviderTimeoutError(), ProviderTimeoutError(), ProviderTimeoutError()]
    )
    second = FakeProvider(results=[make_result("from-second")])
    breaker = FakeCircuitBreaker()
    sink = FakeEventSink()
    executor = Executor(
        {"fake": first, "other": second},
        _credentials("fake", "other"),
        breaker=breaker,
        event_sinks=[sink],
        max_attempts=3,
        jitter=lambda: 1.0,
        clock=clock,
        sleep=clock.sleep,
    )
    candidates = [
        _candidate("m1", provider="fake"),
        _candidate("m2", provider="other"),
    ]

    response = await executor.run(_request(), candidates, PRINCIPAL)

    assert response.model_used == "m2"
    assert len(first.calls) == 3
    assert len(second.calls) == 1
    assert clock.delays == [0.25, 0.5]
    assert [attempt.status for attempt in response.fallback_trace] == [
        "failed",
        "failed",
        "failed",
        "success",
    ]
    assert all(attempt.error_code == "timeout" for attempt in response.fallback_trace[:3])
    assert breaker.failures["fake"] == 3
    assert breaker.successes["other"] == 1
    assert sink.fallbacks == [("req-1", "m1", "m2")]


async def test_auth_error_falls_back_without_retry() -> None:
    first = FakeProvider(results=[AuthError()])
    second = FakeProvider(results=[make_result()])
    sink = FakeEventSink()
    executor = Executor(
        {"fake": first, "other": second},
        _credentials("fake", "other"),
        event_sinks=[sink],
        max_attempts=3,
    )

    response = await executor.run(
        _request(),
        [_candidate("m1"), _candidate("m2", provider="other")],
        PRINCIPAL,
    )

    assert response.model_used == "m2"
    assert len(first.calls) == 1
    assert response.fallback_trace[0].error_code == "auth"
    assert response.fallback_trace[0].status == "failed"


async def test_bad_request_falls_back_without_retry() -> None:
    first = FakeProvider(results=[BadRequestError()])
    second = FakeProvider(results=[make_result()])
    executor = Executor(
        {"fake": first, "other": second},
        _credentials("fake", "other"),
        max_attempts=3,
    )

    response = await executor.run(
        _request(),
        [_candidate("m1"), _candidate("m2", provider="other")],
        PRINCIPAL,
    )

    assert response.model_used == "m2"
    assert len(first.calls) == 1
    assert response.fallback_trace[0].error_code == "bad_request"


async def test_all_candidates_failure_raises_with_full_trace() -> None:
    first = FakeProvider(results=[AuthError()])
    second = FakeProvider(results=[BadRequestError()])
    sink = FakeEventSink()
    executor = Executor(
        {"fake": first, "other": second},
        _credentials("fake", "other"),
        event_sinks=[sink],
    )

    with pytest.raises(AllCandidatesFailedError) as excinfo:
        await executor.run(
            _request(),
            [_candidate("m1"), _candidate("m2", provider="other")],
            PRINCIPAL,
        )

    error = excinfo.value
    assert [attempt.error_code for attempt in error.trace] == ["auth", "bad_request"]
    assert [attempt.status for attempt in error.trace] == ["failed", "failed"]
    assert isinstance(error.last_error, BadRequestError)
    assert "2" in str(error)
    assert sink.completed[-1].status == "failed"


async def test_total_deadline_exceeded_raises_deadline_error() -> None:
    clock = FakeClock()
    provider = FakeProvider(results=[ServerError()], latency_s=2.0, sleep=clock.sleep)
    executor = Executor(
        {"fake": provider},
        _credentials("fake"),
        default_timeout_s=1.0,
        clock=clock,
        sleep=clock.sleep,
    )

    with pytest.raises(DeadlineExceededError) as excinfo:
        await executor.run(_request(), [_candidate("m1")], PRINCIPAL)

    error = excinfo.value
    assert isinstance(error, AllCandidatesFailedError)
    assert len(error.trace) == 1
    assert error.trace[0].error_code == "server_error"
    assert isinstance(error.last_error, ServerError)


async def test_cancellation_propagates_without_further_candidates() -> None:
    class BlockingProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.started = asyncio.Event()

        async def complete(self, req, creds, model):  # type: ignore[no-untyped-def]
            self.started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    first = BlockingProvider()
    second = FakeProvider(results=[make_result()])
    sink = FakeEventSink()
    executor = Executor(
        {"fake": first, "other": second},
        _credentials("fake", "other"),
        event_sinks=[sink],
    )

    task = asyncio.create_task(
        executor.run(
            _request(),
            [_candidate("m1"), _candidate("m2", provider="other")],
            PRINCIPAL,
        )
    )
    await first.started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert second.calls == []
    assert sink.fallbacks == []


async def test_content_filter_is_terminal_and_does_not_fall_back() -> None:
    first = FakeProvider(results=[ContentFilterError()])
    second = FakeProvider(results=[make_result()])
    sink = FakeEventSink()
    executor = Executor(
        {"fake": first, "other": second},
        _credentials("fake", "other"),
        event_sinks=[sink],
    )

    with pytest.raises(ContentFilterError):
        await executor.run(
            _request(),
            [_candidate("m1"), _candidate("m2", provider="other")],
            PRINCIPAL,
        )

    assert len(second.calls) == 0
    assert sink.fallbacks == []
    assert sink.completed[-1].error_code == "content_filter"


async def test_missing_credentials_skips_candidate() -> None:
    first = FakeProvider(results=[make_result()])
    second = FakeProvider(results=[make_result("second")])
    executor = Executor(
        {"fake": first, "other": second},
        FakeCredentialResolver(platform={"other": Credentials(api_key="sk-other")}),
    )

    response = await executor.run(
        _request(),
        [_candidate("m1"), _candidate("m2", provider="other")],
        PRINCIPAL,
    )

    assert response.model_used == "m2"
    assert len(first.calls) == 0
    assert response.fallback_trace[0].status == "skipped"
    assert response.fallback_trace[0].error_code == "credentials_missing"


async def test_open_circuit_skips_candidate() -> None:
    first = FakeProvider(results=[make_result()])
    second = FakeProvider(results=[make_result("second")])
    breaker = FakeCircuitBreaker(open_providers={"fake"})
    sink = FakeEventSink()
    executor = Executor(
        {"fake": first, "other": second},
        _credentials("fake", "other"),
        breaker=breaker,
        event_sinks=[sink],
    )

    response = await executor.run(
        _request(),
        [_candidate("m1"), _candidate("m2", provider="other")],
        PRINCIPAL,
    )

    assert response.model_used == "m2"
    assert len(first.calls) == 0
    assert response.fallback_trace[0].status == "skipped"
    assert response.fallback_trace[0].error_code == "circuit_open"
    assert any(event.status == "skipped" for event in sink.events)


async def test_missing_provider_adapter_is_a_failed_attempt() -> None:
    second = FakeProvider(results=[make_result("second")])
    executor = Executor(
        {"other": second},
        _credentials("ghost", "other"),
    )

    response = await executor.run(
        _request(),
        [_candidate("m1", provider="ghost"), _candidate("m2", provider="other")],
        PRINCIPAL,
    )

    assert response.model_used == "m2"
    assert response.fallback_trace[0].status == "failed"
    assert response.fallback_trace[0].error_code == "provider_unavailable"


async def test_cost_uses_pricing_table_and_counts_images() -> None:
    price = Price(
        input_per_1m=Decimal("3"),
        output_per_1m=Decimal("6"),
        per_image_usd=Decimal("0.01"),
    )
    pricing = FakePricingTable()
    pricing.add("m1", price)
    result = make_result(input_tokens=2000, output_tokens=1000)
    provider = FakeProvider(results=[result])
    executor = Executor(
        {"fake": provider},
        _credentials("fake"),
        pricing=pricing,
    )

    response = await executor.run(_request(image=True), [_candidate("m1")], PRINCIPAL)

    expected = calculate_cost(result.usage, price, image_count=1)
    assert response.cost == expected
    assert response.cost.image_usd == Decimal("0.01")
    assert response.cost.total_usd == Decimal("0.022")
    assert response.usage == result.usage


async def test_zero_cost_when_no_price_available() -> None:
    provider = FakeProvider(results=[make_result()])
    executor = Executor({"fake": provider}, _credentials("fake"))

    response = await executor.run(_request(), [_candidate("m1")], PRINCIPAL)

    assert response.cost.total_usd == Decimal("0")

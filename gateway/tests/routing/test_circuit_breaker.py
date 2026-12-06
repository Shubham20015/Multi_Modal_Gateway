"""State-transition tests for the in-memory circuit breaker."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.core.interfaces import CircuitBreaker as CircuitBreakerProtocol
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
from app.routing.circuit_breaker import InMemoryCircuitBreaker


@dataclass
class FakeClock:
    """Deterministic monotonic clock for breaker tests."""

    now: float = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_implements_protocol() -> None:
    assert isinstance(InMemoryCircuitBreaker(), CircuitBreakerProtocol)


def test_opens_at_failure_threshold() -> None:
    clock = FakeClock()
    breaker = InMemoryCircuitBreaker(failure_threshold=3, clock=clock)

    breaker.record_failure("openai")
    breaker.record_failure("openai")
    assert breaker.state("openai") == "closed"
    assert breaker.allow("openai") is True

    breaker.record_failure("openai")
    assert breaker.state("openai") == "open"
    assert breaker.allow("openai") is False


def test_cooldown_moves_to_half_open_and_allows_probe() -> None:
    clock = FakeClock()
    breaker = InMemoryCircuitBreaker(failure_threshold=1, cooldown_s=30, clock=clock)
    breaker.record_failure("openai")
    assert breaker.allow("openai") is False

    clock.advance(29.9)
    assert breaker.allow("openai") is False

    clock.advance(0.2)
    assert breaker.state("openai") == "half_open"
    assert breaker.allow("openai") is True
    assert breaker.allow("openai") is False


def test_success_closes_breaker() -> None:
    clock = FakeClock()
    breaker = InMemoryCircuitBreaker(failure_threshold=2, clock=clock)
    breaker.record_failure("openai")
    breaker.record_failure("openai")
    assert breaker.state("openai") == "open"

    clock.advance(30)
    assert breaker.allow("openai") is True

    breaker.record_success("openai")
    assert breaker.state("openai") == "closed"
    assert breaker.allow("openai") is True


def test_failure_in_half_open_reopens() -> None:
    clock = FakeClock()
    breaker = InMemoryCircuitBreaker(failure_threshold=1, cooldown_s=30, clock=clock)
    breaker.record_failure("openai")
    clock.advance(30)
    assert breaker.allow("openai") is True

    breaker.record_failure("openai")
    assert breaker.state("openai") == "open"
    assert breaker.allow("openai") is False

    clock.advance(30)
    assert breaker.allow("openai") is True


def test_rolling_window_expires_old_failures() -> None:
    clock = FakeClock()
    breaker = InMemoryCircuitBreaker(failure_threshold=2, window_s=10, clock=clock)

    breaker.record_failure("p")
    clock.advance(10.1)
    breaker.record_failure("p")
    assert breaker.state("p") == "closed"

    breaker.record_failure("p")
    assert breaker.state("p") == "open"


def test_success_resets_the_failure_window() -> None:
    clock = FakeClock()
    breaker = InMemoryCircuitBreaker(failure_threshold=2, clock=clock)

    breaker.record_failure("p")
    breaker.record_success("p")
    breaker.record_failure("p")

    assert breaker.state("p") == "closed"


def test_half_open_probe_limit_and_concurrency() -> None:
    clock = FakeClock()
    breaker = InMemoryCircuitBreaker(
        failure_threshold=1,
        cooldown_s=30,
        half_open_max_probes=2,
        clock=clock,
    )
    breaker.record_failure("p")
    clock.advance(30)

    assert breaker.allow("p") is True
    assert breaker.allow("p") is True
    assert breaker.allow("p") is False

    breaker.record_success("p")
    assert breaker.state("p") == "closed"
    assert breaker.allow("p") is True


def test_per_model_keys_are_independent() -> None:
    clock = FakeClock()
    breaker = InMemoryCircuitBreaker(failure_threshold=1, clock=clock)

    breaker.record_failure("p", "a")

    assert breaker.state("p", "a") == "open"
    assert breaker.allow("p", "a") is False
    assert breaker.state("p", "b") == "closed"
    assert breaker.allow("p", "b") is True


def test_provider_and_model_keys_are_independent() -> None:
    clock = FakeClock()
    breaker = InMemoryCircuitBreaker(failure_threshold=1, clock=clock)

    breaker.record_failure("p", "a")

    assert breaker.state("p") == "closed"
    assert breaker.allow("p") is True


@pytest.mark.parametrize(
    "error",
    [
        BadRequestError(),
        ContentFilterError(),
        AuthError(),
        ProviderError("bad request", status_code=404),
        ProviderError("opaque failure"),
    ],
)
def test_non_health_errors_are_ignored(error: Exception) -> None:
    breaker = InMemoryCircuitBreaker(failure_threshold=1)

    breaker.record_error("p", "m", error)

    assert breaker.state("p", "m") == "closed"


@pytest.mark.parametrize(
    "error",
    [
        RateLimitError(),
        ServerError(),
        ProviderTimeoutError(),
        NetworkError(),
        ProviderError("upstream failure", status_code=503),
        TimeoutError("slow"),
        ConnectionResetError("reset"),
    ],
)
def test_health_errors_count(error: Exception) -> None:
    breaker = InMemoryCircuitBreaker(failure_threshold=1)

    breaker.record_error("p", "m", error)

    assert breaker.state("p", "m") == "open"


def test_snapshot_lists_every_known_state() -> None:
    clock = FakeClock()
    breaker = InMemoryCircuitBreaker(failure_threshold=1, clock=clock)

    breaker.record_failure("open-provider", "m")
    breaker.record_success("closed-provider", "m")

    assert breaker.snapshot() == {
        "open-provider:m": "open",
        "closed-provider:m": "closed",
    }
    assert breaker.states() == breaker.snapshot()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"failure_threshold": 0}, "failure_threshold"),
        ({"window_s": 0}, "window_s"),
        ({"cooldown_s": -1}, "cooldown_s"),
        ({"half_open_max_probes": 0}, "half_open_max_probes"),
    ],
)
def test_rejects_invalid_configuration(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        InMemoryCircuitBreaker(**kwargs)  # type: ignore[arg-type]

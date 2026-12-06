"""Tests for the Prometheus metrics observer (GW-208)."""

from __future__ import annotations

from decimal import Decimal
from uuid import uuid4

import pytest
from prometheus_client import REGISTRY

from app.core.interfaces import AttemptEvent
from app.observability import metrics
from app.observability.observers import MetricsObserver
from app.schemas import Usage


def _unique(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex}"


def _sample(name: str, **labels: str) -> float:
    value = REGISTRY.get_sample_value(name, labels)
    return 0.0 if value is None else float(value)


def _counter_value(counter: metrics.Counter, *labels: str) -> float:
    return _sample(f"{counter._name}_total", **dict(zip(counter._labelnames, labels, strict=True)))


def _histogram_values(histogram: metrics.Histogram, *labels: str) -> tuple[float, float]:
    label_map = dict(zip(histogram._labelnames, labels, strict=True))
    count = _sample(f"{histogram._name}_count", **label_map)
    total = _sample(f"{histogram._name}_sum", **label_map)
    return count, total


def test_attempt_succeeded_updates_requests_latency_tokens_and_cost() -> None:
    observer = MetricsObserver()
    model = _unique("model")
    provider = _unique("provider")
    event = AttemptEvent(
        request_id="req",
        model=model,
        provider=provider,
        status="succeeded",
        latency_ms=150,
        usage=Usage(input_tokens=10, output_tokens=5),
        cost_usd=Decimal("0.0012"),
    )

    requests_before = _counter_value(metrics.llm_requests_total, provider, model, "success")
    count_before, sum_before = _histogram_values(
        metrics.llm_request_duration_seconds, provider, model
    )
    input_before = _counter_value(metrics.llm_tokens_total, provider, model, "input")
    output_before = _counter_value(metrics.llm_tokens_total, provider, model, "output")
    cost_before = _counter_value(metrics.llm_cost_usd_total, provider, model)

    observer.attempt_succeeded(event)

    assert (
        _counter_value(metrics.llm_requests_total, provider, model, "success") - requests_before
        == 1
    )
    count_after, sum_after = _histogram_values(
        metrics.llm_request_duration_seconds, provider, model
    )
    assert count_after - count_before == 1
    assert sum_after - sum_before == pytest.approx(0.15)
    assert _counter_value(metrics.llm_tokens_total, provider, model, "input") - input_before == 10
    assert _counter_value(metrics.llm_tokens_total, provider, model, "output") - output_before == 5
    assert _counter_value(
        metrics.llm_cost_usd_total, provider, model
    ) - cost_before == pytest.approx(0.0012)


def test_attempt_failed_uses_error_code_as_status_label() -> None:
    observer = MetricsObserver()
    model = _unique("model")
    provider = _unique("provider")
    event = AttemptEvent(
        request_id="req",
        model=model,
        provider=provider,
        status="failed",
        latency_ms=250,
        error_code="rate_limit",
    )

    before = _counter_value(metrics.llm_requests_total, provider, model, "rate_limit")
    count_before, sum_before = _histogram_values(
        metrics.llm_request_duration_seconds, provider, model
    )

    observer.attempt_failed(event)

    assert _counter_value(metrics.llm_requests_total, provider, model, "rate_limit") - before == 1
    count_after, sum_after = _histogram_values(
        metrics.llm_request_duration_seconds, provider, model
    )
    assert count_after - count_before == 1
    assert sum_after - sum_before == pytest.approx(0.25)


def test_attempt_failed_without_error_code_uses_failed_label() -> None:
    observer = MetricsObserver()
    model = _unique("model")
    provider = _unique("provider")
    event = AttemptEvent(
        request_id="req",
        model=model,
        provider=provider,
        status="failed",
    )

    before = _counter_value(metrics.llm_requests_total, provider, model, "failed")
    observer.attempt_failed(event)
    after = _counter_value(metrics.llm_requests_total, provider, model, "failed")

    assert after - before == 1
    count, _ = _histogram_values(metrics.llm_request_duration_seconds, provider, model)
    assert count == 0


def test_attempt_skipped_counts_skipped_status() -> None:
    observer = MetricsObserver()
    model = _unique("model")
    provider = _unique("provider")
    event = AttemptEvent(
        request_id="req",
        model=model,
        provider=provider,
        status="skipped",
        error_code="circuit_open",
    )

    before = _counter_value(metrics.llm_requests_total, provider, model, "skipped")
    observer.attempt_skipped(event)
    after = _counter_value(metrics.llm_requests_total, provider, model, "skipped")

    assert after - before == 1


def test_fallback_taken_counts_source_and_destination() -> None:
    observer = MetricsObserver()
    from_model = _unique("from")
    to_model = _unique("to")

    before = _counter_value(metrics.llm_fallbacks_total, from_model, to_model)
    observer.fallback_taken("req", from_model, to_model)
    after = _counter_value(metrics.llm_fallbacks_total, from_model, to_model)

    assert after - before == 1


def test_request_completed_does_not_double_count() -> None:
    observer = MetricsObserver()
    model = _unique("model")
    provider = _unique("provider")
    event = AttemptEvent(
        request_id="req",
        model=model,
        provider=provider,
        status="succeeded",
        latency_ms=10,
        usage=Usage(input_tokens=1, output_tokens=1),
        cost_usd=Decimal("0.0001"),
    )

    before = _counter_value(metrics.llm_requests_total, provider, model, "success")
    observer.attempt_succeeded(event)
    observer.request_completed(event)
    after = _counter_value(metrics.llm_requests_total, provider, model, "success")

    assert after - before == 1


def test_set_circuit_state_maps_gauge_values() -> None:
    observer = MetricsObserver()
    provider = _unique("provider")

    observer.set_circuit_state(provider, "closed")
    assert metrics.llm_circuit_state.labels(provider)._value.get() == 0

    observer.set_circuit_state(provider, "half_open")
    assert metrics.llm_circuit_state.labels(provider)._value.get() == 1

    observer.set_circuit_state(provider, "open")
    assert metrics.llm_circuit_state.labels(provider)._value.get() == 2

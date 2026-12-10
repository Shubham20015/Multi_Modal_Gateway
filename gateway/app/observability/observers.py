"""Prometheus-backed :class:`~app.core.interfaces.EventSink` observer.

The executor emits provider-agnostic events; this observer translates them
into the metric objects defined in :mod:`app.observability.metrics`. Label
values are restricted to the model, provider, terminal status and token
direction, so cardinality stays bounded.
"""

from __future__ import annotations

from app.core.interfaces import AttemptEvent
from app.observability import metrics

__all__ = ["MetricsObserver"]

_CIRCUIT_STATE_VALUES: dict[str, int] = {
    "closed": 0,
    "half_open": 1,
    "open": 2,
}


class MetricsObserver:
    """Turn executor events into Prometheus counter, histogram and gauge updates."""

    def attempt_started(self, event: AttemptEvent) -> None:
        """Nothing is counted until the attempt reaches a terminal state."""

    def attempt_succeeded(self, event: AttemptEvent) -> None:
        """Count a successful request, its latency, tokens and cost."""
        metrics.llm_requests_total.labels(event.provider, event.model, "success").inc()
        if event.latency_ms is not None:
            metrics.llm_request_duration_seconds.labels(event.provider, event.model).observe(
                event.latency_ms / 1000.0
            )
        if event.usage is not None:
            metrics.llm_tokens_total.labels(event.provider, event.model, "input").inc(
                event.usage.input_tokens
            )
            metrics.llm_tokens_total.labels(event.provider, event.model, "output").inc(
                event.usage.output_tokens
            )
        if event.cost_usd is not None:
            metrics.llm_cost_usd_total.labels(event.provider, event.model).inc(
                float(event.cost_usd)
            )

    def attempt_failed(self, event: AttemptEvent) -> None:
        """Count a failed attempt under its bounded error code."""
        status = event.error_code or "failed"
        metrics.llm_requests_total.labels(event.provider, event.model, status).inc()
        if event.latency_ms is not None:
            metrics.llm_request_duration_seconds.labels(event.provider, event.model).observe(
                event.latency_ms / 1000.0
            )

    def attempt_skipped(self, event: AttemptEvent) -> None:
        """Count a candidate that never reached the provider."""
        metrics.llm_requests_total.labels(event.provider, event.model, "skipped").inc()

    def request_completed(self, event: AttemptEvent) -> None:
        """Terminal outcome is already counted by the attempt callbacks."""

    def fallback_taken(self, request_id: str, from_model: str, to_model: str) -> None:
        """Count a move from one candidate model to the next."""
        metrics.llm_fallbacks_total.labels(from_model, to_model).inc()

    def set_circuit_state(self, provider: str, state: str) -> None:
        """Publish a breaker state: closed=0, half_open=1, open=2."""
        metrics.llm_circuit_state.labels(provider).set(_CIRCUIT_STATE_VALUES[state])

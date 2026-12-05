"""Prometheus metric definitions for the gateway.

Label cardinality is deliberately bounded: labels are limited to provider,
model, status and direction names. Prompt text, user ids and other unbounded
values must never be used as labels.
"""

from __future__ import annotations

from fastapi import APIRouter
from prometheus_client import Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response

__all__ = [
    "llm_circuit_state",
    "llm_cost_usd_total",
    "llm_fallbacks_total",
    "llm_request_duration_seconds",
    "llm_requests_total",
    "llm_tokens_total",
    "router",
]

llm_requests_total = Counter(
    "llm_requests_total",
    "Total LLM requests handled, by provider, model and terminal status.",
    ["provider", "model", "status"],
)

llm_request_duration_seconds = Histogram(
    "llm_request_duration_seconds",
    "End-to-end LLM request latency in seconds, by provider and model.",
    ["provider", "model"],
)

llm_tokens_total = Counter(
    "llm_tokens_total",
    "Total tokens consumed, by provider, model and direction.",
    ["provider", "model", "direction"],
)

llm_cost_usd_total = Counter(
    "llm_cost_usd_total",
    "Total estimated cost in USD, by provider and model.",
    ["provider", "model"],
)

llm_fallbacks_total = Counter(
    "llm_fallbacks_total",
    "Total fallbacks taken, by source and destination model.",
    ["from_model", "to_model"],
)

llm_circuit_state = Gauge(
    "llm_circuit_state",
    "Circuit breaker state per provider: 0=closed, 1=half-open, 2=open.",
    ["provider"],
)

router = APIRouter()

_PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


@router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Expose the default Prometheus registry in text exposition format."""
    return Response(content=generate_latest(), media_type=_PROMETHEUS_CONTENT_TYPE)

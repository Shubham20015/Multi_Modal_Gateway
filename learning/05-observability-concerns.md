# 05-observability-concerns.md — Why the observability folder has 3 files

## Purpose

The `gateway/app/observability/` directory contains three separate Python modules, each handling a distinct observability concern: **logging**, **metrics**, and **traces**. This file explains why they're split into three files instead of one big file, and what each one is responsible for.

---

## The 3 Files at a Glance

| File | Concern | Exported key names |
|---|---|---|
| `logging.py` | Structured per‑request logs (JSON) + correlation | `get_logger()`, `log_request_start()`, `log_request_end()` |
| `metrics.py` | Prometheus metrics — counters, histograms, gauges + `/metrics` endpoint | `REQUEST_COUNT`, `REQUEST_LATENCY`, `REQUEST_ERRORS`, `IN_FLIGHT_REQUESTS` |
| `tracing.py` | OpenTelemetry spans + distributed request flow | `tracer`, `start_span()`, `add_event()`, `inject_trace_context()` |

---

## File-by-File Breakdown

### 1. `gateway/app/observability/__init__.py`

- **What it is**: Empty init file that makes `observability/` a Python package.
- **Why it matters**: Ensures `from app.observability import ...` works across the project.

### 2. `gateway/app/observability/logging.py`

- **Purpose**: Provides **structured, correlated per‑request logs**.
- **Key helpers**:
  - `get_logger()` → returns a `structlog` logger.
  - `log_request_start(logger, request)` → logs when a request begins.
  - `log_request_end(logger, request, response, latency, cost)` → logs when a request finishes.
- **Typical log output (JSON)**:
  ```json
  {
    "timestamp": "2026-12-05T22:13:45.123Z",
    "level": "INFO",
    "logger": "app.observability.logging",
    "request_id": "req_8f2b1c7d",
    "latency_ms": 241,
    "model": "gpt-4o-mini",
    "provider": "openai",
    "status": "success",
    "cost_usd": 0.03
  }
  ```
- **Why one file?**: All logging helpers live in one place so you can import them in any handler without scattering `structlog` configuration across 20 files.

### 3. `gateway/app/observability/metrics.py`

- **Purpose**: Provides **Prometheus‑format aggregated metrics**.
- **Key metrics defined**:
  - `REQUEST_COUNT` — Counter, total requests (optionally broken down by `method`, `status`, `model`).
  - `REQUEST_LATENCY` — Histogram with buckets e.g. `[0.05, 0.1, 0.2, 0.5, 1, 5]` seconds.
  - `REQUEST_ERRORS` — Counter for requests with status >= 400 or 500.
  - `IN_FLIGHT_REQUESTS` — Gauge of how many requests are being processed right now.
- **Key helpers**:
  - `instrument_request(REQUEST_COUNT, REQUEST_LATENCY)` → a decorator/middleware that automatically increments the counter and records latency on every request.
- **Why one file?**: All metric definitions and the `instrument()` / `track()` logic live here so you change bucket sizes or add new counters in one place. If they were scattered, you'd risk inconsistent metrics.

### 4. `gateway/app/observability/tracing.py`

- **Purpose**: Provides **OpenTelemetry tracing** — distributed request spans.
- **Key helpers**:
  - `tracer` → OpenTelemetry tracer instance (usually `tracer = otel.get_tracer(__name__)`).
  - `start_span(name, attributes)` / `end_span()` → create a span for a unit of work (e.g. "gateway_request", "router_pick", "provider_call").
  - `inject_trace_context(span)` → adds `traceparent` header to outbound `httpx` calls so provider adapters can continue the same span.
  - `set_sample_rate(rate)` → configure sampling (e.g. sample 10% of requests to reduce overhead).
- **Typical span flow**:
  ```
  request enters gateway
    ↓
  [start_span "gateway_request"]
    ↓
  router picks model
    ↓
  [start_span "router_pick"]
    ↓
  httpx call to provider (with traceparent header)
    ↓
  provider response
    ↓
  [end_span "provider_call"]
    ↓
  [end_span "gateway_request"]
  ```
- **Why one file?**: All tracing setup (tracer creation, span helpers, context propagation) is in one place so you don't have `tracer = otel.get_tracer(__name__)` in every adapter file.

---

## How They Work Together (Typical Handler Flow)

```python
from fastapi import Request
from app.observability.logging import get_logger, log_request_start, log_request_end
from app.observability.metrics import REQUEST_COUNT, REQUEST_LATENCY, REQUEST_ERRORS
from app.observability.tracing import start_span, end_span, tracer

@app.post("/v1/chat")
async def chat(request: Request):
    logger = get_logger()
    # 1️⃣ Start a trace span
    with tracer.start_span("chat_request", attributes={"request_id": req_id}) as span:
        # 2️⃣ Log request start (structured log)
        log_request_start(logger, request)
        # 3️⃣ Increment Prometheus counter + start timing histogram
        REQUEST_COUNT.labels(method="POST", status="processing").inc()
        with REQUEST_LATENCY.labels(method="POST").time():
            # 4️⃣ Do the actual work (router → provider → normalizer)
            response = await call_provider(...)
        # 5️⃣ Log request end + cost
        cost = compute_cost(...)
        log_request_end(logger, request, response, latency, cost)
        # 6️⃣ Record error if needed
        if response.status >= 400:
            REQUEST_ERRORS.labels(model=response.model).inc()
    return response
```

Each of the three helper families (`logging`, `metrics`, `tracing`) is **imported from its own file**, keeping the handler code clean and modular.

---

## Summary Table

| Concern | File | Primary output | Typical consumers |
|---|---|---|---|
| **Structured logs** | `logging.py` | JSON log lines (per request) | ELK / Loki / Datadog / CloudWatch |
| **Prometheus metrics** | `metrics.py` | Counters / Histograms / Gauges + `/metrics` endpoint | Prometheus server, Grafana dashboards |
| **OpenTelemetry traces** | `tracing.py` | Spans + trace IDs + distributed flow | Jaeger / Zipkin / Cloud Trace |

**Bottom line**: Three files = **single responsibility per file**, easy imports, clean testing, and natural extensibility as the project grows. Each concern is independently versionable, replaceable, and testable.

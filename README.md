# Multi-Modal LLM Gateway

A single FastAPI service that routes prompts across multiple LLM providers with fallback, cost tracking, and observability.

## Folder Structure

```
Multi_Modal_Gateway/
├── architecture_build_plan.md        # Architecture and build plan
├── missing_feature.md                # Gap analysis / feature backlog
├── observality_prod.md               # Production observability notes
├── README.md
├── skills-lock.json
├── .github/workflows/ci.yml          # CI pipeline
├── _bmad/  _bmad-output/ .agents/    # BMad tooling artifacts
├── learning/                         # Agent learning notes (numbered markdown)
│   ├── 01-requirements.md
│   ├── 02-config_model_settings.md
│   ├── 03-encryption.md
│   ├── 04-core_helpers.md
│   ├── 05-observability-concerns.md
│   ├── 06-token_cost_calculator.md
│   ├── 07-auth_dependencies.md
│   ├── 08-routing_logic.md
│   ├── 09-finding_credentials.md
│   ├── 10-offhotpath_logging.md
│   ├── 11-admin_apis_workflow.md
│   ├── 12-budget_caching_optimisation.md
│   ├── 13-platform_security.md
│   ├── 14-site_user_security.md
│   └── 15-budgeting_llms.md
└── gateway/                          # FastAPI service
    ├── app/
    │   ├── main.py                   # App factory and lifespan wiring
    │   ├── __init__.py
    │   ├── api/
    │   │   ├── __init__.py
    │   │   ├── chat.py               # POST /v1/chat/completions (non-streaming)
    │   │   ├── chat_stream.py        # SSE streaming for stream: true
    │   │   ├── deps.py               # FastAPI dependency injection
    │   │   ├── deps_auth.py          # Authentication & principal resolution
    │   │   ├── errors.py             # Unified error response helper
    │   │   ├── models.py             # Admin models endpoints
    │   │   └── admin/                # Admin plane APIs
    │   │       ├── __init__.py
    │   │       ├── api_keys.py
    │   │       ├── common.py
    │   │       ├── credentials.py
    │   │       ├── models.py
    │   │       ├── pricing.py
    │   │       ├── providers.py
    │   │       └── usage.py
    │   ├── core/
    │   │   ├── __init__.py
    │   │   ├── config.py             # Pydantic settings (env-configured)
    │   │   ├── crypto.py             # Encryption helpers for credentials
    │   │   ├── hardening.py          # Security middleware (GW-408): body size, CORS, headers, SSRF
    │   │   ├── interfaces.py         # Protocol definitions (CircuitBreaker, LatencyStats, etc.)
    │   │   ├── middleware.py         # Request ID middleware
    │   │   └── security.py           # Security utilities
    │   ├── db/
    │   │   ├── __init__.py
    │   │   ├── base.py               # SQLAlchemy declarative base
    │   │   ├── health.py             # Database readiness probe
    │   │   ├── models.py             # ORM models
    │   │   ├── seed.py               # Bootstrap seed data
    │   │   ├── session.py            # Async session factory
    │   │   └── repositories/         # DB access layer (pricing, registry, credentials, request_logs)
    │   ├── observability/
    │   │   ├── __init__.py
    │   │   ├── logging.py            # Structured request logging
    │   │   ├── metrics.py            # Prometheus metrics
    │   │   ├── observers.py          # Metrics observer for executor events
    │   │   └── tracing.py            # Distributed tracing
    │   ├── providers/
    │   │   ├── __init__.py
    │   │   ├── base.py               # LLMProvider interface + credentials + result types
    │   │   ├── errors.py             # Provider error types (RateLimitError, AuthError, etc.)
    │   │   ├── registry.py           # Provider discovery and instantiation
    │   │   ├── _openai_format.py     # Shared OpenAI-compatible request/response mapping
    │   │   ├── openai.py             # OpenAI adapter
    │   │   ├── anthropic.py          # Anthropic adapter
    │   │   ├── gemini.py             # Gemini adapter
    │   │   └── openai_compatible.py  # Generic OpenAI-compatible adapter
    │   ├── routing/
    │   │   ├── __init__.py
    │   │   ├── router.py             # Model router: filter + rank candidates
    │   │   ├── strategies.py         # Candidate dataclass (routing contract)
    │   │   ├── circuit_breaker.py    # In-memory circuit breaker
    │   │   ├── circuit_breaker_redis.py   # Redis-backed shared circuit breaker (multi-instance)
    │   │   ├── latency.py            # Rolling p50/p95 latency stats per model
    │   │   └── registry_static.py    # Static model registry fallback
    │   ├── schemas/
    │   │   ├── __init__.py
    │   │   ├── request.py            # UnifiedRequest schema
    │   │   ├── response.py           # UnifiedResponse, StreamChunk, ErrorResponse
    │   │   ├── routing.py            # RoutingStrategy, RoutingOptions
    │   │   ├── message.py            # Message, content part types
    │   │   ├── content.py            # TextPart, ImagePart, AudioPart
    │   │   ├── params.py             # Request parameters (temperature, max_tokens, etc.)
    │   │   ├── cost.py               # Cost model
    │   │   └── usage.py              # Usage model (input/output tokens)
    │   └── services/
    │       ├── __init__.py
    │       ├── budget.py             # Daily/monthly per-key spend caps (GW-403)
    │       ├── budget_reconciliation.py   # Background sync from Postgres logs to Redis
    │       ├── cache.py              # Exact-match response cache (GW-404)
    │       ├── cost.py               # Cost calculation from usage + pricing
    │       ├── credentials.py        # Database credential resolver
    │       ├── executor.py           # Execution engine: retries, fallback, deadline, streaming
    │       ├── idempotency.py        # Idempotency-Key lifecycle (GW-403)
    │       ├── logging.py            # RequestLogService (DB-backed request logging)
    │       ├── ratelimit.py          # Per-key request + token rate limiting (GW-402)
    │       ├── redis.py              # Shared Redis client creation / health check
    │       └── tokens.py             # Token estimation (approximate + tiktoken backends)
    ├── alembic/                      # Database migrations
    ├── config/                       # models.yaml, pricing.yaml
    ├── deploy/                       # Grafana dashboards, Prometheus config
    ├── docs/                         # Operational runbooks (performance.md, security.md)
    ├── loadtest/                     # k6.js load tests + fake_upstream.py
    ├── scripts/                      # gen_env.py, scan_secrets.py
    ├── tests/                        # Test suite (mirrors app layout)
    │   ├── api/, contract/, core/, db/, e2e/, fakes/, fixtures/
    │   ├── observability/, providers/, routing/, schemas/, services/
    ├── .dockerignore
    ├── .env.example
    ├── .python-version
    ├── alembic.ini
    ├── Dockerfile
    ├── docker-compose.yml            # app + postgres + redis
    ├── Makefile                      # Common dev commands
    ├── pyproject.toml
    └── uv.lock
```

## Setup

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker (for Postgres/Redis).

```bash
cd gateway

# 1. Install dependencies and enable the pre-commit hook
make install
make hooks

# 2. Create .env and generate required secrets
make env

# 3. Start Postgres and Redis
docker compose up -d postgres redis

# 4. Apply database migrations
uv run alembic upgrade head

# 5. Seed the bootstrap admin API key
uv run python -m app.db.seed
```

Add your provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) to `gateway/.env` as needed.

## Run

Local development (auto-reload on port 8000):

```bash
make dev
```

Verify it's up:

```bash
make smoke   # GET /health -> {"status":"ok"}
```

Full stack via Docker (app + Postgres + Redis):

```bash
make docker-up
make docker-down   # to stop
```

## API Endpoints

Data plane (authenticated via API key):

| Endpoint | Method | What it does |
|----------|--------|--------------|
| `/health` | GET | Health check — returns `{"status":"ok"}` when the gateway is up. |
| `/v1/chat` | POST | Create a chat completion — authenticate, route to a model (with fallbacks), execute, log, and return a unified response. |
| `/v1/models` | GET | List enabled models the caller may use, with current pricing. |

Admin plane (requires admin API key):

| Endpoint | Method | What it does |
|----------|--------|--------------|
| `/admin/models` | GET/POST | List or create catalog models. |
| `/admin/models/{id}` | GET/PATCH/DELETE | Get, update, or delete a catalog model. |
| `/admin/api-keys` | GET/POST | List or create API keys. |
| `/admin/api-keys/{id}` | GET/POST/DELETE | Get, revoke, rotate, or delete an API key. |
| `/admin/credentials` | GET/POST | List or create provider credentials. |
| `/admin/credentials/{id}` | PATCH/DELETE/POST test | Update, delete, or test a credential. |
| `/admin/providers` | GET/POST | List or create providers. |
| `/admin/providers/{id}` | GET/PATCH/DELETE | Get, update, or delete a provider. |
| `/admin/pricing` | GET/POST | Read or upsert model price history. |
| `/admin/logs` | GET | Query request logs. |
| `/admin/usage` | GET | Aggregate request usage. |

## Tests & Checks

```bash
make test        # pytest
make lint        # ruff check + format check
make typecheck   # mypy (strict)
make check       # lint + typecheck + test
```

## Supported Features

| Area | Features |
|------|----------|
| **Routing** | Model selection by strategy (`explicit`, `cheapest`, `lowest_latency`, `priority`), capability/modality/context-window filtering, provider allow/deny lists, per-key model allowlists, fallback chains, `auto` model resolution |
| **Execution** | Retry with exponential backoff + jitter, total request deadline, circuit breaker (in-memory + Redis-shared), streaming via SSE (`text/event-stream`), client-disconnect handling |
| **Cost & Budget** | Per-key daily/monthly spend caps in Redis, estimate → reserve → adjust → release lifecycle, budget alerts at 80% threshold, background reconciliation from Postgres logs every 15 min |
| **Idempotency** | `Idempotency-Key` header for safe retries — first call claims key, duplicate same body replays cached response, different body → `409`, in-flight → `409`, failure → key released for retry |
| **Caching** | Exact-match response cache for `temperature == 0` non-streaming requests, keyed by SHA-256 of normalized body (request ID stripped), TTL-based expiry |
| **Rate Limiting** | Per-key requests/min and tokens/min via sliding window + token bucket, atomic Lua script, `X-RateLimit-*` and `Retry-After` headers, fail-open when Redis is down |
| **Security** | Request body size limit (413), security headers, CORS (configured origins only), trusted hosts, SSRF guard on outbound provider URLs |
| **Observability** | Request logging to Postgres, Prometheus metrics, structured logging, distributed tracing |

## Important Flows

**Non-streaming chat completion:**
1. Auth → principal resolved with per-key rate/budget limits
2. Rate limit check → `429` if exceeded
3. Idempotency key claimed (if provided) → replay/conflict/in-progress handling
4. Cache lookup → return cached hit if available
5. Model router filters + ranks candidates → `NoEligibleModelError` if none
6. Budget reserve (estimated cost) → `429` if cap exceeded
7. Executor calls provider (with retries, fallback, circuit breaker)
8. On success: budget adjust (actual − estimate), idempotency complete, cache store, log to Postgres
9. On failure: budget release, idempotency abandon, error response

**Streaming chat completion (`stream: true`):**
1. Steps 1–5 same as above (no idempotency for streams)
2. Budget reserve before first byte
3. SSE stream: `event: chunk` → `event: done` → `data: [DONE]`
4. On client disconnect: estimate cost, log as `client_disconnect_estimated`, settle budget
5. On provider failure mid-stream: `event: error` with error code, stream ends

## Quick Setup

1. `cd gateway`
2. `make install && make hooks`
3. `make env` (generates `.env` with secrets)
4. `docker compose up -d postgres redis`
5. `uv run alembic upgrade head`
6. `uv run python -m app.db.seed`
7. Add provider API keys to `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`)
8. `make dev` — server on `http://localhost:8000`
9. `make smoke` — verify `GET /health`
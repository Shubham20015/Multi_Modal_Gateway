# Multi-Modal LLM Gateway: Architecture and Build Plan

## 1. What we're building

A single FastAPI service where a client sends a prompt plus preferences (model, cost strategy, fallbacks). The gateway picks a provider, calls it asynchronously, normalizes the response, attaches cost, and logs everything. It has two surfaces:

- **Data plane:** the completion API clients call.
- **Control plane:** the admin API for providers, keys, models and pricing.

## 2. High-level architecture

```
Client ──► API Layer (FastAPI, async)
              │  auth (gateway API key) → rate limit → validation
              ▼
          Router / Policy Engine
              │  picks ordered list of candidates (model, provider)
              ▼
          Execution Layer
              │  retry → timeout → circuit breaker → fallback to next candidate
              ▼
          Provider Adapters (OpenAI, Anthropic, Gemini, Mistral, Ollama…)
              │  translate unified request → provider format → call → raw response
              ▼
          Normalizer + Cost Calculator
              ▼
          Unified Response ──► Client
              │
              └─► Async logging + metrics (background task / queue)

Control plane:  Admin API ──► Postgres (providers, encrypted keys, models, pricing, users)
                                 + Redis (cache, rate limits, circuit-breaker state)
```

## 3. Core components

### API layer

Endpoints: `POST /v1/chat` (and optionally `/v1/chat/stream` via SSE), `GET /v1/models`, `GET /health`, `GET /metrics` (Prometheus), plus `/admin/*`. Clients authenticate with a gateway API key, which is separate from provider keys.

### Provider adapters

Define one abstract interface and implement it per provider:

```python
class LLMProvider(ABC):
    name: str
    async def complete(self, req: UnifiedRequest, creds: Credentials) -> ProviderResult: ...
    async def stream(self, req, creds) -> AsyncIterator[Chunk]: ...
```

Use a shared `httpx.AsyncClient` with connection pooling. Adding a provider means adding one file. Many providers expose OpenAI-compatible endpoints, so one generic adapter can cover several of them. You can also wrap the LiteLLM library for the long tail, but writing your own adapters for 2-3 providers first helps you understand the abstraction.

### Router / policy engine

It takes the request plus the model registry and returns an *ordered list of candidates*. Strategies:

- **Explicit:** the client names a model, and fallbacks apply only if it fails.
- **Cheapest:** among models that satisfy the constraints (capabilities, context length, modality), sort by estimated cost.
- **Lowest latency:** use a rolling p50/p95 per model from metrics.
- **Priority/weighted:** admin-defined order or traffic split.
- **Capability-aware:** filter out models that can't handle images, tools or the prompt's token count.

### Execution layer (resilience)

For each candidate in order: apply a timeout, retry on transient errors (429, 5xx, timeouts) with exponential backoff and jitter, then fall to the next candidate. Do not retry 400 or 401 errors, since they won't fix themselves. Add a circuit breaker per provider so a failing provider is skipped for N seconds instead of costing every request a timeout.

### Normalizer

Every provider's response becomes one schema (see section 4).

### Cost calculator

`cost = input_tokens × input_price + output_tokens × output_price` (plus image or audio pricing where relevant), using the pricing table in the DB. Prices change, so store them with an `effective_from` date so historical logs stay accurate.

### Observability

Structured logs per request, Prometheus metrics, and optional OpenTelemetry tracing.

## 4. Unified request and response

```json
// Request
{
  "model": "gpt-4o",                 // or "auto"
  "routing": { "strategy": "cheapest", "fallbacks": ["claude-sonnet", "gemini-flash"],
               "max_cost_usd": 0.05, "timeout_s": 30 },
  "messages": [
    {"role": "user", "content": [
      {"type": "text", "text": "Describe this"},
      {"type": "image_url", "url": "https://..."}
    ]}
  ],
  "params": {"temperature": 0.7, "max_tokens": 500},
  "stream": false
}

// Response
{
  "id": "req_123",
  "model_used": "claude-sonnet", "provider": "anthropic",
  "output": [{"type": "text", "text": "..."}],
  "usage": {"input_tokens": 120, "output_tokens": 300},
  "cost": {"input_usd": 0.0004, "output_usd": 0.0045, "total_usd": 0.0049},
  "latency_ms": 1840,
  "fallback_trace": [{"model": "gpt-4o", "status": "failed", "error": "429"}],
  "finish_reason": "stop"
}
```

The `fallback_trace` field is very useful for debugging.

**Multi-modal tip:** use a content-parts format (text, image, audio) as the internal standard, and have each adapter translate it. Add a `capabilities` field on each model (`vision`, `audio`, `tools`, `json_mode`) so the router can filter.

## 5. Data model (Postgres)

- **users / orgs:** admin and tenant accounts
- **gateway\_api\_keys:** hashed key, owner, rate limits, budget, allowed models
- **providers:** name, type, base\_url, enabled
- **provider\_credentials:** provider\_id, owner (global or per-user), **encrypted** key
- **models:** provider\_id, model\_name, alias, capabilities, context\_window, enabled
- **model\_pricing:** model\_id, input\_price\_per\_1M, output\_price\_per\_1M, effective\_from
- **routing\_policies:** named policies (e.g. "cheap-with-fallback")
- **request\_logs:** id, api\_key\_id, model\_requested, model\_used, tokens, cost, latency, status, fallback\_trace, timestamp. Log metadata by default and make prompt storage optional, because prompts may contain sensitive data.

## 6. Keys: env file plus user-provided (BYOK)

Support two sources with a clear precedence:

1. **Platform keys** from `.env` (loaded via `pydantic-settings`), seeded into the DB at startup. These are the global defaults.
2. **User or org keys** added through the admin API and stored **encrypted at rest** (Fernet/AES with a master key from env or a KMS). Never return them in API responses; show only the last 4 characters.

At call time, resolve credentials as: user key for that provider, else platform key, else skip that candidate. Validate a key on submission with a cheap test call. Admin endpoints (`POST /admin/providers`, `/admin/credentials`, `/admin/models`, `/admin/pricing`) need role-based access.

## 7. Suggested project structure

```
gateway/
  app/
    main.py
    api/            # routes: chat.py, models.py, admin/*.py
    core/           # config.py, security.py, crypto.py, deps.py
    providers/      # base.py, openai.py, anthropic.py, gemini.py, registry.py
    routing/        # strategies.py, router.py, circuit_breaker.py
    services/       # executor.py, normalizer.py, cost.py, logging.py
    schemas/        # unified request/response (Pydantic)
    db/             # models.py (SQLAlchemy async), session.py, migrations (Alembic)
    observability/  # metrics.py, tracing.py
  tests/
  docker-compose.yml  # app + postgres + redis (+ prometheus/grafana later)
  .env.example
```

**Stack:** FastAPI, Pydantic v2, SQLAlchemy 2.0 async with asyncpg, Alembic, Redis, httpx, tenacity (or hand-rolled retries), prometheus-client, structlog, pytest with pytest-asyncio and respx for mocking providers.

## 8. Development plan

### Phase 1: Walking skeleton (days 1-3)

Project setup, config, Docker Compose. Define the unified schemas. Build the adapter interface plus **one** provider. `POST /v1/chat` works end to end, with cost computed from a hardcoded pricing dict.

### Phase 2: Multi-provider and routing (weeks 1-2)

Add 2 more adapters. Add the model registry and the router with the explicit and cheapest strategies. Add the executor with timeouts, retries and fallback, including `fallback_trace`.

### Phase 3: Persistence and logging (week 2)

Postgres and Alembic. Move models and pricing into the DB. Add request logging via background tasks, and gateway API-key auth.

### Phase 4: Admin and BYOK (week 3)

Admin CRUD for providers, credentials, models and pricing. Encryption, credential resolution, key validation, and RBAC.

### Phase 5: Production hardening (weeks 3-4)

Streaming (SSE), Redis rate limiting and caching, circuit breakers, budget limits per key, Prometheus metrics and a Grafana dashboard, and load testing.

### Phase 6: Extras

Latency-based routing, semantic caching, tool/function-calling normalization, an admin UI (a simple React or HTMX dashboard), usage reports, and guardrails.

## 9. Pitfalls to design for early

- **Token counting differs by provider.** Use the provider's reported usage for billing and a tokenizer estimate only for pre-call routing.
- **Streaming and cost.** Usage often arrives only in the final chunk, so log cost after the stream closes.
- **Don't block the event loop.** Use async DB and HTTP, and push logging off the hot path.
- **Fallback must respect capabilities.** Don't fall back from a vision model to a text-only one.
- **Idempotency.** Accept an optional request ID so client retries don't double-bill.
- **Secrets hygiene.** Redact keys and (optionally) prompts from logs.

## 11. Story Breakdown for Parallel Agent Work

This section turns the plan above into stories that independent agents can pick up. Every story lists what it depends on, what it blocks, detailed requirements, acceptance criteria and the files it owns.

### 11.1 Ground rules for parallel work

1. **Contract first.** Wave 0 freezes the shared contracts: schemas, adapter interface, error taxonomy and service interfaces (Protocols). Once those are merged, almost everything else can be built in parallel against them.
2. **Depends on = must be merged before starting.** Soft dependencies (listed as *Mock until ready*) are replaced with fakes from `tests/fakes` so the agent is never blocked. Real integration happens when the other story merges.
3. **File ownership.** Each story owns the listed files and directories only. If a story needs a change in a file it does not own, it raises a *contract change* request instead of editing it. This avoids merge conflicts.
4. **Contract changes** (to schemas or interfaces from GW-002 or GW-003) need a small separate PR that every affected story owner reviews.
5. **Definition of done for every story:** tests pass (pytest-asyncio, respx for HTTP), `ruff` and `mypy` are clean, new settings are added to `.env.example`, public functions have docstrings, and no secret or prompt text appears in logs.
6. **Money math** uses `Decimal`, never `float`.
7. A wave is the *earliest* group a story can start in. A story can start as soon as its own hard dependencies are merged, even if the rest of the previous wave is still running.

### 11.2 Wave overview

```
WAVE 0  Contracts      GW-001  GW-002  GW-003            (GW-001 and GW-002 in parallel; GW-003 after GW-002)
                          |       |       |
WAVE 1  Foundations    GW-101 GW-102 GW-103 GW-105 GW-106 GW-107 GW-108 GW-109 GW-110   (all parallel)
                       GW-104 (after GW-101)
                          |
WAVE 2  Core services  GW-201 GW-202 GW-203 GW-204 GW-205 GW-206 GW-207 GW-208           (mostly parallel)
                          |
WAVE 3  API surface    GW-301 GW-302 GW-303 GW-304 GW-305 GW-306 GW-307 GW-308 GW-309
                          |
WAVE 4  Hardening      GW-401 GW-402 GW-403 GW-404 GW-405 GW-406 GW-407 GW-408
                          |
WAVE 5  Extras         GW-501 ... GW-506
```

**Critical path:** GW-002 -> GW-003 -> GW-101 -> GW-202 -> GW-301 -> GW-401. Put your strongest agent on these and keep them unblocked.

### 11.3 Dependency table

| Story | Title | Depends on (must be merged) | Mock until ready |
| --- | --- | --- | --- |
| GW-001 | Scaffold, config, Docker, CI | none | none |
| GW-002 | Unified schemas | none | none |
| GW-003 | Adapter interface, errors, service Protocols | GW-002 | none |
| GW-101 | OpenAI adapter | GW-003 | GW-110 |
| GW-102 | Anthropic adapter | GW-003 | GW-110 |
| GW-103 | Gemini adapter | GW-003 | GW-110 |
| GW-104 | OpenAI-compatible generic adapter | GW-101 | none |
| GW-105 | Cost calculator and token estimator | GW-003 | none |
| GW-106 | Model registry (static YAML) | GW-003 | none |
| GW-107 | Database layer and migrations | GW-001 | none |
| GW-108 | Crypto and secrets handling | GW-001 | none |
| GW-109 | Logging and metrics foundation | GW-001 | none |
| GW-110 | Test infrastructure and adapter contract suite | GW-001, GW-003 | none |
| GW-201 | Router and strategies | GW-003 | GW-105, GW-106 |
| GW-202 | Executor (timeout, retry, fallback) | GW-003 | GW-105, GW-203, GW-204 |
| GW-203 | Circuit breaker (in-memory) | GW-003 | none |
| GW-204 | Credential resolver | GW-107, GW-108 | none |
| GW-205 | DB-backed registry and pricing | GW-107, GW-105, GW-106 | none |
| GW-206 | Request logging service | GW-107, GW-002 | none |
| GW-207 | Gateway API-key auth and RBAC | GW-107 | GW-108 |
| GW-208 | Metrics observers | GW-109, GW-202 | none |
| GW-301 | POST /v1/chat integration | GW-201, GW-202, GW-204, GW-206, GW-207, GW-101 | GW-102, GW-103 |
| GW-302 | GET /v1/models | GW-205, GW-207 | none |
| GW-303 | Admin: providers | GW-107, GW-207 | none |
| GW-304 | Admin: credentials and key validation | GW-204, GW-207 | GW-101 to GW-103 |
| GW-305 | Admin: models | GW-205, GW-207 | none |
| GW-306 | Admin: pricing | GW-205, GW-207 | none |
| GW-307 | Admin: gateway API keys | GW-207 | none |
| GW-308 | Admin: usage and logs query | GW-206, GW-207 | none |
| GW-309 | End-to-end tests | GW-301 | none |
| GW-401 | Streaming (SSE) | GW-301 | adapter stream() |
| GW-402 | Redis rate limiting | GW-207, GW-301 | none |
| GW-403 | Budget limits | GW-206, GW-207, GW-301 | none |
| GW-404 | Idempotency and response cache | GW-301 | none |
| GW-405 | Redis circuit breaker and latency stats | GW-202, GW-203 | none |
| GW-406 | Prometheus and Grafana dashboards | GW-208 | none |
| GW-407 | Load and chaos tests | GW-301 | none |
| GW-408 | Security hardening | GW-301, GW-304 | none |
| GW-5xx | Extras | see section 11.8 | none |

### 11.4 Wave 0: Contracts

#### GW-001: Project scaffold, config, Docker Compose, CI

**Depends on:** none. **Blocks:** GW-107, GW-108, GW-109, GW-110, GW-203. **Parallel with:** GW-002.

**Requirements**

- Python 3.12, `pyproject.toml` (uv or poetry), the folder layout from section 7.
- `app/main.py` with an app factory and a lifespan handler. The lifespan creates one shared `httpx.AsyncClient` (connection pooling, sane limits) and stores it on `app.state`.
- `app/core/config.py` using `pydantic-settings`. Settings: `DATABASE_URL`, `REDIS_URL`, `MASTER_ENCRYPTION_KEY`, `ADMIN_BOOTSTRAP_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `LOG_LEVEL`, `DEFAULT_TIMEOUT_S`, `STORE_PROMPTS` (default false).
- `docker-compose.yml` with app, Postgres and Redis. `.env.example` listing every setting.
- `GET /health` (liveness) returns 200. Readiness checks come later with GW-107.
- Tooling: ruff, mypy, pytest, pytest-asyncio, a Makefile (`make dev`, `make test`, `make lint`).
- CI workflow that runs lint, type check and tests on every PR.

**Acceptance criteria**

- `docker compose up` starts the app and `/health` responds.
- CI is green on an empty test suite plus one smoke test.
- Missing required settings fail fast at startup with a clear message.

**Owns:** `pyproject.toml`, `docker-compose.yml`, `.env.example`, `Makefile`, `.github/`, `app/main.py`, `app/core/config.py`.

#### GW-002: Unified request and response schemas (contract)

**Depends on:** none. **Blocks:** GW-003 and, through it, everything else. **Parallel with:** GW-001.

**Requirements** (Pydantic v2, in `app/schemas/`)

- Content parts as a discriminated union: `TextPart`, `ImageUrlPart`, `ImageBase64Part` (with media type), `AudioPart`.
- `Message` with role `system | user | assistant | tool`, and content as a string or a list of parts (a string is normalized to one `TextPart`).
- `RoutingOptions`: `strategy` (`explicit | cheapest | lowest_latency | priority`), `fallbacks` (list of model names), `max_cost_usd`, `timeout_s`, `allow_providers`, `deny_providers`.
- `GenerationParams`: temperature, top\_p, max\_tokens, stop, seed, response\_format (text or json).
- `UnifiedRequest`: model (a name or `auto`), messages, routing, params, stream, `request_id` (optional, used for idempotency).
- `Usage` (input, output, optional cached and reasoning tokens), `Cost` (Decimal fields), `FallbackAttempt` (model, provider, status, error\_code, latency\_ms), `UnifiedResponse` as in section 4, `StreamChunk`, `ErrorResponse` (code, message, request\_id, fallback\_trace).
- Validators: at least one message, no empty content, `max_cost_usd` greater than 0.
- JSON examples under `tests/fixtures/schemas/` that other stories reuse.

**Acceptance criteria**

- Round-trip serialization tests for every model.
- The generated OpenAPI schema renders cleanly.
- A plain string message and an equivalent single-text-part message produce identical normalized objects.

**Owns:** `app/schemas/*`, `tests/fixtures/schemas/*`.

#### GW-003: Adapter interface, error taxonomy and service Protocols (contract)

**Depends on:** GW-002. **Blocks:** all Wave 1 and Wave 2 stories. This story is deliberately small so it can merge fast.

**Requirements**

- `app/providers/base.py`: abstract `LLMProvider` with `name`, `complete(req, creds, model) -> ProviderResult`, `stream(req, creds, model) -> AsyncIterator[StreamChunk]`, `validate_credentials(creds) -> bool`.
- `Credentials` dataclass (api key, optional base URL override, extras) with a `__repr__` that never prints the key.
- `ProviderResult`: output parts, `Usage`, `finish_reason`, provider response id, latency.
- Error taxonomy in `app/providers/errors.py`, all subclasses of `ProviderError` with `retryable: bool`, `status_code` and `provider`: `RateLimitError` (with `retry_after`), `ProviderTimeoutError`, `AuthError`, `BadRequestError`, `ContentFilterError`, `ServerError`, `NetworkError`.
- A helper that maps `httpx` exceptions and HTTP status codes to this taxonomy, so every adapter behaves the same.
- Provider registry (`registry.py`) mapping a provider type string to its adapter class.
- `app/core/interfaces.py` with Protocols for the services other stories implement: `ModelRegistry` (get, list, filter by capability), `PricingTable` (price for a model at a point in time), `CredentialResolver`, `CircuitBreaker` (allow, record success, record failure), `LatencyStats`, `EventSink` (executor events for metrics and logs).
- `tests/fakes/`: a scriptable `FakeProvider` (configurable latency, a sequence of results and errors), plus in-memory fakes for every Protocol above. All later stories use these.

**Acceptance criteria**

- `FakeProvider` can simulate a 429 followed by success and a timeout.
- Error mapping tests cover 400, 401, 403, 429, 5xx, timeouts and connection errors.
- Every Protocol has a fake and a short docstring that states its contract.

**Owns:** `app/providers/base.py`, `app/providers/errors.py`, `app/providers/registry.py`, `app/core/interfaces.py`, `tests/fakes/*`.

### 11.5 Wave 1: Foundations (all run in parallel once GW-003 is merged)

#### GW-101: OpenAI adapter

**Depends on:** GW-003. **Blocks:** GW-104, GW-301. **Parallel with:** GW-102, GW-103, GW-105 to GW-110.

**Requirements**

- Implement `complete()` and `stream()` against the chat completions endpoint using the shared `httpx.AsyncClient` (never create a client per call).
- Translate unified messages: text parts, image URL parts and base64 image parts, system role, tool role.
- Map params (`max_tokens`, `temperature`, `top_p`, `stop`, `seed`, `response_format`).
- Extract `Usage` from the response. For streams, request usage in the final chunk and surface it.
- Map `finish_reason` values to the unified set (`stop`, `length`, `content_filter`, `tool_calls`, `error`).
- Map every failure through the GW-003 error helper. A 429 must carry `retry_after` when the header is present.
- Implement `validate_credentials()` with a cheap authenticated call (list models).
- Put reusable OpenAI-format translation in `providers/_openai_format.py`, because GW-104 reuses it.

**Acceptance criteria**

- Passes the shared adapter contract suite from GW-110.
- respx-based tests for success, multimodal input, 429 with Retry-After, 401, 500, timeout and a streamed response.
- The API key never appears in logs or exception messages.

**Owns:** `app/providers/openai.py`, `app/providers/_openai_format.py`, `tests/providers/test_openai.py`.

#### GW-102: Anthropic adapter

**Depends on:** GW-003. **Parallel with:** GW-101, GW-103.

**Requirements**

- Use the Messages API. Move system messages into the top-level `system` field.
- `max_tokens` is required by the provider, so apply a configurable default when the client omits it.
- Convert image parts (URL or base64) to the provider's content block format. Enforce alternating user and assistant turns by merging consecutive same-role messages.
- Map `stop_reason` to the unified `finish_reason`. Map usage fields to input and output tokens.
- Implement `stream()` by parsing the provider's SSE events and emitting unified chunks, with usage taken from the final event.
- Implement `validate_credentials()` and full error mapping.

**Acceptance criteria:** same as GW-101, plus a test that proves consecutive user messages are merged correctly and a system message lands in the right field.

**Owns:** `app/providers/anthropic.py`, `tests/providers/test_anthropic.py`.

#### GW-103: Gemini adapter

**Depends on:** GW-003. **Parallel with:** GW-101, GW-102.

**Requirements**

- Use `generateContent` and `streamGenerateContent`.
- Role mapping (`assistant` becomes `model`), `systemInstruction`, text parts, inline image data, and audio parts (this is the main multimodal adapter).
- Map `usageMetadata` to unified usage. Map safety blocks and `finishReason` values to `content_filter` and the other unified values.
- Credentials are passed as a header or query parameter per provider rules. They must be redacted from any logged URL.
- `validate_credentials()` and full error mapping.

**Acceptance criteria:** contract suite passes. Tests cover an image prompt, an audio prompt, a safety-blocked response and a 429.

**Owns:** `app/providers/gemini.py`, `tests/providers/test_gemini.py`.

#### GW-104: OpenAI-compatible generic adapter

**Depends on:** GW-101. **Parallel with:** GW-102 and GW-103 (it starts when GW-101 merges).

**Requirements**

- A configurable adapter that reuses `_openai_format.py` and takes `base_url` from the provider record. It covers Mistral, Groq, Together, vLLM, Ollama and similar.
- Per-provider quirks are expressed as small config flags (for example: no `seed` support, different usage field, no auth header for local Ollama), not as copied code.
- Capability flags (vision, tools) are declared per model in the registry, not hard-coded here.

**Acceptance criteria:** works against two different mocked base URLs. Missing-auth local mode works. Contract suite passes.

**Owns:** `app/providers/openai_compatible.py`, `tests/providers/test_openai_compatible.py`.

#### GW-105: Cost calculator and token estimator

**Depends on:** GW-003. **Blocks:** GW-201 (integration), GW-205, GW-301. **Parallel with:** all other Wave 1 stories.

**Requirements**

- `calculate_cost(usage, price) -> Cost` using `Decimal`. Price is per 1M tokens, with separate input and output prices. Optional fields: cached-input price, per-image price, per-second audio price.
- `estimate_cost(request, model_info, price)` for pre-call routing: estimate input tokens from the messages and assume output tokens equal `max_tokens` (or a configurable default).
- A token estimator with a swappable backend. The default is a cheap approximation (about 4 characters per token plus a fixed overhead per image). A tiktoken backend is optional.
- An in-memory `PricingTable` implementation that supports `effective_from` lookups, loaded from `config/pricing.yaml`. GW-205 later swaps in the DB version.
- Rounding policy: keep 8 decimal places internally and round only for display.

**Acceptance criteria**

- Table-driven tests for text-only, cached-token, image and audio pricing.
- A price change with a new `effective_from` is applied only to later requests.
- Estimates are within a documented tolerance of real usage on the recorded fixtures.

**Owns:** `app/services/cost.py`, `app/services/tokens.py`, `config/pricing.yaml`, `tests/services/test_cost.py`.

#### GW-106: Model registry (static YAML)

**Depends on:** GW-003. **Blocks:** GW-201 (integration), GW-205.

**Requirements**

- `ModelInfo`: id, alias, provider, upstream model name, capabilities (`vision`, `audio`, `tools`, `json_mode`, `streaming`), input modalities, context window, max output tokens, enabled flag.
- A `ModelRegistry` implementation loaded from `config/models.yaml` with alias resolution (for example `claude-sonnet` maps to a concrete model id) and filter helpers (by capability, modality, minimum context).
- Clear errors for an unknown model and for an ambiguous alias.
- Seed file with at least 6 models across 3 providers.

**Acceptance criteria:** filter tests pass. A disabled model never appears in results. Loading an invalid YAML file fails with a readable message.

**Owns:** `app/routing/registry_static.py`, `config/models.yaml`, `tests/routing/test_registry.py`.

#### GW-107: Database layer and migrations

**Depends on:** GW-001. **Blocks:** GW-204, GW-205, GW-206, GW-207, GW-303.

**Requirements**

- SQLAlchemy 2.0 async models and an async session dependency (asyncpg) for every table in section 5: users and orgs, gateway API keys, providers, provider credentials, models, model pricing, routing policies, request logs.
- Alembic set up for async, with an initial migration. Indexes: `request_logs(created_at)`, `request_logs(api_key_id, created_at)`, `model_pricing(model_id, effective_from)`, unique on key prefix.
- Credentials table stores ciphertext only, plus `last4`, scope (global, org, user) and an active flag.
- Cost columns use `Numeric(18, 8)`.
- A seed script (idempotent) that creates the bootstrap admin from `ADMIN_BOOTSTRAP_KEY`.
- A readiness check (`/ready`) that verifies DB connectivity.

**Acceptance criteria:** `alembic upgrade head` and `alembic downgrade base` both work on a clean database. Tests use a real Postgres container, not SQLite.

**Owns:** `app/db/*`, `alembic/*`, `tests/db/*`.

#### GW-108: Crypto and secrets handling

**Depends on:** GW-001. **Blocks:** GW-204, GW-304.

**Requirements**

- `encrypt(plaintext) -> ciphertext` and `decrypt(ciphertext) -> plaintext` using Fernet with `MultiFernet`, so the master key can be rotated without breaking old records.
- `mask(key) -> '****abcd'` (last 4 characters only).
- Hashing helper for gateway API keys: random key with a visible prefix, stored as prefix plus salted hash, with constant-time comparison.
- A `structlog` processor that redacts any value matching known key patterns and fields named like `api_key`, `authorization` or `secret`.

**Acceptance criteria:** encrypt and decrypt round trip. A key encrypted with an old master key still decrypts after rotation. The redaction test proves that no key reaches log output, including nested dictionaries.

**Owns:** `app/core/crypto.py`, `app/core/security.py` (hashing only), `tests/core/test_crypto.py`.

#### GW-109: Logging and metrics foundation

**Depends on:** GW-001. **Blocks:** GW-208.

**Requirements**

- `structlog` JSON logging with a `request_id` bound through a context variable, set by middleware (use the incoming `X-Request-ID` or generate one) and echoed in the response header.
- Prometheus metric definitions in `app/observability/metrics.py`: `llm_requests_total{provider,model,status}`, `llm_request_duration_seconds{provider,model}`, `llm_tokens_total{provider,model,direction}`, `llm_cost_usd_total{provider,model}`, `llm_fallbacks_total{from_model,to_model}`, `llm_circuit_state{provider}`.
- `GET /metrics` endpoint, protected by a setting.
- Optional OpenTelemetry hooks behind a feature flag.

**Acceptance criteria:** every log line in a request carries the same request id. `/metrics` exposes the metric names above, with bounded label cardinality (no prompt text, no user ids as labels).

**Owns:** `app/observability/*`, `app/core/middleware.py`.

#### GW-110: Test infrastructure and adapter contract suite

**Depends on:** GW-001, GW-003. **Parallel with:** GW-101 to GW-103 (they adopt it as it lands).

**Requirements**

- A parametrized contract test module that every adapter must pass: text completion, multi-turn, system prompt, image input (when supported), usage always present, error mapping for 401, 429, 500 and timeout, stream ends with usage, credentials never appear in exceptions.
- Recorded response fixtures per provider (sanitized) under `tests/fixtures/providers/`.
- Shared `conftest.py`: async test client, Postgres test container, respx router, factory helpers for users, keys, models and prices.
- A CI job that runs the contract suite on every adapter file change.

**Acceptance criteria:** the suite runs against `FakeProvider` first. Adding a new adapter requires only registering it in one parametrization list.

**Owns:** `tests/contract/*`, `tests/conftest.py`, `tests/fixtures/providers/*`.

### 11.6 Wave 2: Core services

All of these start as soon as their hard dependencies are merged. Each one is built and tested against the fakes from GW-003, so they do not wait for each other.

#### GW-201: Router and strategies

**Depends on:** GW-003. **Mock until ready:** GW-105, GW-106 (use fakes). **Blocks:** GW-301.

**Requirements**

- `Router.plan(request, principal) -> list[Candidate]`, where a candidate is a model plus its provider, an estimated cost and the reason it was chosen.
- Strategies: **explicit** (the named model first, then the client's fallbacks), **cheapest** (sort eligible models by estimated cost), **priority/weighted** (admin-defined order or traffic split), **lowest\_latency** (reads `LatencyStats`; with no data it falls back to cheapest).
- `model: auto` means: use the strategy over all eligible models.
- Capability filter applied before ranking: input modalities found in the content parts, tools and JSON mode if requested, estimated input tokens must fit the context window.
- Constraint filters: `max_cost_usd`, `allow_providers`, `deny_providers`, the API key's `allowed_models`, disabled models, providers whose circuit is open (soft, via the `CircuitBreaker` Protocol).
- Fallbacks never violate capabilities. A vision request must not fall back to a text-only model.
- Raise `NoEligibleModelError` with a per-model list of reasons for exclusion.
- Deterministic output for the same inputs (ties broken by a stable rule), so tests are reliable.

**Acceptance criteria:** table-driven tests for each strategy and each filter. A property test checks that the candidate list never contains duplicates and never contains an incapable model.

**Owns:** `app/routing/router.py`, `app/routing/strategies.py`, `tests/routing/test_router.py`.

#### GW-202: Executor (timeout, retry, fallback)

**Depends on:** GW-003. **Mock until ready:** GW-105, GW-203, GW-204. **Blocks:** GW-208, GW-301, GW-405.

**Requirements**

- `Executor.run(request, candidates, principal) -> UnifiedResponse`. For each candidate in order: ask the circuit breaker, resolve credentials, call the adapter under `asyncio.timeout`, then compute cost.
- Retry only errors with `retryable = True`, on the same candidate, with exponential backoff and full jitter. Honor `Retry-After` but cap it. Configurable max attempts per candidate.
- Fallback rules: `AuthError` skips to the next candidate and flags the credential as suspect. `BadRequestError` is not retried but does move to the next candidate (another provider may accept it). `ContentFilterError` is returned to the client without fallback unless configured otherwise.
- A total deadline for the whole request, so retries and fallbacks cannot exceed the client's `timeout_s`.
- Build `fallback_trace` with one entry per attempt (model, provider, status, error code, latency).
- Emit events through the `EventSink` Protocol (attempt started, failed, succeeded, fallback taken). Metrics and logs subscribe to these, so the executor has no direct dependency on them.
- Raise `AllCandidatesFailedError` carrying the full trace when nothing succeeds.
- Safe under cancellation: if the client disconnects, in-flight upstream calls are cancelled and no further candidates are tried.

**Acceptance criteria:** with `FakeProvider`, tests cover: success on first try, 429 then success, timeout then fallback, 401 then fallback, all fail, total deadline exceeded, and cancellation. No test uses real sleep (use a fake clock).

**Owns:** `app/services/executor.py`, `tests/services/test_executor.py`.

#### GW-203: Circuit breaker (in-memory)

**Depends on:** GW-003. **Blocks:** GW-405.

**Requirements**

- Per-provider breaker (optionally per model) with states closed, open and half-open. Configurable failure threshold within a rolling window, cooldown period, and a limited number of half-open probe requests.
- Only count failures that indicate provider health problems (5xx, timeouts, network errors, repeated 429). Do not count 400 or content-filter errors.
- Implement the `CircuitBreaker` Protocol so the Redis version in GW-405 is a drop-in replacement.
- Expose state for the `llm_circuit_state` gauge.

**Acceptance criteria:** state-transition tests with a fake clock, and a concurrency test showing that only the allowed number of probes pass in half-open.

**Owns:** `app/routing/circuit_breaker.py`, `tests/routing/test_circuit_breaker.py`.

#### GW-204: Credential resolver

**Depends on:** GW-107, GW-108. **Blocks:** GW-301, GW-304.

**Requirements**

- `resolve(principal, provider) -> Credentials | None` with the precedence: the user's own key, then the org's key, then the platform key, otherwise `None` (the executor skips that candidate).
- Seed platform keys from environment settings into the DB at startup, idempotently, encrypted.
- Decrypt only at call time and never cache plaintext beyond a short TTL in process memory. Provide an invalidation hook that admin changes call.
- Respect the credential's active flag and, optionally, an expiry date.
- Return base URL overrides for OpenAI-compatible providers.

**Acceptance criteria:** precedence tests for all four cases. A test proves that plaintext keys never reach logs or exception text. Rotation of a key is visible on the next request after invalidation.

**Owns:** `app/services/credentials.py`, `tests/services/test_credentials.py`.

#### GW-205: DB-backed registry and pricing

**Depends on:** GW-107, GW-105, GW-106. **Blocks:** GW-302, GW-305, GW-306.

**Requirements**

- Implement the `ModelRegistry` and `PricingTable` Protocols over Postgres, including `effective_from` lookup (latest price whose date is not after the request time).
- In-process cache with a short TTL and an explicit invalidate call used by admin endpoints.
- Seed from the YAML files from GW-105 and GW-106 on first start.

**Acceptance criteria:** historical price lookup test (two prices, requests before and after the change). Cache invalidation test. The same contract tests as the static versions pass against this implementation.

**Owns:** `app/db/repositories/registry.py`, `app/db/repositories/pricing.py`, `tests/db/test_registry_repo.py`.

#### GW-206: Request logging service

**Depends on:** GW-107, GW-002. **Blocks:** GW-301, GW-308, GW-403.

**Requirements**

- Off the hot path: the request handler puts a log record on a bounded `asyncio.Queue`, and a background worker (started in the lifespan) writes batches to `request_logs`.
- Record: request id, API key id, model requested, model used, provider, status, error code, input and output tokens, cost, latency, fallback trace (JSON), timestamp.
- Prompt and response bodies are stored only when `STORE_PROMPTS` is true, and always pass through the redaction processor first.
- Overflow policy: when the queue is full, drop the oldest record and increment a counter metric. Never block a request.
- Flush the queue on graceful shutdown.

**Acceptance criteria:** test with 1,000 records and a slow DB shows that request latency is unaffected. Shutdown flush test. Redaction test.

**Owns:** `app/services/logging.py`, `tests/services/test_request_logging.py`.

#### GW-207: Gateway API-key auth and RBAC

**Depends on:** GW-107. **Mock until ready:** GW-108 (hashing helper). **Blocks:** GW-301 and all admin stories.

**Requirements**

- A FastAPI dependency that reads `Authorization: Bearer gw_...` and returns a `Principal` (key id, org, role, rate limits, budget, allowed models).
- Roles: `admin` and `user` (extendable). Separate dependencies `require_user` and `require_admin`.
- Constant-time comparison, prefix lookup, then hash verification. A revoked or expired key returns 401. A valid key without the needed role returns 403.
- Update `last_used_at` asynchronously, not in the request path.
- The bootstrap admin key (from the environment) works only until a real admin key exists, or when explicitly allowed.

**Acceptance criteria:** tests for missing, malformed, revoked, expired, wrong-role and valid keys. A timing test is not required, but the code path must use constant-time comparison.

**Owns:** `app/api/deps_auth.py`, `tests/api/test_auth.py`.

#### GW-208: Metrics observers

**Depends on:** GW-109, GW-202. **Blocks:** GW-406.

**Requirements**

- An `EventSink` implementation that turns executor events into the Prometheus metrics defined in GW-109: request counts and latency, tokens, cost, fallbacks, and circuit state.
- Label values come from a bounded set (model and provider names only).

**Acceptance criteria:** replaying a scripted event sequence produces the expected metric values.

**Owns:** `app/observability/observers.py`, `tests/observability/test_observers.py`.

### 11.7 Wave 3: API surface

#### GW-301: POST /v1/chat integration

**Depends on:** GW-201, GW-202, GW-204, GW-206, GW-207, GW-101. **Mock until ready:** GW-102, GW-103. **Blocks:** Wave 4, GW-309. This is the integration story and should be done by one agent.

**Requirements**

- Wire everything in `app/api/deps.py` and `app/api/chat.py`: validate, authenticate, plan, execute, respond, enqueue the log.
- Response headers: `X-Request-ID`, `X-Model-Used`, `X-Gateway-Cost-USD`.
- HTTP error mapping: 400 and 422 for invalid input, 401 and 403 for auth, 404 for an unknown model, 422 when no eligible model exists (with reasons), 429 for rate limits, 502 when all candidates failed (include `fallback_trace`), 504 when the total deadline is exceeded.
- Error bodies use the unified `ErrorResponse`. Upstream provider error text is never passed through unfiltered.
- OpenAPI examples for text, multimodal and fallback requests.

**Acceptance criteria:** happy path with fake and real-shaped providers. Failure paths return the right status and body. Logging happens after the response without delaying it.

**Owns:** `app/api/chat.py`, `app/api/deps.py`, `tests/api/test_chat.py`.

#### GW-302: GET /v1/models

**Depends on:** GW-205, GW-207.

**Requirements:** list the models the caller may use, with capabilities, context window and current price. Filter by `?capability=vision` and `?provider=`. Hide disabled models and models the key may not use.

**Owns:** `app/api/models.py`, `tests/api/test_models.py`.

#### GW-303: Admin: providers

**Depends on:** GW-107, GW-207. **Parallel with:** GW-304 to GW-308.

**Requirements:** CRUD for providers (name, type, base URL, enabled), admin-only. Validation of the provider type against the adapter registry. Disabling a provider removes its models from routing immediately (cache invalidation).

**Owns:** `app/api/admin/providers.py`, `tests/api/admin/test_providers.py`.

#### GW-304: Admin: credentials and key validation

**Depends on:** GW-204, GW-207. **Mock until ready:** adapters GW-101 to GW-103 for the validation call.

**Requirements**

- `POST /admin/credentials` (provider, scope global, org or user, key). The key is validated through the adapter's `validate_credentials()` before saving and is stored encrypted.
- Responses never contain the key. They show only `last4`, scope, active flag and validation status.
- `GET` (list, masked), `PATCH` (rotate or deactivate), `DELETE`, and `POST /admin/credentials/{id}/test` to re-validate.
- Non-admin users can manage only their own user-scope keys.
- Every change calls the resolver's cache invalidation and writes an audit log entry (who, what, when, no secret values).

**Acceptance criteria:** a test confirms that no response, log line or error contains the key. Rotation works without a restart. A failed validation returns a clear error and stores nothing.

**Owns:** `app/api/admin/credentials.py`, `tests/api/admin/test_credentials.py`.

#### GW-305: Admin: models

**Depends on:** GW-205, GW-207.

**Requirements:** CRUD for models: provider, upstream name, alias, capabilities, modalities, context window, max output, enabled flag. Alias uniqueness check. Enabling a model without a price is rejected with a clear message.

**Owns:** `app/api/admin/models.py`, `tests/api/admin/test_models.py`.

#### GW-306: Admin: pricing

**Depends on:** GW-205, GW-207.

**Requirements:** add a price with `effective_from`. Prices are append-only (history is never overwritten), and a read endpoint returns the history. Cache invalidation on write. Decimal validation.

**Owns:** `app/api/admin/pricing.py`, `tests/api/admin/test_pricing.py`.

#### GW-307: Admin: gateway API keys

**Depends on:** GW-207.

**Requirements:** create a key (the plaintext is shown exactly once), list (prefix only), revoke, rotate. Set per-key limits: requests per minute, tokens per minute, budget, allowed models, expiry.

**Owns:** `app/api/admin/api_keys.py`, `tests/api/admin/test_api_keys.py`.

#### GW-308: Admin: usage and logs query

**Depends on:** GW-206, GW-207.

**Requirements:** `GET /admin/logs` (filter by key, model, provider, status, time range, with pagination) and `GET /admin/usage?group_by=model|provider|key|day` returning requests, tokens, cost, average latency, error rate and fallback rate. Indexed queries only, with a maximum time window.

**Owns:** `app/api/admin/usage.py`, `tests/api/admin/test_usage.py`.

#### GW-309: End-to-end tests

**Depends on:** GW-301.

**Requirements:** scenario tests against the running app with mocked upstream HTTP: cheapest-strategy routing, explicit model with fallback, vision request skipping a text-only model, BYOK key overriding the platform key, a price change affecting only later requests, an open circuit skipping a provider.

**Owns:** `tests/e2e/*`.

### 11.8 Wave 4: Production hardening

#### GW-401: Streaming (SSE)

**Depends on:** GW-301. **Mock until ready:** adapter `stream()` implementations (already part of GW-101 to GW-103).

**Requirements**

- `stream: true` on `/v1/chat` returns `text/event-stream` with unified `StreamChunk` events and a final event carrying usage, cost, model used and `fallback_trace`.
- Fallback is allowed only before the first byte is sent to the client. After that, a failure is sent as an error event and the stream ends.
- Cost is calculated and logged after the stream closes, using provider-reported usage from the last chunk. If the client disconnects early, log an estimated cost and mark it as an estimate.
- Client disconnect cancels the upstream call. Send periodic heartbeat comments to keep proxies from closing idle connections.

**Acceptance criteria:** tests for normal completion, mid-stream upstream failure, client disconnect (upstream is cancelled) and fallback before first byte.

**Owns:** `app/api/chat_stream.py`, `tests/api/test_stream.py`.

#### GW-402: Redis rate limiting

**Depends on:** GW-207, GW-301.

**Requirements:** per-key requests per minute and tokens per minute using an atomic Redis script (sliding window or token bucket). Return 429 with `Retry-After` and `X-RateLimit-*` headers. Configurable behavior when Redis is down (default: fail open, with a metric and an alert).

**Acceptance criteria:** concurrency test showing the limit holds under parallel requests. Redis outage test.

**Owns:** `app/services/ratelimit.py`, `tests/services/test_ratelimit.py`.

#### GW-403: Budget limits

**Depends on:** GW-206, GW-207, GW-301.

**Requirements:** daily and monthly spend caps per key. Pre-check with the estimated cost, then increment atomically after the call using the actual cost. Reconcile Redis counters against `request_logs` on a schedule. Return a clear `budget_exceeded` error. Emit a metric at 80% of budget.

**Acceptance criteria:** parallel requests cannot overshoot the cap by more than one in-flight request's estimate. Counters survive a Redis restart through reconciliation.

**Owns:** `app/services/budget.py`, `tests/services/test_budget.py`.

#### GW-404: Idempotency and response cache

**Depends on:** GW-301.

**Requirements:** an optional `Idempotency-Key` header (or `request_id`). A repeated request with the same key and body returns the stored response without calling a provider or billing again. The same key with a different body returns 409. An opt-in exact-match cache for deterministic requests (temperature 0), keyed by a hash of the normalized request, with a TTL. Cached responses are clearly marked and have zero provider cost.

**Owns:** `app/services/idempotency.py`, `app/services/cache.py`, `tests/services/test_idempotency.py`.

#### GW-405: Redis circuit breaker and latency stats

**Depends on:** GW-202, GW-203.

**Requirements:** a Redis-backed implementation of the `CircuitBreaker` Protocol so state is shared across workers and instances. A `LatencyStats` implementation (rolling p50 and p95 per model) that powers the `lowest_latency` strategy. Falls back to the in-memory breaker if Redis is unavailable.

**Acceptance criteria:** two app instances share breaker state in a test. The latency strategy picks the faster of two fake providers.

**Owns:** `app/routing/circuit_breaker_redis.py`, `app/routing/latency.py`, `tests/routing/test_redis_breaker.py`.

#### GW-406: Prometheus and Grafana dashboards

**Depends on:** GW-208.

**Requirements:** Prometheus and Grafana services in Docker Compose, a scrape config, and a provisioned dashboard with: request rate, error rate, p50 and p95 latency by model, cost per hour by provider, fallback rate, circuit state, token throughput. Alert rule examples for error rate and open circuits.

**Owns:** `deploy/prometheus/*`, `deploy/grafana/*`.

#### GW-407: Load and chaos tests

**Depends on:** GW-301. **Soft:** GW-405 for the full chaos scenarios.

**Requirements:** a Locust or k6 script and a fake upstream server with configurable latency and failure rates. Scenarios: steady load, burst, one provider down, one provider slow, rate-limit storms. Document the measured throughput, p95 gateway overhead (target: under 20 ms excluding upstream time) and any event-loop blocking found.

**Owns:** `loadtest/*`, `docs/performance.md`.

#### GW-408: Security hardening

**Depends on:** GW-301, GW-304.

**Requirements:** request body size limits, strict CORS, a secrets-in-logs scan in CI, SSRF protection if the gateway ever fetches image URLs itself (block private IP ranges and metadata addresses), an admin audit log review, dependency vulnerability scanning in CI, and a documented key-rotation runbook for the master encryption key.

**Owns:** `app/core/hardening.py`, `docs/security.md`, CI additions.

### 11.9 Wave 5: Extras (lower detail, plan when Wave 4 is done)

| Story | Title | Depends on | Summary |
| --- | --- | --- | --- |
| GW-501 | Latency-based routing tuning | GW-405 | Weighted score of cost and latency, with a configurable balance per routing policy. |
| GW-502 | Semantic cache | GW-404 | Embedding-based cache with a similarity threshold, opt-in per key, with clear cache-hit markers. |
| GW-503 | Tool and function-calling normalization | GW-301, GW-101 to GW-103 | One unified tool schema and tool-call response format across providers, including streamed tool calls. |
| GW-504 | Admin UI | GW-303 to GW-308 | React or HTMX dashboard for providers, keys, models, prices and usage charts. |
| GW-505 | Guardrails | GW-301 | Pluggable pre and post checks: PII redaction, prompt-injection heuristics, output moderation. |
| GW-506 | OpenAI-compatible shim | GW-301, GW-401 | `/v1/chat/completions` endpoint so existing OpenAI SDK clients work by changing only the base URL. |

### 11.10 Suggested agent lanes

Nine to ten agents can work without stepping on each other if each takes a lane. Lanes are chosen so that file ownership never overlaps.

| Lane | Stories | Starts when |
| --- | --- | --- |
| A. Contracts (one agent, first) | GW-002, GW-003 | immediately |
| B. Platform | GW-001, GW-109, GW-110 | immediately (GW-110 after GW-003) |
| C. Providers | GW-101, GW-102, GW-103, then GW-104 | after GW-003 (one agent per adapter if capacity allows) |
| D. Pricing and registry | GW-105, GW-106, then GW-205 | after GW-003 |
| E. Data and security | GW-107, GW-108, then GW-204, GW-207 | after GW-001 |
| F. Routing and resilience | GW-201, GW-202, GW-203 | after GW-003 |
| G. Observability and logging | GW-206, GW-208, later GW-406 | after GW-107 and GW-202 |
| H. Admin API | GW-303 to GW-308 | after GW-205 and GW-207 |
| I. Integration (strongest agent) | GW-301, GW-302, GW-309, then GW-401 | after Wave 2 core services land |
| J. Hardening | GW-402 to GW-405, GW-407, GW-408 | after GW-301 |

### 11.11 Suggested timeline

| Stage | What happens | Rough duration |
| --- | --- | --- |
| 1 | GW-001 and GW-002 in parallel, then GW-003 | 1 to 2 days |
| 2 | All of Wave 1 in parallel | 3 to 4 days |
| 3 | Wave 2 in parallel (the executor and router are the longest) | 4 to 5 days |
| 4 | GW-301 integration, plus the admin stories in parallel | 3 to 4 days |
| 5 | Wave 4 hardening in parallel, streaming first | 5 to 7 days |
| 6 | Wave 5 extras as needed | open-ended |

The first useful milestone is the end of stage 4: a gateway that routes across providers, falls back, prices every call, logs, and has a working admin API for keys and models.

### 11.12 Risks to watch while agents work in parallel

- **Contract drift.** If GW-002 or GW-003 change after others start, many stories break. Freeze them early and treat changes as formal contract-change PRs.
- **Fakes that lie.** A fake that behaves differently from the real thing hides bugs. GW-110's contract suite should run against fakes and real-shaped recorded fixtures alike.
- **Integration surprises.** Keep GW-301 with a single agent and merge Wave 2 stories frequently, rather than all at once.
- **Duplicate helpers.** Shared helpers (HTTP error mapping, redaction, hashing) must live in exactly one story's files. Other stories import them.
- **Secrets in tests.** Use obviously fake keys in fixtures and keep the CI secrets scan on from day one.

## 12. Tech Stack

Pin exact versions in `pyproject.toml` and the lock file at the start of GW-001, using the latest stable release of each tool at that point. The table shows what each tool is for and which stories use it.

### 12.1 Core application

| Area | Choice | Why | Used in |
| --- | --- | --- | --- |
| Language | Python 3.12 | Async support, strong typing, best LLM SDK and tooling ecosystem | all |
| Web framework | FastAPI | Async-first, automatic OpenAPI docs, dependency injection | GW-001, GW-301, GW-303 to GW-308 |
| ASGI server | Uvicorn (dev) and Gunicorn with Uvicorn workers (prod) | Standard, production-proven combination for FastAPI | GW-001 |
| Validation and schemas | Pydantic v2 and pydantic-settings | Fast validation, discriminated unions for content parts, typed config from `.env` | GW-001, GW-002 |
| HTTP client | httpx (`AsyncClient`, shared, pooled) | Async, HTTP/2 option, timeouts and limits per client, easy to mock | GW-101 to GW-104 |
| Retries | Hand-rolled backoff with jitter in the executor (tenacity as an optional helper) | Retry logic must understand fallback and the total deadline, so it lives in our own code | GW-202 |
| Streaming | Server-Sent Events (sse-starlette or a native `StreamingResponse`) | Simple, works through proxies, matches how providers stream | GW-401 |

### 12.2 Data and state

| Area | Choice | Why | Used in |
| --- | --- | --- | --- |
| Database | PostgreSQL | Reliable relational store for keys, models, prices and logs | GW-107 |
| ORM and driver | SQLAlchemy 2.0 (async) with asyncpg | Typed async queries, mature, works well with Alembic | GW-107, GW-205, GW-206 |
| Migrations | Alembic | Versioned schema changes, async support | GW-107 |
| Cache and counters | Redis | Rate limits, budgets, idempotency keys, shared circuit breaker state, response cache | GW-402 to GW-405 |
| Redis client | redis-py (asyncio) | Official client with async support and Lua script support | GW-402 to GW-405 |
| Log retention (later) | Postgres partitioning by month, optional move to ClickHouse or object storage if volume grows | Keeps `request_logs` fast without early over-engineering | GW-308 and beyond |

### 12.3 Security

| Area | Choice | Why | Used in |
| --- | --- | --- | --- |
| Encryption of provider keys | `cryptography` (Fernet and MultiFernet) | Authenticated encryption with built-in support for master key rotation | GW-108 |
| Master key storage | Environment variable to start, cloud KMS or a secrets manager in production | Keeps the master key out of the database | GW-108, GW-408 |
| Gateway API keys | Random token with a visible prefix, stored as a salted hash | The database never holds a usable key | GW-108, GW-207 |
| Dependency and secret scanning | pip-audit and a secrets scanner (for example gitleaks) in CI | Catches vulnerable packages and leaked keys early | GW-001, GW-408 |

### 12.4 Observability

| Area | Choice | Why | Used in |
| --- | --- | --- | --- |
| Structured logging | structlog (JSON output) with a request id context variable | Machine-readable logs and easy redaction | GW-109 |
| Metrics | prometheus-client | Standard format, works with Grafana and most alerting | GW-109, GW-208 |
| Dashboards and alerts | Prometheus and Grafana | Cost, latency, error rate, fallback rate and circuit state at a glance | GW-406 |
| Tracing (optional) | OpenTelemetry SDK and OTLP exporter, behind a feature flag | End-to-end traces across gateway, provider calls and DB | GW-109 |
| Error reporting (optional) | Sentry | Alerts on unhandled exceptions | GW-408 |

### 12.5 Quality, testing and tooling

| Area | Choice | Why | Used in |
| --- | --- | --- | --- |
| Package manager | uv (or Poetry) with a lock file | Reproducible installs, fast CI | GW-001 |
| Linting and formatting | ruff | One fast tool for lint and format | GW-001 |
| Type checking | mypy (strict on `app/`) | Catches contract mismatches between parallel work streams | GW-001 |
| Test runner | pytest with pytest-asyncio | Standard async testing | GW-110 |
| HTTP mocking | respx | Mocks httpx calls at the transport level, so adapters are tested for real | GW-101 to GW-110 |
| Database tests | testcontainers (real Postgres and Redis) | Avoids SQLite differences hiding bugs | GW-107, GW-110 |
| Time control | A fake clock fixture (for example time-machine) | Deterministic retry, breaker and cache tests | GW-202, GW-203 |
| Load testing | Locust or k6 | Measures gateway overhead and behavior under failure | GW-407 |
| Pre-commit hooks | pre-commit (ruff, mypy, secrets scan) | Catches problems before CI | GW-001 |

### 12.6 Infrastructure and delivery

| Area | Choice | Why | Used in |
| --- | --- | --- | --- |
| Containers | Docker and Docker Compose (app, Postgres, Redis, Prometheus, Grafana) | One command to run the whole stack locally | GW-001, GW-406 |
| CI | GitHub Actions: lint, type check, tests, contract suite, security scans | Gate every PR | GW-001, GW-110 |
| Deployment target | Container on a managed platform (Kubernetes, ECS, Cloud Run or Fly.io), with managed Postgres and Redis | Stateless app containers scale horizontally | after GW-408 |
| Configuration | Environment variables for secrets, YAML seed files (`config/models.yaml`, `config/pricing.yaml`) for defaults | Defaults are versioned in git, runtime changes go through the admin API | GW-105, GW-106 |

### 12.7 LLM provider integration

| Area | Choice | Notes |
| --- | --- | --- |
| First-party adapters | OpenAI, Anthropic and Gemini, written by us over raw HTTP with httpx | Gives full control over errors, usage, streaming and multimodal translation |
| Generic adapter | OpenAI-compatible adapter with a configurable base URL | Covers Mistral, Groq, Together, vLLM and Ollama |
| Provider SDKs | Not used in the first version | Fewer dependencies, uniform error handling and easier mocking. Revisit if an SDK adds a feature we need |
| LiteLLM | Optional later, as an adapter for the long tail of providers | Evaluate after the three first-party adapters work |
| Token counting | Provider-reported usage for billing, a lightweight estimator (optionally tiktoken) for pre-call routing only | Estimates are never used for billing |

### 12.8 Admin UI (Wave 5, optional)

| Option | When to pick it |
| --- | --- |
| HTMX with Jinja templates, served by FastAPI | Smallest effort, no separate frontend build, good enough for an internal admin tool |
| React with Vite and a component library | If the admin UI becomes a customer-facing product with richer charts and interactions |

### 12.9 Decisions to confirm before starting

1. **Hosting target** (Kubernetes, ECS, Cloud Run, Fly.io, or a single VM) affects secrets management and the KMS choice.
2. **Dependency manager:** uv or Poetry. Pick one so all agents use the same commands.
3. **Admin UI approach:** HTMX or React, decided before GW-504 starts.
4. **Log volume:** if you expect millions of requests per day, plan the move of `request_logs` to a columnar store before GW-308.
5. **Own adapters or LiteLLM** for the long tail of providers.

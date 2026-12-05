# 01-requirements.md — Gateway Python dependencies

## Dependencies — one line each

| Dependency | Why |
|---|---|
| `fastapi>=0.165` | Fast web framework with ASGI and automatic OpenAPI docs |
| `uvicorn[standard]>=0.30` | ASGI server, production-grade with stdout/stderr support |
| `pydantic>=2.8` | Data validation, settings management, and serialization |
| `pydantic-settings>=2.4` | Hierarchical config from env/files with Pydantic integration |
| `httpx>=0.27` | Async HTTP client with connection pooling and timeout control |
| `tenacity>=8.5` | Retry logic with exponential backoff and jitter for resilience |
| `structlog>=24.1` | Structured logging with consistent JSON output across modules |
| `prometheus-client>=0.20` | Exposes request latency, throughput, and error metrics |
| `sqlalchemy[asyncio]>=2.0` | Async ORM for Postgres with SQL-models and session management |
| `asyncpg>=0.29` | Native async PostgreSQL driver — faster and lighter than psycopg |
| `alembic>=1.13` | Database schema migrations versioned with Alembic |
| `redis>=5.0` | In-memory data store for rate limits, circuit breaker state, cache |
| `cryptography>=43.0` | Fernet encryption for master key and admin bootstrap key rotation |
| `pytest>=8.2` | Test runner with `pytest-asyncio` for async test support |
| `pytest-asyncio>=0.23` | Run async test functions and event-loop management |
| `respx>=0.21` | Mock HTTP responses in provider adapter tests (via `respx`/responses) |
| `ruff>=0.6` | Ultra-fast linter + formatter for Python |
| `mypy>=1.11` | Static type checker with strict mode and pydantic plugin |

These form the async Python stack for the gateway: **FastAPI + Uvicorn** handle HTTP; **Pydantic** validates every request/response; **httpx + tenacity** power the provider adapters with retries; **SQLAlchemy + asyncpg** drive Postgres; **Redis** backs rate limiting and circuit breakers; **Prometheus** + **structlog** provide observability; **pytest** + **ruff** drive quality gates.

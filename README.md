# Multi-Modal LLM Gateway

A single FastAPI service that routes prompts across multiple LLM providers with fallback, cost tracking, and observability.

## Folder Structure

```
Multi_Modal_Gateway/
├── architecture_build_plan.md        # Architecture and build plan
├── README.md
├── skills-lock.json
├── .github/workflows/ci.yml         # CI pipeline
├── _bmad/  _bmad-output/  .agents/  # BMad tooling artifacts
└── gateway/                         # FastAPI service
    ├── app/
    │   ├── main.py                  # App factory and lifespan wiring
    │   ├── api/                     # HTTP endpoints (data + admin planes)
    │   ├── core/                    # config, crypto, interfaces, middleware, security
    │   ├── db/                      # SQLAlchemy models, session, health, seed
    │   ├── observability/           # logging, metrics, tracing
    │   ├── providers/               # OpenAI, Anthropic, Gemini adapters + registry
    │   ├── routing/                 # Router / policy engine
    │   ├── schemas/                 # Unified request/response/message/cost schemas
    │   └── services/                # cost.py, tokens.py
    ├── alembic/                     # Database migrations
    ├── config/                      # models.yaml, pricing.yaml
    ├── scripts/gen_env.py           # Generates .env with required secrets
    ├── tests/                       # Test suite (mirrors app layout)
    ├── Dockerfile
    ├── docker-compose.yml           # app + postgres + redis
    ├── Makefile                     # Common dev commands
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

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

# 1. Install dependencies
make install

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

## Tests & Checks

```bash
make test        # pytest
make lint        # ruff check + format check
make typecheck   # mypy (strict)
make check       # lint + typecheck + test
```

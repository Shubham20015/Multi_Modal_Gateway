# 04-core_helpers.md — gateway/app/core/ files explained

## Purpose

This markdown documents every file under `gateway/app/core/`. Each file has a single, well-defined responsibility that the FastAPI gateway depends on. Together they form the infrastructure layer: config → crypto → contracts → middleware → auth.

---

## 1. `gateway/app/core/__init__.py`

**What it is**: Empty init file.

**Why it matters**: Makes `core/` a Python package. Without it, `from app.core.config import get_settings` would fail. No custom logic.

---

## 2. `gateway/app/core/config.py`

**What it is**: Pydantic-settings powered settings manager.

**Key responsibilities**:
- Loads configuration from `.env`, OS environment variables, and `gateway/config/models.yaml` / `pricing.yaml`.
- Provides `get_settings()` — a cached function returned once at app startup.
- Exposes common settings: `default_timeout_s`, `database_url`, `redis_url`, `master_encryption_key`, `admin_bootstrap_key`, `environment`, `log_level`.
- Used by `main.py` (lifespan), every handler, and tests.

**Typical usage**:

```python
from app.core.config import get_settings
settings = get_settings()
# → settings.database_url
# → settings.default_timeout_s  (int, from .env DEFAULT_TIMEOUT_S=30)
```

**Why it matters**: Centralizes config so you don't have `os.environ` scattered across 50 files. Also makes testing easier — you can pass custom settings to `create_app()` in `main.py`.

---

## 3. `gateway/app/core/crypto.py`

**What it is**: Fernet encryption/decryption wrappers.

**Key responsibilities**:
- Uses `cryptography.Fernet` (initialized with `MASTER_ENCRYPTION_KEY`) to encrypt and decrypt strings.
- Exposes simple functions like:
  - `encrypt(plaintext: str) → str` → returns base64 ciphertext stored in DB.
  - `decrypt(ciphertext: str) → str` → returns original plaintext.
- Used by the provider credentials service to encrypt keys before writing to `provider_credentials.ciphertext` and decrypt them when calling provider APIs.

**Typical usage** (behind the scenes):

```python
from app.core.crypto import encrypt, decrypt
ciphertext = encrypt("sk- openai-xyz123")   # → "gAAAAAB...=" (stored in DB)
plaintext = decrypt(ciphertext)           # → "sk- openai-xyz123"
```

**Why it matters**: Keeps provider API keys out of plaintext in Postgres. The `MASTER_ENCRYPTION_KEY` from `.env` is the single rotation point for all encrypted credentials.

---

## 4. `gateway/app/core/interfaces.py`

**What it is**: Abstract base interfaces / contracts for the app's core building blocks.

**Key responsibilities**:
- Defines the `LLMProvider` ABC with methods:
  - `async def complete(self, req: UnifiedRequest, creds: Credentials) -> ProviderResult`
  - `async def stream(self, req, creds) → AsyncIterator[Chunk]`
- May also define interfaces for:
  - `Router` / `PolicyEngine` (strategies: cheapest, latency, capability-aware)
  - `CostCalculator` (compute cost from `UnifiedRequest` + `pricing.yaml`)
  - `Normalizer` (convert provider-specific `Chunk` / `Response` → `UnifiedResponse`)
- These interfaces allow multiple implementations to be swapped while keeping the same contract.

**Why it matters**: Enables **dependency injection** and **testing**. You can pass a `MockProvider`, `CheapestRouter`, or `MockCostCalculator` into handlers without coupling the HTTP layer to concrete classes.

---

## 5. `gateway/app/core/middleware.py`

**What it is**: FastAPI middleware and request-level middleware.

**Key responsibilities** (based on typical gateway patterns):
- May add **structured logging** per request (request ID, latency, model used, status).
- May add **CORS** configuration or **security headers** (X-Content-Type-Options, X-Frame-Options).
- May add **OpenTelemetry tracing** middleware.
- Each middleware class or function follows the FastAPI `async def dispatch(request, call_next)` pattern.

**Typical example** (if present):

```python
from fastapi import Request, Response
from structlog import get_logger
import time

async def logging_middleware(request: Request, call_next):
    logger = get_logger()
    start = time.time()
    response = await call_next(request)
    latency = time.time() - start
    logger.info(
        "request_completed",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        latency_ms=int(latency * 1000),
    )
    return response
```

**Why it matters**: Cross-cutting concerns (logging, metrics, security) are applied globally without duplicating code in every endpoint. Middleware is added in `main.py` via `app.add_middleware()`.

---

## 6. `gateway/app/core/security.py`

**What it is**: Authentication and authorization helpers for the gateway API key plane.

**Key responsibilities**:
- Validates **gateway API keys** (the `X-API-Key` header clients send for data-plane calls like `POST /v1/chat`).
- Checks the key against `gateway_api_keys` table in Postgres (verified against SHA-256 hashed key).
- Distinguishes between **admin keys** and **user keys** (different roles/prefixes).
- Enforces **rate limits** or **IP-based restrictions** if configured.
- Raises `HTTPException(401)` or `HTTPException(403)` if validation fails.

**Typical flow**:

```
Client: GET /v1/chat
        Header: X-API-Key: sk-abc123
          ↓
app/core/security.py:validate_gateway_key(key)
          ↓
DB: SELECT * FROM gateway_api_keys
    WHERE prefix = 'sk-' AND hashed_key = SHA256('sk-abc123')
          ↓
Key valid? → Yes → handler proceeds
          ↓
Key invalid? → raise HTTPException(401) → {"detail": "Invalid or expired API key"}
```

**Why it matters**: The data plane is protected by gateway-specific API keys (separate from provider keys like `OPENAI_API_KEY` stored encrypted in `provider_credentials`). This layer ensures only authorized clients can send requests.

---

## Summary table

| File | Main purpose | Key exports |
|---|---|---|
| `__init__.py` | Makes `core/` a package | — |
| `config.py` | Settings from `.env` + YAML | `get_settings()` |
| `crypto.py` | Fernet encrypt/decrypt | `encrypt()`, `decrypt()` |
| `interfaces.py` | ABCs / contracts | `LLMProvider`, `Router`, `CostCalculator` |
| `middleware.py` | FastAPI middleware | `logging_middleware()`, etc. |
| `security.py` | API key validation | `validate_gateway_key()`, `get_key_from_request()` |

These six files are the **foundation** everything else builds on: config → encryption → contracts → middleware → auth → routes → handlers.

# 12 — Budget & Caching Optimisation (GW-403 / GW-408)

## Budget (per-key spend caps)

`BUDGET_ENABLED=true` toggles the feature **globally** for the whole app, but enforcement is **per API key** (per user), not whole-app:

- Redis keys are scoped as `gw:budget:{key_id}:{period}:{suffix}`, keyed on `key_id`.
- Each key can carry its own monthly cap via the `budget_usd` column on the key row. The chat endpoint passes `monthly_usd=principal.budget_usd`.
- Env var defaults (`# BUDGET_DAILY_USD=5`, `# BUDGET_MONTHLY_USD=100`) are app-wide fallbacks applied only when a key has no `budget_usd` set.
- Reconciliation (`budget_reconciliation.py`) groups spend by `RequestLog.api_key_id` and rewrites counters per key from Postgres `request_logs`.
- Fail-open behavior: if Redis is down, requests are allowed through (unless configured otherwise) and marked degraded.

## Caching (exact-match response cache)

`RESPONSE_CACHE_ENABLED=true` enables an **exact-match response cache** in Redis (`gateway:cache`), not prompt caching and not semantic caching:

- Cache key = SHA-256 of the normalized request (model + messages + params, `request_id` removed). Prompt/message contents never appear in Redis.
- Cache hits only for deterministic requests: `temperature == 0` and not streaming.
- On hit: returns the stored response with `cached=True` and a zeroed cost (provider was not called).
- TTL is configurable via `RESPONSE_CACHE_TTL_S` (default 300 s in `.env.example`).
- Degrades gracefully: missing Redis client or Redis errors result in a cache miss/no-op.

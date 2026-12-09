# 14 — Site & User Security

This note covers the production safeguards that protect the gateway and its API keys: idempotency, exact-match caching, budget enforcement, and security hardening.

---

### Idempotency (GW-403) — safe client retries

**What it is:** Lets a client safely retry a failed or timed-out request by sending an `Idempotency-Key` header. The provider is called **at most once** for the same key + same body, preventing double-charging and duplicate executions.

**How it works:**
1. First call claims the key in Redis using an atomic Lua script and executes normally.
2. After success, the response is stored against the key.
3. A duplicate key with the **same body** replays the stored response (`X-Idempotency-Replayed: true`) — no provider call, no billing.
4. A duplicate key with a **different body** returns `409 conflict`.
5. A request still **in flight** returns `409` with `Retry-After: 1`.
6. On any failure, `_rollback` deletes the pending key so a later retry can claim it again.
7. If Redis is down, it **fails open** as `new` — traffic is never blocked.

### Exact-match cache (GW-404) — skip repeat provider calls

**What it is:** For deterministic, non-streaming requests (`temperature == 0`), the gateway caches the successful response so identical repeat requests are served from Redis without calling the provider.

**How it works:**
- Cache key: `gw:cache:<model>:sha256(normalized_body)` — the request ID is stripped so identical logical requests share the same entry.
- On a hit: returns immediately with `X-Gateway-Cached: true`, `cached=true`, and zeroed cost (no provider was called).
- On a miss: executes normally and stores the result for future hits (TTL default 300s).
- If Redis is down, it degrades to a miss / no-op — the request still works.

### Budget enforcement — per-key spend caps

**What it is:** Daily and monthly spend limits per API key so no key can overspend.

**How it works:**
- Money is stored in Redis as integer `1e-8` USD units (avoids floating-point drift).
- Before calling a provider: `reserve()` atomically checks the cap and charges the **estimated** cost in one Lua script. Concurrent requests can't both pass the cap.
- After the call: `adjust()` settles `actual - estimate` (refunds surplus or charges the difference).
- On failure: `release()` refunds the full estimate so the key isn't charged for nothing.
- If Redis is down, it **fails open** (`allowed=True`) — traffic keeps flowing.
- A background reconciliation loop (every 15 minutes) rewrites Redis counters from durable Postgres request logs, self-healing after restarts.

---

### Hardening.py — security guard for the gateway

**What it is:** Middleware that sits between the internet and your app, blocking bad requests before they reach your code. Think of it like a bouncer at a club — checks ID, limits bag size, confirms the guest list, and blocks back-door sneaking.

**What it does:**

| Control | What it does | Why it matters |
|---------|-------------|----------------|
| Body size limit | Rejects requests over `max_request_body_bytes` with `413` | Stops massive payloads from crashing the server |
| Security headers | Adds `nosniff`, `DENY`, `no-referrer`, CSP, etc. to every response | Protects against browser-based attacks |
| CORS | Only allows configured origins (no `*`) | Blocks unauthorized websites from calling your API |
| Trusted hosts | Only accepts known domain names | Prevents host-header attacks |
| URL checker (`validate_outbound_url`) | Validates outbound provider URLs — blocks local/private/internal addresses and embedded credentials | Stops SSRF (server-side request forgery) where attackers trick your server into calling itself or cloud metadata |

**How it's used:** `install_hardening(app, settings)` is called once at app startup. Everything is optional and controlled via `Settings` — turn controls on or off as needed.

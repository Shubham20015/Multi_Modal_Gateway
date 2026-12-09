# 15 — Budgeting for LLM Spend

## Overview

Budget enforcement puts a **daily and monthly spend cap on every API key**. Before the gateway calls an AI provider, it reserves the estimated cost in Redis. After the call, it settles to the actual cost. If the request fails, the reservation is refunded. If Redis is down, the gateway **fails open** (requests are still allowed).

---

## The money model

All amounts are `Decimal`, stored in Redis as integer **1e-8 USD units** (100 million units = $1). This avoids floating-point drift when adding many small costs across thousands of requests.

---

## Request lifecycle

```
1. estimate   — tokens × price = estimated cost
2. reserve    — Redis: check cap + charge estimate atomically
3. execute    — call the provider
4. adjust     — Redis: actual − estimate (refund surplus or charge difference)
5. release    — on failure: refund the full estimate back
```

If any step after `reserve` fails, `_rollback()` in `chat.py` calls `release()` so the key is not charged for a failed call.

---

## Files involved

| File | Role |
|------|------|
| `core/config.py` | Budget settings: enabled flags, daily/monthly defaults, alert fraction, Redis key prefix, reconciliation interval |
| `services/budget.py` | Core engine: `BudgetManager` with `reserve()`, `adjust()`, `release()`, `reconcile()`; two Redis Lua scripts; `resolve_budget_limits()`; Prometheus metrics |
| `services/budget_reconciliation.py` | Background loop (every 15 min) that rewrites Redis counters from Postgres `request_logs`; self-heals after restarts |
| `api/chat.py` | Non-streaming endpoint: reserves before execution, adjusts after success, releases on failure; returns `429 budget_exceeded` when denied |
| `api/chat_stream.py` | Streaming endpoint: reserves before streaming, settles in the generator's `finally` block (covers normal completion, provider failure, client disconnect) |
| `api/deps.py` | Dependency injection: `get_budget_manager()` reads `app.state.budget_manager`; `BudgetManagerDep` |
| `api/deps_auth.py` | Populates `Principal.budget_usd` from the API key record (per-key monthly cap) |
| `main.py` | Wires up `BudgetManager`, stores it on `app.state`, starts/stops the reconciliation background task |
| `services/redis.py` | Creates and probes the shared Redis client; returns `None` if Redis is down (triggers fail-open) |
| `services/cost.py` | `calculate_cost()` — prices token usage against model rates to produce USD cost |
| `services/tokens.py` | `estimate_prompt_tokens()` — estimates input tokens for the reserve step |

---

## Redis key structure

```
gw:budget:<key_id>:day:<YYYYMMDD>   → integer units spent today
gw:budget:<key_id>:month:<YYYYMM>   → integer units spent this month
```

Both keys expire at end of their UTC period via `PEXPIRE`.

---

## Alerts

When spend crosses `budget_alert_fraction` (default 80%) of a limit for the first time, a Prometheus counter `llm_budget_alerts_total` is incremented for that period.

---

## Fail-open behavior

| Scenario | Result |
|----------|--------|
| Redis down | `reserve()` returns `allowed=True, degraded=True` — request proceeds |
| No daily/monthly cap configured | Redis is never touched; request proceeds |
| Reconciliation loop fails | Logs a warning, retries on the next 15-minute tick — does not block requests |

---

## Design decision: reconciliation loop vs CDC

The reconciliation loop is a **safety net, not the primary enforcer**. Budget is enforced synchronously in Redis on every request via the Lua script. The 15-minute Postgres→Redis loop only repairs drift after Redis restarts or missed adjustments.

### Why the loop fits this project

| Factor | Reconciliation loop (current) | CDC (Debezium + Kafka) |
|--------|------------------------------|------------------------|
| Infrastructure | None — uses existing Postgres + Redis | Debezium, Kafka, consumer, schema registry |
| Latency | Up to 15 minutes | Seconds |
| Consistency | Eventually consistent | Near real-time |
| Operational burden | Low — one `asyncio` task | High — connectors, offsets, DLQ, exactly-once |
| Failure handling | Simple — logs warning, retries | Complex — connector lag, schema changes, duplicates |
| Fit for this project | Good — matches "fail open, keep it simple" | Overkill unless you already run Debezium/Kafka |

### When CDC would make sense

- You run **many gateway instances** and Redis drift between them matters financially
- You need **near real-time** budget alerts (cut off at 100% within seconds)
- You already operate **Debezium + Kafka** for other services

### Recommendation

Keep the reconciliation loop. Do not introduce Kafka and Debezium just to fix a 15-minute compensation window on a best-effort spend cap. If budget accuracy becomes a critical issue later, add CDC incrementally.

---

## Summary

Budget is **enforced synchronously in Redis** on every request (atomic check + charge), **settled after the call**, and **self-healed every 15 minutes from Postgres**. A Redis outage never blocks traffic because every budget operation fails open.

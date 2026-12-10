# 13 — Platform Security & Load Testing

## `gateway/docs/` — Operational documentation

Two Markdown files act as runbooks for SREs / platform engineers:

| File | Purpose |
|------|---------|
| `performance.md` | Defines the performance target (**p95 gateway overhead under 20 ms**, excluding upstream time), how to measure it, a results template table, and known hotspots to watch (Redis round trips, asyncio debug warnings, streaming body limits, etc.) |
| `security.md` | Documents the security hardening controls: `MAX_REQUEST_BODY_BYTES` (413), `CORS_ALLOWED_ORIGINS`, `TRUSTED_HOSTS`, security headers, SSRF policy (`validate_outbound_url`), secrets redaction in logs, `scan_secrets.py` usage, master encryption key rotation runbook, and an admin audit checklist |

**Why needed:** These tell operators what to expect and how to run / rotate things — how to measure performance without guessing, how the security controls work, and how to rotate encryption keys without downtime.

**How implemented:** Plain Markdown, no code. References `app/core/hardening.py`, `scripts/scan_secrets.py`, and `loadtest/fake_upstream.py`.

---

## `gateway/loadtest/` — Load & chaos testing

Three files validate the gateway under real load and failure conditions — catching regressions unit tests miss (queueing, rate-limit storms, provider outages, unhandled errors):

### `fake_upstream.py`
A minimal Python HTTP server (`ThreadingHTTPServer`, stdlib only) that mimics an OpenAI-compatible LLM provider:
- `POST /chat/completions` — returns a fake completion with configurable token usage
- `GET /health` — health check
- CLI flags: `--port`, `--latency-ms`, `--failure-rate` (simulates slow or flaky providers for chaos tests)

### `k6.js`
A k6 JavaScript load test with four scenarios:

| Scenario | What it tests |
|----------|---------------|
| `steady` | Constant arrival rate — baseline throughput/p95 |
| `burst` | Ramp-up then plateau — queueing behavior |
| `chaos` | Steady traffic while operator kills/slows a provider — failure handling |
| `storm` | Traffic above per-key limit — expects graceful 429s |

**Smoke mode:** When `SMOKE=1`, it runs 1 VU / 1 iteration and only checks that the server answered — this is what CI's `loadtest-smoke` job uses.

**Custom metrics:** `gateway_rate_limited`, `gateway_upstream_rate_limited`, `gateway_unhandled_errors` — track 429s from the gateway vs. provider, and responses without the unified error envelope.

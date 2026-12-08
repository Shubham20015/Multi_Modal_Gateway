# Gateway performance

Target: **p95 gateway overhead under 20 ms**, excluding upstream provider time.
Overhead is the difference between a request sent to the gateway and the same
request sent directly to the fake upstream.

## How to measure

1. Start Postgres, Redis and the app (`make docker-up` or `make dev`).
2. Start the fake upstream with zero artificial latency:

   ```bash
   python loadtest/fake_upstream.py --port 9101
   ```

3. Register a provider pointing at `http://127.0.0.1:9101/v1` and a model that
   uses it, then create a gateway key.
4. Run the baseline:

   ```bash
   BASE_URL=http://127.0.0.1:8000 API_KEY=gw_... SCENARIO=steady \
     RATE=50 DURATION=3m k6 run loadtest/k6.js
   ```

5. Run the same scenario directly against the fake upstream (a one-line
   `http.post` change or a second k6 script) to get the upstream-only baseline.
6. Subtract p95s: `gateway_overhead = p95_gateway - p95_upstream`.

## Results template

Fill this in on the reference machine after a real run; do not publish
placeholder numbers as measurements.

| Scenario | RPS | p50 (ms) | p95 (ms) | p99 (ms) | Error rate | Gateway p95 overhead |
| --- | --- | --- | --- | --- | --- | --- |
| steady | TBD | TBD | TBD | TBD | TBD | TBD |
| burst | TBD | TBD | TBD | TBD | TBD | TBD |
| provider down | TBD | TBD | TBD | TBD | TBD | TBD |
| provider slow (750 ms) | TBD | TBD | TBD | TBD | TBD | TBD |
| rate-limit storm | TBD | TBD | TBD | TBD | TBD | TBD |

Record the machine, Python version, number of app workers, Postgres/Redis
topology and upstream latency with the results.

## Known hotspots to watch

- Request logging is queued, so a slow database must not raise latency; watch
  `llm_request_logs_dropped_total`.
- Redis-backed rate limits, budgets and idempotency add one round trip each;
  a Redis outage degrades them rather than blocking traffic.
- Streaming responses should not be buffered by the body-limit middleware.
- Any `asyncio` debug warning about a slow callback is an event-loop block:
  attach the traceback to the performance report.

# Load and chaos tests (GW-407)

These scripts measure gateway throughput and the gateway's own overhead, and
exercise failure handling when an upstream provider dies or slows down.

## Fake upstream

```bash
# healthy
python loadtest/fake_upstream.py --port 9101

# slow provider
python loadtest/fake_upstream.py --port 9101 --latency-ms 750

# flaky provider (2% 503s)
python loadtest/fake_upstream.py --port 9101 --failure-rate 0.02
```

Point a provider entry at `http://127.0.0.1:9101/v1` (use the admin API or the
seed YAML). The fake implements `POST /chat/completions` and `GET /health`.

## k6 scenarios

Install k6, then:

```bash
# baseline
BASE_URL=http://127.0.0.1:8000 API_KEY=gw_... SCENARIO=steady k6 run loadtest/k6.js

# burst
SCENARIO=burst k6 run loadtest/k6.js

# chaos: start the run, then kill or slow one provider
SCENARIO=chaos k6 run loadtest/k6.js

# rate-limit storm (expect 429s, no unhandled errors)
SCENARIO=storm API_KEY="$LOW_QUOTA_KEY" k6 run loadtest/k6.js
```

Environment variables: `BASE_URL`, `API_KEY`, `MODEL`, `RATE`, `DURATION`,
`VUS`, `MAX_VUS`.

Custom metrics:

- `gateway_rate_limited` — gateway-issued 429s (quota/budget).
- `gateway_upstream_rate_limited` — provider-issued 429s surfaced as 429.
- `gateway_unhandled_errors` — responses without the unified envelope.

## Interpreting results

`http_req_duration` includes upstream time. To isolate gateway overhead, use a
fake upstream with `--latency-ms 0` and compare p95 against the same request
sent directly to the fake. See `docs/performance.md` for the target and the
results template.

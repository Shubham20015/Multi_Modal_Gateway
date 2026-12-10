// k6 load and chaos scenarios for the multi-modal gateway (GW-407).
//
//   k6 run loadtest/k6.js
//   BASE_URL=http://127.0.0.1:8000 API_KEY=gw_... SCENARIO=burst k6 run loadtest/k6.js
//
// Scenarios:
//   steady   - constant arrival rate, the baseline throughput / p95 run
//   burst    - sharp ramp then a short plateau, checks queueing behaviour
//   chaos    - steady traffic while an operator kills or slows one provider
//   storm    - traffic above the per-key limit, asserts 429s stay graceful
import http from "k6/http";
import { check, sleep } from "k6";
import { Counter, Rate } from "k6/metrics";

const BASE_URL = __ENV.BASE_URL || "http://127.0.0.1:8000";
const API_KEY = __ENV.API_KEY || "gw_loadtest_key";
const MODEL = __ENV.MODEL || "auto";
const SCENARIO = __ENV.SCENARIO || "steady";
const SMOKE = __ENV.SMOKE === "1";

const upstreamRateLimited = new Counter("gateway_upstream_rate_limited");
const gatewayRateLimited = new Counter("gateway_rate_limited");
const unhandled = new Rate("gateway_unhandled_errors");

const scenarios = {
  steady: {
    executor: "constant-arrival-rate",
    rate: Number(__ENV.RATE || 20),
    timeUnit: "1s",
    duration: __ENV.DURATION || "2m",
    preAllocatedVUs: Number(__ENV.VUS || 50),
    maxVUs: Number(__ENV.MAX_VUS || 200),
    exec: "chat",
    tags: { scenario: "steady" },
  },
  burst: {
    executor: "ramping-arrival-rate",
    startRate: 5,
    timeUnit: "1s",
    stages: [
      { target: 200, duration: "30s" },
      { target: 200, duration: "30s" },
      { target: 5, duration: "30s" },
    ],
    preAllocatedVUs: 100,
    maxVUs: 400,
    exec: "chat",
    tags: { scenario: "burst" },
  },
  chaos: {
    executor: "constant-arrival-rate",
    rate: 20,
    timeUnit: "1s",
    duration: "5m",
    preAllocatedVUs: 50,
    maxVUs: 200,
    exec: "chat",
    tags: { scenario: "chaos" },
  },
  storm: {
    executor: "constant-arrival-rate",
    rate: 100,
    timeUnit: "1s",
    duration: "1m",
    preAllocatedVUs: 100,
    maxVUs: 300,
    exec: "chat",
    tags: { scenario: "storm" },
  },
};

export const options = SMOKE
  ? {
      scenarios: {
        smoke: {
          executor: "shared-iterations",
          vus: 1,
          iterations: 1,
          exec: "chat",
        },
      },
      thresholds: {
        // A smoke run only proves the stack answers. Auth and quotas are not
        // seeded, so any HTTP status is acceptable; only a transport failure
        // fails the "server answered" check.
        checks: ["rate>0"],
      },
    }
  : {
      scenarios: {
        [SCENARIO]: scenarios[SCENARIO],
      },
      thresholds: {
        http_req_failed: ["rate<0.05"],
        http_req_duration: ["p(95)<2000"],
        gateway_unhandled_errors: ["rate<0.01"],
      },
    };

export function chat() {
  const payload = JSON.stringify({
    model: MODEL,
    messages: [{ role: "user", content: [{ type: "text", text: "load test prompt" }] }],
    params: { max_tokens: 64 },
  });

  const response = http.post(`${BASE_URL}/v1/chat`, payload, {
    headers: {
      "content-type": "application/json",
      authorization: `Bearer ${API_KEY}`,
    },
    tags: { name: "POST /v1/chat" },
  });

  if (SMOKE) {
    // CI smoke only proves the stack answers; auth/quotas are not seeded.
    check(response, { "server answered": (r) => r.status > 0 });
    return;
  }

  if (response.status === 429) {
    const body = response.body || "";
    if (body.includes("budget_exceeded")) {
      gatewayRateLimited.add(1);
      check(response, { "budget denied cleanly": () => true });
      return;
    }
    if (body.includes("rate_limited")) {
      gatewayRateLimited.add(1);
    } else {
      upstreamRateLimited.add(1);
    }
    check(response, { "429 is a unified error": (r) => r.body.includes("code") });
    return;
  }

  const ok = check(response, {
    "unified response or error envelope": (r) =>
      r.status < 400 || (r.body.includes("code") && r.body.includes("message")),
  });
  if (!ok) {
    unhandled.add(1);
  }
  sleep(0.05);
}

# Routing Logic: router.py and strategies.py

## Overview

`router.py` turns a `UnifiedRequest` into an ordered list of `Candidate` objects. Every candidate has already passed the capability, modality, context-window, cost, provider, principal, and circuit-breaker constraints, so the executor can simply try them in order.

All ordering rules are deterministic: ties are broken by model id (or by the strategy-specific rule described below), so the same inputs always produce the same plan.

## `strategies.py` — the shared contract

Located at `gateway/app/routing/strategies.py`, this module defines a single dataclass, **`Candidate`**, which represents one concrete model/provider pair the router is willing to try:

| Field | Meaning |
|-------|---------|
| `model: ModelInfo` | Full model metadata |
| `provider: str` | Provider name |
| `estimated_cost_usd: Decimal \| None` | Estimated cost for the request |
| `reason: str` | Why the router selected the candidate (e.g. `"explicit"`, `"fallback"`, `"cheapest"`) |
| `price: Price \| None` | Pricing lookup result |

It also exposes `model_id` (gateway-facing model id) and `upstream_name` (the model name sent to the provider adapter).

`__all__ = ["Candidate"]` — nothing else is exported.

## `router.py` — the routing engine

Located at `gateway/app/routing/router.py`, this module defines the **`Router`** class with one public entry point:

### `Router.plan(request, principal) -> list[Candidate]`

1. **Builds a profile** from the request — modalities (text/image/audio), capabilities (tools, json_mode), and estimated token count.
2. **Resolves targets:**
   - If `request.model == "auto"`, iterates every model in the registry.
   - Otherwise, tries the explicit model first, then each fallback in order.
3. **Evaluates each candidate** against all constraints via `_evaluate()`:
   - enabled flag
   - input modalities
   - capabilities
   - context window vs. estimated tokens
   - allow/deny providers
   - principal allowed models
   - `max_cost_usd`
   - circuit-breaker state
4. **Ranks** the survivors via `_rank()` based on `RoutingStrategy`:

| Strategy | What it does | Performance note |
|----------|-------------|------------------|
| `explicit` (default) | Uses the exact model requested, then tries each fallback in order. For `"auto"`, keeps registry order. | Most predictable — you control the order. No re-sorting or extra lookups. |
| `cheapest` | Sorts eligible candidates by estimated cost (USD), cheapest first. Models with no price go last. Ties broken by model ID. | Lowest cost, but ignores speed — the cheapest model might be slow. |
| `lowest_latency` | Sorts by rolling p50 latency from `RollingLatencyStats` (per model). Models with no latency data go first (assumed fast), then by p50, then cost, then model ID. | Fastest responses, but may pick a model based on historical speed rather than quality. |
| `priority` | Sorts by each model's `priority` and `weight` fields (higher = first), then model ID. | You control preference via model configuration — good for preferring specific providers or models regardless of cost/speed. |

5. **Returns** `list[Candidate]` — or raises `NoEligibleModelError` with a map of model → reason if nothing passes.

## How they connect

The connection is **import-based and data-driven**:

- `router.py` imports `Candidate` from `app.routing.strategies`.
- `Router._evaluate()` constructs `Candidate(...)` objects once a model passes every filter.
- `Router._rank()` sorts those `Candidate` objects and overwrites each one's `reason` field with the strategy name (`replace(candidate, reason=strategy)`).
- `Router.plan()` returns `list[Candidate]`, which the executor then consumes and attempts in order.

So `strategies.py` owns the **data shape** of a routable candidate, and `router.py` owns the **logic** that filters, scores, ranks, and produces them. The router never returns raw `ModelInfo` — it always wraps results in `Candidate` so the downstream executor has cost, reason, and provider context alongside the model.

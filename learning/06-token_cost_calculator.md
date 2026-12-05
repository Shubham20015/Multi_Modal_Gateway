# Token Cost Calculator

This document summarizes how the Multi-Modal Gateway handles model routing, token estimation, and cost calculation.

---

## 1. Routing Folder — Model Registry (`gateway/app/routing/`)

### `registry_static.py`

Loads models from `config/models.yaml` and acts as the gateway's model catalog:

| Method | Purpose |
|---|---|
| `get(model)` | Resolve a model ID or alias to its `ModelInfo`; raises errors if unknown, disabled, or ambiguous |
| `list()` | Return all enabled models in configuration order |
| `filter(...)` | Return enabled models matching capability, modality, min context window, or provider |

### `config/models.yaml`

Defines each model with:

- `id` — canonical gateway-facing name
- `alias` — optional alternative name (e.g., `gpt-4o-latest` → `gpt-4o`)
- `provider` — which adapter handles it (`openai`, `anthropic`, `gemini`)
- `capabilities` — feature flags (`vision`, `tools`, `json_mode`, `streaming`)
- `input_modalities` — supported input types (`text`, `image`, `audio`)
- `context_window` — maximum context tokens
- `max_output_tokens` — maximum output tokens
- `enabled` — whether the model is active

### Routing Strategies

Defined in `gateway/app/schemas/routing.py`:

- `explicit` (default) — user picks the exact model
- `cheapest` — select by lowest cost
- `lowest_latency` — select by fastest observed latency
- `priority` — select by priority weight

---

## 2. Services Folder — Cost & Tokens (`gateway/app/services/`)

### `tokens.py` — Pre-call Token Estimation

Token counting happens before you know the real count, so it uses approximation:

| Component | What it does |
|---|---|
| `TokenBackend` (Protocol) | Pluggable interface: `count_text`, `count_image`, `count_audio` |
| `ApproximateTokenBackend` (default) | ~4 chars per token, 85 tokens per image, 25 tokens per audio second; no external dependency |
| `TiktokenBackend` (optional) | Exact tokenizer via `tiktoken` library; falls back to approximation for image/audio |
| `estimate_prompt_tokens(request)` | Counts tokens across all message parts in a `UnifiedRequest` |

### `cost.py` — Cost Calculation and Pricing

| Component | What it does |
|---|---|
| `calculate_cost(usage, price, ...)` | Computes actual USD cost from real provider `Usage` (input/output/cached tokens, images, audio) |
| `estimate_cost(request, model_info, price, ...)` | Estimates pre-call cost using approximate token counts |
| `StaticPricingTable` | Loads pricing YAML; `price_for(model_id, at)` returns the latest effective price for a model |

---

## 3. Why Actual Tokens Aren't Used Pre-Call

The system uses **two separate functions for two different stages**:

| Stage | Function | Token Source | Purpose |
|---|---|---|---|
| **Before call** | `estimate_cost()` | `tokens.py` approximation (chars/4, fixed per image) | Budget checks, routing decisions, pre-flight cost display |
| **After call** | `calculate_cost()` | Actual `Usage` parsed from provider API response | Final billing, metrics, logging |

Each provider extracts real usage from its API response:

- **OpenAI:** `prompt_tokens`, `completion_tokens`, `cached_tokens`, `reasoning_tokens`
- **Anthropic:** input/output token counts from response
- **Gemini:** token counts from response metadata

**Key point:** Actual token usage is used for final cost — estimates are only used before the call because the real count doesn't exist yet. The `AttemptEvent` interface already carries a `usage` field so actuals can flow through for metrics after completion.
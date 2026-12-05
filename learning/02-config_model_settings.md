# 02-config_model_settings.md — Gateway model registry and pricing config

## Purpose

Two static YAML config files control the gateway's **model availability** and **pricing**. They are the single source of truth for what models the gateway can route to, what modalities each supports, and how much each costs per token.

---

## Config files

| File | Location | Description |
|---|---|---|
| `gateway/config/models.yaml` | `gateway/config/models.yaml` | Model registry — lists every model the gateway knows about, its provider, supported modalities, and context window. |
| `gateway/config/pricing.yaml` | `gateway/config/pricing.yaml` | Pricing table — input/output token prices per model, with `effective_from` dates for historical accuracy. |

---

## `gateway/config/models.yaml`

### Structure

```yaml
models:
  - name: gpt-4o-mini
    provider: openai
    modalities:
      - text
    context_length: 128000
  - name: claude-3-5-sonnet-20240620
    provider: anthropic
    modalities:
      - text
    context_length: 200000
  - name: gemini-1.5-flash
    provider: gemini
    modalities:
      - text
    context_length: 1048576
```

### Fields per model entry

| Field | Type | Meaning |
|---|---|---|
| `name` | `str` | Canonical model identifier — must match what the provider adapter recognizes. |
| `provider` | `str` | Key into the provider registry (`openai`, `anthropic`, `gemini`, etc.). |
| `modalities` | `list[str]` | Modalities this model supports — e.g. `['text']`, `['text', 'image']`. The router uses this to filter out models that can't handle the request. |
| `context_length` | `int` | Maximum tokens the model can accept in a single request (prompt + completion). Used for capability-aware routing. |

### How it's used

1. **Router (`app/routing/registry_static.py`)** — reads `models.yaml` at startup and builds an ordered candidate list. Strategies (cheapest, lowest latency, capability-aware) all start from this registry.
2. **Provider registry (`app/providers/registry.py`)** — maps `model.name` → the corresponding adapter class (e.g. `OpenAIAdapter`, `AnthropicAdapter`).
3. **Admin API** — exposes the model list so operators can verify what's available without code changes.

### Why static config helps

- **Add a model without code**: Just add a YAML entry — the router picks it up on next restart.
- **Capability filtering**: The `modalities` field lets the router reject models that can't handle images, tools, or other media.
- **Version tracking**: Diff `models.yaml` across releases to see what changed.

---

## `gateway/config/pricing.yaml`

### Structure

```yaml
pricing:
  - model: gpt-4o-mini
    input_price_usd_per_1k: 0.15
    output_price_usd_per_1k: 0.60
    effective_from: "2025-01-01"
  - model: claude-3-5-sonnet-20240620
    input_price_usd_per_1k: 3.00
    output_price_usd_per_1k: 15.00
    effective_from: "2025-01-01"
```

### Fields per pricing entry

| Field | Type | Meaning |
|---|---|---|
| `model` | `str` | Model name — must match an entry in `models.yaml`. |
| `input_price_usd_per_1k` | `float` | Price per 1,000 input tokens in USD. |
| `output_price_usd_per_1k` | `float` | Price per 1,000 output tokens in USD. |
| `effective_from` | `str` (ISO date) | When this price schedule becomes active. Historical logs use the price that was active at log time. |

### How it's used

1. **Cost calculator (`app/services/cost.py`)** — looks up the model's price rows and computes:
   ```
   cost = (input_tokens / 1000) × input_price_usd_per_1k + (output_tokens / 1000) × output_price_usd_per_1k
   ```
   If the request includes image/audio tokens, those rows are also consulted.
2. **Logging** — every request log stores the `price_id` (or `effective_from`) so historical billing is accurate even if prices change later.
3. **Admin API** — operators can update prices without a code redeploy; just edit the YAML and redeploy (or hot-reload).

### Why static config helps

- **No hardcoded prices**: Changing a cent per 1K tokens doesn't require a PR or redeploy.
- **Historical accuracy**: `effective_from` lets you charge the price that was in effect when the request happened — essential for SaaS billing.
- **Auditable**: Pricing changes are YAML diffs, not opaque code changes.

---

## Config loading (`app/core/config.py`)

Both YAML files are loaded at startup using **Pydantic-settings** with YAML file support. Example simplified flow:

```python
from pydantic_settings import BaseSettings, SettingsConfigDict

class ModelsSettings(BaseSettings):
    model_registry_path: str = "gateway/config/models.yaml"

    model_config = SettingsConfigDict(env_prefix="GW_")

    # Pydantic will parse the YAML into a list of ModelConfig objects
    models: List[ModelConfig] = Field(default_factory=list)

class PricingSettings(BaseSettings):
    pricing_table_path: str = "gateway/config/pricing.yaml"

    model_config = SettingsConfigDict(env_prefix="GW_")

    pricing: List[PricingConfig] = Field(default_factory=list)

# Instantiated once at app startup (via lifespan in main.py)
settings = get_settings()  # reads gateway/config/models.yaml + pricing.yaml automatically
```

The resulting `settings.models` and `settings.pricing` lists are then injected into the router, cost service, and provider registry.

### Reloading

If you need to hot-reload configs without restarting the app, you can call `get_settings()` again or trigger a reload endpoint — the YAML files are read fresh each time.

---

## Summary

| Aspect | `models.yaml` | `pricing.yaml` |
|---|---|---|
| **What it controls** | Which models are available, their modalities, context limits | Token prices per model, effective dates |
| **Who reads it** | Router, provider registry, admin API | Cost calculator, request logger, admin API |
| **Edit impact** | New model appears in routing immediately | Prices change on next request (or reload) |
| **No-code change** | Yes — add YAML entry | Yes — update price fields |
| **Historical billing** | Not directly | Yes — via `effective_from` |

These two files let the gateway be **configuration-driven** rather than code-driven — product and ops teams can adjust models and pricing without engineer involvement.

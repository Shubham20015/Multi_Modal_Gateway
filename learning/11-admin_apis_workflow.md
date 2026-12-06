# Admin APIs Workflow

## 1. Admin sets up the gateway (one-time)

| Step | Endpoint | What it creates | Used for |
|------|----------|-----------------|----------|
| A | `POST /admin/providers` | Provider row (e.g. OpenAI, Anthropic) | Tells the gateway which upstream adapters exist |
| B | `POST /admin/credentials` | Encrypted provider API key (e.g. `sk-...`) | Gateway → upstream provider authentication |
| C | `POST /admin/models` | Model row linked to a provider | Catalog of routable models |
| D | `POST /admin/pricing` | Price row for that model | Enables the model (a model can't be enabled without a price) |
| E | `POST /admin/api-keys` | Gateway API key (`gw_...`) | Client → gateway authentication |

## 2. Client calls chat completion

The client uses the gateway API key from step E:

```
POST /chat
Authorization: Bearer gw_<prefix-from-step-E>
{
  "model": "gpt-4o",
  "messages": [...]
}
```

## What happens inside the gateway

1. **Auth** — `get_principal` verifies the `gw_...` key against the `gateway_api_keys` table (created in step E). If it's a user key, role is `user`; if admin, role is `admin`.
2. **Routing** — The router looks up the requested model in the `models` table (step C), confirms it's enabled and has a `model_pricing` row (step D), and resolves which provider it belongs to (step A).
3. **Upstream call** — The gateway fetches the encrypted provider credential (step B), decrypts it, and calls the upstream provider (OpenAI/Anthropic/etc.) with that key.
4. **Logging & cost** — The request is logged to `request_logs`, and cost is computed from the pricing row.

## So to directly answer your question

Yes, you generally generate **credentials first** (so the gateway can talk to the upstream model provider), then **api-keys** (so a client can authenticate to the gateway). You can't use the chat endpoint successfully without both, plus a model and price row:

- No credentials → gateway can't call upstream → upstream auth fails
- No API key → client gets 401 on the chat endpoint
- No model/price → router has nothing to route to (or model is disabled)

## Example sequence

```bash
# 1. Admin creates provider
curl -X POST /admin/providers -d '{"name":"openai","type":"openai","base_url":"https://api.openai.com/v1"}'

# 2. Admin stores OpenAI API key (upstream credential)
curl -X POST /admin/credentials -d '{"provider":"openai","scope":"GLOBAL","key":"sk-..."}'

# 3. Admin creates model
curl -X POST /admin/models -d '{"provider":"openai","model_name":"gpt-4o","alias":"gpt-4o","enabled":true}'

# 4. Admin adds pricing (required to enable routing)
curl -X POST /admin/pricing -d '{"model":"gpt-4o","input_price_per_1m":5,"output_price_per_1m":15}'

# 5. Admin creates a client API key (returns plaintext ONCE)
curl -X POST /admin/api-keys -d '{"name":"mobile-app","requests_per_minute":60}'
# => returns "key": "gw_live_abc123..."

# 6. Client uses it
curl -X POST /chat -H "Authorization: Bearer gw_live_abc123..." -d '{"model":"gpt-4o","messages":[...]}'
```

If you're the admin setting this up, you'd do steps 1–5 once, then distribute the API key from step 5 to your clients.
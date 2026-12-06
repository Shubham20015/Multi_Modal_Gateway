# Finding Credentials: User > Org > Global Precedence

The **user > org > global** precedence means: when the gateway needs an API key for a provider (e.g., OpenAI), it looks for credentials in this order, and stops at the first one it finds:

1. **User-level** — the calling user's own key (most specific)
2. **Org-level** — a key shared by everyone in the user's organization
3. **Global** — a platform-wide fallback key (seeded from environment variables)

## How the code does it

In `gateway/app/services/credentials.py`, `DatabaseCredentialResolver.resolve()` builds a scope list like this:

```python
scopes: list[tuple[str, str]] = []

user_id = _parse_uuid(principal.user_id)
if user_id is not None:
    scopes.append((CredentialScope.USER.value, str(user_id)))   # 1. user

org_id = _parse_uuid(principal.org_id)
if org_id is not None:
    scopes.append((CredentialScope.ORG.value, str(org_id)))     # 2. org

scopes.append((CredentialScope.GLOBAL.value, _GLOBAL_OWNER))    # 3. global
```

Then it loops and returns the **first** credential that exists:

```python
for scope, owner_id in scopes:
    credentials = await self._resolve_scope(...)
    if credentials is not None:
        return credentials
return None
```

## Concrete example

Say three people in Acme Corp use the gateway, and OpenAI credentials exist at multiple levels:

| Level | Who it applies to | Where it lives |
|-------|-------------------|----------------|
| **User** | Alice only | `ProviderCredential` where `scope = USER`, `user_id = alice-uuid` |
| **Org** | Everyone at Acme | `ProviderCredential` where `scope = ORG`, `org_id = acme-uuid` |
| **Global** | Everyone in the platform | `ProviderCredential` where `scope = GLOBAL`, `org_id IS NULL`, `user_id IS NULL` |

When **Alice** makes a request:

1. Gateway checks Alice's user key → found → **uses Alice's key**, stops.
2. If Alice has no personal key, it checks Acme's org key → found → **uses the org key**, stops.
3. If neither Alice nor Acme has a key, it checks the global key → found → **uses the global key**.

When **Bob** (also at Acme, but no personal key) makes a request:

1. Bob's user key → not found → skip.
2. Acme's org key → found → **uses the org key**, even though Alice has her own key (irrelevant — Bob is a different user).

## Why this matters

- **User override:** A power user can bring their own API key and bypass org/rate limits or use a different account.
- **Org default:** An admin can set one key for the whole team so individual users don't need to configure anything.
- **Platform fallback:** The operator seeds global keys from env vars (via `seed_platform_credentials`) so the gateway works out of the box even when no user or org has configured anything.

If no credential exists at any level, `resolve()` returns `None`, and the executor skips that candidate with reason `"credentials_missing"`.

## Related files

- `gateway/app/services/credentials.py` — `DatabaseCredentialResolver`, `resolve()`, `_resolve_scope()`, `_fetch_credential()`, `seed_platform_credentials()`
- `gateway/app/services/executor.py` — `Executor.run()` calls `self._credentials.resolve(principal, provider)` for each candidate

# 07 — Auth Dependencies (`deps_auth.py`) & Bootstrap Key

## Auth Dependencies (`deps_auth.py`)

### Purpose
`gateway/app/api/deps_auth.py` implements API-key authentication and role checks for the Gateway API (story GW-207). Clients authenticate with `Authorization: Bearer gw_...`. The module converts that header into a `Principal` object that downstream routes use to identify the caller and enforce authorization.

### Public API
| Symbol | Purpose |
|--------|---------|
| `get_principal` | Main FastAPI dependency. Resolves the caller's `Principal` from the Bearer token, or raises **401**. |
| `require_admin` | Dependency requiring `role == "admin"`; authenticated non-admins get **403**. |
| `require_user` | Dependency requiring any authenticated caller (user or admin). |
| `BOOTSTRAP_PRINCIPAL_ID` | Constant `"bootstrap-admin"` used for the break-glass bootstrap identity. |

### How `get_principal` works
1. **Parse header** — Extracts the bearer token from `Authorization: Bearer <token>`. Missing/malformed → 401.
2. **Lookup by prefix** — Uses `token[:KEY_PREFIX_LENGTH]` to find a `GatewayApiKey` row. No row found → try the bootstrap key.
3. **Verify hash** — Compares plaintext token against stored `hashed_key` using constant-time comparison. Supports three hash formats: `hmac-sha256$...`, `sha256$...`, and legacy unsalted SHA-256 hex.
4. **Revoke / expiry check** — Rejects if `key.revoked` is true or `key.expires_at` has passed.
5. **Load user + org** — Loads the `User` (must be active) and `Org` (must be active). Inactive → 401.
6. **Build `Principal`** — Role is `"admin"` if the user's role is ADMIN, else `"user"`. Carries `key_id`, `user_id`, `org_id`, `allowed_models`, `requests_per_minute`, `budget_usd`.
7. **Touch `last_used_at`** — Scheduled as a **background task** so the auth dependency never writes to the DB on the request path.

### Route usage
```python
from app.api.deps_auth import get_principal, require_admin, require_user
from app.core.interfaces import Principal

@app.get("/models")
async def list_models(principal: Principal = Depends(get_principal)):
    # any authenticated caller
    ...

@app.post("/admin/keys")
async def create_key(principal: Principal = Depends(require_admin)):
    # only admins; non-admins get 403
    ...
```

### Security properties
- No plaintext keys are compared or logged; only hashes are compared via `hmac.compare_digest`.
- Revocation, expiry, and user/org active status are all enforced.
- No DB writes occur on the request path (`last_updated_at` refresh is fire-and-forget in the background).

---

## Bootstrap Key (`BOOTSTRAP_PRINCIPAL_ID = "bootstrap-admin"`)

### The chicken-and-egg problem
On a fresh install, there are **no admin keys** in the database. To create a real admin key, someone must call an admin endpoint — but that endpoint requires authentication (`Depends(require_admin)`). With no existing token, there is no way to authenticate. The bootstrap key solves this by acting as a temporary, break-glass admin identity.

### How it works
1. **Fresh install** — Set the env var `admin_bootstrap_key` (e.g., `gw_bootstrap_abc123`). No admin keys exist in the DB yet.
2. Call an admin endpoint with `Authorization: Bearer gw_bootstrap_abc123`.
3. `_bootstrap_principal` verifies the token against the env var in constant time, then checks via `_non_bootstrap_admin_key_exists()` that no real admin key exists yet.
4. Returns `Principal(key_id="bootstrap-admin", role="admin")`, allowing the caller to create real admin API keys in the DB.
5. **Self-retires** — Once any real (non-bootstrap) admin key exists, `_non_bootstrap_admin_key_exists()` returns `True`, and the bootstrap key stops authenticating (returns 401).

### Where it's enforced
In `_bootstrap_principal`:
```python
if await _non_bootstrap_admin_key_exists(session):
    return None
```
In `get_principal`:
```python
if key.name == BOOTSTRAP_KEY_NAME and await _non_bootstrap_admin_key_exists(session):
    raise _unauthorized()
```

### Why not force-create a key first?
There is no authenticated session, user account, or email service on a fresh install to generate and deliver a first key. The bootstrap key is the **escape hatch** — the master key under the mat that lets you enter the building for the first time, after which you cut real keys and the master key stops working.

| Situation | Bootstrap key works? |
|-----------|----------------------|
| Fresh install, no admin keys in DB, env var set | ✅ Yes |
| After first real admin key created | ❌ No (401) |
| Env var `admin_bootstrap_key` not set | ❌ No |

# Missing Feature: User-Scoped Gateway API Keys

## Goal

Allow regular authenticated users to generate their own gateway API keys for chat/completion usage, while keeping models, pricing, providers, and credential management restricted to admins (or a future superadmin tier).

## Current State

| Resource | Who can create/update/delete | Dependency |
|----------|------------------------------|------------|
| Providers | Admin only | `AdminDep` (`require_admin`) |
| Models | Admin only | `AdminDep` |
| Pricing | Admin only | `AdminDep` |
| Credentials | Admin + user-scoped (own `USER` scope) | `AdminPrincipalDep` + `_can_manage()` |
| API keys | Admin only | `AdminDep` |

**Gap:** `gateway/app/api/admin/api_keys.py` uses `AdminDep` on every endpoint, so regular users cannot mint a `gw_...` key to call `/chat`. Users must ask an admin to create a key for them.

## Desired State

| Resource | Who can create/update/delete | Dependency |
|----------|------------------------------|------------|
| Providers | Admin / Superadmin only | `AdminDep` |
| Models | Admin / Superadmin only | `AdminDep` |
| Pricing | Admin / Superadmin only | `AdminDep` |
| Credentials | Admin + user-scoped (own `USER` scope) | existing |
| API keys | Admin (any) + User (own keys only) | `AdminDep` for `/admin/api-keys`, `PrincipalDep` for `/api-keys/me` |

## Files to Change

### 1. `gateway/app/api/deps.py`
- Add `UserDep = Annotated[Principal, Depends(require_user)]` (already exists as `PrincipalDep`; can alias or reuse).
- Optionally add `SuperAdminDep` if a separate superadmin role is introduced later.

### 2. `gateway/app/api/admin/api_keys.py`
- Keep existing admin router (`/admin/api-keys`) unchanged — superadmin/admin only.
- Add a new user router, e.g. `user_api_keys_router` with prefix `/api-keys`:
  - `POST /api-keys` — create a key owned by `principal.user_id`; force `user_id`/`org_id` from the principal so users cannot spoof ownership.
  - `GET /api-keys` — list only the caller's keys (filter by `user_id`).
  - `GET /api-keys/{api_key_id}` — return only if `row.user_id == principal.user_id`.
  - `POST /api-keys/{api_key_id}/revoke` — revoke only if owned by caller.
  - `POST /api-keys/{api_key_id}/rotate` — rotate only if owned by caller; return new plaintext once.
  - `DELETE /api-keys/{api_key_id}` — delete only if owned by caller.
- Reuse `ApiKeyCreate`, `ApiKeyView`, `ApiKeyCreated`, `_view`, `_created`, `_error`, `_not_found`, `audit`.

### 3. `gateway/app/main.py`
- Import the new user router.
- Mount it without admin dependency:
  ```python
  app.include_router(user_api_keys.router)   # /api-keys (any authenticated user)
  app.include_router(admin_api_keys.router)  # /admin/api-keys (admin only)
  ```

### 4. `gateway/app/db/models.py` (verify)
- Confirm `GatewayApiKey` has `user_id`, `org_id`, `revoked`, `expires_at`, `allowed_models`, `requests_per_minute`, `tokens_per_minute`, `budget_usd` — already present.

### 5. `gateway/tests/api/admin/test_api_keys.py`
- Add tests for user-scoped key creation, listing, get, revoke, rotate, delete.
- Add negative tests: user cannot list/manage another user's key; user cannot access `/admin/api-keys`.

## Acceptance Criteria

- [ ] A regular user with `Authorization: Bearer gw_<user-key>` can call `POST /api-keys` and receive a plaintext key exactly once.
- [ ] The created key is bound to `principal.user_id` and cannot be listed/revoked/rotated by other users.
- [ ] Admin endpoints under `/admin/api-keys` remain admin-only (403 for non-admins).
- [ ] Plaintext is never stored; only prefix + hash are persisted (existing behavior preserved).
- [ ] Rotation invalidates the old key and returns new plaintext once.
- [ ] Unit tests pass for both admin and user API-key flows.

## Notes

- The `master_encryption_key` remains a server-side secret; neither users nor admins generate it via API.
- Credentials (provider keys) are already user-scopable via `CredentialScope.USER`; no change needed there.
- If a formal "superadmin" tier is desired later, introduce `Role = Literal["admin", "superadmin"]` and a `require_superadmin` dependency for models/pricing/providers.
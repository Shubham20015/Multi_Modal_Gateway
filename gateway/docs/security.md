# Security hardening and operations

## Request limits and browser policy

- `MAX_REQUEST_BODY_BYTES` (default 1 MB) is enforced by
  `app/core/hardening.py`. Oversized requests get a unified `413` envelope;
  streaming responses are never buffered.
- `CORS_ALLOWED_ORIGINS` must be an explicit JSON list. Wildcards are rejected;
  leave it empty when browsers do not call the gateway directly.
- `TRUSTED_HOSTS` optionally adds Starlette's trusted-host middleware.
- Security headers (`nosniff`, `DENY` framing, `no-referrer`, restrictive CSP)
  are added to every response.

## SSRF policy

`validate_outbound_url` blocks non-HTTP schemes, embedded credentials, private,
loopback, link-local, multicast, reserved and cloud-metadata addresses
(`169.254.169.254`, `169.254.170.2`, `100.100.100.200`, `fd00:ec2::254`).
Call it before the gateway fetches any user-supplied image URL.

The check resolves DNS once; the HTTP client resolves again when connecting, so
a DNS-rebinding race remains possible. Run the service behind an egress
firewall or a forward proxy for untrusted URLs, and never expose the admin
plane to the public internet.

## Secrets in logs

- Provider errors and stored prompt bodies pass through
  `app.providers.errors.redact_text`.
- `python scripts/scan_secrets.py .` scans text files for OpenAI-shaped keys,
  gateway keys, AWS access keys, private-key blocks and bearer tokens.
  `.githooks/pre-commit` runs the scanner on staged files; enable it once per
  clone with `make hooks` (from `gateway/`).
- Run dependency scanning locally with `uv run --with pip-audit pip-audit`
  (from `gateway/`).

## Master encryption key rotation runbook

`MASTER_ENCRYPTION_KEY` accepts a comma-separated list of Fernet keys.
`MultiFernet` encrypts with the first key and tries every key when decrypting,
which is what makes rotation possible without downtime. Rotate it as follows:

1. Generate a new key:
   ```bash
   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```
2. Deploy the new key first and keep the current key second:
   ```text
   MASTER_ENCRYPTION_KEY=<new-key>,<old-key>
   ```
   New credentials are encrypted with `<new-key>`; existing rows still decrypt
   with `<old-key>`. Restart every app instance so they share the same list.
3. Run the re-encryption job (one-off script or migration task) that decrypts
   each provider credential and API-key secret with the composite key and
   writes it again, so it is encrypted with the new primary key. It must never
   log plaintext or ciphertext.
4. Verify every provider credential with
   `POST /admin/credentials/{id}/test`.
5. Remove `<old-key>` from `MASTER_ENCRYPTION_KEY`, restart, and confirm
   startup, login, admin key auth and one chat call per provider.
6. Destroy the old key in the secret store after the rollback window.

Rollback: restore the previous key list and the database snapshot taken before
step 3. Rotating `ADMIN_BOOTSTRAP_KEY` only needs a restart; it is a break-glass
credential and stops working once a real admin key exists.

## Admin audit review checklist

- Who created, rotated or deleted provider credentials in the period?
- Were any user-scope credentials granted to the wrong user or org?
- Were providers, models or prices changed outside a change window?
- Are revoked keys and disabled providers actually absent from routing?
- Do request logs contain prompts only when `STORE_PROMPTS=true`?
- Are `llm_rate_limit_degraded_total` and budget alerts explained?

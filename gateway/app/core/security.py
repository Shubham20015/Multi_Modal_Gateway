"""Gateway API-key hashing and secret-redaction helpers.

API keys are never stored in plaintext.  ``generate_api_key`` returns the
plaintext token together with a short prefix (for database lookup) and a hash.
When a server secret is supplied the hash is HMAC-SHA256; otherwise a random
salt is generated and embedded in the stored hash string.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import Any

_REDACTED = "****"
_SENSITIVE_KEY_NAMES = (
    "api_key",
    "authorization",
    "secret",
    "password",
    "token",
    "master_encryption_key",
)
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9][A-Za-z0-9_-]{2,}"),
    re.compile(r"\bgw_[A-Za-z0-9_-]{3,}"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]+"),
)


def hash_api_key(plaintext: str, secret: str) -> str:
    """Return an HMAC-SHA256 hash of ``plaintext`` keyed by ``secret``."""
    if not plaintext:
        raise ValueError("API key must not be empty.")
    if not secret:
        raise ValueError("Hash secret must not be empty.")
    digest = hmac.new(
        secret.encode("utf-8"),
        plaintext.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"hmac-sha256${digest}"


def verify_api_key(
    plaintext: str,
    stored_hash: str,
    secret: str | None = None,
) -> bool:
    """Verify a plaintext API key against a stored hash in constant time.

    ``secret`` may contain a comma-separated rotation list. Encryption uses the
    first key, while verification accepts any listed key so rotating the master
    key does not invalidate existing gateway keys.
    """
    if not plaintext or not stored_hash:
        return False
    if stored_hash.startswith("sha256$"):
        return _verify_salted_hash(plaintext, stored_hash)
    candidates = _secret_candidates(secret)
    if not candidates:
        return False
    matched = False
    for candidate in candidates:
        expected = hash_api_key(plaintext, candidate)
        matched = hmac.compare_digest(expected, stored_hash) or matched
    return matched


def generate_api_key(secret: str | None = None) -> tuple[str, str, str]:
    """Return ``(plaintext, prefix, hashed)`` for a new gateway API key.

    ``prefix`` is the first 12 characters of the token and is safe to store for
    lookup.  When ``secret`` is omitted a random salt is embedded in ``hashed``
    and verification does not need a server-wide secret.
    """
    plaintext = f"gw_{secrets.token_urlsafe(32)}"
    prefix = plaintext[:12]
    if secret is None:
        hashed = _salted_hash(plaintext)
    else:
        hashed = hash_api_key(plaintext, _secret_candidates(secret)[0])
    return plaintext, prefix, hashed


def _secret_candidates(secret: str | None) -> list[str]:
    """Return the non-empty keys in a comma-separated rotation list."""
    if not secret:
        return []
    return [item.strip() for item in secret.split(",") if item.strip()]


def _salted_hash(plaintext: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.sha256((salt + plaintext).encode("utf-8")).hexdigest()
    return f"sha256${salt}${digest}"


def _verify_salted_hash(plaintext: str, stored_hash: str) -> bool:
    try:
        scheme, salt, digest = stored_hash.split("$", 2)
    except ValueError:
        return False
    if scheme != "sha256" or not salt or not digest:
        return False
    expected = hashlib.sha256((salt + plaintext).encode("utf-8")).hexdigest()
    return hmac.compare_digest(expected, digest)


def _is_sensitive_key(key: object) -> bool:
    if not isinstance(key, str):
        return False
    normalized = key.strip().lower().replace("-", "_")
    return any(name in normalized for name in _SENSITIVE_KEY_NAMES)


def _redact_text(value: str) -> str:
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub(_REDACTED, value)
    return value


def _redact_value(value: Any, *, key: object = None) -> Any:
    if key is not None and _is_sensitive_key(key):
        return _REDACTED
    if isinstance(value, dict):
        return {
            item_key: _redact_value(item_value, key=item_key)
            for item_key, item_value in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    if isinstance(value, str):
        return _redact_text(value)
    return value


def redact_secrets(
    _logger: Any,
    _method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """structlog processor returning a redacted copy of ``event_dict``.

    Keys that look like credentials are replaced with ``****`` and string
    values matching common key formats have the matching portion redacted.
    Nested dictionaries, lists and tuples are handled recursively; the input
    is never mutated.
    """
    return {key: _redact_value(value, key=key) for key, value in event_dict.items()}

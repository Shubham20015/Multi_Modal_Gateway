"""Symmetric encryption helpers for provider credentials and other secrets.

Ciphertexts are produced with :class:`cryptography.fernet.MultiFernet`.  The
first configured key is used for encryption while every key is tried during
decryption, which allows the master key to be rotated without re-encrypting
existing records.
"""

from __future__ import annotations

from collections.abc import Sequence

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

_ENCRYPTION_KEYS = str | Sequence[str]


def _build_fernet(keys: _ENCRYPTION_KEYS) -> MultiFernet:
    """Build a ``MultiFernet`` from a list or comma-separated key string."""
    raw_keys = keys.split(",") if isinstance(keys, str) else list(keys)
    cleaned = [key.strip() for key in raw_keys]
    if not cleaned or any(not key for key in cleaned):
        raise ValueError("At least one non-empty encryption key is required.")

    fernets: list[Fernet] = []
    for key in cleaned:
        try:
            fernets.append(Fernet(key))
        except (TypeError, UnicodeError, ValueError):
            raise ValueError(
                "Invalid encryption key: expected a URL-safe base64-encoded 32-byte Fernet key."
            ) from None
    return MultiFernet(fernets)


def encrypt(plaintext: str, keys: _ENCRYPTION_KEYS) -> str:
    """Encrypt ``plaintext`` using the first key in ``keys``.

    ``keys`` may be a sequence of Fernet keys or a comma-separated string.
    """
    token = _build_fernet(keys).encrypt(plaintext.encode("utf-8"))
    return token.decode("ascii")


def decrypt(ciphertext: str, keys: _ENCRYPTION_KEYS) -> str:
    """Decrypt ``ciphertext``, trying every key in ``keys``.

    The error messages never contain the ciphertext, plaintext or key material.
    """
    fernet = _build_fernet(keys)
    try:
        token = ciphertext.encode("ascii")
    except (AttributeError, UnicodeEncodeError):
        raise ValueError("Ciphertext must be an ASCII Fernet token.") from None

    try:
        decrypted = fernet.decrypt(token)
    except InvalidToken:
        raise ValueError(
            "Failed to decrypt: invalid token or no matching encryption key."
        ) from None

    try:
        return decrypted.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("Decrypted payload is not valid UTF-8.") from None


def mask(key: str) -> str:
    """Return a display-safe fingerprint: ``****`` plus the last four chars."""
    if not key:
        return "****"
    return "****" + key[-4:]

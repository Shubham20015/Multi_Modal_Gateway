"""Tests for encryption, API-key hashing and log redaction."""

from __future__ import annotations

import copy

import pytest
from cryptography.fernet import Fernet

from app.core.crypto import decrypt, encrypt, mask
from app.core.security import (
    generate_api_key,
    hash_api_key,
    redact_secrets,
    verify_api_key,
)

SERVER_SECRET = "server-side-test-secret"


def new_key() -> str:
    return Fernet.generate_key().decode()


def test_encrypt_decrypt_round_trip() -> None:
    key = new_key()
    plaintext = "super-secret-provider-key"

    ciphertext = encrypt(plaintext, [key])

    assert ciphertext != plaintext
    assert plaintext not in ciphertext
    assert decrypt(ciphertext, [key]) == plaintext


def test_encrypt_decrypt_accepts_comma_separated_keys() -> None:
    first, second = new_key(), new_key()

    ciphertext = encrypt("value", f"{first}, {second}")

    assert decrypt(ciphertext, first) == "value"
    assert decrypt(ciphertext, f"{first},{second}") == "value"


def test_rotation_old_ciphertext_decrypts_with_new_and_old_keys() -> None:
    old_key, new_key_value = new_key(), new_key()
    ciphertext = encrypt("rotate-me", [old_key])

    assert decrypt(ciphertext, [new_key_value, old_key]) == "rotate-me"
    assert decrypt(ciphertext, f"{new_key_value},{old_key}") == "rotate-me"


def test_new_key_encrypts_after_rotation() -> None:
    old_key, new_key_value = new_key(), new_key()
    ciphertext = encrypt("fresh", [new_key_value, old_key])

    assert decrypt(ciphertext, [new_key_value]) == "fresh"
    with pytest.raises(ValueError):
        decrypt(ciphertext, [old_key])


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("abcdefghij", "****ghij"),
        ("abcd", "****abcd"),
        ("abc", "****abc"),
        ("", "****"),
    ],
)
def test_mask(key: str, expected: str) -> None:
    assert mask(key) == expected


def test_invalid_key_error_is_clear_and_does_not_leak_key() -> None:
    invalid_key = "not-a-valid-fernet-key-SECRET"

    with pytest.raises(ValueError) as excinfo:
        encrypt("payload", [invalid_key])

    message = str(excinfo.value)
    assert "Fernet" in message
    assert invalid_key not in message


@pytest.mark.parametrize("keys", [[], "", " , "])
def test_empty_key_list_is_rejected(keys: list[str] | str) -> None:
    with pytest.raises(ValueError):
        encrypt("payload", keys)


def test_decrypt_error_does_not_leak_plaintext_or_keys() -> None:
    key, other_key = new_key(), new_key()
    plaintext = "TOP-SECRET-PLAINTEXT"
    ciphertext = encrypt(plaintext, [key])

    with pytest.raises(ValueError) as excinfo:
        decrypt(ciphertext, [other_key])

    message = str(excinfo.value)
    assert plaintext not in message
    assert key not in message
    assert other_key not in message


def test_generate_api_key_with_server_secret() -> None:
    plaintext, prefix, hashed = generate_api_key(SERVER_SECRET)

    assert plaintext.startswith("gw_")
    assert prefix == plaintext[:12]
    assert hashed != plaintext
    assert plaintext not in hashed
    assert verify_api_key(plaintext, hashed, SERVER_SECRET) is True


def test_generate_api_key_without_secret_uses_salted_hash() -> None:
    plaintext, prefix, hashed = generate_api_key()

    assert plaintext.startswith("gw_")
    assert prefix == plaintext[:12]
    assert hashed != plaintext
    assert plaintext not in hashed
    assert verify_api_key(plaintext, hashed) is True


def test_composite_secret_rotates_without_invalidating_old_keys() -> None:
    old_secret = SERVER_SECRET
    new_secret = SERVER_SECRET + "-rotated"
    composite = f"{new_secret},{old_secret}"

    old_key, _, old_hash = generate_api_key(old_secret)
    new_key, _, new_hash = generate_api_key(composite)

    # Existing keys keep verifying while both keys are deployed.
    assert verify_api_key(old_key, old_hash, composite) is True
    # New keys are hashed with the primary (first) key.
    assert verify_api_key(new_key, new_hash, new_secret) is True
    # Dropping the old key invalidates keys that still depend on it.
    assert verify_api_key(old_key, old_hash, new_secret) is False
    assert verify_api_key(new_key, new_hash, old_secret) is False


def test_wrong_api_key_and_wrong_secret_are_rejected() -> None:
    plaintext, _, hashed = generate_api_key(SERVER_SECRET)

    assert verify_api_key("gw_wrong_key", hashed, SERVER_SECRET) is False
    assert verify_api_key(plaintext, hashed, "wrong-secret") is False


def test_hash_api_key_is_deterministic_and_secret_dependent() -> None:
    first = hash_api_key("gw_value", SERVER_SECRET)
    second = hash_api_key("gw_value", SERVER_SECRET)
    other = hash_api_key("gw_value", "another-secret")

    assert first == second
    assert first != other
    assert verify_api_key("gw_value", first, SERVER_SECRET) is True


def test_hash_api_key_rejects_empty_secret_without_leaking_input() -> None:
    plaintext = "gw_secret_value"

    with pytest.raises(ValueError) as excinfo:
        hash_api_key(plaintext, "")

    assert plaintext not in str(excinfo.value)


@pytest.mark.parametrize("stored_hash", ["", "garbage", "sha256$missing-digest"])
def test_verify_api_key_rejects_malformed_hashes(stored_hash: str) -> None:
    assert verify_api_key("gw_key", stored_hash, SERVER_SECRET) is False


def test_redact_top_level_secret_fields() -> None:
    event = {
        "api_key": "sk-abcdef123456",
        "Authorization": "Bearer token.abc-123",
        "PASSWORD": "hunter2",
        "master_encryption_key": "not-a-real-key",
        "user": "alice",
    }
    original = copy.deepcopy(event)

    result = redact_secrets(None, "info", event)

    assert result["api_key"] == "****"
    assert result["Authorization"] == "****"
    assert result["PASSWORD"] == "****"
    assert result["master_encryption_key"] == "****"
    assert result["user"] == "alice"
    assert event == original


def test_redact_nested_dicts_and_lists() -> None:
    event = {
        "request": {
            "headers": {"x-api-key": "sk-abcdef123456", "accept": "application/json"},
            "body": {
                "password": "hunter2",
                "items": [{"token": "abc"}, {"note": "safe"}],
            },
        },
        "keys": ["sk-abcdef123456", "plain"],
    }
    original = copy.deepcopy(event)

    result = redact_secrets(None, "info", event)

    assert result["request"]["headers"]["x-api-key"] == "****"
    assert result["request"]["headers"]["accept"] == "application/json"
    assert result["request"]["body"]["password"] == "****"
    assert result["request"]["body"]["items"][0]["token"] == "****"
    assert result["request"]["body"]["items"][1]["note"] == "safe"
    assert result["keys"][0] == "****"
    assert result["keys"][1] == "plain"
    assert event == original


def test_redact_pattern_based_strings() -> None:
    event = {
        "message": "request failed for sk-abcdef123456 using Bearer token.abc-123",
        "key_hint": "gw_abcdef1234567890",
        "safe": "nothing to see",
    }

    result = redact_secrets(None, "info", event)

    combined = result["message"] + result["key_hint"]
    assert "sk-abcdef123456" not in combined
    assert "Bearer token.abc-123" not in combined
    assert "gw_abcdef1234567890" not in combined
    assert "****" in result["message"]
    assert result["safe"] == "nothing to see"


def test_redact_handles_tuples_without_mutating_input() -> None:
    event = {"pair": ("sk-abcdef123456", {"secret": "value"})}

    result = redact_secrets(None, "info", event)

    assert result["pair"][0] == "****"
    assert result["pair"][1]["secret"] == "****"
    assert event["pair"][0] == "sk-abcdef123456"
    assert event["pair"][1]["secret"] == "value"


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "API_KEY",
        "Authorization",
        "secret",
        "password",
        "token",
        "master_encryption_key",
        "openai_api_key",
        "x-api-key",
        "client_secret",
        "access_token",
    ],
)
def test_redact_sensitive_key_names(key: str) -> None:
    result = redact_secrets(None, "info", {key: "value"})

    assert result[key] == "****"

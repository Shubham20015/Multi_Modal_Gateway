"""Tests for the Redis-backed idempotency store (GW-404)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from app.services.idempotency import IdempotencyOutcome, IdempotencyStore

TTL = 60


@dataclass
class FakeRedis:
    """Minimal async Redis double with hash storage and TTLs."""

    now: float = 0.0
    fail: bool = False
    hashes: dict[str, dict[str, str]] = field(default_factory=dict)
    expires_at: dict[str, float] = field(default_factory=dict)

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def _purge(self, key: str) -> None:
        expires = self.expires_at.get(key)
        if expires is not None and expires <= self.now:
            self.hashes.pop(key, None)
            self.expires_at.pop(key, None)

    async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
        assert numkeys == 1
        if self.fail:
            raise ConnectionError("redis down")

        key = args[0]
        self._purge(key)

        if "-- idem:begin" in script:
            body_hash, ttl = args[1], int(args[2])
            current = self.hashes.get(key)
            if current is None:
                self.hashes[key] = {
                    "body_hash": body_hash,
                    "status": "pending",
                    "response": "",
                }
                self.expires_at[key] = self.now + ttl
                return [1, ""]
            if current["body_hash"] != body_hash:
                return [3, ""]
            if current["status"] == "complete":
                return [2, current["response"]]
            return [4, ""]

        if "-- idem:complete" in script:
            body_hash, response, ttl = args[1], args[2], int(args[3])
            current = self.hashes.setdefault(key, {})
            if "body_hash" in current and current["body_hash"] != body_hash:
                return 0
            current.update(
                body_hash=body_hash,
                status="complete",
                response=response,
            )
            self.expires_at[key] = self.now + ttl
            return 1

        if "-- idem:abandon" in script:
            current = self.hashes.get(key)
            if current is not None and current.get("status") == "pending":
                del self.hashes[key]
                self.expires_at.pop(key, None)
                return 1
            return 0

        raise AssertionError(f"unexpected script: {script[:40]}")


def make_store(redis: FakeRedis | None) -> IdempotencyStore:
    return IdempotencyStore(redis, prefix="test:idem", ttl_s=TTL)


def test_disabled_store_is_a_noop() -> None:
    store = make_store(None)
    assert store.enabled is False


async def test_disabled_store_begin_returns_disabled() -> None:
    store = make_store(None)
    outcome = await store.begin("key-1", "idem-1", "hash-a")
    assert outcome == IdempotencyOutcome(state="disabled")
    await store.complete("key-1", "idem-1", "hash-a", {"id": "resp"})
    await store.abandon("key-1", "idem-1")


async def test_new_then_replay_same_body() -> None:
    redis = FakeRedis()
    store = make_store(redis)
    response = {"id": "resp-1", "output": [{"type": "text", "text": "hello"}]}

    assert (await store.begin("key-1", "idem-1", "hash-a")).state == "new"
    await store.complete("key-1", "idem-1", "hash-a", response)

    replay = await store.begin("key-1", "idem-1", "hash-a")
    assert replay.state == "replay"
    assert replay.response == response


async def test_same_key_different_body_conflicts() -> None:
    redis = FakeRedis()
    store = make_store(redis)
    await store.begin("key-1", "idem-1", "hash-a")
    await store.complete("key-1", "idem-1", "hash-a", {"id": "resp-1"})

    outcome = await store.begin("key-1", "idem-1", "hash-b")
    assert outcome.state == "conflict"
    assert outcome.response is None


async def test_duplicate_while_in_flight() -> None:
    redis = FakeRedis()
    store = make_store(redis)

    assert (await store.begin("key-1", "idem-1", "hash-a")).state == "new"
    assert (await store.begin("key-1", "idem-1", "hash-a")).state == "in_progress"


async def test_abandon_releases_pending_key() -> None:
    redis = FakeRedis()
    store = make_store(redis)

    await store.begin("key-1", "idem-1", "hash-a")
    await store.abandon("key-1", "idem-1")
    assert (await store.begin("key-1", "idem-1", "hash-a")).state == "new"


async def test_entries_expire_after_ttl() -> None:
    redis = FakeRedis()
    store = make_store(redis)

    await store.begin("key-1", "idem-1", "hash-a")
    await store.complete("key-1", "idem-1", "hash-a", {"id": "resp-1"})

    redis.advance(TTL - 1)
    assert (await store.begin("key-1", "idem-1", "hash-a")).state == "replay"

    redis.advance(2)
    assert (await store.begin("key-1", "idem-1", "hash-a")).state == "new"


async def test_pending_key_expires_after_ttl() -> None:
    redis = FakeRedis()
    store = make_store(redis)

    await store.begin("key-1", "idem-1", "hash-a")
    redis.advance(TTL + 1)
    assert (await store.begin("key-1", "idem-1", "hash-a")).state == "new"


async def test_keys_are_scoped_per_gateway_key() -> None:
    redis = FakeRedis()
    store = make_store(redis)

    assert (await store.begin("key-1", "idem-1", "hash-a")).state == "new"
    await store.complete("key-1", "idem-1", "hash-a", {"id": "resp-1"})

    # The same client-supplied key under another gateway key is independent.
    assert (await store.begin("key-2", "idem-1", "hash-a")).state == "new"


async def test_redis_outage_fails_open() -> None:
    redis = FakeRedis(fail=True)
    store = make_store(redis)

    assert (await store.begin("key-1", "idem-1", "hash-a")).state == "new"
    await store.complete("key-1", "idem-1", "hash-a", {"id": "resp-1"})
    await store.abandon("key-1", "idem-1")


async def test_malformed_replay_payload_returns_none() -> None:
    redis = FakeRedis()
    store = make_store(redis)
    await store.begin("key-1", "idem-1", "hash-a")
    await store.complete("key-1", "idem-1", "hash-a", {"id": "resp-1"})
    redis.hashes["test:idem:key-1:idem-1"]["response"] = "not-json"

    outcome = await store.begin("key-1", "idem-1", "hash-a")
    assert outcome.state == "replay"
    assert outcome.response is None


async def test_complete_does_not_overwrite_conflicting_body() -> None:
    redis = FakeRedis()
    store = make_store(redis)
    await store.begin("key-1", "idem-1", "hash-a")

    await store.complete("key-1", "idem-1", "hash-b", {"id": "other"})
    assert json.loads(redis.hashes["test:idem:key-1:idem-1"]["response"] or "{}") != {"id": "other"}

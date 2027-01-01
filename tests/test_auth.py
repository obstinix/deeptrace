"""
tests/test_auth.py

Unit tests for DeepTrace API key management, database operations,
tier restrictions, and in-memory rate limit fallbacks.
"""
from types import SimpleNamespace

import api.auth.keys as key_store
import api.auth.ratelimit as rl
import pytest
from api.auth.tiers import get_tier


@pytest.fixture(autouse=True)
async def setup_test_db(tmp_path, monkeypatch):
    """A clean database for every test, and a Redis that is down without a connection timeout."""
    def down():
        raise ConnectionError("no Redis in tests")

    monkeypatch.setattr(key_store, "DB_PATH", str(tmp_path / "keys.db"))
    monkeypatch.setattr(rl, "_r", down)
    monkeypatch.setattr(rl, "_silent_until", 0.0)
    await key_store.init_db()


@pytest.mark.anyio
async def test_key_lifecycle():
    """Tests creating, listing, validating, and revoking API keys."""
    # 1. Create Key
    key_info = await key_store.create_key(name="test-key", tier="free", notes="Unit test key")
    assert "raw_key" in key_info
    assert key_info["tier"] == "free"

    raw_key = key_info["raw_key"]
    key_id = key_info["id"]

    # 2. Validate Key
    record = await key_store.validate_raw_key(raw_key)
    assert record is not None
    assert record["id"] == key_id
    assert record["name"] == "test-key"
    assert record["tier"] == "free"

    # 3. List Keys
    keys = await key_store.list_keys()
    assert len(keys) >= 1
    assert any(k["id"] == key_id for k in keys)

    # 4. Revoke Key
    ok = await key_store.revoke_key(key_id)
    assert ok is True

    # 5. Confirm Revoked
    record_after = await key_store.validate_raw_key(raw_key)
    assert record_after is None

@pytest.mark.anyio
async def test_rate_limiting_fallback(monkeypatch):
    """Tests that rate limiter falls back gracefully to in-memory limits when Redis is down."""
    # Reset in-memory counter state
    rl._IN_MEMORY_LIMITS.clear()
    # The limiter counts per clock minute, so the clock must not move during the test
    monkeypatch.setattr(rl, "time", SimpleNamespace(time=lambda: 1_000_000.0, monotonic=lambda: 0.0))

    key_id = "test-client-id"

    # 1. Run 3 requests under a limit of 5
    for i in range(3):
        state = rl.check_and_increment(
            key_id=key_id,
            requests_per_minute=5,
            requests_per_hour=100,
            requests_per_day=500,
        )
        assert state["minute"]["used"] == i + 1
        assert state["minute"]["limit"] == 5

    # 2. Trigger 2 more to hit limit
    rl.check_and_increment(key_id, 5, 100, 500)
    rl.check_and_increment(key_id, 5, 100, 500)

    # 3. Assert next one raises RateLimitExceeded
    with pytest.raises(rl.RateLimitExceeded) as exc_info:
        rl.check_and_increment(key_id, 5, 100, 500)

    assert exc_info.value.window == "minute"
    assert exc_info.value.limit == 5

@pytest.mark.anyio
async def test_tier_resolutions():
    """Tests tier retrieval and capability gating properties."""
    free_tier = get_tier("free")
    assert free_tier.name == "free"
    assert free_tier.requests_per_minute == 10
    assert free_tier.can_submit_video is True
    assert free_tier.can_use_ensemble is False

    pro_tier = get_tier("pro")
    assert pro_tier.name == "pro"
    assert pro_tier.requests_per_minute == 60
    assert pro_tier.can_use_ensemble is True

    admin_tier = get_tier("admin")
    assert admin_tier.name == "admin"
    assert admin_tier.can_manage_keys is True


def test_a_redis_that_is_down_is_not_asked_every_time(monkeypatch):
    asked = []

    def down():
        asked.append(1)
        raise ConnectionError

    monkeypatch.setattr(rl, "_r", down)
    for _ in range(5):
        rl.check_and_increment("quiet-key", 100, 1000, 10000)
        assert rl.get_cached_key_id("dt_x") is None
    assert len(asked) == 1
    monkeypatch.setattr(rl, "_silent_until", 0.0)
    rl.get_cached_key_id("dt_x")
    assert len(asked) == 2

"""
api/auth/ratelimit.py

Redis-backed token-bucket rate limiter for DeepTrace API keys.

Uses a sliding-window counter per (key_id, window) — simpler than a
true token bucket but sufficient for API rate limiting at this scale.
Three windows are checked independently: per-minute, per-hour, per-day.

All rate limit keys are prefixed "dt:rl:" and expire automatically.

Auth cache: bcrypt is slow (~100ms). We cache validated key IDs in Redis
for 60 seconds so each key only pays the bcrypt cost once per minute.

Keys:
  dt:rl:{key_id}:min:{epoch_minute}    TTL: 120s
  dt:rl:{key_id}:hour:{epoch_hour}     TTL: 7200s
  dt:rl:{key_id}:day:{epoch_day}       TTL: 172800s
  dt:auth:cache:{key_prefix}:{suffix}  TTL: 60s   (bcrypt result cache)
"""
from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from typing import TypeVar

import redis
from worker.redis_url import broker_url, with_database

T = TypeVar("T")

REDIS_URL = broker_url()

_AUTH_REDIS_URL = with_database(REDIS_URL, 2)


RETRY_REDIS_SECONDS = 15.0
_silent_until = 0.0


def _r() -> redis.Redis:
    return redis.Redis.from_url(_AUTH_REDIS_URL, decode_responses=True, socket_connect_timeout=1, socket_timeout=2)


def _ask(work: Callable[[redis.Redis], T], otherwise: T) -> T:
    global _silent_until
    if time.monotonic() < _silent_until:
        return otherwise
    try:
        return work(_r())
    except (redis.RedisError, ConnectionError):
        _silent_until = time.monotonic() + RETRY_REDIS_SECONDS
        return otherwise


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------

class RateLimitExceeded(Exception):
    def __init__(self, window: str, limit: int, reset_in: int):
        self.window   = window    # "minute" | "hour" | "day"
        self.limit    = limit
        self.reset_in = reset_in  # seconds until window resets
        super().__init__(f"Rate limit exceeded ({window}: {limit} req)")


_IN_MEMORY_LIMITS = {}  # key: count


def check_and_increment(
    key_id:              str,
    requests_per_minute: int,
    requests_per_hour:   int,
    requests_per_day:    int,
) -> dict:
    """
    Check all three rate limit windows and increment counters atomically.
    Falls back gracefully to an in-memory dictionary if Redis is down.

    Returns a dict of current window counts (for response headers).
    Raises RateLimitExceeded if any window is exceeded.
    """
    now         = time.time()
    epoch_min   = int(now // 60)
    epoch_hour  = int(now // 3600)
    epoch_day   = int(now // 86400)

    k_min  = f"dt:rl:{key_id}:min:{epoch_min}"
    k_hour = f"dt:rl:{key_id}:hour:{epoch_hour}"
    k_day  = f"dt:rl:{key_id}:day:{epoch_day}"

    names = (k_min, k_hour, k_day)
    counted = _ask(lambda client: [int(value or 0) for value in client.mget(names)], None)
    use_redis = counted is not None
    cur_min, cur_hour, cur_day = counted if use_redis else [_IN_MEMORY_LIMITS.get(name, 0) for name in names]

    # Check before incrementing
    if cur_min >= requests_per_minute:
        reset_in = 60 - int(now % 60)
        raise RateLimitExceeded("minute", requests_per_minute, reset_in)
    if cur_hour >= requests_per_hour:
        reset_in = 3600 - int(now % 3600)
        raise RateLimitExceeded("hour", requests_per_hour, reset_in)
    if cur_day >= requests_per_day:
        reset_in = 86400 - int(now % 86400)
        raise RateLimitExceeded("day", requests_per_day, reset_in)

    def count(client: redis.Redis) -> None:
        pipe = client.pipeline()
        for name, seconds in zip(names, (120, 7_200, 172_800)):
            pipe.incr(name)
            pipe.expire(name, seconds)
        pipe.execute()

    if use_redis:
        _ask(count, None)
    else:
        # Save in-memory
        _IN_MEMORY_LIMITS[k_min] = cur_min + 1
        _IN_MEMORY_LIMITS[k_hour] = cur_hour + 1
        _IN_MEMORY_LIMITS[k_day] = cur_day + 1

        # Simple cleanup of old keys to avoid memory leak
        cutoff = now - 172800
        for k in list(_IN_MEMORY_LIMITS.keys()):
            try:
                parts = k.split(":")
                if len(parts) >= 5:
                    window = parts[3]
                    epoch = int(parts[4])
                    if window == "min" and epoch < int(cutoff // 60):
                        _IN_MEMORY_LIMITS.pop(k, None)
                    elif window == "hour" and epoch < int(cutoff // 3600):
                        _IN_MEMORY_LIMITS.pop(k, None)
                    elif window == "day" and epoch < int(cutoff // 86400):
                        _IN_MEMORY_LIMITS.pop(k, None)
            except Exception:
                pass

    return {
        "minute":  {"used": cur_min  + 1, "limit": requests_per_minute,
                    "reset_in": 60 - int(now % 60)},
        "hour":    {"used": cur_hour + 1, "limit": requests_per_hour,
                    "reset_in": 3600 - int(now % 3600)},
        "day":     {"used": cur_day  + 1, "limit": requests_per_day,
                    "reset_in": 86400 - int(now % 86400)},
    }


# ---------------------------------------------------------------------------
# Auth cache
# ---------------------------------------------------------------------------

def _cache_key(raw_key: str) -> str:
    """Hash the raw key for cache storage — never store the key itself."""
    h = hashlib.sha256(raw_key.encode()).hexdigest()
    return f"dt:auth:cache:{h}"


def get_cached_key_id(raw_key: str) -> str | None:
    return _ask(lambda client: client.get(_cache_key(raw_key)), None)


def cache_key_id(raw_key: str, key_id: str, ttl: int = 60) -> None:
    _ask(lambda client: client.set(_cache_key(raw_key), key_id, ex=ttl), None)


def invalidate_cached_key(raw_key: str) -> None:
    _ask(lambda client: client.delete(_cache_key(raw_key)), None)

"""Atomic fixed-window limits shared by every API process."""

import hashlib
from functools import lru_cache

from fastapi import HTTPException
from redis import Redis
from redis.exceptions import RedisError

from app.core.config import get_settings

_SCRIPT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
return {count, redis.call('TTL', KEYS[1])}
"""


@lru_cache
def get_redis() -> Redis:
    return Redis.from_url(
        get_settings().redis_url,
        socket_timeout=3,
        socket_connect_timeout=3,
        health_check_interval=30,
        decode_responses=True,
    )


def enforce_rate_limit(key: str, limit: int, window_seconds: int = 60) -> None:
    digest = hashlib.sha256(key.encode()).hexdigest()
    try:
        count, ttl = get_redis().eval(_SCRIPT, 1, f"deepscene:rate:{digest}", window_seconds)
    except RedisError as exc:
        raise HTTPException(status_code=503, detail="Rate-limit service unavailable") from exc
    if count > limit:
        raise HTTPException(
            status_code=429,
            detail="Too many requests",
            headers={"Retry-After": str(max(1, ttl))},
        )

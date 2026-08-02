"""
Pluggable caching layer for pricing results.

Pricing requests are pure functions of their parameters, so identical
requests can be served from cache instead of recomputed -- this matters most
for Monte Carlo, where 50k+ path simulations are the expensive path.
"""
from __future__ import annotations

import json
import os
import time
from typing import Protocol


class CacheBackend(Protocol):
    def get(self, key: str) -> dict | None: ...
    def set(self, key: str, value: dict, ttl_seconds: int) -> None: ...


class InMemoryCache:
    """Simple TTL cache. Used in tests and as a fallback if Redis is unreachable."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[float, dict]] = {}

    def get(self, key: str) -> dict | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            del self._store[key]
            return None
        return value

    def set(self, key: str, value: dict, ttl_seconds: int) -> None:
        self._store[key] = (time.monotonic() + ttl_seconds, value)


class RedisCache:
    """Thin wrapper around redis-py. Import is deferred so the package is
    only required when this backend is actually selected."""

    def __init__(self, url: str) -> None:
        import redis  # local import: keeps redis optional for in-memory mode

        self._client = redis.Redis.from_url(url, decode_responses=True)

    def get(self, key: str) -> dict | None:
        raw = self._client.get(key)
        return json.loads(raw) if raw else None

    def set(self, key: str, value: dict, ttl_seconds: int) -> None:
        self._client.set(key, json.dumps(value), ex=ttl_seconds)


def build_cache_from_env() -> CacheBackend:
    """Selects the cache backend based on CACHE_BACKEND / REDIS_URL env vars,
    falling back to in-memory if Redis is configured but unreachable so the
    API degrades gracefully instead of failing every request."""
    backend = os.environ.get("CACHE_BACKEND", "memory")
    if backend == "redis":
        url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        try:
            cache = RedisCache(url)
            cache._client.ping()
            return cache
        except Exception:
            return InMemoryCache()
    return InMemoryCache()


def cache_key(prefix: str, params: dict) -> str:
    return f"{prefix}:{json.dumps(params, sort_keys=True)}"

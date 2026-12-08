import json
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Tuple

import redis
import redis.asyncio as aioredis


_sync_client: Optional[redis.Redis] = None
_async_clients_by_loop: dict = {}
_client_lock = threading.Lock()
_test_sync_override: Optional[Any] = None
_test_async_override: Optional[Any] = None


class BoundedInMemoryTTL:
    """Thread-safe bounded LRU+TTL fallback cache used only when Redis is disabled/unreachable."""

    def __init__(self, maxsize: int = 512):
        self.maxsize = max(16, int(maxsize))
        self._store: OrderedDict[str, Tuple[Any, Optional[float]]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        now = time.time()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            val, exp = item
            if exp is not None and exp < now:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return val

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        exp = (time.time() + ttl_seconds) if (ttl_seconds and ttl_seconds > 0) else None
        with self._lock:
            self._store[key] = (value, exp)
            self._store.move_to_end(key)
            while len(self._store) > self.maxsize:
                self._store.popitem(last=False)

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)


_fallback_cache = BoundedInMemoryTTL(maxsize=1024)


def get_redis_url() -> str:
    return (os.getenv("REDIS_URL") or "").strip()


def set_redis_clients_for_tests(
    sync_client: Optional[Any] = None,
    async_client: Optional[Any] = None,
) -> None:
    """Allows pytest suites to inject fakeredis sync/async clients cleanly."""
    global _test_sync_override, _test_async_override
    _test_sync_override = sync_client
    _test_async_override = async_client


def reset_redis_clients() -> None:
    global _sync_client
    with _client_lock:
        _sync_client = None
        _async_clients_by_loop.clear()


def _redis_kwargs(url: str) -> dict:
    kwargs: dict = {
        "decode_responses": True,
        "socket_connect_timeout": 3,
        "socket_timeout": 5,
    }
    if url.startswith("rediss://"):
        cert_reqs = (os.getenv("REDIS_SSL_CERT_REQS") or "none").strip().lower()
        if cert_reqs == "none":
            kwargs["ssl_cert_reqs"] = None
    return kwargs


def get_sync_redis() -> Optional[Any]:
    global _sync_client
    if _test_sync_override is not None:
        return _test_sync_override
    url = get_redis_url()
    if not url:
        return None
    if _sync_client is None:
        with _client_lock:
            if _sync_client is None:
                _sync_client = redis.Redis.from_url(url, **_redis_kwargs(url))
    return _sync_client


def get_async_redis() -> Optional[Any]:
    import asyncio

    if _test_async_override is not None:
        return _test_async_override
    url = get_redis_url()
    if not url:
        return None
    try:
        loop_key = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_key = 0
    client = _async_clients_by_loop.get(loop_key)
    if client is None:
        with _client_lock:
            client = _async_clients_by_loop.get(loop_key)
            if client is None:
                client = aioredis.Redis.from_url(url, **_redis_kwargs(url))
                _async_clients_by_loop[loop_key] = client
    return client


def redis_get_json(key: str) -> Optional[Any]:
    client = get_sync_redis()
    if client is not None:
        try:
            raw = client.get(key)
            if raw is not None:
                return json.loads(raw)
            return None
        except Exception:
            pass
    return _fallback_cache.get(key)


def redis_set_json(key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
    payload = json.dumps(value)
    client = get_sync_redis()
    if client is not None:
        try:
            if ttl_seconds and ttl_seconds > 0:
                client.set(key, payload, ex=int(ttl_seconds))
            else:
                client.set(key, payload)
            return
        except Exception:
            pass
    _fallback_cache.set(key, value, ttl_seconds=ttl_seconds)


def redis_delete_key(key: str) -> None:
    client = get_sync_redis()
    if client is not None:
        try:
            client.delete(key)
        except Exception:
            pass
    _fallback_cache.delete(key)


def publish_job_event_sync(job_id: str, event: dict) -> None:
    """Publishes job progress/completion event on Redis Pub/Sub channel job_events:{job_id}."""
    client = get_sync_redis()
    if client is None:
        return
    try:
        client.publish(f"job_events:{job_id}", json.dumps(event))
    except Exception:
        pass


async def publish_job_event_async(job_id: str, event: dict) -> None:
    """Async helper to publish job progress/completion event to Redis Pub/Sub."""
    client = get_async_redis()
    if client is None:
        return
    try:
        await client.publish(f"job_events:{job_id}", json.dumps(event))
    except Exception:
        pass

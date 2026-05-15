"""Optional Redis backend.

Strategy:

- Payloads live in a Redis hash (`semcache:entry:<key>` → JSON). TTLs are
  enforced via `PEXPIREAT`.
- Embeddings live in a NumPy mirror inside the process. On startup we scan
  Redis for existing entries and re-build the mirror. This keeps lookups
  sub-millisecond while still surviving process restarts.
- Invalidation is a SCAN + DEL by prefix / tag / system_hash / model.

We deliberately avoid RedisVL / Redis Stack for v0 — they add dependencies
and the in-process NumPy mirror is fast enough at the spec's target scale.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from ..logging import get_logger
from ..models import CachedEntry
from .backend import CacheBackend, LookupResult
from .memory import InMemoryBackend

if TYPE_CHECKING:
    pass

log = get_logger(__name__)
_KEY_PREFIX = "semcache:entry:"


class RedisBackend(CacheBackend):  # pragma: no cover — requires real Redis
    """Redis-backed cache. The vector mirror is an `InMemoryBackend` sibling."""

    def __init__(self, *, url: str, capacity: int = 100_000):
        try:
            import redis.asyncio as redis
        except ImportError as exc:
            raise ImportError(
                "RedisBackend requires the `[redis]` extra; install with `pip install .[redis]`."
            ) from exc

        self._redis = redis.from_url(url, decode_responses=True)
        self._mirror = InMemoryBackend(capacity=capacity)
        self._loaded = False

    async def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        async for key in self._redis.scan_iter(f"{_KEY_PREFIX}*"):
            raw = await self._redis.get(key)
            if raw is None:
                continue
            try:
                entry = CachedEntry.model_validate_json(raw)
            except Exception:
                continue
            await self._mirror.insert(entry)
        self._loaded = True

    async def lookup(
        self,
        *,
        cache_key: str,
        embedding: list[float],
        system_prompt_hash: str,
        model: str,
        similarity_threshold: float,
    ) -> LookupResult:
        await self._ensure_loaded()
        return await self._mirror.lookup(
            cache_key=cache_key,
            embedding=embedding,
            system_prompt_hash=system_prompt_hash,
            model=model,
            similarity_threshold=similarity_threshold,
        )

    async def insert(self, entry: CachedEntry) -> None:
        await self._mirror.insert(entry)
        ttl_seconds = max(1, int((entry.expires_at - datetime.now(UTC)).total_seconds()))
        await self._redis.set(
            f"{_KEY_PREFIX}{entry.cache_key}",
            entry.model_dump_json(),
            ex=ttl_seconds,
        )

    async def invalidate(
        self,
        *,
        prefix: str | None = None,
        tag: str | None = None,
        system_prompt_hash: str | None = None,
        model: str | None = None,
    ) -> int:
        n = await self._mirror.invalidate(
            prefix=prefix, tag=tag, system_prompt_hash=system_prompt_hash, model=model
        )
        # Mirror is the truth for what we know about; Redis is best-effort.
        async for key in self._redis.scan_iter(f"{_KEY_PREFIX}{prefix or ''}*"):
            raw = await self._redis.get(key)
            if raw is None:
                continue
            try:
                entry = CachedEntry.model_validate_json(raw)
            except Exception:
                continue
            if tag is not None and tag not in entry.tags:
                continue
            if system_prompt_hash is not None and entry.system_prompt_hash != system_prompt_hash:
                continue
            if model is not None and entry.model != model:
                continue
            await self._redis.delete(key)
        return n

    async def expire_now(self) -> int:
        # Redis handles expiry; we only sweep the mirror.
        return await self._mirror.expire_now()

    async def size(self) -> int:
        return await self._mirror.size()

    async def aclose(self) -> None:
        await self._redis.aclose()

"""Cache backend ABC.

Two implementations ship:

- `InMemoryBackend` — default, NumPy + dict, no extra deps. Suitable for a
  single process and small/medium working sets (≤ 10K entries by default).
- `RedisBackend` (optional, via `[redis]` extra) — uses plain Redis hashes
  for payload storage and a NumPy in-memory mirror for vector search. We
  deliberately avoid RedisVL: it adds heavy deps and the vector index is
  rebuilt on startup anyway. The mirror is repopulated from Redis at boot.

Both implementations are async at the interface level so callers don't have
to care; the in-memory one runs synchronously under the hood.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..models import CachedEntry


@dataclass(slots=True, frozen=True)
class LookupResult:
    entry: CachedEntry | None
    similarity: float = 0.0
    is_exact: bool = False


class CacheBackend(ABC):
    """Async cache surface. Implementations may be sync internally."""

    @abstractmethod
    async def lookup(
        self,
        *,
        cache_key: str,
        embedding: list[float],
        system_prompt_hash: str,
        model: str,
        similarity_threshold: float,
    ) -> LookupResult:  # pragma: no cover
        ...

    @abstractmethod
    async def insert(self, entry: CachedEntry) -> None:  # pragma: no cover
        ...

    @abstractmethod
    async def invalidate(
        self,
        *,
        prefix: str | None = None,
        tag: str | None = None,
        system_prompt_hash: str | None = None,
        model: str | None = None,
    ) -> int:  # pragma: no cover
        ...

    @abstractmethod
    async def expire_now(self) -> int:  # pragma: no cover
        """Sweep expired entries; return how many were removed."""

    @abstractmethod
    async def size(self) -> int:  # pragma: no cover
        ...

    @abstractmethod
    async def aclose(self) -> None:  # pragma: no cover
        ...

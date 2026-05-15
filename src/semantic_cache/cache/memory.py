"""In-memory backend: dict + NumPy cosine. Default and dependency-free.

We keep a parallel `np.ndarray` of embeddings so lookup is `O(N)` NumPy dot
product rather than per-entry Python iteration. For the default capacity of
10K entries and 1536-dim embeddings, lookup is well below 1ms on commodity
hardware.

Eviction is FIFO once capacity is reached. The expiration sweep removes
entries whose `expires_at` is in the past.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ..models import CachedEntry
from .backend import CacheBackend, LookupResult


class InMemoryBackend(CacheBackend):
    def __init__(self, *, capacity: int = 10_000, persistence_path: Path | None = None):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._entries: OrderedDict[str, CachedEntry] = OrderedDict()
        self._matrix: np.ndarray | None = None
        self._ids: list[str] = []
        self._lock = asyncio.Lock()
        self._persistence_path = persistence_path
        self._load_persisted()

    async def lookup(
        self,
        *,
        cache_key: str,
        embedding: list[float],
        system_prompt_hash: str,
        model: str,
        similarity_threshold: float,
    ) -> LookupResult:
        async with self._lock:
            now = datetime.now(UTC)
            # Exact-key path first — cheap and avoids the cosine pass entirely.
            exact = self._entries.get(cache_key)
            if exact is not None and exact.expires_at > now:
                # Re-prioritize in the OrderedDict to act like recently-used.
                self._entries.move_to_end(cache_key)
                return LookupResult(entry=exact, similarity=1.0, is_exact=True)

            if self._matrix is None or not embedding:
                return LookupResult(entry=None)

            q = _normalize(np.asarray(embedding, dtype=np.float64))
            sims = self._matrix @ q
            # Constrain to entries with matching system_prompt_hash + model;
            # everything else is a different semantic context.
            best_idx = -1
            best_sim = -2.0
            for i, eid in enumerate(self._ids):
                e = self._entries.get(eid)
                if e is None:
                    continue
                if e.expires_at <= now:
                    continue
                if e.system_prompt_hash != system_prompt_hash:
                    continue
                if e.model != model:
                    continue
                s = float(sims[i])
                if s > best_sim:
                    best_sim = s
                    best_idx = i
            if best_idx == -1:
                return LookupResult(entry=None)
            if best_sim < similarity_threshold:
                # Surface as a "near miss" via similarity in the result; caller
                # can choose to log it for tuning. Entry is None → caller treats
                # as a miss but knows the closest neighbor's score.
                return LookupResult(
                    entry=None,
                    similarity=best_sim,
                    is_exact=False,
                )
            best_entry = self._entries[self._ids[best_idx]]
            self._entries.move_to_end(best_entry.cache_key)
            return LookupResult(entry=best_entry, similarity=best_sim, is_exact=False)

    async def insert(self, entry: CachedEntry) -> None:
        async with self._lock:
            if entry.cache_key in self._entries:
                # Replace in place; keep MRU order.
                self._entries[entry.cache_key] = entry
                self._entries.move_to_end(entry.cache_key)
            else:
                self._entries[entry.cache_key] = entry
                while len(self._entries) > self._capacity:
                    self._entries.popitem(last=False)
            self._rebuild_matrix()
            self._persist_if_configured()

    async def invalidate(
        self,
        *,
        prefix: str | None = None,
        tag: str | None = None,
        system_prompt_hash: str | None = None,
        model: str | None = None,
    ) -> int:
        async with self._lock:
            keys_to_delete = []
            for key, entry in self._entries.items():
                if prefix is not None and not key.startswith(prefix):
                    continue
                if tag is not None and tag not in entry.tags:
                    continue
                if system_prompt_hash is not None and entry.system_prompt_hash != system_prompt_hash:
                    continue
                if model is not None and entry.model != model:
                    continue
                # If no filters are passed, this would be a wholesale wipe.
                # We reject that by requiring at least one filter.
                if all(
                    f is None for f in (prefix, tag, system_prompt_hash, model)
                ):
                    return 0
                keys_to_delete.append(key)
            for k in keys_to_delete:
                self._entries.pop(k, None)
            self._rebuild_matrix()
            self._persist_if_configured()
            return len(keys_to_delete)

    async def expire_now(self) -> int:
        async with self._lock:
            now = datetime.now(UTC)
            expired = [k for k, e in self._entries.items() if e.expires_at <= now]
            for k in expired:
                self._entries.pop(k, None)
            self._rebuild_matrix()
            self._persist_if_configured()
            return len(expired)

    async def size(self) -> int:
        return len(self._entries)

    async def aclose(self) -> None:
        return None

    def _rebuild_matrix(self) -> None:
        if not self._entries:
            self._matrix = None
            self._ids = []
            return
        rows: list[list[float]] = []
        ids: list[str] = []
        for eid, e in self._entries.items():
            if not e.embedding:
                continue
            rows.append(e.embedding)
            ids.append(eid)
        if not rows:
            self._matrix = None
            self._ids = []
            return
        arr = np.asarray(rows, dtype=np.float64)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        self._matrix = arr / norms
        self._ids = ids

    def _persist_if_configured(self) -> None:
        if self._persistence_path is None:
            return
        import json

        self._persistence_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "entries": [e.model_dump(mode="json") for e in self._entries.values()],
        }
        self._persistence_path.write_text(json.dumps(payload), encoding="utf-8")

    def _load_persisted(self) -> None:
        if self._persistence_path is None or not self._persistence_path.exists():
            return
        import json

        try:
            data = json.loads(self._persistence_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        for raw in data.get("entries", []):
            entry = CachedEntry.model_validate(raw)
            self._entries[entry.cache_key] = entry
        self._rebuild_matrix()


def _normalize(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec)) or 1.0
    return vec / n

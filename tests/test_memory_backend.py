from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from semantic_cache.cache import InMemoryBackend
from semantic_cache.models import (
    CachedEntry,
    ChatCompletionChoice,
    ChatCompletionResponse,
    ChatMessage,
    Role,
)


def _entry(
    *,
    key: str = "sem:abc",
    embedding: list[float] | None = None,
    system_hash: str = "no-system",
    model: str = "gpt-4o-mini",
    ttl_s: int = 300,
    tags: list[str] | None = None,
) -> CachedEntry:
    return CachedEntry(
        cache_key=key,
        fingerprint="ping",
        embedding=embedding or [1.0, 0.0, 0.0],
        system_prompt_hash=system_hash,
        model=model,
        response=ChatCompletionResponse(
            id="resp",
            created=0,
            model=model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role=Role.ASSISTANT, content="pong"),
                    finish_reason="stop",
                )
            ],
        ),
        expires_at=datetime.now(UTC) + timedelta(seconds=ttl_s),
        tags=tags or [],
    )


@pytest.mark.asyncio
async def test_insert_and_exact_lookup() -> None:
    b = InMemoryBackend(capacity=8)
    await b.insert(_entry(key="sem:k1"))
    res = await b.lookup(
        cache_key="sem:k1",
        embedding=[1.0, 0.0, 0.0],
        system_prompt_hash="no-system",
        model="gpt-4o-mini",
        similarity_threshold=0.9,
    )
    assert res.entry is not None
    assert res.is_exact is True
    assert res.similarity == 1.0


@pytest.mark.asyncio
async def test_similarity_lookup_above_threshold() -> None:
    b = InMemoryBackend(capacity=8)
    await b.insert(_entry(key="sem:k1", embedding=[1.0, 0.0, 0.0]))
    # Slightly perturbed query — still highly similar.
    res = await b.lookup(
        cache_key="sem:k-other",
        embedding=[0.99, 0.01, 0.0],
        system_prompt_hash="no-system",
        model="gpt-4o-mini",
        similarity_threshold=0.9,
    )
    assert res.entry is not None
    assert res.is_exact is False
    assert res.similarity > 0.99


@pytest.mark.asyncio
async def test_similarity_lookup_below_threshold_reports_near_miss() -> None:
    b = InMemoryBackend(capacity=8)
    await b.insert(_entry(key="sem:k1", embedding=[1.0, 0.0, 0.0]))
    res = await b.lookup(
        cache_key="sem:k-other",
        embedding=[0.5, 0.5, 0.0],
        system_prompt_hash="no-system",
        model="gpt-4o-mini",
        similarity_threshold=0.95,
    )
    assert res.entry is None
    assert 0.0 < res.similarity < 0.95


@pytest.mark.asyncio
async def test_lookup_filters_on_system_hash_and_model() -> None:
    b = InMemoryBackend(capacity=8)
    await b.insert(_entry(key="sem:k1", system_hash="hash-A", model="gpt-4o-mini"))
    res = await b.lookup(
        cache_key="sem:k-other",
        embedding=[1.0, 0.0, 0.0],
        system_prompt_hash="hash-B",  # different
        model="gpt-4o-mini",
        similarity_threshold=0.5,
    )
    assert res.entry is None


@pytest.mark.asyncio
async def test_expired_entries_are_invisible() -> None:
    b = InMemoryBackend(capacity=8)
    e = _entry(key="sem:expired", ttl_s=-5)  # already expired
    await b.insert(e)
    res = await b.lookup(
        cache_key="sem:expired",
        embedding=[1.0, 0.0, 0.0],
        system_prompt_hash="no-system",
        model="gpt-4o-mini",
        similarity_threshold=0.5,
    )
    assert res.entry is None


@pytest.mark.asyncio
async def test_capacity_evicts_fifo() -> None:
    b = InMemoryBackend(capacity=2)
    await b.insert(_entry(key="sem:a", embedding=[1.0, 0.0]))
    await b.insert(_entry(key="sem:b", embedding=[0.0, 1.0]))
    await b.insert(_entry(key="sem:c", embedding=[0.7, 0.7]))
    assert await b.size() == 2
    res = await b.lookup(
        cache_key="sem:a",  # evicted
        embedding=[1.0, 0.0],
        system_prompt_hash="no-system",
        model="gpt-4o-mini",
        similarity_threshold=0.5,
    )
    assert res.entry is None or res.entry.cache_key != "sem:a"


@pytest.mark.asyncio
async def test_invalidate_requires_a_filter() -> None:
    b = InMemoryBackend(capacity=8)
    await b.insert(_entry(key="sem:a"))
    n = await b.invalidate()
    assert n == 0  # safety guard: no filter → no-op


@pytest.mark.asyncio
async def test_invalidate_by_tag() -> None:
    b = InMemoryBackend(capacity=8)
    await b.insert(_entry(key="sem:a", tags=["batch-1"]))
    await b.insert(_entry(key="sem:b", tags=["batch-2"]))
    n = await b.invalidate(tag="batch-1")
    assert n == 1
    assert await b.size() == 1


@pytest.mark.asyncio
async def test_invalidate_by_prefix() -> None:
    b = InMemoryBackend(capacity=8)
    await b.insert(_entry(key="sem:abc"))
    await b.insert(_entry(key="sem:xyz"))
    n = await b.invalidate(prefix="sem:a")
    assert n == 1


@pytest.mark.asyncio
async def test_invalidate_by_system_hash_and_model() -> None:
    b = InMemoryBackend(capacity=8)
    await b.insert(_entry(key="sem:a", system_hash="HA", model="gpt-4o-mini"))
    await b.insert(_entry(key="sem:b", system_hash="HB", model="gpt-4o"))
    assert await b.invalidate(system_prompt_hash="HA") == 1
    assert await b.invalidate(model="gpt-4o") == 1


@pytest.mark.asyncio
async def test_expire_now_sweeps_expired() -> None:
    b = InMemoryBackend(capacity=8)
    await b.insert(_entry(key="sem:fresh", ttl_s=300))
    await b.insert(_entry(key="sem:stale", ttl_s=-5))
    n = await b.expire_now()
    assert n == 1


@pytest.mark.asyncio
async def test_persistence_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    b1 = InMemoryBackend(capacity=8, persistence_path=path)
    await b1.insert(_entry(key="sem:persist"))
    b2 = InMemoryBackend(capacity=8, persistence_path=path)
    res = await b2.lookup(
        cache_key="sem:persist",
        embedding=[1.0, 0.0, 0.0],
        system_prompt_hash="no-system",
        model="gpt-4o-mini",
        similarity_threshold=0.5,
    )
    assert res.entry is not None


def test_capacity_must_be_positive() -> None:
    with pytest.raises(ValueError):
        InMemoryBackend(capacity=0)

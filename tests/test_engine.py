from __future__ import annotations

import pytest

from semantic_cache.engine import ProxyEngine
from semantic_cache.models import EmbeddingRequest
from semantic_cache.providers.base import ProviderError

from .conftest import StubProvider, make_chat_request


@pytest.mark.asyncio
async def test_chat_first_call_is_miss_second_is_hit(
    engine: ProxyEngine, stub_provider: StubProvider
) -> None:
    req = make_chat_request(user="What's the capital of France?", temperature=0.0)
    resp1 = await engine.chat(req)
    assert resp1.x_cache == "miss"
    assert resp1.choices[0].message.content == "stub answer"

    resp2 = await engine.chat(req)
    assert resp2.x_cache == "hit"
    assert resp2.choices[0].message.content == "stub answer"
    # Only the first call should have hit the provider.
    assert len(stub_provider.chat_calls) == 1


@pytest.mark.asyncio
async def test_chat_bypass_skips_cache(
    engine: ProxyEngine, stub_provider: StubProvider
) -> None:
    req = make_chat_request(user="hello", temperature=0.0, cache_bypass=True)
    resp1 = await engine.chat(req)
    resp2 = await engine.chat(req)
    assert resp1.x_cache == "bypass"
    assert resp2.x_cache == "bypass"
    assert len(stub_provider.chat_calls) == 2


@pytest.mark.asyncio
async def test_chat_high_temperature_bypasses(
    engine: ProxyEngine, stub_provider: StubProvider
) -> None:
    req = make_chat_request(user="anything", temperature=1.6)
    resp = await engine.chat(req)
    assert resp.x_cache == "bypass"


@pytest.mark.asyncio
async def test_chat_different_models_do_not_collide(
    engine: ProxyEngine, stub_provider: StubProvider
) -> None:
    req_a = make_chat_request(user="hi", model="gpt-4o-mini")
    req_b = make_chat_request(user="hi", model="gpt-4o")
    await engine.chat(req_a)
    resp_b = await engine.chat(req_b)
    assert resp_b.x_cache == "miss"


@pytest.mark.asyncio
async def test_chat_different_system_prompts_do_not_share(
    engine: ProxyEngine, stub_provider: StubProvider
) -> None:
    a = make_chat_request(user="hi", system="be terse")
    b = make_chat_request(user="hi", system="be verbose")
    await engine.chat(a)
    resp_b = await engine.chat(b)
    assert resp_b.x_cache == "miss"


@pytest.mark.asyncio
async def test_chat_stream_replays_on_hit(
    engine: ProxyEngine, stub_provider: StubProvider
) -> None:
    req = make_chat_request(user="ping", temperature=0.0, stream=True)
    seen_first = []
    async for chunk in engine.chat_stream(req):
        seen_first.append(chunk)
    assert seen_first  # stream produced bytes
    # Second time → should be served from cache (replayed locally).
    seen_second = []
    async for chunk in engine.chat_stream(req):
        seen_second.append(chunk)
    # Only one provider call.
    assert len(stub_provider.chat_calls) == 1
    # Reconstruct content from second pass.
    body = b"".join(seen_second)
    assert b"[DONE]" in body


@pytest.mark.asyncio
async def test_embed_passthrough(engine: ProxyEngine, stub_provider: StubProvider) -> None:
    req = EmbeddingRequest(model="text-embedding-3-small", input=["hi", "bye"])
    resp = await engine.embed(req)
    assert len(resp.data) == 2
    # First call: from the engine's chat embed pass; this is a separate call.
    assert stub_provider.embed_calls[-1][1] == ["hi", "bye"]


@pytest.mark.asyncio
async def test_near_miss_records_when_similar_but_below_threshold(
    engine: ProxyEngine, stub_provider: StubProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Override the stub provider's embed to return controllable vectors so
    # we can drive the similarity below the threshold.
    seq = iter([
        [1.0, 0.0, 0.0],  # first insert
        [0.1, 1.0, 0.0],  # second lookup — nearly orthogonal (cosine ~0.1)
    ])

    async def patched_embed(model: str, texts: list[str]) -> list[list[float]]:
        return [next(seq)]

    monkeypatch.setattr(stub_provider, "embed", patched_embed)
    await engine.chat(make_chat_request(user="A", temperature=0.0))
    resp2 = await engine.chat(make_chat_request(user="B", temperature=0.0))
    # second is a miss because similarity falls below low-temp threshold
    assert resp2.x_cache == "miss"
    assert engine.near_misses  # at least one near-miss recorded


@pytest.mark.asyncio
async def test_router_rejects_unknown_model(engine: ProxyEngine) -> None:
    # Replace router supports() to be selective and assert a ProviderError surfaces.
    from semantic_cache.providers import ProviderRouter

    class _Selective(StubProvider):
        def supports(self, model: str) -> bool:
            return model.startswith("gpt-")

    only = _Selective()
    router = ProviderRouter([only], embedding_provider=only)
    engine_strict = ProxyEngine(router=router, backend=engine._backend, settings=engine._settings)
    req = make_chat_request(model="totally-unknown", cache_bypass=True)
    with pytest.raises(ProviderError):
        await engine_strict.chat(req)

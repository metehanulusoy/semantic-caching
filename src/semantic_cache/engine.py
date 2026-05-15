"""ProxyEngine: glue between API → cache → provider.

Flow:
    1. Compose `CacheKey`.
    2. Classify TTL. If bypass → skip cache, go straight to provider.
    3. Embed the fingerprint (single OpenAI call).
    4. Look up in cache. Hit → return (rewrite as stream if needed).
    5. Miss → forward to provider, persist on success.

Streaming responses are accumulated as they pass through to the client so
the cache only ever stores a fully-complete response.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

from .cache import (
    CacheBackend,
    classify_ttl,
    compose_key,
)
from .config import Settings
from .logging import get_logger
from .metrics import (
    BYPASSES_TOTAL,
    CACHE_HITS_TOTAL,
    CACHE_LATENCY,
    CACHE_MISSES_TOTAL,
    CACHE_SIZE,
    EMBED_REQUESTS_TOTAL,
    ESTIMATED_DOLLARS_SAVED,
    NEAR_MISSES_TOTAL,
    PROVIDER_LATENCY,
    REQUESTS_TOTAL,
)
from .models import (
    CachedEntry,
    ChatCompletionRequest,
    ChatCompletionResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    NearMissReport,
)
from .providers import ProviderRouter
from .streaming import StreamAccumulator, parse_sse_payload, replay_response_as_stream

log = get_logger(__name__)


def _now() -> datetime:
    return datetime.now(UTC)


class ProxyEngine:
    def __init__(
        self,
        *,
        router: ProviderRouter,
        backend: CacheBackend,
        settings: Settings,
    ):
        self._router = router
        self._backend = backend
        self._settings = settings
        self._near_misses: list[NearMissReport] = []

    @property
    def near_misses(self) -> list[NearMissReport]:
        return list(self._near_misses)[-200:]

    def _threshold_for(self, req: ChatCompletionRequest) -> float:
        if req.temperature < self._settings.high_temp_cutoff:
            return self._settings.threshold_low_temp
        return self._settings.threshold_high_temp

    async def _embed_fingerprint(self, text: str) -> list[float]:
        EMBED_REQUESTS_TOTAL.labels(self._settings.embedding_model).inc()
        vectors = await self._router.embedding_provider.embed(
            self._settings.embedding_model, [text]
        )
        return vectors[0] if vectors else []

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        key = compose_key(req)
        ttl = classify_ttl(
            req,
            high_temp_cutoff=self._settings.high_temp_cutoff,
            bypass_above_temp=self._settings.bypass_above_temp,
            ttl_short_s=self._settings.ttl_short_s,
            ttl_default_s=self._settings.ttl_default_s,
            ttl_long_s=self._settings.ttl_long_s,
        )
        if not ttl.cacheable:
            BYPASSES_TOTAL.inc()
            REQUESTS_TOTAL.labels(req.model, "bypass").inc()
            return await self._forward_chat(req, key.key, x_cache="bypass")

        # Cache lookup.
        embedding = await self._embed_fingerprint(key.fingerprint_text)
        threshold = self._threshold_for(req)
        t0 = time.perf_counter()
        lookup = await self._backend.lookup(
            cache_key=key.key,
            embedding=embedding,
            system_prompt_hash=key.system_prompt_hash,
            model=req.model,
            similarity_threshold=threshold,
        )
        CACHE_LATENCY.observe(time.perf_counter() - t0)

        if lookup.entry is not None:
            kind = "exact" if lookup.is_exact else "similar"
            CACHE_HITS_TOTAL.labels(kind).inc()
            REQUESTS_TOTAL.labels(req.model, "hit").inc()
            entry = lookup.entry
            ESTIMATED_DOLLARS_SAVED.set(self._dollars_from_usage(entry.response))
            return entry.response.model_copy(
                update={
                    "x_cache": "hit",
                    "x_similarity": lookup.similarity,
                    "x_cache_key": entry.cache_key,
                }
            )

        if lookup.similarity > 0.0 and lookup.similarity < threshold:
            NEAR_MISSES_TOTAL.inc()
            self._near_misses.append(
                NearMissReport(
                    query_fingerprint=key.fingerprint_text[:200],
                    closest_entry_key="",  # backend doesn't surface this today
                    similarity=lookup.similarity,
                    threshold=threshold,
                )
            )

        CACHE_MISSES_TOTAL.inc()
        REQUESTS_TOTAL.labels(req.model, "miss").inc()
        response = await self._forward_chat(req, key.key, x_cache="miss")

        # Write-through.
        entry = CachedEntry(
            cache_key=key.key,
            fingerprint=key.fingerprint_text,
            embedding=embedding,
            system_prompt_hash=key.system_prompt_hash,
            model=req.model,
            response=response,
            created_at=_now(),
            expires_at=_now() + timedelta(seconds=ttl.ttl_seconds),
            tags=[ttl.tier],
        )
        await self._backend.insert(entry)
        CACHE_SIZE.set(await self._backend.size())
        return response

    async def chat_stream(self, req: ChatCompletionRequest) -> AsyncIterator[bytes]:
        """Streaming pipeline.

        - On hit: replay the cached response as SSE chunks.
        - On miss: forward to provider, pass chunks through to the client,
          and write to cache when the stream completes successfully.
        """
        key = compose_key(req)
        ttl = classify_ttl(
            req,
            high_temp_cutoff=self._settings.high_temp_cutoff,
            bypass_above_temp=self._settings.bypass_above_temp,
            ttl_short_s=self._settings.ttl_short_s,
            ttl_default_s=self._settings.ttl_default_s,
            ttl_long_s=self._settings.ttl_long_s,
        )
        if not ttl.cacheable:
            BYPASSES_TOTAL.inc()
            REQUESTS_TOTAL.labels(req.model, "bypass").inc()
            async for chunk in self._router.for_model(req.model).chat_stream(req):
                yield chunk
            return

        embedding = await self._embed_fingerprint(key.fingerprint_text)
        threshold = self._threshold_for(req)
        t0 = time.perf_counter()
        lookup = await self._backend.lookup(
            cache_key=key.key,
            embedding=embedding,
            system_prompt_hash=key.system_prompt_hash,
            model=req.model,
            similarity_threshold=threshold,
        )
        CACHE_LATENCY.observe(time.perf_counter() - t0)

        if lookup.entry is not None:
            kind = "exact" if lookup.is_exact else "similar"
            CACHE_HITS_TOTAL.labels(kind).inc()
            REQUESTS_TOTAL.labels(req.model, "hit").inc()
            async for chunk in replay_response_as_stream(lookup.entry.response):
                yield chunk
            return

        CACHE_MISSES_TOTAL.inc()
        REQUESTS_TOTAL.labels(req.model, "miss").inc()
        accumulator = StreamAccumulator(model=req.model)
        upstream = self._router.for_model(req.model).chat_stream(req)
        t1 = time.perf_counter()
        async for raw in upstream:
            yield raw
            for line in raw.split(b"\n"):
                payload = parse_sse_payload(line)
                if payload is not None:
                    accumulator.consume_chunk(payload)
            if b"[DONE]" in raw:
                accumulator.mark_done()
        PROVIDER_LATENCY.observe(time.perf_counter() - t1)

        if accumulator.is_cacheable():
            response = accumulator.to_response(response_id=f"chatcmpl-{uuid.uuid4().hex[:12]}")
            entry = CachedEntry(
                cache_key=key.key,
                fingerprint=key.fingerprint_text,
                embedding=embedding,
                system_prompt_hash=key.system_prompt_hash,
                model=req.model,
                response=response,
                created_at=_now(),
                expires_at=_now() + timedelta(seconds=ttl.ttl_seconds),
                tags=[ttl.tier, "stream"],
            )
            await self._backend.insert(entry)
            CACHE_SIZE.set(await self._backend.size())

    async def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        """Embedding requests go straight through; we don't cache them yet."""
        EMBED_REQUESTS_TOTAL.labels(req.model).inc()
        provider = self._router.embedding_provider
        inputs = req.input if isinstance(req.input, list) else [req.input]
        vectors = await provider.embed(req.model, inputs)
        from .models import EmbeddingItem

        return EmbeddingResponse(
            data=[
                EmbeddingItem(index=i, embedding=vec) for i, vec in enumerate(vectors)
            ],
            model=req.model,
        )

    async def _forward_chat(
        self,
        req: ChatCompletionRequest,
        cache_key: str,
        *,
        x_cache: str,
    ) -> ChatCompletionResponse:
        provider = self._router.for_model(req.model)
        t0 = time.perf_counter()
        response = await provider.chat(req)
        PROVIDER_LATENCY.observe(time.perf_counter() - t0)
        return response.model_copy(
            update={
                "x_cache": x_cache,
                "x_cache_key": cache_key,
            }
        )

    @staticmethod
    def _dollars_from_usage(response: ChatCompletionResponse) -> float:
        # Conservative blended-rate estimate. The actual savings depend on the
        # specific model/provider; for headline display this is "you would have
        # been billed roughly this many cents if we had forwarded the call".
        prompt_rate = 2.5 / 1_000_000  # $/token, gpt-4o blended
        completion_rate = 10.0 / 1_000_000
        usage = response.usage
        return usage.prompt_tokens * prompt_rate + usage.completion_tokens * completion_rate

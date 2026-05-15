"""Shared fixtures: stub provider + deterministic embedding."""

from __future__ import annotations

import hashlib
import math
from collections.abc import AsyncIterator
from time import time

import pytest

from semantic_cache.cache import InMemoryBackend
from semantic_cache.config import Settings, load_settings
from semantic_cache.engine import ProxyEngine
from semantic_cache.models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Role,
)
from semantic_cache.providers import Provider, ProviderRouter


def deterministic_embedding(text: str, dim: int = 32) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [math.sin(b * (i + 1) / 13.0) for i, b in enumerate(digest[:dim])]


class StubProvider(Provider):
    """Async test double. Records calls; returns canned responses."""

    name = "stub"

    def __init__(self, *, chat_response_text: str = "stub answer"):
        self._chat_text = chat_response_text
        self.chat_calls: list[ChatCompletionRequest] = []
        self.embed_calls: list[tuple[str, list[str]]] = []

    def supports(self, model: str) -> bool:
        return True

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        self.chat_calls.append(req)
        return ChatCompletionResponse(
            id=f"chatcmpl-{int(time())}-{len(self.chat_calls)}",
            created=int(time()),
            model=req.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role=Role.ASSISTANT, content=self._chat_text),
                    finish_reason="stop",
                )
            ],
        )

    def chat_stream(self, req: ChatCompletionRequest) -> AsyncIterator[bytes]:
        return self._chat_stream_impl(req)

    async def _chat_stream_impl(self, req: ChatCompletionRequest) -> AsyncIterator[bytes]:
        self.chat_calls.append(req)
        import json

        for piece in (self._chat_text[:5], self._chat_text[5:]):
            payload = {
                "id": "stream-1",
                "object": "chat.completion.chunk",
                "created": int(time()),
                "model": req.model,
                "choices": [
                    {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(payload)}\n\n".encode()
        final = {
            "id": "stream-1",
            "object": "chat.completion.chunk",
            "created": int(time()),
            "model": req.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(final)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        self.embed_calls.append((model, list(texts)))
        return [deterministic_embedding(t) for t in texts]

    async def aclose(self) -> None:
        return None


@pytest.fixture
def settings(tmp_path) -> Settings:
    return load_settings(
        openai_api_key="sk-test",
        in_memory_capacity=64,
        cache_file=None,
        ttl_default_s=300,
        ttl_long_s=600,
        ttl_short_s=60,
        threshold_low_temp=0.6,
        threshold_high_temp=0.9,
        high_temp_cutoff=0.3,
        bypass_above_temp=1.5,
    )


@pytest.fixture
def stub_provider() -> StubProvider:
    return StubProvider()


@pytest.fixture
def backend() -> InMemoryBackend:
    return InMemoryBackend(capacity=64)


@pytest.fixture
def engine(
    settings: Settings, stub_provider: StubProvider, backend: InMemoryBackend
) -> ProxyEngine:
    router = ProviderRouter([stub_provider], embedding_provider=stub_provider)
    return ProxyEngine(router=router, backend=backend, settings=settings)


def make_chat_request(
    *,
    model: str = "gpt-4o-mini",
    user: str = "Hello there",
    system: str | None = None,
    temperature: float = 0.0,
    stream: bool = False,
    cache_bypass: bool = False,
    cache_ttl_s: int | None = None,
) -> ChatCompletionRequest:
    msgs: list[ChatMessage] = []
    if system is not None:
        msgs.append(ChatMessage(role=Role.SYSTEM, content=system))
    msgs.append(ChatMessage(role=Role.USER, content=user))
    return ChatCompletionRequest(
        model=model,
        messages=msgs,
        temperature=temperature,
        stream=stream,
        cache_bypass=cache_bypass,
        cache_ttl_s=cache_ttl_s,
    )

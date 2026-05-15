"""Async Provider ABC. All adapters return / yield OpenAI-shaped payloads."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from ..models import ChatCompletionRequest, ChatCompletionResponse


class ProviderError(Exception):
    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


class Provider(ABC):
    name: str

    @abstractmethod
    def supports(self, model: str) -> bool:  # pragma: no cover
        ...

    @abstractmethod
    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:  # pragma: no cover
        ...

    @abstractmethod
    def chat_stream(self, req: ChatCompletionRequest) -> AsyncIterator[bytes]:  # pragma: no cover
        # Declared sync-returning-AsyncIterator so concrete implementations
        # can use `async def` + `yield` (mypy reads those as coroutines
        # returning the iterator) without false override-incompatibility
        # errors on `engine.chat_stream`'s `async for` consumers.
        ...

    @abstractmethod
    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:  # pragma: no cover
        ...

    @abstractmethod
    async def aclose(self) -> None:  # pragma: no cover
        ...

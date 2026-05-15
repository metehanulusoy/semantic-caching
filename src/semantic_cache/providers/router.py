"""Pick a provider by model-name prefix. Embeddings always use OpenAI by default."""

from __future__ import annotations

from .base import Provider, ProviderError


class ProviderRouter:
    def __init__(self, providers: list[Provider], *, embedding_provider: Provider):
        if not providers:
            raise ValueError("at least one provider required")
        self._providers = providers
        self._embedding_provider = embedding_provider

    def for_model(self, model: str) -> Provider:
        for p in self._providers:
            if p.supports(model):
                return p
        raise ProviderError(f"no provider supports model={model!r}", status=400)

    @property
    def embedding_provider(self) -> Provider:
        return self._embedding_provider

    async def aclose(self) -> None:
        seen: set[int] = set()
        for p in (*self._providers, self._embedding_provider):
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            await p.aclose()

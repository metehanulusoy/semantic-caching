"""OpenAI adapter. Used for both proxy passthrough and embedding-store calls."""

from __future__ import annotations

from collections.abc import AsyncIterator
from time import time

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Role,
    TokenUsage,
    to_provider_messages,
)
from .base import Provider, ProviderError


class _Retryable(ProviderError):
    pass


class OpenAIProvider(Provider):
    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 120.0,
        max_retries: int = 1,
        client: httpx.AsyncClient | None = None,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._owns_client = client is None

    def supports(self, model: str) -> bool:
        return model.startswith(("gpt-", "o1-", "o3-", "o4-", "text-embedding-"))

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        payload = self._chat_payload(req, stream=False)

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self._max_retries + 1),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
            retry=retry_if_exception_type(_Retryable),
            reraise=True,
        ):
            with attempt:
                return await self._post_chat(payload)
        raise RuntimeError("unreachable")  # pragma: no cover

    async def _post_chat(self, payload: dict[str, object]) -> ChatCompletionResponse:
        try:
            resp = await self._client.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=payload,
            )
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise _Retryable(str(exc)) from exc
        if resp.status_code in (429, 500, 502, 503, 504):
            raise _Retryable(f"openai {resp.status_code}: {resp.text[:200]}", status=resp.status_code)
        if resp.status_code >= 400:
            raise ProviderError(
                f"openai {resp.status_code}: {resp.text[:200]}", status=resp.status_code
            )
        data = resp.json()
        choices_raw = data.get("choices") or []
        choices: list[ChatCompletionChoice] = []
        for i, c in enumerate(choices_raw):
            msg = c.get("message") or {}
            choices.append(
                ChatCompletionChoice(
                    index=int(c.get("index", i)),
                    message=ChatMessage(
                        role=Role(str(msg.get("role", "assistant"))),
                        content=str(msg.get("content", "")),
                    ),
                    finish_reason=str(c.get("finish_reason", "stop")) or "stop",
                )
            )
        usage_raw = data.get("usage") or {}
        return ChatCompletionResponse(
            id=str(data.get("id") or f"chatcmpl-{int(time())}"),
            created=int(data.get("created") or time()),
            model=str(data.get("model") or payload.get("model")),
            choices=choices,
            usage=TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                total_tokens=int(usage_raw.get("total_tokens", 0)),
            ),
        )

    async def chat_stream(self, req: ChatCompletionRequest) -> AsyncIterator[bytes]:
        payload = self._chat_payload(req, stream=True)
        async with self._client.stream(
            "POST",
            f"{self._base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
        ) as resp:
            if resp.status_code >= 400:
                body = await resp.aread()
                raise ProviderError(
                    f"openai {resp.status_code}: {body[:200].decode('utf-8', 'replace')}",
                    status=resp.status_code,
                )
            async for chunk in resp.aiter_raw():
                yield chunk

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            resp = await self._client.post(
                f"{self._base_url}/embeddings",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": model, "input": texts},
            )
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise _Retryable(str(exc)) from exc
        if resp.status_code >= 400:
            raise ProviderError(
                f"openai-embed {resp.status_code}: {resp.text[:200]}", status=resp.status_code
            )
        data = resp.json()
        return [list(item["embedding"]) for item in data.get("data", [])]

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @staticmethod
    def _chat_payload(req: ChatCompletionRequest, *, stream: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": req.model,
            "messages": to_provider_messages(req.messages),
            "temperature": req.temperature,
            "stream": stream,
        }
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens
        return payload

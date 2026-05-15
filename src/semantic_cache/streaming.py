"""Streaming-aware response accumulator.

We pass SSE chunks straight through to the client while accumulating a
complete `ChatCompletionResponse`. The cache writer only runs after we see
the terminal `data: [DONE]` sentinel **and** every chunk had `finish_reason`
set to a non-error value. Partial / error streams are not cached.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from time import time

from .models import (
    ChatCompletionChoice,
    ChatCompletionResponse,
    ChatMessage,
    Role,
    TokenUsage,
)


@dataclass(slots=True)
class StreamAccumulator:
    """Builds a `ChatCompletionResponse` from OpenAI-style streaming chunks."""

    model: str
    content_parts: list[str] = field(default_factory=list)
    finish_reason: str = "stop"
    completion_tokens: int = 0
    prompt_tokens: int = 0
    completed: bool = False
    error: bool = False

    def consume_chunk(self, chunk_payload: dict[str, object]) -> None:
        choices = chunk_payload.get("choices") or []
        if not isinstance(choices, list) or not choices:
            return
        first = choices[0]
        if not isinstance(first, dict):
            return
        delta = first.get("delta") or {}
        if isinstance(delta, dict):
            piece = delta.get("content")
            if isinstance(piece, str):
                self.content_parts.append(piece)
        finish = first.get("finish_reason")
        if isinstance(finish, str):
            self.finish_reason = finish

        usage = chunk_payload.get("usage")
        if isinstance(usage, dict):
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens")
            if isinstance(pt, int):
                self.prompt_tokens = pt
            if isinstance(ct, int):
                self.completion_tokens = ct

    def mark_done(self) -> None:
        self.completed = True

    def mark_error(self) -> None:
        self.error = True

    def to_response(self, *, response_id: str) -> ChatCompletionResponse:
        text = "".join(self.content_parts)
        finish: str = self.finish_reason if self.finish_reason in (
            "stop", "length", "content_filter", "tool_calls"
        ) else "stop"
        return ChatCompletionResponse(
            id=response_id,
            created=int(time()),
            model=self.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role=Role.ASSISTANT, content=text),
                    finish_reason=finish,
                )
            ],
            usage=TokenUsage(
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                total_tokens=self.prompt_tokens + self.completion_tokens,
            ),
            x_cache="miss",
        )

    def is_cacheable(self) -> bool:
        return (
            self.completed
            and not self.error
            and self.finish_reason in {"stop", "length", "tool_calls"}
            and any(self.content_parts)
        )


def parse_sse_payload(raw_line: bytes | str) -> dict[str, object] | None:
    """Pull the JSON payload out of an SSE `data:` line. Returns None for sentinels."""
    line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
    line = line.strip()
    if not line.startswith("data:"):
        return None
    body = line[len("data:"):].strip()
    if body in {"", "[DONE]"}:
        return None
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


async def replay_response_as_stream(
    response: ChatCompletionResponse,
    *,
    chunk_size: int = 40,
) -> AsyncIterator[bytes]:
    """Replay a cached response back as SSE chunks so cache hits can serve
    streaming clients without changing their parser path.
    """
    text = response.choices[0].message.content if response.choices else ""
    base_chunk: dict[str, object] = {
        "id": response.id,
        "object": "chat.completion.chunk",
        "created": response.created,
        "model": response.model,
    }
    for i in range(0, len(text), chunk_size):
        piece = text[i : i + chunk_size]
        payload = {
            **base_chunk,
            "choices": [
                {"index": 0, "delta": {"content": piece}, "finish_reason": None}
            ],
        }
        yield f"data: {json.dumps(payload)}\n\n".encode()
    final = {
        **base_chunk,
        "choices": [
            {"index": 0, "delta": {}, "finish_reason": "stop"}
        ],
    }
    yield f"data: {json.dumps(final)}\n\n".encode()
    yield b"data: [DONE]\n\n"

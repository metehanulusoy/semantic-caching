"""Strict Pydantic v2 contracts.

The OpenAI-compatible API surface we accept and emit is intentionally
duck-typed — we don't try to mirror every field of every model. The shape
matches what most OpenAI client libraries send and parse.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ChatMessage(BaseModel):
    """Mirrors `{"role": ..., "content": ...}` from OpenAI chat-completions."""

    model_config = ConfigDict(extra="allow")  # tolerate provider extensions

    role: Role
    content: str


class ChatCompletionRequest(BaseModel):
    """Incoming POST /v1/chat/completions body. Mirrors OpenAI's shape."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    max_tokens: int | None = None
    stream: bool = False
    user: str | None = None
    # Cache-control headers can also be set via request body for clients
    # that can't tweak HTTP headers (e.g. some SDK wrappers).
    cache_bypass: bool = False
    cache_ttl_s: int | None = None


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length", "content_filter", "error", "tool_calls"] = "stop"


class ChatCompletionResponse(BaseModel):
    """Outgoing OpenAI-shaped response, augmented with `x_cache` for telemetry."""

    model_config = ConfigDict(extra="allow")

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: TokenUsage = Field(default_factory=TokenUsage)
    x_cache: Literal["hit", "miss", "bypass"] = "miss"
    x_similarity: float | None = None
    x_cache_key: str | None = None


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    input: str | list[str] = Field()


class EmbeddingItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float]


class EmbeddingResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    object: Literal["list"] = "list"
    data: list[EmbeddingItem]
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)


class CachedEntry(BaseModel):
    """One stored row in the cache. The embedding is held alongside the payload."""

    model_config = ConfigDict(extra="forbid")

    cache_key: str
    fingerprint: str
    embedding: list[float] = Field(default_factory=list)
    system_prompt_hash: str
    model: str
    response: ChatCompletionResponse
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime
    tags: list[str] = Field(default_factory=list)


class InvalidationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prefix: str | None = None
    tag: str | None = None
    system_prompt_hash: str | None = None
    model: str | None = None


class CacheStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_entries: int
    hits: int
    misses: int
    bypasses: int
    near_misses: int
    avg_hit_latency_ms: float = 0.0
    avg_miss_latency_ms: float = 0.0
    estimated_dollars_saved: float = 0.0


class NearMissReport(BaseModel):
    """Hit candidate that fell below threshold. Surfaced via the admin API."""

    model_config = ConfigDict(extra="forbid")

    query_fingerprint: str
    closest_entry_key: str
    similarity: float
    threshold: float


def to_provider_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    """Render Pydantic messages back into the dict shape providers expect."""
    return [m.model_dump() for m in messages]

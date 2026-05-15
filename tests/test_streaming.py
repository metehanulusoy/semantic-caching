from __future__ import annotations

import pytest

from semantic_cache.streaming import (
    StreamAccumulator,
    parse_sse_payload,
    replay_response_as_stream,
)


def test_parse_sse_payload_skips_sentinels() -> None:
    assert parse_sse_payload(b"data: [DONE]") is None
    assert parse_sse_payload(b"") is None
    assert parse_sse_payload(b"event: ping") is None


def test_parse_sse_payload_extracts_json() -> None:
    raw = b'data: {"id": "x", "choices": [{"index": 0, "delta": {"content": "hi"}}]}'
    payload = parse_sse_payload(raw)
    assert payload is not None
    assert payload["id"] == "x"


def test_accumulator_assembles_text() -> None:
    acc = StreamAccumulator(model="gpt-4o-mini")
    acc.consume_chunk({"choices": [{"index": 0, "delta": {"content": "Hel"}}]})
    acc.consume_chunk({"choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]})
    acc.mark_done()
    response = acc.to_response(response_id="r1")
    assert response.choices[0].message.content == "Hello"
    assert acc.is_cacheable() is True


def test_accumulator_not_cacheable_when_no_content() -> None:
    acc = StreamAccumulator(model="m")
    acc.mark_done()
    assert acc.is_cacheable() is False


def test_accumulator_not_cacheable_when_marked_error() -> None:
    acc = StreamAccumulator(model="m")
    acc.consume_chunk({"choices": [{"index": 0, "delta": {"content": "partial"}}]})
    acc.mark_error()
    acc.mark_done()
    assert acc.is_cacheable() is False


def test_accumulator_not_cacheable_without_done() -> None:
    acc = StreamAccumulator(model="m")
    acc.consume_chunk({"choices": [{"index": 0, "delta": {"content": "incomplete"}}]})
    # never mark_done
    assert acc.is_cacheable() is False


def test_accumulator_carries_usage_through() -> None:
    acc = StreamAccumulator(model="m")
    acc.consume_chunk({
        "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 7},
    })
    acc.mark_done()
    resp = acc.to_response(response_id="r")
    assert resp.usage.prompt_tokens == 3
    assert resp.usage.completion_tokens == 7
    assert resp.usage.total_tokens == 10


@pytest.mark.asyncio
async def test_replay_response_as_stream_emits_done() -> None:
    from semantic_cache.models import (
        ChatCompletionChoice,
        ChatCompletionResponse,
        ChatMessage,
        Role,
    )

    response = ChatCompletionResponse(
        id="r",
        created=0,
        model="gpt-4o-mini",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role=Role.ASSISTANT, content="Hello world"),
                finish_reason="stop",
            )
        ],
    )
    seen: list[bytes] = []
    async for chunk in replay_response_as_stream(response, chunk_size=4):
        seen.append(chunk)
    body = b"".join(seen)
    assert b"[DONE]" in body
    # Reconstruct chunks: collect delta content from each data: line
    text_parts = []
    for line in body.split(b"\n"):
        payload = parse_sse_payload(line)
        if payload is None:
            continue
        choices = payload.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        text_parts.append(delta.get("content") or "")
    assert "".join(text_parts) == "Hello world"

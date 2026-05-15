# ADR-001: OpenAI-compatible API surface as the public contract

**Status:** Accepted

## Context

The spec calls for a "drop-in proxy: tek satır base_url değişikliği yeterli" — clients should be able to point an OpenAI SDK at this service with a single config line and have everything work. We have to decide:

1. Mirror OpenAI's exact endpoint shape (`POST /v1/chat/completions`, `POST /v1/embeddings`) and let every OpenAI SDK in any language work unmodified.
2. Invent a thinner "neutral" shape and ship our own SDK.

## Decision

Mirror the OpenAI shape. Accept everything the OpenAI client libraries send; emit responses with their exact field names. Augment with `x_cache`, `x_similarity`, `x_cache_key` — these are namespaced fields that clients can read for telemetry but don't have to parse.

## Consequences

**Why this is right:**

- **Zero-code-change adoption.** A team running `openai.ChatCompletion.create(...)` swaps `base_url` and gets caching for free. Same for `langchain`, `litellm`, etc.
- **Streaming compatibility.** SSE-based streaming is part of the OpenAI shape; cache replays use the same `data:` framing so client parsers don't branch.
- **Reduced cognitive cost.** Engineers don't have to learn a new API surface.
- **Augmentation, not replacement.** `x_cache` is the only added field, and it's optional — clients that don't read it see a perfectly normal OpenAI response.

**Trade-offs:**

- We're coupled to OpenAI's evolving response shape. New fields (e.g. `tool_calls`, `reasoning_content`) need adapters. Mitigated by `extra="allow"` on every Pydantic model — unknown fields flow through.
- Provider routing has to translate Anthropic and Ollama responses back into the OpenAI shape. We do this in the provider adapter, not in the engine.
- Some clients send non-standard fields (e.g. `stream_options`, `seed`); we accept and forward, but don't act on them for caching purposes.

## Alternatives considered

- **Neutral shape + per-vendor SDKs.** Too much friction; teams resist learning a new API for a caching layer.
- **REST passthrough without parsing.** Cheap to ship, but then we can't compute a cache key — we have to parse `messages` and `temperature` regardless.

## Revisit if

- OpenAI deprecates `chat/completions` in favor of a different shape. We'll add the new endpoint alongside.
- A real-world client needs a feature we can't express in the OpenAI shape (rare).

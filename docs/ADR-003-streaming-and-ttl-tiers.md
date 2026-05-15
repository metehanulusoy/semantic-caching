# ADR-003: Pass-through streaming + temperature-keyed TTL tiers

**Status:** Accepted

## Context

Two design decisions are easier to discuss together:

1. **Streaming.** OpenAI clients expect `stream: true` to return SSE chunks. We can't make those clients wait for a complete response. But we *also* can't safely cache half-streamed responses (a network drop mid-stream would persist a truncated answer).
2. **TTL tiers.** A `temperature=0` classification response is stable for days. A `temperature=0.9` creative draft has no value the second time. The spec calls for "auto-classified TTL tiers" — we have to map a request's properties to a TTL.

## Decision

**Streaming:**
- The proxy passes every upstream chunk through to the client immediately. A `StreamAccumulator` records the parts in parallel.
- Cache write happens only after the stream's final chunk arrives (`data: [DONE]`) **and** the accumulator's `finish_reason` is in `{stop, length, tool_calls}` **and** content is non-empty.
- Cache hits replay the cached response back as SSE chunks (`replay_response_as_stream`) so client parsers see exactly the framing they expect.

**TTL tiers:**
- `temperature < high_temp_cutoff` (default 0.4): `ttl_long_s` (default 24h). Classification, extraction.
- `high_temp_cutoff ≤ temperature < bypass_above_temp` (default 0.4 ≤ t < 1.0): `ttl_default_s` (1h) or `ttl_short_s` (5m) above 0.9. Typical chat.
- `temperature > bypass_above_temp` (default > 1.0): bypass the cache entirely.
- Per-request `cache_bypass: true` and `cache_ttl_s: N` overrides everything.

## Consequences

**Why this is right:**

- **Streaming clients are not penalized.** They see real-time chunks on miss; on hit they get replayed chunks at network speed (which actually *exceeds* the upstream provider's chunk rate, so the user experience is faster).
- **Partial responses never poison the cache.** A network drop, a timeout, or a `content_filter` finish-reason all gate out of the write path.
- **Temperature-keyed TTLs match user intent.** Low-temperature requests are deterministic by design and worth caching aggressively. High-temperature requests are diverse by design and should not be cached at all.
- **The bypass override is the right escape hatch.** "I want this specific call to not be cached" is a per-request override that doesn't require global config changes.

**Trade-offs:**

- Streaming hits replay at our chunk-size (default 40 chars per chunk). That's faster than typical OpenAI streaming but not byte-identical to the original. Clients that depend on chunk timing for UX shouldn't notice; clients that depend on exact byte-for-byte chunk boundaries will.
- The temperature mapping is heuristic. We expose `high_temp_cutoff`, `bypass_above_temp`, and the three TTL knobs so teams can tune.
- We don't currently cache *just the embedding* on miss — only the full response. A future optimization would store embeddings even for misses so re-asking a near-identical question after a TTL expiry doesn't re-embed.

## Alternatives considered

- **Cache partial streams.** Rejected: the safety risk dwarfs the savings.
- **Single TTL for everyone.** Easier to explain but wastes cache slots on creative requests that will never hit again.
- **TTL keyed on prompt content semantics.** Tempting; would require an LLM call at write time, defeating the cost savings.

## Revisit if

- A team reports that the chunk-size on replays is too coarse for their UX. We make it configurable.
- The temperature heuristic is consistently wrong for a workload (e.g. a team running creative-but-deterministic seeds). The override knobs already handle that, but we could add a per-model TTL config block.

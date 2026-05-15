# ADR-002: Cache key = `model + system_hash + temperature + max_tokens + fingerprint`

**Status:** Accepted

## Context

A semantic cache has two distinct identity questions:

1. *Exact*: have I seen this exact request before? (Cheap dict lookup.)
2. *Semantic*: have I seen a request that meant the same thing? (Embedding-similarity lookup.)

The spec calls for a key that includes "prompt embedding + system_prompt_hash + temperature + model + max_tokens." We have to decide what flows into the exact key vs the embedding-only similarity.

## Decision

- **Exact key (`cache_key`)** is a sha256 over `model`, `system_prompt_hash`, `temperature` (3 decimal places), `max_tokens`, and a sha256 of the normalized user/assistant message text. Two byte-identical requests hash to the same key and always hit.
- **Fingerprint** is the normalized user/assistant message text only. The system prompt, temperature, and model are NOT in the fingerprint — they're enforced as equality constraints during the similarity lookup. The embedding is computed over the fingerprint text.

So a lookup matches an entry iff:
- `system_prompt_hash` is equal (catches the spec's "system_prompt-hash based invalidation").
- `model` is equal (different models give different outputs even on identical questions).
- Cosine similarity of fingerprint embeddings is ≥ the temperature-tier threshold.

## Consequences

**Why this is right:**

- **Cross-temperature collisions don't happen.** Two requests at `temperature=0` and `temperature=0.7` have different exact keys, so they don't accidentally serve each other. We could argue temperature should drop the cosine bar, but in practice "same question, different temperature" should produce different answers; we treat them as different.
- **System-prompt isolation.** Changing the system prompt changes the response distribution. The hash check prevents a tutor-mode response from being served to a customer-support query.
- **Embedding only the user-message bag** keeps similarity meaningful. If we embedded the full request including the system prompt, two requests with very different user questions but the same system prompt would look spuriously similar.
- **Invalidation by `system_prompt_hash`** is a primary use case: a team updates their system prompt, wants every cached response that used the old prompt purged. The hash is recorded on every entry; one SCAN-and-delete clears them.

**Trade-offs:**

- Requests with subtly different `system_prompt` content but functionally identical behavior can't share cache entries. We accept this — system prompts are a small, low-frequency change relative to user questions.
- The `max_tokens` is part of the key. Two requests asking the same question but capping at different lengths get different keys. Defensible: a 100-token cap vs a 4000-token cap should yield different responses.

## Alternatives considered

- **Embed the full request including system prompt.** Cleaner mental model; works against the spec's invalidation requirement and obscures similarity.
- **No exact key at all, similarity only.** Simpler but punishes byte-identical retries with embedding cost on every call. The exact key path is sub-microsecond.

## Revisit if

- A team reports that `max_tokens` is a noisy field they want excluded from the key (move it out of the hash, keep it as a min-bound check on cached responses).
- We add tool-calling: tools should likely participate in the key.

# Changelog

## [0.1.0] — Initial release

### Added
- OpenAI-compatible HTTP surface (`POST /v1/chat/completions`, `POST /v1/embeddings`, streaming + non-streaming). One-line `base_url` swap for any existing OpenAI client.
- Strict Pydantic v2 contracts (`ChatCompletionRequest`, `ChatCompletionResponse`, `CachedEntry`, `InvalidationRequest`, `NearMissReport`, `CacheStats`).
- Cache key composer: `model + system_prompt_hash + temperature + max_tokens + fingerprint`. System prompt hash recorded on every entry for invalidation.
- TTL tier classifier: long for low-temp / default for typical chat / short for high-temp / bypass beyond a configurable threshold. Per-request `cache_bypass` and `cache_ttl_s` overrides.
- `InMemoryBackend` (default, NumPy cosine top-K, FIFO eviction, optional JSON persistence) + `RedisBackend` (optional `[redis]` extra; vector mirror in-process, payloads in Redis hashes with native TTL).
- Streaming-aware writer: pass-through SSE to clients while accumulating a complete response; cache write only after `[DONE]` with a non-error finish reason and non-empty content.
- Cache hit replay: cached responses are streamed back as SSE chunks so client parsers don't branch.
- Prometheus metrics: requests, hits/misses/bypasses, near-misses, cache lookup latency, provider latency, cache size, estimated dollars saved.
- Admin endpoints: `POST /admin/invalidate` (by prefix / tag / system_hash / model — empty body is a safe no-op), `GET /admin/near-misses`.
- Click CLI: `semcache serve`, `semcache config`.
- ~55-test pytest suite with stubbed providers; no real network in CI.
- mypy strict, ruff lint, GitHub Actions matrix py3.11 / py3.12.
- Dockerfile + docker-compose with Redis service and optional Prometheus / Grafana observability profile.
- Three architecture decision records (OpenAI-compat surface, cache-key composition, streaming + TTL tiers).

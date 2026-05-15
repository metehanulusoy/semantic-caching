# semantic-caching

> An OpenAI-compatible drop-in caching proxy. Embedding-based similarity dedup, streaming-aware writer, temperature-keyed TTL tiers, Prometheus observability. One config line swaps your client into it.

[![Tests](https://github.com/metehanulusoy/semantic-caching/actions/workflows/test.yml/badge.svg)](https://github.com/metehanulusoy/semantic-caching/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type checked: mypy](https://img.shields.io/badge/typed-mypy%20strict-blueviolet.svg)](https://mypy-lang.org/)

`semantic-caching` (CLI: `semcache`) is a small, opinionated FastAPI proxy that mirrors OpenAI's `chat/completions` and `embeddings` endpoints. It sits in front of one or more LLM providers, looks each incoming request up by embedding similarity, and returns a cached response when one is close enough to the new question. Misses pass through to the provider and are written to the cache on success.

The only client change is `base_url=http://localhost:8200`. No SDK rewrite, no decorators, no new wire format.

---

## Why this exists

Most LLM workloads have a heavy tail of near-duplicate questions:

- Customer-support classifiers see the same paraphrased complaint hundreds of times a day.
- Onboarding chatbots field the same five FAQs over and over.
- Eval harnesses replay golden datasets again and again.

A traditional dict cache misses all of these because the surface text differs. A semantic cache embeds the request, finds near-neighbors above a similarity threshold, and serves them in sub-millisecond time. Workloads in the spec's target zone (30–60 % hit rates) routinely cut LLM bills in half.

---

## Architecture

```
   ┌──────────────────────────────────────────────────────────────────┐
   │                  POST /v1/chat/completions                      │
   │                  (OpenAI-shape JSON)                            │
   └────────────────────────────┬─────────────────────────────────────┘
                                ▼
          ┌─────────────────────────────────────────────┐
          │  compose_key(req)                            │
          │  → cache_key  + fingerprint_text             │
          │  + system_prompt_hash  + model               │
          └──────────────────┬──────────────────────────┘
                             │
                             ▼
                ┌────────────────────────────┐
                │  classify_ttl(temperature) │
                │  → bypass | long | default │
                │     | short | override     │
                └────────────────┬───────────┘
                                 │
                ┌────────────────┴────────────────┐
                │                                 │
                ▼                                 ▼
       bypass = forward                    embed → backend.lookup
                                                 │
                          ┌──────────────────────┼────────────────────────┐
                          ▼                      ▼                        ▼
                      exact hit              similar hit ≥ threshold    miss / near-miss
                          │                      │                        │
                          ▼                      ▼                        ▼
                  return (x_cache=hit)   return (x_cache=hit)     provider.chat(...)
                                                                    + backend.insert
                                                                    + return (x_cache=miss)
```

Six independently testable layers:

1. **Strict Pydantic v2 contracts** — every cross-component message is typed. `extra="allow"` on the OpenAI-shape models so vendor extensions flow through; `extra="forbid"` on internal contracts.
2. **Cache key composition** — exact key (sha256 of normalized payload) + similarity fingerprint (user/assistant message text only). System prompt is matched via `system_prompt_hash` constraint, not via embedding.
3. **TTL tiers** — automatic mapping from `temperature` to a TTL bucket. Per-request `cache_bypass` and `cache_ttl_s` overrides.
4. **Cache backends** — `InMemoryBackend` default (NumPy cosine top-K, FIFO eviction, optional JSON persistence) + optional `RedisBackend` with an in-process vector mirror.
5. **Streaming** — `StreamAccumulator` parses SSE chunks while passing them through to the client. Cache write only on `[DONE]` + non-error finish reason + non-empty content. Cache hits replay through `replay_response_as_stream` so SSE parsers don't branch on the cache state.
6. **Provider routing + Prometheus + admin** — model-name prefix → provider; counter/histogram/gauge metrics exposed at `/metrics`; `POST /admin/invalidate` and `GET /admin/near-misses` for ops.

---

## Quickstart

```bash
git clone https://github.com/metehanulusoy/semantic-caching
cd semantic-caching
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

export SEMCACHE_OPENAI_API_KEY=sk-...
semcache serve   # http://localhost:8200
```

Point any OpenAI client at the proxy:

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-...",            # the proxy forwards this; same key as your OpenAI account
    base_url="http://localhost:8200/v1",  # only line that changed
)

resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Translate hi to French."}],
    temperature=0.0,
)
print(resp.choices[0].message.content)
print(resp.model_extra.get("x_cache"))  # "miss" first call, "hit" second
```

Or with docker-compose (includes Redis + Prometheus + Grafana profile):

```bash
docker compose up -d           # api + redis
docker compose --profile observability up -d   # adds prometheus + grafana
```

---

## OpenAI-compatible API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat/completions` | Chat (streaming + non-streaming). |
| `POST` | `/v1/embeddings` | Pass-through embeddings (used internally and exposed). |
| `POST` | `/admin/invalidate` | Targeted invalidation by `prefix` / `tag` / `system_prompt_hash` / `model`. Empty body is a safe no-op. |
| `GET`  | `/admin/near-misses` | The last 200 lookups whose similarity was non-zero but below threshold. Useful for threshold tuning. |
| `GET`  | `/metrics` | Prometheus exposition format. |
| `GET`  | `/health` | Liveness + cache size. |

Response augmentation: every chat response carries three extra fields the OpenAI clients silently ignore:

| Field | Type | Meaning |
|---|---|---|
| `x_cache` | `"hit" \| "miss" \| "bypass"` | Whether the response was served from cache. |
| `x_similarity` | `float \| null` | Cosine similarity of the matched entry (null on miss/bypass). |
| `x_cache_key` | `string` | The exact cache key the request resolved to. |

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `SEMCACHE_OPENAI_API_KEY` | _(required)_ | OpenAI API key. The proxy forwards it on miss. |
| `SEMCACHE_EMBEDDING_MODEL` | `text-embedding-3-small` | Embeddings used for similarity lookup. |
| `SEMCACHE_BACKEND` | `memory` | `memory` or `redis`. |
| `SEMCACHE_REDIS_URL` | `redis://localhost:6379/0` | Used when backend is `redis`. |
| `SEMCACHE_IN_MEMORY_CAPACITY` | `10000` | Entries before FIFO eviction. |
| `SEMCACHE_CACHE_FILE` | _(unset)_ | Optional JSON path for in-memory backend persistence. |
| `SEMCACHE_THRESHOLD_LOW_TEMP` | `0.92` | Similarity threshold for low-temperature requests (precise tasks). |
| `SEMCACHE_THRESHOLD_HIGH_TEMP` | `0.98` | Similarity threshold for higher-temperature requests. |
| `SEMCACHE_HIGH_TEMP_CUTOFF` | `0.4` | `temperature` below this uses `threshold_low_temp`. |
| `SEMCACHE_BYPASS_ABOVE_TEMP` | `1.0` | `temperature` above this is never cached. |
| `SEMCACHE_TTL_DEFAULT_S` | `3600` | Default tier TTL. |
| `SEMCACHE_TTL_LONG_S` | `86400` | Low-temp tier TTL. |
| `SEMCACHE_TTL_SHORT_S` | `300` | High-temp-but-still-cacheable tier TTL. |
| `SEMCACHE_API_PORT` | `8200` | Listening port. |
| `SEMCACHE_LOG_LEVEL` | `INFO` | structlog level. |

Per-request overrides (in the JSON body):

- `cache_bypass: true` — forward without cache.
- `cache_ttl_s: 600` — override TTL for this request.

---

## Performance targets

- **Cache lookup latency < 5 ms** (sub-ms target). The exact-match path is a dict lookup; the similarity path is one NumPy `matrix @ vector` over ≤ 10K rows.
- **2K+ concurrent requests** per single instance under load.
- **30–60 % hit rate** on typical workloads (classification, FAQ, eval replay). Higher with low-temperature traffic.
- **Adaptive thresholds.** Low-temp requests trade more aggressive similarity (`0.92`) for higher hit rates; creative requests demand near-exact matches (`0.98`) or bypass.
- **Strict OpenAI compatibility.** Drop-in zero-code-change is the project's headline contract.

---

## Project standards

- **Strict OpenAI API compatibility.** The public surface mirrors the OpenAI shape; the only additions are namespaced telemetry fields (`x_cache`, `x_similarity`, `x_cache_key`).
- **Cache key composition.** `prompt embedding + system_prompt_hash + temperature + model + max_tokens` — fixed by ADR-002.
- **Streaming passthrough is mandatory.** Cache hits replay as SSE so client parsers don't branch on cache state. Partial / errored streams are never cached.
- **Configurable invalidation API.** By `prefix`, `tag`, `system_prompt_hash`, or `model`. An empty body is a safe no-op so accidental wholesale wipes are impossible.
- **Type-safe.** `mypy --strict` with `pydantic.mypy`. `ruff` lint clean.
- **Tested.** `pytest` + a `StubProvider` doubles every provider call; no real network in CI.

---

## Architecture decision records

- [`docs/ADR-001-openai-compat-shape.md`](docs/ADR-001-openai-compat-shape.md) — Why we mirror OpenAI's exact endpoint shape.
- [`docs/ADR-002-cache-key-composition.md`](docs/ADR-002-cache-key-composition.md) — How the cache key composes and why the system prompt is hashed-not-embedded.
- [`docs/ADR-003-streaming-and-ttl-tiers.md`](docs/ADR-003-streaming-and-ttl-tiers.md) — Streaming pass-through and temperature-keyed TTL tiers.

---

## License

MIT — see [`LICENSE`](LICENSE).

---

## Acknowledgments

Built collaboratively with **Claude Opus 4.7** as a co-author. Architecture and code review benefited from Anthropic's models throughout.

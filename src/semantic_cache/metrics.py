"""Prometheus metrics. One module-level registry so the `/metrics` endpoint
exposes whatever the rest of the app populates.

`prometheus_client` is a required dependency of this project. If a downstream
deployment strips it out, the import error here surfaces clearly at startup
rather than silently disabling metrics.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry(auto_describe=True)

REQUESTS_TOTAL = Counter(
    "semcache_requests_total",
    "Total chat-completion requests routed through the proxy.",
    labelnames=("model", "outcome"),
    registry=REGISTRY,
)
EMBED_REQUESTS_TOTAL = Counter(
    "semcache_embed_requests_total",
    "Total embedding requests routed through the proxy.",
    labelnames=("model",),
    registry=REGISTRY,
)
CACHE_HITS_TOTAL = Counter(
    "semcache_cache_hits_total",
    "Cache hits served. Includes both exact and similarity hits.",
    labelnames=("kind",),  # "exact" | "similar"
    registry=REGISTRY,
)
CACHE_MISSES_TOTAL = Counter(
    "semcache_cache_misses_total",
    "Cache misses forwarded to a provider.",
    registry=REGISTRY,
)
NEAR_MISSES_TOTAL = Counter(
    "semcache_near_misses_total",
    "Lookups where similarity was non-zero but below the threshold.",
    registry=REGISTRY,
)
BYPASSES_TOTAL = Counter(
    "semcache_bypasses_total",
    "Requests bypassed the cache (per-request flag or temperature policy).",
    registry=REGISTRY,
)
CACHE_LATENCY = Histogram(
    "semcache_cache_lookup_seconds",
    "Cache lookup latency seconds.",
    buckets=(0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0),
    registry=REGISTRY,
)
PROVIDER_LATENCY = Histogram(
    "semcache_provider_seconds",
    "Provider call latency seconds (only on cache miss).",
    buckets=(0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
    registry=REGISTRY,
)
CACHE_SIZE = Gauge(
    "semcache_cache_size",
    "Current number of cached entries.",
    registry=REGISTRY,
)
ESTIMATED_DOLLARS_SAVED = Gauge(
    "semcache_estimated_dollars_saved",
    "Estimated cost saved by cache hits since process start.",
    registry=REGISTRY,
)


def render_latest() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST

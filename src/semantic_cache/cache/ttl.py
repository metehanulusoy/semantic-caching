"""TTL tier classifier.

Auto-classify per-request TTL based on temperature (the spec's "auto-classified
TTL tiers" requirement):

- temperature < `high_temp_cutoff` (default 0.4): low-temp = mostly classification
  / extraction. Outputs are stable; cache them for `ttl_long_s` (default 24h).
- temperature between `high_temp_cutoff` and `bypass_above_temp`: typical chat;
  use `ttl_default_s` (default 1h).
- temperature > `bypass_above_temp`: creative / divergent; bypass the cache.

Per-request `cache_ttl_s` and `cache_bypass` overrides everything.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import ChatCompletionRequest


@dataclass(slots=True, frozen=True)
class TtlDecision:
    cacheable: bool
    ttl_seconds: int
    tier: str  # "bypass" | "short" | "default" | "long" | "override"


def classify_ttl(
    req: ChatCompletionRequest,
    *,
    high_temp_cutoff: float,
    bypass_above_temp: float,
    ttl_short_s: int,
    ttl_default_s: int,
    ttl_long_s: int,
) -> TtlDecision:
    if req.cache_bypass:
        return TtlDecision(cacheable=False, ttl_seconds=0, tier="bypass")
    if req.cache_ttl_s is not None:
        return TtlDecision(cacheable=req.cache_ttl_s > 0, ttl_seconds=req.cache_ttl_s, tier="override")
    if req.temperature > bypass_above_temp:
        return TtlDecision(cacheable=False, ttl_seconds=0, tier="bypass")
    if req.temperature < high_temp_cutoff:
        return TtlDecision(cacheable=True, ttl_seconds=ttl_long_s, tier="long")
    if req.temperature >= 0.9:
        return TtlDecision(cacheable=True, ttl_seconds=ttl_short_s, tier="short")
    return TtlDecision(cacheable=True, ttl_seconds=ttl_default_s, tier="default")

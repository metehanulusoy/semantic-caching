from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from semantic_cache.api.app import AppState, create_app
from semantic_cache.cache import InMemoryBackend
from semantic_cache.config import Settings, load_settings
from semantic_cache.engine import ProxyEngine
from semantic_cache.providers import ProviderRouter

from .conftest import StubProvider


@pytest.fixture
def api_client() -> TestClient:
    settings: Settings = load_settings(
        openai_api_key="sk-test",
        ttl_default_s=300,
        ttl_long_s=600,
        ttl_short_s=60,
        threshold_low_temp=0.6,
        threshold_high_temp=0.9,
        high_temp_cutoff=0.3,
        bypass_above_temp=1.5,
    )
    stub = StubProvider()
    router = ProviderRouter([stub], embedding_provider=stub)
    backend = InMemoryBackend(capacity=64)
    engine = ProxyEngine(router=router, backend=backend, settings=settings)
    return TestClient(create_app(AppState(engine=engine, backend=backend, router=router)))


def test_health(api_client: TestClient) -> None:
    r = api_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "cache_size" in body


def test_metrics_endpoint_returns_prometheus_payload(api_client: TestClient) -> None:
    r = api_client.get("/metrics")
    assert r.status_code == 200
    # Prometheus exposition format always starts with `# HELP` or `# TYPE`.
    assert "semcache_" in r.text


def test_chat_completion_round_trip(api_client: TestClient) -> None:
    body = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello, world."}],
        "temperature": 0.0,
    }
    r1 = api_client.post("/v1/chat/completions", json=body)
    assert r1.status_code == 200
    data1 = r1.json()
    assert data1["x_cache"] == "miss"
    r2 = api_client.post("/v1/chat/completions", json=body)
    data2 = r2.json()
    assert data2["x_cache"] == "hit"


def test_chat_completion_streaming_yields_sse(api_client: TestClient) -> None:
    body = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Stream please"}],
        "temperature": 0.0,
        "stream": True,
    }
    with api_client.stream("POST", "/v1/chat/completions", json=body) as r:
        assert r.status_code == 200
        text = "".join(r.iter_text())
    assert "data:" in text
    assert "[DONE]" in text


def test_embeddings_endpoint(api_client: TestClient) -> None:
    body = {"model": "text-embedding-3-small", "input": ["a", "b"]}
    r = api_client.post("/v1/embeddings", json=body)
    assert r.status_code == 200
    data = r.json()
    assert len(data["data"]) == 2


def test_admin_invalidate_requires_a_filter(api_client: TestClient) -> None:
    # First, populate the cache.
    body = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.0,
    }
    api_client.post("/v1/chat/completions", json=body)
    # Empty body → no filter → no-op.
    r = api_client.post("/admin/invalidate", json={})
    assert r.status_code == 200
    assert r.json() == {"invalidated": 0}

    r2 = api_client.post("/admin/invalidate", json={"model": "gpt-4o-mini"})
    assert r2.status_code == 200
    assert r2.json()["invalidated"] >= 1


def test_admin_near_misses(api_client: TestClient) -> None:
    r = api_client.get("/admin/near-misses")
    assert r.status_code == 200
    assert isinstance(r.json(), list)

"""CLI entry point. Two commands: `semcache serve`, `semcache config`."""

from __future__ import annotations

import json
import sys

import click
import uvicorn

from .api.app import AppState, create_app
from .cache import CacheBackend, InMemoryBackend
from .config import Settings, load_settings
from .engine import ProxyEngine
from .logging import configure as configure_logging
from .providers import OpenAIProvider, ProviderRouter


def _build_state(settings: Settings) -> AppState:
    configure_logging(settings.log_level)
    if not settings.openai_api_key:
        click.echo("SEMCACHE_OPENAI_API_KEY is required", err=True)
        sys.exit(1)

    openai = OpenAIProvider(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout_s=settings.request_timeout_s,
        max_retries=settings.max_retries,
    )
    router = ProviderRouter([openai], embedding_provider=openai)

    backend: CacheBackend
    if settings.backend == "redis":
        from .cache.redis import RedisBackend

        backend = RedisBackend(
            url=settings.redis_url, capacity=settings.in_memory_capacity
        )
    else:
        backend = InMemoryBackend(
            capacity=settings.in_memory_capacity,
            persistence_path=settings.cache_file,
        )

    engine = ProxyEngine(router=router, backend=backend, settings=settings)
    return AppState(engine=engine, backend=backend, router=router)


@click.group()
def main() -> None:
    """semantic-caching CLI."""


@main.command("serve")
def serve_cmd() -> None:
    settings = load_settings()
    state = _build_state(settings)
    app = create_app(state)
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
    )


@main.command("config")
def config_cmd() -> None:
    s = load_settings()
    click.echo(json.dumps(s.model_dump(mode="json"), indent=2, default=str))


if __name__ == "__main__":  # pragma: no cover
    main()

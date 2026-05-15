"""FastAPI app factory: OpenAI-compatible endpoints + admin/metrics."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse

from ..cache import CacheBackend
from ..engine import ProxyEngine
from ..metrics import CACHE_SIZE, render_latest
from ..models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    InvalidationRequest,
    NearMissReport,
)
from ..providers import ProviderRouter

if TYPE_CHECKING:
    pass


@dataclass
class AppState:
    engine: ProxyEngine
    backend: CacheBackend
    router: ProviderRouter


def create_app(state: AppState) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # type: ignore[no-untyped-def]
        try:
            yield
        finally:
            await state.router.aclose()
            await state.backend.aclose()

    app = FastAPI(
        title="semantic-caching",
        version="0.1.0",
        description="OpenAI-compatible semantic caching proxy.",
        lifespan=lifespan,
    )
    app.state.app_state = state

    @app.get("/health", tags=["meta"])
    async def health() -> dict[str, object]:
        return {"status": "ok", "cache_size": await state.backend.size()}

    @app.get("/metrics", tags=["meta"])
    async def metrics() -> Response:
        body, content_type = render_latest()
        return Response(content=body, media_type=content_type)

    @app.post("/v1/chat/completions", tags=["openai"])
    async def chat_completions(request: Request) -> Response:
        """OpenAI-compatible endpoint. Streams when `stream=true`."""
        body = await request.json()
        req = ChatCompletionRequest.model_validate(body)
        s = cast(AppState, request.app.state.app_state)
        if req.stream:
            return StreamingResponse(s.engine.chat_stream(req), media_type="text/event-stream")
        resp: ChatCompletionResponse = await s.engine.chat(req)
        return Response(content=resp.model_dump_json(), media_type="application/json")

    @app.post("/v1/embeddings", response_model=EmbeddingResponse, tags=["openai"])
    async def embeddings(req: EmbeddingRequest, request: Request) -> EmbeddingResponse:
        s = cast(AppState, request.app.state.app_state)
        return await s.engine.embed(req)

    @app.post("/admin/invalidate", tags=["admin"])
    async def invalidate(req: InvalidationRequest, request: Request) -> dict[str, int]:
        s = cast(AppState, request.app.state.app_state)
        n = await s.backend.invalidate(
            prefix=req.prefix,
            tag=req.tag,
            system_prompt_hash=req.system_prompt_hash,
            model=req.model,
        )
        CACHE_SIZE.set(await s.backend.size())
        return {"invalidated": n}

    @app.get("/admin/near-misses", response_model=list[NearMissReport], tags=["admin"])
    async def near_misses(request: Request) -> list[NearMissReport]:
        s = cast(AppState, request.app.state.app_state)
        return s.engine.near_misses

    return app

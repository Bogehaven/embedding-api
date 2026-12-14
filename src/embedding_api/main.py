"""Application factory and lifecycle.

The model (~2.2 GB) loads in the background after the server starts: ``/health/live`` answers
immediately, ``/health/ready`` flips to 200 once the model is loaded *and* warmed up. This is
what Kubernetes-style orchestration wants: no traffic until ready, no restart loop while loading.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from starlette.concurrency import run_in_threadpool

from embedding_api import __version__, metrics
from embedding_api.api.routes import ops, v1
from embedding_api.batching import DynamicBatcher
from embedding_api.config import Settings, get_settings
from embedding_api.errors import install_error_handlers
from embedding_api.logging_config import configure_logging
from embedding_api.middleware import ObservabilityMiddleware
from embedding_api.models.base import EmbeddingModel, InputType
from embedding_api.models.registry import ModelRegistry, ServedModel
from embedding_api.service import EmbeddingService

logger = logging.getLogger(__name__)

ModelFactory = Callable[[Settings], EmbeddingModel]


def _default_factory(settings: Settings) -> EmbeddingModel:
    from embedding_api.models.e5 import E5Model  # heavy import (torch); keep it lazy

    return E5Model(settings)


async def _load_model(app: FastAPI, settings: Settings, factory: ModelFactory) -> None:
    registry: ModelRegistry = app.state.registry
    try:
        model = await run_in_threadpool(factory, settings)
        if settings.warmup:
            # First forward pass pays for CUDA context / kernel selection / allocator growth;
            # do it now rather than on a user's request.
            await run_in_threadpool(model.encode, [model.prepare("warm-up", InputType.QUERY)])
        batcher = DynamicBatcher(
            model.encode,
            model_name=model.info.name,
            max_batch_size=settings.batch_max_size,
            max_wait_ms=settings.batch_max_wait_ms,
            max_queue_size=settings.max_queue_size,
        )
        batcher.start()
        registry.register(ServedModel(model=model, batcher=batcher))
        info = model.info
        metrics.MODEL_INFO.labels(
            info.name, info.model_id, info.revision or "", info.device, info.dtype
        ).set(1)
        metrics.MODEL_READY.labels(info.name).set(1)
        app.state.status = "ready"
        logger.info("ready", extra={"model": info.name, "device": info.device})
    except Exception:
        app.state.status = "failed"
        logger.critical("model failed to load", exc_info=True)


def create_app(
    settings: Settings | None = None, model_factory: ModelFactory | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_format)
    factory = model_factory or _default_factory

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        loader = asyncio.create_task(_load_model(app, settings, factory), name="model-loader")
        try:
            yield
        finally:
            loader.cancel()
            await app.state.registry.stop()
            metrics.MODEL_READY.labels(settings.model_name).set(0)
            logger.info("shutdown complete")

    app = FastAPI(
        title="Embedding API",
        version=__version__,
        summary="Production-ready multilingual text embeddings (intfloat/multilingual-e5-large).",
        description=_DESCRIPTION,
        lifespan=lifespan,
        openapi_tags=[
            {"name": "embeddings", "description": "Turn text into vectors."},
            {"name": "health", "description": "Liveness / readiness probes for orchestration."},
        ],
    )
    app.state.settings = settings
    app.state.status = "loading"
    app.state.registry = ModelRegistry(default=settings.model_name)
    app.state.service = EmbeddingService(app.state.registry, settings)

    install_error_handlers(app)
    app.include_router(v1)
    app.include_router(ops)
    app.add_middleware(ObservabilityMiddleware, max_request_bytes=settings.max_request_bytes)

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    return app


_DESCRIPTION = """
Serves **[multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large)**
(1024-dim, 100+ languages incl. Danish, 512-token context).

### Quick start
```bash
curl -s localhost:8000/v1/embed -H 'content-type: application/json' \\
  -d '{"texts": ["Hvornår kan jeg gå på pension?"], "input_type": "query"}'
```

### Things the API does for you
* **E5 prefixes**: pass `input_type` = `query` | `passage`; the API adds `query: ` / `passage: `.
* **Truncation is never silent**: truncated inputs are listed in `usage.truncated`, or
  rejected with `truncate=false`.
* **Dynamic batching**: concurrent requests are merged into one forward pass.

### Errors
Every error has the same shape; branch on `error.code`, quote `error.request_id` to support:
```json
{"error": {"code": "input_too_long", "message": "...", "request_id": "3f2a..."}}
```
"""

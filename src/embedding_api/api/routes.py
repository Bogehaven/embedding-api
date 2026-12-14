from __future__ import annotations

import secrets
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from embedding_api.config import Settings
from embedding_api.errors import ErrorResponse, ModelNotReady, Unauthorized
from embedding_api.schemas import (
    EmbedRequest,
    EmbedResponse,
    HealthStatus,
    ModelCard,
    ModelList,
)
from embedding_api.service import EmbeddingService

_bearer = HTTPBearer(auto_error=False, description="Only enforced when EMBED_API_KEYS is set.")


def _settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def require_api_key(
    settings: Settings = Depends(_settings),
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    if not settings.api_keys:
        return
    if creds is None:
        raise Unauthorized()
    # Constant-time comparison: don't leak key prefixes through response timing.
    supplied = creds.credentials.encode()
    if not any(
        secrets.compare_digest(supplied, k.get_secret_value().encode()) for k in settings.api_keys
    ):
        raise Unauthorized()


def require_ready(request: Request) -> EmbeddingService:
    if request.app.state.status != "ready":
        raise ModelNotReady()
    service: EmbeddingService = request.app.state.service
    return service


def _errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    text = {
        401: "Missing or invalid API key.",
        404: "Unknown model.",
        413: "Request body too large.",
        422: "Invalid input (validation_error, invalid_input or input_too_long).",
        503: "Model loading (model_not_ready) or server at capacity (overloaded). "
        "Honour the Retry-After header.",
        504: "Inference timed out.",
    }
    return {c: {"model": ErrorResponse, "description": text[c]} for c in codes}


v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


@v1.post(
    "/embed",
    response_model=EmbedResponse,
    tags=["embeddings"],
    summary="Embed one or more texts",
    responses=_errors(401, 404, 413, 422, 503, 504),
)
async def embed(
    body: EmbedRequest, service: EmbeddingService = Depends(require_ready)
) -> EmbedResponse:
    """Return one dense vector per input text, in input order.

    Requests are transparently **batched together** with concurrent requests for higher
    throughput. Vectors are L2-normalised by default, so `cosine(a, b) == a · b`.
    """
    return await service.embed(body)


@v1.get("/models", response_model=ModelList, tags=["embeddings"], summary="List served models")
async def list_models(request: Request) -> ModelList:
    registry = request.app.state.registry
    return ModelList(
        models=[
            ModelCard(**asdict(s.model.info), default=s.model.info.name == registry.default)
            for s in registry.all()
        ]
    )


ops = APIRouter()


@ops.get("/health/live", response_model=HealthStatus, tags=["health"], summary="Liveness probe")
async def live(request: Request) -> Response:
    """Process is up. Fails only if model loading failed irrecoverably (so the orchestrator
    restarts the container)."""
    if request.app.state.status == "failed":
        return JSONResponse({"status": "failed", "detail": "model failed to load"}, 503)
    return JSONResponse({"status": "ok"})


@ops.get(
    "/health/ready",
    response_model=HealthStatus,
    tags=["health"],
    summary="Readiness probe",
    responses={503: {"model": HealthStatus, "description": "Not ready (loading or failed)."}},
)
async def ready(request: Request) -> Response:
    """Model loaded, warmed up and accepting traffic. Load balancers should only route here
    when this returns 200."""
    status = request.app.state.status
    return JSONResponse({"status": status}, 200 if status == "ready" else 503)


@ops.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

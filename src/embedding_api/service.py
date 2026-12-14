"""Use-case layer: turns a validated request into embeddings.

Kept free of FastAPI types so it can be unit-tested and reused (e.g. from a queue consumer).
"""

from __future__ import annotations

import asyncio
import base64
import logging

import numpy as np
from starlette.concurrency import run_in_threadpool

from embedding_api import metrics
from embedding_api.config import Settings
from embedding_api.errors import InferenceTimeout, InputTooLong, InvalidInput
from embedding_api.models.base import FloatArray
from embedding_api.models.registry import ModelRegistry
from embedding_api.schemas import EmbedRequest, EmbedResponse, EncodingFormat, Usage

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, registry: ModelRegistry, settings: Settings) -> None:
        self._registry = registry
        self._settings = settings

    def _check_limits(self, req: EmbedRequest) -> None:
        s = self._settings
        if len(req.texts) > s.max_batch_size:
            raise InvalidInput(
                f"Too many texts: {len(req.texts)} > max_batch_size {s.max_batch_size}. "
                "Split the request into smaller batches."
            )
        too_long = [i for i, t in enumerate(req.texts) if len(t) > s.max_text_chars]
        if too_long:
            raise InvalidInput(
                f"Texts exceed {s.max_text_chars} characters at indices {too_long}.",
                details=[
                    {"loc": ["body", "texts", i], "type": "string_too_long"} for i in too_long
                ],
            )

    async def embed(self, req: EmbedRequest) -> EmbedResponse:
        self._check_limits(req)
        served = self._registry.get(req.model)
        model, info = served.model, served.model.info

        prepared = [model.prepare(t, req.input_type) for t in req.texts]
        # Tokenising up to 128 x 8k chars takes milliseconds; keep it off the event loop anyway.
        counts = await run_in_threadpool(model.count_tokens, prepared)
        truncated = [i for i, c in enumerate(counts) if c > info.max_tokens]
        if truncated and not req.truncate:
            raise InputTooLong(
                f"Texts at indices {truncated} exceed the model's {info.max_tokens}-token "
                "context. Shorten/chunk them or set truncate=true.",
                details=[
                    {
                        "loc": ["body", "texts", i],
                        "tokens": counts[i],
                        "max_tokens": info.max_tokens,
                    }
                    for i in truncated
                ],
            )

        try:
            async with asyncio.timeout(self._settings.request_timeout_s):
                vectors = await served.batcher.embed(prepared)
        except TimeoutError:
            raise InferenceTimeout(
                f"Inference did not finish within {self._settings.request_timeout_s}s."
            ) from None

        if req.normalize:
            vectors = _l2_normalize(vectors)

        prompt_tokens = sum(min(c, info.max_tokens) for c in counts)
        metrics.TEXTS.labels(info.name, req.input_type.value).inc(len(prepared))
        metrics.TOKENS.labels(info.name).inc(prompt_tokens)
        if truncated:
            metrics.TRUNCATED.labels(info.name).inc(len(truncated))
            logger.info("texts truncated", extra={"truncated_indices": truncated})

        embeddings: list[list[float]] | list[str]
        if req.encoding_format is EncodingFormat.BASE64:
            embeddings = [base64.b64encode(v.astype("<f4").tobytes()).decode() for v in vectors]
        else:
            embeddings = vectors.tolist()

        logger.info(
            "embedded",
            extra={
                "model": info.name,
                "texts": len(prepared),
                "tokens": prompt_tokens,
                "input_type": req.input_type.value,
            },
        )
        return EmbedResponse(
            model=info.name,
            dimensions=info.dimensions,
            embeddings=embeddings,
            usage=Usage(prompt_tokens=prompt_tokens, truncated=truncated),
        )


def _l2_normalize(v: FloatArray) -> FloatArray:
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / np.maximum(norms, 1e-12)).astype(np.float32)

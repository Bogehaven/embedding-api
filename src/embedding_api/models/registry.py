"""Serving-side model registry: public model name -> loaded model + its batcher.

Today one model is configured. The request schema already has an optional ``model`` field and
``GET /v1/models`` lists what is served, so adding models is a configuration change, not an API
change (see docs/multi-model.md for the trade-offs of in-process vs. one-deployment-per-model).
"""

from __future__ import annotations

from dataclasses import dataclass

from embedding_api.batching import DynamicBatcher
from embedding_api.errors import ModelNotFound
from embedding_api.models.base import EmbeddingModel


@dataclass(slots=True)
class ServedModel:
    model: EmbeddingModel
    batcher: DynamicBatcher


class ModelRegistry:
    def __init__(self, default: str) -> None:
        self.default = default
        self._models: dict[str, ServedModel] = {}

    def register(self, served: ServedModel) -> None:
        self._models[served.model.info.name] = served

    def get(self, name: str | None) -> ServedModel:
        key = name or self.default
        try:
            return self._models[key]
        except KeyError:
            raise ModelNotFound(
                f"Model '{key}' is not served. Available: {sorted(self._models)}."
            ) from None

    def all(self) -> list[ServedModel]:
        return list(self._models.values())

    async def stop(self) -> None:
        for served in self._models.values():
            await served.batcher.stop()
        self._models.clear()

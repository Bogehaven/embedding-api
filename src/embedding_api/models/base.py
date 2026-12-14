"""The contract every embedding backend implements.

The HTTP layer, batching and metrics only ever see this Protocol. Adding a second model
(BGE, a fine-tuned E5, an ONNX-exported variant, a remote TEI/Triton endpoint, ...) means writing
one class that satisfies it and registering it; nothing above this layer changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float32]


class InputType(StrEnum):
    """How the text will be used. Asymmetric retrieval models embed the two sides differently."""

    QUERY = "query"
    PASSAGE = "passage"


@dataclass(frozen=True, slots=True)
class ModelInfo:
    name: str
    model_id: str
    revision: str | None
    dimensions: int
    max_tokens: int
    device: str
    dtype: str


@runtime_checkable
class EmbeddingModel(Protocol):
    @property
    def info(self) -> ModelInfo: ...

    def prepare(self, text: str, input_type: InputType) -> str:
        """Apply model-specific formatting (e.g. E5's ``query: `` / ``passage: `` prefixes)."""
        ...

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Token count per *prepared* text, including special tokens, before truncation.

        Must be thread-safe: it is called concurrently from request handlers.
        """
        ...

    def encode(self, texts: Sequence[str]) -> FloatArray:
        """Embed *prepared* texts -> float32 array of shape (len(texts), dimensions).

        Inputs longer than ``max_tokens`` are truncated. Vectors are NOT normalised.
        Only ever called from the single inference worker thread.
        """
        ...

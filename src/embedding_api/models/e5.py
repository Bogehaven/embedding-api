"""multilingual-e5-large backend (PyTorch + Hugging Face transformers).

Implemented directly on ``transformers`` instead of ``sentence-transformers`` so every step the
model card prescribes is explicit and under our control:

1. prefix the text with ``query: `` or ``passage: `` (E5 was trained this way; leaving the prefix
   out silently degrades retrieval quality, which is exactly the kind of mistake an API should
   make impossible for its clients);
2. tokenise, truncating at 512 tokens;
3. average-pool the last hidden state over non-padding tokens;
4. (optionally, done by the caller) L2-normalise.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModel, AutoTokenizer

from embedding_api.config import Settings
from embedding_api.models.base import FloatArray, InputType, ModelInfo

logger = logging.getLogger(__name__)

_PREFIX = {InputType.QUERY: "query: ", InputType.PASSAGE: "passage: "}


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(requested: str, device: torch.device) -> torch.dtype:
    if requested == "auto":
        # fp16 halves memory and roughly doubles throughput on GPU with no measurable quality
        # loss for this model; on CPU fp32 is generally fastest.
        return torch.float16 if device.type == "cuda" else torch.float32
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        requested
    ]


class E5Model:
    def __init__(self, settings: Settings) -> None:
        started = time.perf_counter()
        if settings.torch_threads:
            torch.set_num_threads(settings.torch_threads)

        self._device = resolve_device(settings.device)
        self._dtype = resolve_dtype(settings.dtype, self._device)
        self._max_tokens = settings.max_tokens
        self._micro_batch = settings.batch_max_size

        self._tokenizer = AutoTokenizer.from_pretrained(
            settings.model_id, revision=settings.model_revision
        )
        # A private copy of the Rust tokenizer for token counting. HF fast tokenizers mutate
        # their truncation/padding state per call and raise "Already borrowed" when shared
        # across threads; counting runs on request threads, encoding on the inference thread.
        self._counter = Tokenizer.from_str(self._tokenizer.backend_tokenizer.to_str())
        self._counter.no_truncation()
        self._counter.no_padding()
        self._counter_lock = threading.Lock()

        self._model = AutoModel.from_pretrained(
            settings.model_id, revision=settings.model_revision, dtype=self._dtype
        )
        self._model.eval().to(self._device)

        self._info = ModelInfo(
            name=settings.model_name,
            model_id=settings.model_id,
            revision=settings.model_revision,
            dimensions=int(self._model.config.hidden_size),
            max_tokens=self._max_tokens,
            device=str(self._device),
            dtype=str(self._dtype).removeprefix("torch."),
        )
        logger.info(
            "model loaded",
            extra={
                "model_id": settings.model_id,
                "device": self._info.device,
                "dtype": self._info.dtype,
                "load_seconds": round(time.perf_counter() - started, 2),
            },
        )

    @property
    def info(self) -> ModelInfo:
        return self._info

    def prepare(self, text: str, input_type: InputType) -> str:
        prefix = _PREFIX[input_type]
        # Be forgiving if a client already followed the model card and prefixed the text itself.
        return text if text.startswith(prefix) else prefix + text

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        with self._counter_lock:
            encodings = self._counter.encode_batch(list(texts))
        return [len(e.ids) for e in encodings]

    @torch.inference_mode()
    def encode(self, texts: Sequence[str]) -> FloatArray:
        if not texts:
            return np.empty((0, self._info.dimensions), dtype=np.float32)

        tokenized: Any = self._tokenizer(
            list(texts), truncation=True, max_length=self._max_tokens, padding=False
        )
        ids: list[list[int]] = tokenized["input_ids"]

        # Sort by length before chunking so each micro-batch pads to a similar length:
        # attention cost is quadratic in the padded length, so mixing a 10-token and a
        # 500-token text in one batch wastes most of the compute.
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out = np.empty((len(ids), self._info.dimensions), dtype=np.float32)

        for start in range(0, len(order), self._micro_batch):
            chunk = order[start : start + self._micro_batch]
            batch = self._tokenizer.pad(
                {
                    "input_ids": [ids[i] for i in chunk],
                    "attention_mask": [tokenized["attention_mask"][i] for i in chunk],
                },
                return_tensors="pt",
            ).to(self._device)
            hidden = self._model(**batch).last_hidden_state
            out[chunk] = _average_pool(hidden, batch["attention_mask"]).cpu().numpy()
        return out


def _average_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over real tokens only. Accumulate in fp32 so fp16 inference doesn't lose precision."""
    m = mask.unsqueeze(-1).to(torch.float32)
    summed = (hidden.to(torch.float32) * m).sum(dim=1)
    return summed / m.sum(dim=1).clamp(min=1.0)

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Iterator, Sequence

import numpy as np
import pytest
from fastapi.testclient import TestClient

from embedding_api.config import Settings
from embedding_api.main import create_app
from embedding_api.models.base import FloatArray, InputType, ModelInfo


class FakeModel:
    """Deterministic stand-in for E5: same text -> same vector, 1 token per word (+2 special).

    Lets the full HTTP stack be tested in milliseconds without torch or a 2 GB download.
    """

    def __init__(self, dims: int = 8, max_tokens: int = 16, delay_s: float = 0.0) -> None:
        self._info = ModelInfo(
            name="fake-e5",
            model_id="test/fake-e5",
            revision="abc123",
            dimensions=dims,
            max_tokens=max_tokens,
            device="cpu",
            dtype="float32",
        )
        self.delay_s = delay_s
        self.fail = False
        self.calls: list[list[str]] = []
        self._lock = threading.Lock()

    @property
    def info(self) -> ModelInfo:
        return self._info

    def prepare(self, text: str, input_type: InputType) -> str:
        prefix = f"{input_type.value}: "
        return text if text.startswith(prefix) else prefix + text

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(t.split()) + 2 for t in texts]

    def encode(self, texts: Sequence[str]) -> FloatArray:
        with self._lock:
            self.calls.append(list(texts))
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("CUDA out of memory (simulated)")
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)

    def _vec(self, text: str) -> FloatArray:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        return np.random.default_rng(seed).normal(size=self._info.dimensions).astype(np.float32) * 3


def make_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "model_name": "fake-e5",
        "log_format": "console",
        "warmup": False,
        "max_batch_size": 8,
        "max_text_chars": 200,
        "batch_max_wait_ms": 2,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def wait_ready(client: TestClient, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.get("/health/ready").status_code == 200:
            return
        time.sleep(0.01)
    raise AssertionError("app never became ready")


@pytest.fixture
def fake_model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def client(fake_model: FakeModel) -> Iterator[TestClient]:
    app = create_app(make_settings(), model_factory=lambda _s: fake_model)
    with TestClient(app) as c:
        wait_ready(c)
        yield c

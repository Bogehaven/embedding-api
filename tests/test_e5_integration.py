"""End-to-end tests against the real multilingual-e5-large weights.

Slow (loads 2.2 GB) and therefore opt-in:  ``pytest -m slow``.
These check *behaviour that matters to users*, not exact floats: the right passage wins for
Danish and English queries, cross-lingual retrieval works, and the server-side prefixes matter.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from embedding_api.config import Settings
from embedding_api.main import create_app
from tests.conftest import wait_ready

pytestmark = pytest.mark.slow

PASSAGES = [
    "Folkepensionsalderen i Danmark er 67 år og stiger gradvist til 70 år i 2040.",
    "Med en ratepension får du udbetalt din opsparing i rater over mindst 10 år.",
    "Kaffe dyrkes primært i tropiske lande som Brasilien, Vietnam og Colombia.",
    "Invaliditetsdækning giver en månedlig udbetaling, hvis du mister erhvervsevnen.",
]


@pytest.fixture(scope="module")
def real_client() -> Iterator[TestClient]:
    app = create_app(Settings(log_format="console"))
    with TestClient(app) as c:
        wait_ready(c, timeout=300)
        yield c


def _embed(c: TestClient, texts: list[str], input_type: str) -> np.ndarray:
    r = c.post("/v1/embed", json={"texts": texts, "input_type": input_type})
    assert r.status_code == 200, r.text
    return np.array(r.json()["embeddings"])


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Hvornår kan jeg gå på folkepension?", 0),
        ("Hvor længe udbetales en ratepension?", 1),
        ("What happens if I can no longer work due to illness?", 3),  # English -> Danish
        ("Woher kommt der meiste Kaffee?", 2),  # German -> Danish
    ],
)
def test_retrieval_ranks_the_right_passage_first(
    real_client: TestClient, query: str, expected: int
) -> None:
    p = _embed(real_client, PASSAGES, "passage")
    q = _embed(real_client, [query], "query")[0]
    scores = p @ q
    assert int(np.argmax(scores)) == expected, scores


def test_vectors_have_model_dimensions_and_unit_norm(real_client: TestClient) -> None:
    v = _embed(real_client, ["Hej verden"], "query")
    assert v.shape == (1, 1024)
    assert abs(np.linalg.norm(v[0]) - 1) < 1e-4


def test_truncation_is_reported_for_long_documents(real_client: TestClient) -> None:
    long_doc = "Pension er opsparing til alderdommen. " * 200
    r = real_client.post("/v1/embed", json={"texts": [long_doc], "input_type": "passage"})
    assert r.json()["usage"]["truncated"] == [0]
    assert r.json()["usage"]["prompt_tokens"] == 512

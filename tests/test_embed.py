from __future__ import annotations

import base64

import numpy as np
from fastapi.testclient import TestClient

from tests.conftest import FakeModel


def test_embed_returns_one_normalised_vector_per_text_in_order(client: TestClient) -> None:
    texts = ["Hvornår kan jeg gå på pension?", "When can I retire?", "Pension"]
    r = client.post("/v1/embed", json={"texts": texts})

    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "fake-e5"
    assert body["dimensions"] == 8
    vecs = np.array(body["embeddings"])
    assert vecs.shape == (3, 8)
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, rtol=1e-5)
    # Order is preserved: embedding a single text gives the same vector as in the batch.
    single = client.post("/v1/embed", json={"texts": [texts[1]]}).json()["embeddings"][0]
    np.testing.assert_allclose(vecs[1], single, rtol=1e-6)


def test_input_type_controls_prefix(client: TestClient, fake_model: FakeModel) -> None:
    client.post("/v1/embed", json={"texts": ["a"], "input_type": "query"})
    client.post("/v1/embed", json={"texts": ["b"], "input_type": "passage"})
    client.post("/v1/embed", json={"texts": ["query: c"], "input_type": "query"})
    seen = [t for call in fake_model.calls for t in call]
    assert seen == ["query: a", "passage: b", "query: c"]  # no double prefix


def test_query_and_passage_embeddings_differ(client: TestClient) -> None:
    q = client.post("/v1/embed", json={"texts": ["x"], "input_type": "query"}).json()
    p = client.post("/v1/embed", json={"texts": ["x"], "input_type": "passage"}).json()
    assert q["embeddings"] != p["embeddings"]


def test_normalize_false_returns_raw_vectors(client: TestClient) -> None:
    r = client.post("/v1/embed", json={"texts": ["hello world"], "normalize": False})
    assert abs(np.linalg.norm(r.json()["embeddings"][0]) - 1.0) > 0.1


def test_base64_encoding_roundtrips_to_float_vectors(client: TestClient) -> None:
    texts = ["a b", "c"]
    f = client.post("/v1/embed", json={"texts": texts}).json()["embeddings"]
    b = client.post("/v1/embed", json={"texts": texts, "encoding_format": "base64"}).json()
    decoded = [np.frombuffer(base64.b64decode(s), dtype="<f4") for s in b["embeddings"]]
    np.testing.assert_allclose(decoded, f, rtol=1e-6)


def test_usage_counts_tokens_and_reports_truncation(client: TestClient) -> None:
    long_text = " ".join(["ord"] * 30)  # 30 words + prefix + 2 special > max_tokens=16
    r = client.post("/v1/embed", json={"texts": ["kort tekst", long_text]})
    assert r.status_code == 200
    usage = r.json()["usage"]
    assert usage["truncated"] == [1]
    assert usage["prompt_tokens"] == (2 + 1 + 2) + 16  # "query: kort tekst" + capped long text


def test_truncate_false_rejects_long_input_with_indices(client: TestClient) -> None:
    long_text = " ".join(["ord"] * 30)
    r = client.post("/v1/embed", json={"texts": ["ok", long_text], "truncate": False})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "input_too_long"
    assert err["details"][0]["loc"] == ["body", "texts", 1]
    assert err["details"][0]["max_tokens"] == 16


def test_models_endpoint_lists_default_model(client: TestClient) -> None:
    r = client.get("/v1/models")
    assert r.status_code == 200
    (card,) = r.json()["models"]
    assert card["name"] == "fake-e5"
    assert card["default"] is True
    assert card["dimensions"] == 8


def test_explicit_model_name_and_unknown_model(client: TestClient) -> None:
    assert client.post("/v1/embed", json={"texts": ["a"], "model": "fake-e5"}).status_code == 200
    r = client.post("/v1/embed", json={"texts": ["a"], "model": "gpt-embed-9000"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"

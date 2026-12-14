from __future__ import annotations

import threading
import time

from fastapi.testclient import TestClient

from embedding_api.main import create_app
from embedding_api.models.base import EmbeddingModel
from tests.conftest import FakeModel, make_settings, wait_ready


def test_not_ready_while_loading_then_ready(fake_model: FakeModel) -> None:
    release = threading.Event()

    def slow_factory(_s: object) -> EmbeddingModel:
        release.wait(5)
        return fake_model

    app = create_app(make_settings(), model_factory=slow_factory)
    with TestClient(app) as c:
        assert c.get("/health/live").status_code == 200
        assert c.get("/health/ready").json()["status"] == "loading"
        r = c.post("/v1/embed", json={"texts": ["a"]})
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "model_not_ready"
        assert r.headers["retry-after"] == "5"

        release.set()
        wait_ready(c)
        assert c.post("/v1/embed", json={"texts": ["a"]}).status_code == 200


def test_failed_load_fails_liveness_so_orchestrator_restarts() -> None:
    def broken(_s: object) -> EmbeddingModel:
        raise OSError("model files not found")

    app = create_app(make_settings(), model_factory=broken)
    with TestClient(app) as c:
        deadline = time.monotonic() + 5
        while c.get("/health/live").status_code == 200 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert c.get("/health/live").status_code == 503
        assert c.get("/health/ready").json()["status"] == "failed"


def test_metrics_endpoint_exposes_red_and_model_metrics(client: TestClient) -> None:
    client.post("/v1/embed", json={"texts": ["a", "b"], "input_type": "passage"})
    client.post("/v1/embed", json={"texts": []})
    text = client.get("/metrics").text
    assert 'embed_http_requests_total{method="POST",route="/v1/embed",status="200"}' in text
    assert 'embed_errors_total{code="validation_error"}' in text
    assert 'embed_texts_total{input_type="passage",model="fake-e5"}' in text
    assert 'embed_model_ready{model="fake-e5"} 1.0' in text
    assert "embed_inference_duration_seconds_bucket" in text
    assert "embed_batch_size_bucket" in text


def test_openapi_documents_embed_endpoint(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    op = spec["paths"]["/v1/embed"]["post"]
    assert {"200", "401", "422", "503", "504"} <= set(op["responses"])
    assert client.get("/docs").status_code == 200
    assert "/metrics" not in spec["paths"]

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from embedding_api.main import create_app
from tests.conftest import FakeModel, make_settings, wait_ready


@pytest.mark.parametrize(
    ("payload", "expected_loc"),
    [
        ({}, ["body", "texts"]),
        ({"texts": []}, ["body", "texts"]),
        ({"texts": "not a list"}, ["body", "texts"]),
        ({"texts": [1, 2]}, ["body", "texts", 0]),
        ({"texts": ["ok", "   "]}, ["body", "texts"]),
        ({"texts": ["ok"], "input_type": "document"}, ["body", "input_type"]),
        ({"texts": ["ok"], "normalise": True}, ["body", "normalise"]),  # typo -> rejected
        ({"texts": ["ok"], "encoding_format": "int8"}, ["body", "encoding_format"]),
    ],
)
def test_schema_validation_errors_use_the_envelope(
    client: TestClient, payload: dict[str, object], expected_loc: list[object]
) -> None:
    r = client.post("/v1/embed", json=payload)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "validation_error"
    assert err["request_id"] == r.headers["x-request-id"]
    assert any(d["loc"] == expected_loc for d in err["details"]), err["details"]


def test_validation_errors_never_echo_the_input_text(client: TestClient) -> None:
    secret = "CPR 010190-1234"
    r = client.post("/v1/embed", json={"texts": [secret], "input_type": "bogus"})
    assert r.status_code == 422
    assert secret not in r.text


def test_malformed_json(client: TestClient) -> None:
    r = client.post(
        "/v1/embed", content=b'{"texts": [', headers={"content-type": "application/json"}
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_too_many_texts(client: TestClient) -> None:
    r = client.post("/v1/embed", json={"texts": ["a"] * 9})  # max_batch_size=8
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_input"
    assert "max_batch_size" in r.json()["error"]["message"]


def test_text_too_many_characters(client: TestClient) -> None:
    r = client.post("/v1/embed", json={"texts": ["ok", "x" * 201]})  # max_text_chars=200
    assert r.status_code == 422
    assert r.json()["error"]["details"][0]["loc"] == ["body", "texts", 1]


def test_body_too_large_by_content_length(fake_model: FakeModel) -> None:
    app = create_app(make_settings(max_request_bytes=1024), model_factory=lambda _s: fake_model)
    with TestClient(app) as c:
        wait_ready(c)
        r = c.post("/v1/embed", json={"texts": ["x" * 2000]})
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


def test_body_too_large_when_streamed_without_content_length(fake_model: FakeModel) -> None:
    app = create_app(make_settings(max_request_bytes=1024), model_factory=lambda _s: fake_model)

    def chunks():  # generator body -> chunked transfer, no Content-Length header
        yield b'{"texts": ["'
        for _ in range(10):
            yield b"x" * 200
        yield b'"]}'

    with TestClient(app) as c:
        wait_ready(c)
        r = c.post("/v1/embed", content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


def test_unknown_route_and_wrong_method(client: TestClient) -> None:
    assert client.get("/v1/nope").json()["error"]["code"] == "not_found"
    r = client.get("/v1/embed")
    assert r.status_code == 405
    assert r.json()["error"]["code"] == "method_not_allowed"


def test_inference_failure_is_500_without_leaking_internals(
    client: TestClient, fake_model: FakeModel, caplog: pytest.LogCaptureFixture
) -> None:
    fake_model.fail = True
    with caplog.at_level(logging.ERROR):
        r = client.post("/v1/embed", json={"texts": ["a"]})
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "inference_failed"
    assert "CUDA" not in r.text  # internal detail stays in the logs...
    assert any("inference failed" in rec.message for rec in caplog.records)  # ...which have it

    fake_model.fail = False  # worker survived the failure and keeps serving
    assert client.post("/v1/embed", json={"texts": ["a"]}).status_code == 200


def test_unexpected_exception_becomes_generic_500(fake_model: FakeModel) -> None:
    app = create_app(make_settings(), model_factory=lambda _s: fake_model)

    @app.get("/boom")
    async def boom() -> None:
        raise ZeroDivisionError("secret internals")

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/boom")
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert "secret" not in r.text
    assert r.headers["x-request-id"] == r.json()["error"]["request_id"]


def test_timeout_returns_504(fake_model: FakeModel) -> None:
    fake_model.delay_s = 0.5
    app = create_app(make_settings(request_timeout_s=0.05), model_factory=lambda _s: fake_model)
    with TestClient(app) as c:
        wait_ready(c)
        r = c.post("/v1/embed", json={"texts": ["slow"]})
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "timeout"


def test_api_key_auth(fake_model: FakeModel) -> None:
    app = create_app(make_settings(api_keys=["s3cret"]), model_factory=lambda _s: fake_model)
    with TestClient(app) as c:
        wait_ready(c)
        body = {"texts": ["a"]}
        missing = c.post("/v1/embed", json=body)
        wrong = c.post("/v1/embed", json=body, headers={"Authorization": "Bearer nope"})
        ok = c.post("/v1/embed", json=body, headers={"Authorization": "Bearer s3cret"})
        health = c.get("/health/ready")  # probes never need credentials
    assert missing.status_code == wrong.status_code == 401
    assert missing.json()["error"]["code"] == "unauthorized"
    assert missing.headers["www-authenticate"] == "Bearer"
    assert ok.status_code == 200
    assert health.status_code == 200


def test_request_id_is_propagated_or_generated(client: TestClient) -> None:
    r = client.get("/health/live", headers={"X-Request-ID": "trace-abc.123"})
    assert r.headers["x-request-id"] == "trace-abc.123"
    r = client.get("/health/live", headers={"X-Request-ID": "bad id\nwith newline"})
    assert r.headers["x-request-id"] != "bad id\nwith newline"
    assert len(r.headers["x-request-id"]) == 32

"""Prometheus metrics, exposed at ``/metrics``.

Chosen to answer the questions an on-call engineer actually asks:

* Are users getting errors?               -> http_requests_total{status}, errors_total{code}
* Are users getting slow responses?       -> http_request_duration_seconds
* Is it the model or the queue?           -> inference_duration_seconds vs queue_wait_seconds
* Are we saturated?                       -> queue_depth, batch_size
* Is the model even up / which version?   -> model_ready, model_info
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)

HTTP_REQUESTS = Counter(
    "embed_http_requests_total", "HTTP requests by route and status.", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "embed_http_request_duration_seconds",
    "End-to-end HTTP latency.",
    ["method", "route"],
    buckets=_LATENCY_BUCKETS,
)
ERRORS = Counter("embed_errors_total", "Error responses by error code.", ["code"])

TEXTS = Counter("embed_texts_total", "Texts embedded.", ["model", "input_type"])
TOKENS = Counter("embed_tokens_total", "Tokens processed (after truncation).", ["model"])
TRUNCATED = Counter("embed_truncated_texts_total", "Texts truncated to max_tokens.", ["model"])

INFERENCE_LATENCY = Histogram(
    "embed_inference_duration_seconds",
    "Wall time of one batched forward pass.",
    ["model"],
    buckets=_LATENCY_BUCKETS,
)
QUEUE_WAIT = Histogram(
    "embed_queue_wait_seconds",
    "Time a request waited before its batch started.",
    ["model"],
    buckets=_LATENCY_BUCKETS,
)
BATCH_SIZE = Histogram(
    "embed_batch_size",
    "Texts per forward pass (dynamic batching efficiency).",
    ["model"],
    buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
)
QUEUE_DEPTH = Gauge("embed_queue_depth", "Texts waiting for inference.", ["model"])

MODEL_READY = Gauge("embed_model_ready", "1 when the model is loaded and serving.", ["model"])
MODEL_INFO = Gauge(
    "embed_model_info",
    "Static model metadata (value is always 1).",
    ["model", "model_id", "revision", "device", "dtype"],
)

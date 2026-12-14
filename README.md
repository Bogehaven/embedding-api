# Embedding API: multilingual-e5-large

[![CI](https://github.com/Bogehaven/embedding-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Bogehaven/embedding-api/actions/workflows/ci.yml)

A production-ready HTTP API that serves
[`intfloat/multilingual-e5-large`](https://huggingface.co/intfloat/multilingual-e5-large)
(1024-dim multilingual embeddings, 100+ languages incl. Danish) with FastAPI.

```bash
curl -s localhost:8000/v1/embed -H 'content-type: application/json' \
  -d '{"texts": ["Hvornår kan jeg gå på pension?"], "input_type": "query"}'
# {"model":"multilingual-e5-large","dimensions":1024,"embeddings":[[0.0287, ...]],
#  "usage":{"prompt_tokens":12,"truncated":[]}}
```

**Highlights**

* **Correct E5 usage by construction.** Clients say `input_type: query|passage`; the API adds the
  `query: ` / `passage: ` prefixes the model was trained with. Forgetting them is the most common
  way to silently get bad retrieval quality.
* **No silent truncation.** Texts over 512 tokens are reported in `usage.truncated`, or rejected
  with `truncate: false`.
* **Dynamic batching.** Concurrent requests are merged into one forward pass:
  **3.4-4.5x throughput and 3.5-4x lower median latency under load**, with no cost to
  single-request latency; re-measured on a heavily loaded machine the gain was 5.6-6.6x
  ([benchmarks](docs/performance.md)).
* **Operable.** JSON logs with request ids (and never the input text), Prometheus metrics,
  liveness/readiness probes, SLO burn-rate alerts and a correctness canary
  ([operations](docs/operations.md)).
* **Tested.** 39 fast API/unit tests against a fake model (~2 s) plus integration tests that
  check real retrieval quality in Danish, English and cross-lingually. Strict `mypy` and `ruff`
  in CI.

---

## Quick start

### Option A: Docker (CPU, nothing else to install)

```bash
docker build -t embedding-api .          # ~3.5 GB image, model baked in (pinned revision)
docker run --rm -p 8000:8000 embedding-api
```

Or `docker compose up --build` to also get Prometheus with the alert rules on
[localhost:9090](http://localhost:9090/alerts).

### Option B: Locally with [uv](https://docs.astral.sh/uv/)

```bash
uv sync --extra cpu            # or: uv sync --extra gpu   (CUDA build of torch)
uv run embedding-api           # serves on http://localhost:8000
```

The first start downloads the model (~2.2 GB) from Hugging Face into the HF cache. The server
answers `/health/live` immediately and `/health/ready` once the model is loaded and warmed up
(a few seconds on a GPU, ~10-30 s on CPU).

Then open **Swagger UI at <http://localhost:8000/docs>** (ReDoc: `/redoc`, spec: `/openapi.json`).

> Requires Python 3.12+. With `make` installed, `make help` lists shortcuts
> (`make install run test check docker-build compose canary loadtest`).

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/embed` | Embed 1-128 texts |
| `GET`  | `/v1/models` | Served models (name, revision, dims, device, dtype) |
| `GET`  | `/health/live` | Liveness: process is up (503 only if model load failed) |
| `GET`  | `/health/ready` | Readiness: model loaded and warmed up |
| `GET`  | `/metrics` | Prometheus metrics |
| `GET`  | `/docs` | Swagger UI |

### `POST /v1/embed`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `texts` | `string[]` (1..128) | required | Texts to embed; blank strings are rejected |
| `input_type` | `"query"` \| `"passage"` | `"query"` | Search query vs. document being searched. Use `query` for symmetric tasks (similarity, clustering) |
| `normalize` | `bool` | `true` | L2-normalise, so cosine similarity = dot product |
| `truncate` | `bool` | `true` | `true`: cut at 512 tokens and report it; `false`: reject with `input_too_long` |
| `encoding_format` | `"float"` \| `"base64"` | `"float"` | `base64` = little-endian float32, ~3x smaller responses |
| `model` | `string` | server default | See `GET /v1/models` |

Unknown fields are rejected (a typo like `"normalise"` fails loudly instead of being ignored).

**Python client example: semantic search**

```python
import httpx, numpy as np

api = httpx.Client(base_url="http://localhost:8000")
docs = ["Folkepensionsalderen er 67 år.", "Ratepension udbetales over mindst 10 år."]
D = np.array(api.post("/v1/embed", json={"texts": docs, "input_type": "passage"}).json()["embeddings"])
q = np.array(api.post("/v1/embed", json={"texts": ["When can I retire?"]}).json()["embeddings"][0])
print(docs[int(np.argmax(D @ q))])   # -> Folkepensionsalderen er 67 år.
```

### Errors

Every error, from validation to an unexpected crash, uses one envelope. Branch on `code`, and
quote `request_id` to find the exact log lines (it is also returned as the `X-Request-ID`
header):

```json
{"error": {"code": "input_too_long",
           "message": "Texts at indices [1] exceed the model's 512-token context. ...",
           "request_id": "5c0f3b2e9a7d4e1f8b6a2c3d4e5f6a7b",
           "details": [{"loc": ["body", "texts", 1], "tokens": 731, "max_tokens": 512}]}}
```

| HTTP | `code` | When |
|---|---|---|
| 401 | `unauthorized` | API keys are configured and none/wrong key sent |
| 404 | `model_not_found`, `not_found` | Unknown model / route |
| 413 | `payload_too_large` | Body > 2 MiB (checked before reading it) |
| 422 | `validation_error` | Schema violation (input text is **not** echoed back) |
| 422 | `invalid_input` | Too many texts / text too long in characters |
| 422 | `input_too_long` | > 512 tokens with `truncate: false` |
| 500 | `inference_failed`, `internal_error` | Model or server fault (details only in logs) |
| 503 | `model_not_ready`, `overloaded` | Loading, or queue full (load shedding); honour `Retry-After` |
| 504 | `timeout` | Inference exceeded `EMBED_REQUEST_TIMEOUT_S` |

---

## Configuration

All settings are environment variables (or a `.env` file), see
[`config.py`](src/embedding_api/config.py).

| Variable | Default | |
|---|---|---|
| `EMBED_MODEL_ID` / `EMBED_MODEL_REVISION` | `intfloat/multilingual-e5-large` / pinned commit | Pinning the revision means an upstream change cannot alter your vectors |
| `EMBED_DEVICE` | `auto` | `auto` picks `cuda` > `mps` > `cpu` |
| `EMBED_DTYPE` | `auto` | `float16` on CUDA, `float32` otherwise |
| `EMBED_MAX_BATCH_SIZE` | `128` | Max texts per request |
| `EMBED_MAX_TEXT_CHARS` | `8192` | Max characters per text |
| `EMBED_MAX_REQUEST_BYTES` | `2097152` | Max body size |
| `EMBED_BATCH_MAX_SIZE` | `64` | Max texts per forward pass |
| `EMBED_BATCH_MAX_WAIT_MS` | `0` | Extra wait to fill batches (0 = opportunistic batching) |
| `EMBED_MAX_QUEUE_SIZE` | `2048` | Queued texts before shedding load with 503 |
| `EMBED_REQUEST_TIMEOUT_S` | `30` | Per-request inference timeout |
| `EMBED_API_KEYS` | `[]` | JSON list; if set, `Authorization: Bearer <key>` is required |
| `EMBED_LOG_LEVEL` / `EMBED_LOG_FORMAT` | `INFO` / `json` | `console` for local dev |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | |

---

## Development

```bash
uv sync --extra cpu
uv run pytest                 # 39 tests, fake model, ~2 s
uv run pytest -m slow         # real model: Danish/English/cross-lingual retrieval checks
uv run ruff check . && uv run ruff format --check . && uv run mypy   # strict typing
```

```
src/embedding_api/
├── main.py            app factory, lifespan (background model load, warm-up, readiness)
├── api/routes.py      HTTP layer: /v1/embed, /v1/models, health, metrics, auth
├── service.py         use case: limits, prefixes, truncation policy, timeout, normalisation
├── batching.py        dynamic cross-request batching, back-pressure, cancellation
├── models/base.py     EmbeddingModel protocol: the seam for new models/backends
├── models/e5.py       multilingual-e5-large on transformers (pooling, fp16, length bucketing)
├── models/registry.py model name -> (model, batcher)
├── schemas.py         request/response contracts (= the Swagger docs)
├── errors.py          error taxonomy + single error envelope
├── middleware.py      request id, access log, HTTP metrics, body limit, last-resort 500
├── logging_config.py  JSON logs with request ids
├── metrics.py         Prometheus metrics
└── config.py          typed settings from env
ops/                   Prometheus config + alert rules (SLO burn rates)
scripts/canary.py      synthetic correctness probe
scripts/loadtest.sh    load test (oha)
```

## Further reading

* [docs/architecture.md](docs/architecture.md): request flow and design decisions
* [docs/performance.md](docs/performance.md): benchmarks and how to make inference faster
* [docs/operations.md](docs/operations.md): metrics, logs, alerts, canary and runbooks
* [docs/multi-model.md](docs/multi-model.md): extending to several embedding models
* [docs/presentation.html](docs/presentation.html): the slide deck for the walkthrough
* [docs/presentation-guide.md](docs/presentation-guide.md): talk timing, demo script and Q&A prep (Danish)

# Operations: detecting problems before users do

Three complementary signals, because each catches failures the others miss:

| Signal | Catches | Misses |
|---|---|---|
| **Metrics + SLO alerts** (Prometheus) | errors, latency, saturation, crashes | "200 OK but wrong vectors" |
| **Synthetic canary** (`scripts/canary.py`) | wrong model/revision, broken prefixes/pooling, a dead path with no traffic | per-customer issues |
| **Structured logs** (JSON, request id) | the *why* of an individual failure | trends |

## Metrics (`GET /metrics`)

| Metric | Type | Question it answers |
|---|---|---|
| `embed_http_requests_total{route,status}` | counter | Are users getting errors? (RED: rate, errors) |
| `embed_http_request_duration_seconds` | histogram | Are users getting slow responses? (RED: duration) |
| `embed_errors_total{code}` | counter | *Which* errors? (`overloaded` ≠ `inference_failed`) |
| `embed_inference_duration_seconds` | histogram | Is the model slow... |
| `embed_queue_wait_seconds` | histogram | ...or are we queueing? |
| `embed_queue_depth` | gauge | Saturation: scale-out signal for the HPA |
| `embed_batch_size` | histogram | Is batching effective? |
| `embed_texts_total`, `embed_tokens_total` | counter | Traffic/cost per model and input type |
| `embed_truncated_texts_total` | counter | Silent quality loss from over-long inputs |
| `embed_model_ready`, `embed_model_info{revision,device,dtype}` | gauge | What exactly is running where? |

Routes are labelled by template (`/v1/embed`), never by raw path, to keep cardinality bounded.

## Alerts (`ops/alerts.yml`)

Alerts page on **symptoms users feel**, using multi-window **SLO burn rates** (Google SRE
workbook). They fire fast for big outages, still catch slow leaks, and stay quiet for blips.
Causes become tickets.

| Alert | Condition | Severity |
|---|---|---|
| `EmbeddingErrorBudgetFastBurn` | 5xx ratio > 14.4x budget over 1h **and** 5m (99.9% SLO) | page |
| `EmbeddingErrorBudgetSlowBurn` | 5xx ratio > 6x budget over 6h **and** 30m | page |
| `EmbeddingLatencyHigh` | p95 > 500 ms for 10m | page |
| `EmbeddingAPIDown` | scrape target down 1m | page |
| `EmbeddingModelNotReady` | not ready for 5m | page |
| `EmbeddingCanaryFailing` | canary failing 10m | page |
| `EmbeddingLoadShedding` | any `overloaded` 503s for 5m | ticket: scale out |
| `EmbeddingQueueSaturating` | queue > 50% for 5m | ticket: latency will follow |
| `EmbeddingInferenceFailures` | `inference_failed` for 10m | ticket |
| `EmbeddingHighTruncationRate` | > 20% of texts truncated for 1h | ticket: a client should chunk |

Try it: `docker compose up --build`, then <http://localhost:9090/alerts>.

## The canary: catching what users would notice first

Most dangerous failures of an embedding service return **HTTP 200**: a deploy that changes
the model revision or dtype, a refactor that drops the `query: ` prefix, a pooling bug. Error
metrics stay green while search quality collapses, and the users find out first.

`scripts/canary.py` runs every minute against every environment (k8s CronJob / Azure
availability test) and asserts *behaviour*: Danish, English and cross-lingual queries must rank
the known-correct passage first by a margin, with 1024-d unit vectors. It pushes
`embed_canary_success` to a Pushgateway, which `EmbeddingCanaryFailing` alerts on. It also runs
in CI against the freshly built Docker image, so a broken image never ships.

Other "before users" practices:

* **Readiness gates traffic**: a pod gets traffic only after load and warm-up.
* **Deploy safety**: rolling/canary deploys gated on the canary plus burn-rate alerts, with
  automatic rollback (Argo Rollouts / Flagger analysis on the same PromQL).
* **Load shedding** turns overload into fast, retryable 503s with `Retry-After` instead of a
  cascade of timeouts.

## Logs

One JSON object per line on stdout, ready for Loki / ELK / Azure Monitor:

```json
{"ts":"2026-12-14T15:22:55.412+00:00","level":"INFO","logger":"embedding_api.access","msg":"request",
 "request_id":"de24e551...","method":"POST","path":"/v1/embed","status":200,"duration_ms":46.8,"client":"10.0.3.7"}
```

* Every line for a request carries its `request_id`, which is also returned to the client
  (header and error body). Support can go from a customer's error straight to the log lines.
* An upstream `X-Request-ID` (gateway) is honoured if well-formed, for end-to-end tracing.
* **Input text is never logged** (GDPR). Validation errors strip the echoed input too.

## Runbooks

### api-down
`up == 0`. Check pod status/events (OOMKilled? image pull?), then `kubectl logs --previous`.

### model-not-ready
Stuck in `loading` or `failed`: `GET /health/ready`, then logs for `model failed to load`. Common
causes: weights missing from the image, GPU not visible (`device=cuda` without a GPU), too
little memory (~3 GB RAM on CPU, ~1.5 GB VRAM fp16).

### error-rate
Break down by `embed_errors_total{code}`. `overloaded`: scale out. `inference_failed`: look up
the request ids in the logs (CUDA OOM → lower `EMBED_BATCH_MAX_SIZE`). `timeout`: see latency.

### latency
Compare `embed_queue_wait_seconds` (queueing → scale out) with
`embed_inference_duration_seconds` (model slower → device/dtype regression? Check
`embed_model_info`, noisy neighbour on the GPU node).

### canary
The API answers but the vectors are wrong. Check `embed_model_info` (revision/dtype) against
the expected values and diff the last deploy. Roll back first, investigate after.

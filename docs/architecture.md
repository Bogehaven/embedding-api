# Architecture and design decisions

## Request flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant M as ObservabilityMiddleware
    participant R as Route /v1/embed
    participant S as EmbeddingService
    participant B as DynamicBatcher (asyncio)
    participant W as Inference thread (1)
    C->>M: POST /v1/embed
    M->>M: request id, Content-Length check (413)
    M->>R: 
    R->>R: auth (401), ready? (503), pydantic schema (422)
    R->>S: EmbedRequest
    S->>S: limits (422), add query:/passage: prefix
    S->>S: count tokens (threadpool), truncate policy (422)
    S->>B: await embed(texts) with timeout (504)
    B->>B: queue full? (503 overloaded)
    Note over B: coalesce with other waiting requests
    B->>W: one forward pass for the whole batch
    W-->>B: vectors
    B-->>S: this request's rows
    S->>S: L2 normalise, float/base64, metrics
    S-->>C: 200 {embeddings, usage}
    M->>M: access log + latency/status metrics
```

## Layers

| Layer | File | Knows about HTTP? | Knows about torch? |
|---|---|---|---|
| Transport | `api/routes.py`, `middleware.py`, `errors.py` | yes | no |
| Use case | `service.py` | no | no |
| Scheduling | `batching.py` | no | no |
| Model | `models/e5.py` behind `models/base.py::EmbeddingModel` | no | yes |

The `EmbeddingModel` Protocol (`info`, `prepare`, `count_tokens`, `encode`) is the main seam.
It lets the whole HTTP stack be tested against a fake model in ~2 s, and new
models/backends plug in without touching anything above it.

## Decisions and trade-offs

**`transformers` directly instead of `sentence-transformers`.** Every step the model card
prescribes (prefix, tokenise/truncate at 512, mean-pool over the attention mask, normalise) is
visible in ~40 lines, and we control dtype, batching and token counting. Verified against the
model card's reference implementation: cosine similarity 1.00000 (fp16 GPU vs. fp32 CPU),
including truncated inputs.

**Prefixes are server-side (`input_type`).** E5 is trained with `query: `/`passage: `.
Omitting them still "works" but silently lowers retrieval quality. Making clients declare
intent instead of formatting strings removes that failure mode, and it generalises: other
models need different instructions, which `prepare()` hides.

**Truncation is explicit.** Embedding only the first 512 tokens of a long document is a quality
problem that never raises an error. The API reports truncated indices, offers
`truncate=false` for strict callers, and exports a truncation-rate metric with an alert.

**Validation in two tiers.** Static shape rules live in the Pydantic schema (and therefore in
Swagger). Operational limits that depend on configuration (batch size, characters, bytes)
are checked in the service/middleware with the same error envelope. The body-size check
happens *before* the body is read. Unknown fields are rejected (`extra="forbid"`).

**Errors: one envelope, stable codes, no leaks.** Clients branch on `error.code`; humans get a
message; support gets a `request_id`. Pydantic's default 422 echoes the offending *input*,
which for us is customer text, so the handler strips it. Unexpected exceptions become a generic
500 while the traceback goes to the log under the same request id.

**Logging: metadata, never content.** JSON lines with request id, latency, status, text and
token counts. Input texts are never logged: at a pension company they can contain personal
data (GDPR), and logs are copied to more places with looser access control than databases.

**Concurrency model.** The event loop never runs torch. All inference goes through *one*
dedicated thread fed by an asyncio batcher. That gives batching, no GPU contention, no CPU
oversubscription (torch already parallelises a single forward pass over all cores), and
natural back-pressure: a bounded queue sheds load with `503 + Retry-After` instead of queueing
unboundedly and timing everyone out.

**One model per process; scale with replicas.** Each uvicorn worker would load its own
2.2 GB copy, so the entrypoint runs one worker and scaling is horizontal (more
containers/pods behind a load balancer, HPA on queue depth or p95).

**Startup: load in the background, report readiness honestly.** `/health/live` answers at once
(no restart loops while a 2 GB model loads); `/health/ready` turns 200 only after load *and* a
warm-up forward pass (the first CUDA call is slow). A failed load makes liveness fail so the
orchestrator restarts the pod.

**Reproducibility.** Model revision pinned to a commit hash; lockfile with separate CPU/CUDA
torch builds (`uv sync --extra cpu|gpu`); Docker image bakes the weights in, runs as non-root,
and sets `HF_HUB_OFFLINE=1`, so production never talks to huggingface.co.

**Security basics.** Optional bearer API keys compared in constant time (an API gateway or
mTLS would typically own this in production); no CORS by default; request ids from callers
are validated before being echoed into logs and headers.

## What I would add next for real production

* AuthN/Z via the platform (Entra ID / OAuth2 client credentials at the API gateway), per-client
  quotas and rate limits.
* OpenTelemetry tracing (the request id is already the correlation key).
* Kubernetes manifests / Helm chart: probes as above, PodDisruptionBudget, HPA on
  `embed_queue_depth`, GPU node pool.
* An offline evaluation set from our own domain (queries and relevant documents in Danish) run
  in CI, so model or config changes are judged on retrieval quality, not just on whether the
  service stays up.

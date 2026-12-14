# Extending to several embedding models

## What is already in place

The service was built so a second model is a configuration change, not an API change:

* **Request contract**: `POST /v1/embed` takes an optional `model`; responses always say which
  model produced the vectors. `GET /v1/models` lists what is served, with revision and dimensions.
* **`EmbeddingModel` Protocol** (`models/base.py`): `prepare` (model-specific formatting:
  E5 prefixes, BGE/GTE instructions, nothing for others), `count_tokens`, `encode`, `info`.
* **`ModelRegistry`**: name → (model, its own batcher and queue), so models don't
  block each other. Metrics are labelled by `model`.

## The one rule: vectors from different models never mix

Two models, or two *revisions* of the same model, produce **incompatible vector spaces**.
Comparing a query embedded by model B against documents indexed with model A gives
plausible-looking nonsense and no error. So:

* Store `model` + `revision` alongside every vector (or one index/collection per model version).
* Name models with versions (`multilingual-e5-large@3d7cfbd`) and keep revisions pinned.
* Upgrading a model is a **re-indexing migration**: serve old and new side by side,
  backfill a new index (cache-friendly, the bulk path), shadow-compare quality, switch
  the read alias, then retire the old model. That is why serving several models at once matters
  even if "we only use one".

## Deployment options

| | A. Many models in one process | B. One deployment per model + router | C. Dedicated inference server |
|---|---|---|---|
| How | Register several models in the registry | Same image, `EMBED_MODEL_ID` per deployment; gateway routes on `model` | This API as gateway → TEI / Triton / KServe backends |
| Pros | Simplest; no extra infra | Independent scaling, rollouts, hardware per model; failure isolation | Best GPU efficiency, many models per GPU, optimised kernels |
| Cons | Memory adds up; noisy neighbours; one bad model restarts all | More deployments to run | Another system to operate |
| When | Dev, small models, low traffic | **Default for production** | High volume / many models |

My recommendation for PFA: **B**, with this service as the per-model unit and a thin router
(API gateway rule or a small routing layer) keyed on `model`. Evolve to **C** if GPU cost or
model count grows. The router is also where per-team quotas, auth and model deprecation
(`Deprecation`/`Sunset` headers) live.

## Choosing which models to add

Decide with data, not leaderboards: build a small labelled eval set from our own domain
(Danish pension questions → relevant documents) and measure recall@k / nDCG per model, plus
latency and cost. Public references: MTEB and the
[Scandinavian Embedding Benchmark](https://kennethenevoldsen.github.io/scandinavian-embedding-benchmark/).
Candidates: `multilingual-e5-base/small` (cheaper), `bge-m3` (8k context, hybrid sparse/dense),
domain fine-tunes of E5 on our own query/document pairs.

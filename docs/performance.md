# Performance: measurements and how to go faster

## Setup

* GPU: NVIDIA RTX 3060 12 GB (consumer Ampere), fp16. CPU: 16 threads, fp32, same machine.
* Load generator: [`oha`](https://github.com/hatoo/oha), closed loop, 2000 requests per level,
  1 query per request (~25 tokens), the typical online search shape. `scripts/loadtest.sh`.
* Server: `uv run embedding-api` with defaults.

> **Measuring the measurer.** My first benchmark used a Python `httpx` async client. It
> plateaued at ~240 req/s, and server metrics showed batches of only ~1.8 texts: the
> *client* was the bottleneck. With `oha` the same server does 650 req/s. Lesson: check
> server-side metrics (`embed_batch_size`, `embed_queue_wait_seconds`) before trusting a
> client-side number.

## Results (GPU, fp16, quiet machine)

**Dynamic batching OFF** (`EMBED_BATCH_MAX_SIZE=1`): each request gets its own forward pass.

| concurrency | req/s | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|---:|
| 1 | 169 | 5.8 | 6.6 | 7.9 |
| 32 | 170 | 187 | 195 | 201 |
| 64 | 146 | 382 | 600 | 604 |

**Dynamic batching ON** (default, `EMBED_BATCH_MAX_WAIT_MS=0`):

| concurrency | req/s | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|---:|
| 1 | 176 | 5.6 | 6.4 | 8.2 |
| 32 | **575** (3.4x) | **54** (3.5x lower) | 61 | 124 |
| 64 | **650** (4.5x) | **94** (4x lower) | 155 | 163 |

Without batching, throughput is flat at ~170 req/s and latency grows linearly with queue length.
With batching, the GPU does ~4x more useful work per pass.

### Re-run under heavy background CPU load

Re-measured later (torch 2.15 + CUDA 13.2) while unrelated processes kept the 16-core host at a
load average of ~20. Batching OFF and ON ran back-to-back under the same conditions:

| concurrency | OFF req/s | ON req/s | OFF p50 ms | ON p50 ms |
|---:|---:|---:|---:|---:|
| 1 | 70 | 66 | 14.3 | 15.2 |
| 32 | 69 | **385** (5.6x) | 464 | **80** (5.8x lower) |
| 64 | 64 | **423** (6.6x) | 1000 | **138** (7.3x lower) |

**Takeaway:** absolute numbers depend on the host. The Python HTTP tier is CPU-bound, so a busy
machine cuts throughput across the board. The *relative* gain from batching is robust, and it
grows under contention because every avoided forward pass saves CPU as well as GPU time.
Benchmark on the target hardware, with OFF/ON runs interleaved.

**Why `max_wait_ms = 0`?** A 5 ms batching window doubled single-request latency
(~6 → ~13 ms) while adding almost nothing under load: when the GPU is busy, requests pile up
by themselves and the next pass takes all of them ("opportunistic" or continuous batching).
A wait window only pays off for offline/bulk workloads; it stays a config knob.

**CPU (fp32, 16 threads):** ~110 ms p50 for a single query, 18 req/s at concurrency 16
(2.5x over sequential thanks to batching). Fine for low-volume or batch jobs; online search
at scale wants a GPU or the CPU optimisations below.

## Optimisations already in the code

| Technique | Where | Effect |
|---|---|---|
| fp16 on GPU | `e5.py::resolve_dtype` | ~2x speed, half the memory; cosine vs fp32 = 1.00000 |
| Pooling accumulated in fp32 | `e5.py::_average_pool` | no precision loss from fp16 |
| Cross-request dynamic batching | `batching.py` | 3.4-4.5x throughput (measured above) |
| Length-sorted micro-batches | `e5.py::encode` | minimal padding waste: attention is O(n²) in padded length |
| SDPA attention kernels | transformers default | fused attention |
| `torch.inference_mode()` | `e5.py::encode` | no autograd bookkeeping |
| Warm-up pass before readiness | `main.py` | first user request doesn't pay CUDA init |
| Tokenisation off the event loop | `service.py` | loop stays responsive under load |

## How to make it faster (roadmap, roughly by value per effort)

1. **Cache by content hash.** The model is deterministic (pinned revision), so
   `sha256(model, revision, input_type, text) -> vector` in Redis is an *exact* cache. Re-index
   jobs and popular queries hit it constantly. Typically the biggest win for the least risk.
2. **Token-budget batching.** Cap batches by `sum(tokens)` (e.g. 16k) instead of text count, so
   one batch of long passages cannot spike latency or OOM the GPU.
3. **ONNX Runtime / OpenVINO + INT8 quantisation for CPU.** Export with Hugging Face Optimum,
   dynamic INT8-quantise the linear layers: typically 2-3x faster on CPU and 4x smaller. *Must*
   be gated by a retrieval-quality eval on our own data (recall@k vs fp32), not by vibes. It
   slots in as another `EmbeddingModel` backend.
4. **A dedicated inference server for the GPU path.** Hugging Face
   [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference) (Rust,
   flash attention, token-based batching) or NVIDIA Triton + TensorRT (fp16/INT8 engines).
   Keep this API as the thin gateway that owns the contract, validation, auth, quotas and
   observability; it calls the inference server through the same Protocol.
5. **`torch.compile` / CUDA graphs** for the PyTorch path: 10-30% for fixed-shape buckets.
6. **Smaller model where quality allows.** `multilingual-e5-base` (768-d) / `-small` (384-d) are
   3-10x faster and cut vector-DB storage. Decide with an offline eval on Danish pension
   queries; don't guess.
7. **Separate the Python HTTP tier from GPU workers.** At ~650 req/s the event loop, not the GPU,
   becomes the limit. Run several API replicas in front of one GPU worker, or let
   TEI/Triton own the GPU.

## Reproduce

```bash
uv run embedding-api &                                   # defaults: batching on
scripts/loadtest.sh http://localhost:8000 1 32 64
EMBED_BATCH_MAX_SIZE=1 PORT=8001 uv run embedding-api &  # batching off
scripts/loadtest.sh http://localhost:8001 1 32 64
curl -s localhost:8000/metrics | grep -E 'embed_batch_size_(sum|count)'   # batching efficiency
```

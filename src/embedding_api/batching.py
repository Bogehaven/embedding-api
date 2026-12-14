"""Dynamic (cross-request) batching.

A transformer forward pass over 32 texts costs far less than 32 forward passes over one text,
especially on a GPU. Instead of running each HTTP request on its own, requests are put on a queue
and a single worker coalesces whatever is waiting (up to ``max_batch_size`` texts, waiting at
most ``max_wait_ms`` for stragglers) into one forward pass.

Properties worth calling out:

* **One inference thread.** The model is never invoked concurrently, so there is no GPU memory
  thrash or CPU oversubscription, and the event loop is never blocked by torch.
* **Back-pressure.** The queue is bounded in *texts*, not requests. When full, new work is
  rejected immediately with 503 + Retry-After instead of building an unbounded latency queue
  (fail fast > time out slowly).
* **Cancellation-aware.** If a caller times out or disconnects before its batch starts, its
  texts are dropped instead of wasting compute.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from embedding_api import metrics
from embedding_api.errors import InferenceFailed, ModelNotReady, Overloaded
from embedding_api.models.base import FloatArray

logger = logging.getLogger(__name__)

EncodeFn = Callable[[Sequence[str]], FloatArray]


@dataclass(slots=True)
class _Job:
    texts: Sequence[str]
    future: asyncio.Future[FloatArray]
    enqueued_at: float = field(default_factory=time.perf_counter)


class DynamicBatcher:
    def __init__(
        self,
        encode: EncodeFn,
        *,
        model_name: str,
        max_batch_size: int,
        max_wait_ms: float,
        max_queue_size: int,
    ) -> None:
        self._encode = encode
        self._model = model_name
        self._max_batch = max_batch_size
        self._max_wait = max_wait_ms / 1000
        self._max_queue = max_queue_size
        self._queue: asyncio.Queue[_Job] = asyncio.Queue()
        self._pending_texts = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self._worker: asyncio.Task[None] | None = None

    @property
    def pending_texts(self) -> int:
        return self._pending_texts

    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run(), name=f"batcher-{self._model}")

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        while not self._queue.empty():
            job = self._queue.get_nowait()
            if not job.future.done():
                job.future.set_exception(ModelNotReady("Server is shutting down."))
        self._pending_texts = 0
        metrics.QUEUE_DEPTH.labels(self._model).set(0)
        self._executor.shutdown(wait=True, cancel_futures=True)

    async def embed(self, texts: Sequence[str]) -> FloatArray:
        """Queue ``texts`` for inference and wait for their embeddings."""
        if self._worker is None:
            raise ModelNotReady()
        if self._pending_texts + len(texts) > self._max_queue:
            raise Overloaded()
        job = _Job(texts=texts, future=asyncio.get_running_loop().create_future())
        self._pending_texts += len(texts)
        metrics.QUEUE_DEPTH.labels(self._model).set(self._pending_texts)
        self._queue.put_nowait(job)
        return await job.future

    async def _collect(self) -> list[_Job]:
        """Block for the first job, then gather more until the batch is full or time is up."""
        jobs = [await self._queue.get()]
        size = len(jobs[0].texts)
        deadline = time.perf_counter() + self._max_wait
        while size < self._max_batch:
            try:
                job = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    job = await asyncio.wait_for(self._queue.get(), remaining)
                except TimeoutError:
                    break
            jobs.append(job)
            size += len(job.texts)
        return jobs

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            jobs = await self._collect()
            self._pending_texts -= sum(len(j.texts) for j in jobs)
            metrics.QUEUE_DEPTH.labels(self._model).set(self._pending_texts)

            # Callers that timed out / disconnected while queued: don't burn compute on them.
            jobs = [j for j in jobs if not j.future.done()]
            if not jobs:
                continue

            started = time.perf_counter()
            for j in jobs:
                metrics.QUEUE_WAIT.labels(self._model).observe(started - j.enqueued_at)
            texts = [t for j in jobs for t in j.texts]
            metrics.BATCH_SIZE.labels(self._model).observe(len(texts))

            try:
                vectors = await loop.run_in_executor(self._executor, self._encode, texts)
            except Exception:
                # One bad batch (e.g. CUDA OOM) must not kill the worker for everyone else.
                logger.exception("inference failed", extra={"batch_texts": len(texts)})
                for j in jobs:
                    if not j.future.done():
                        j.future.set_exception(InferenceFailed("Model inference failed."))
                continue

            elapsed = time.perf_counter() - started
            metrics.INFERENCE_LATENCY.labels(self._model).observe(elapsed)
            logger.debug(
                "batch done",
                extra={"batch_texts": len(texts), "jobs": len(jobs), "ms": round(elapsed * 1e3, 1)},
            )
            offset = 0
            for j in jobs:
                n = len(j.texts)
                if not j.future.done():
                    j.future.set_result(np.ascontiguousarray(vectors[offset : offset + n]))
                offset += n

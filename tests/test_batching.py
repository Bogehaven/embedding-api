from __future__ import annotations

import asyncio

import numpy as np
import pytest

from embedding_api.batching import DynamicBatcher
from embedding_api.errors import InferenceFailed, ModelNotReady, Overloaded
from tests.conftest import FakeModel


def _batcher(model: FakeModel, **kw: float) -> DynamicBatcher:
    opts: dict[str, float] = {"max_batch_size": 64, "max_wait_ms": 20, "max_queue_size": 1000}
    opts.update(kw)
    return DynamicBatcher(
        model.encode,
        model_name="fake",
        max_batch_size=int(opts["max_batch_size"]),
        max_wait_ms=opts["max_wait_ms"],
        max_queue_size=int(opts["max_queue_size"]),
    )


async def test_concurrent_requests_are_coalesced_into_one_forward_pass() -> None:
    model = FakeModel()
    b = _batcher(model)
    b.start()
    try:
        results = await asyncio.gather(*(b.embed([f"t{i}", f"u{i}"]) for i in range(10)))
    finally:
        await b.stop()

    assert len(model.calls) == 1 and len(model.calls[0]) == 20
    for i, r in enumerate(results):  # each caller gets exactly its own rows, in order
        np.testing.assert_array_equal(r, model.encode([f"t{i}", f"u{i}"]))


async def test_batch_size_cap_splits_work() -> None:
    model = FakeModel()
    b = _batcher(model, max_batch_size=4)
    b.start()
    try:
        await asyncio.gather(*(b.embed([str(i)]) for i in range(10)))
    finally:
        await b.stop()
    assert all(len(c) <= 4 for c in model.calls)
    assert sum(len(c) for c in model.calls) == 10


async def test_queue_full_sheds_load_immediately() -> None:
    model = FakeModel(delay_s=0.2)
    b = _batcher(model, max_queue_size=3, max_wait_ms=0)
    b.start()
    try:
        first = asyncio.create_task(b.embed(["a"]))
        await asyncio.sleep(0.05)  # worker is now busy with "a"; queue is empty
        queued = asyncio.create_task(b.embed(["b", "c", "d"]))  # fills queue to 3
        await asyncio.sleep(0)
        with pytest.raises(Overloaded):
            await b.embed(["e"])
        await asyncio.gather(first, queued)
    finally:
        await b.stop()


async def test_cancelled_callers_are_skipped() -> None:
    model = FakeModel(delay_s=0.1)
    b = _batcher(model, max_wait_ms=0)
    b.start()
    try:
        busy = asyncio.create_task(b.embed(["busy"]))
        await asyncio.sleep(0.02)
        doomed = asyncio.create_task(b.embed(["doomed"]))
        await asyncio.sleep(0)
        doomed.cancel()
        await busy
        await asyncio.sleep(0.05)
    finally:
        await b.stop()
    assert ["doomed"] not in model.calls


async def test_failure_propagates_to_all_callers_and_worker_survives() -> None:
    model = FakeModel()
    b = _batcher(model)
    b.start()
    try:
        model.fail = True
        results = await asyncio.gather(b.embed(["a"]), b.embed(["b"]), return_exceptions=True)
        assert all(isinstance(r, InferenceFailed) for r in results)
        model.fail = False
        assert (await b.embed(["c"])).shape == (1, 8)
    finally:
        await b.stop()


async def test_embed_before_start_or_after_stop_is_not_ready() -> None:
    b = _batcher(FakeModel())
    with pytest.raises(ModelNotReady):
        await b.embed(["a"])
    b.start()
    await b.stop()
    with pytest.raises(ModelNotReady):
        await b.embed(["a"])

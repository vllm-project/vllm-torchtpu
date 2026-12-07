# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reference tests for the host-cycle flags on vLLM v0.32.0.

Each flag must be inert when unset, and when set must give the same results
as the stock vLLM code it replaces (same block hashes, same sampled tokens,
same aggregated KV transfer completions, same index arrays).
"""

from __future__ import annotations

import collections
import gc
import hashlib
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.distributed.device_communicators.shm_broadcast import SpinCondition
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request

from vllm_torchtpu.core import defer_fin, fanin_late, preproc_in_wait
from vllm_torchtpu.runner import gc_at_waits, gc_worker, hostdiet

_FLAGS = (
    "VLLM_TPU_DEFER_FIN",
    "VLLM_TPU_FANIN_LATE",
    "VLLM_TPU_PREPROC_IN_WAIT",
    "VLLM_TPU_GC_WORKER",
    "VLLM_TPU_GC_WORKER_LOG",
    "VLLM_TPU_HD_REQVEC",
    "VLLM_TPU_HD_STAGE_CPU",
    "VLLM_TPU_GC_AT_WAITS",
)


def _patched_targets():
    return (
        SpinCondition.wait,
        SpinCondition.record_read,
        Scheduler._free_request_blocks,
        Scheduler.update_from_output,
        Scheduler.schedule,
        MultiprocExecutor.collective_rpc,
        EngineCore.preprocess_add_request,
        EngineCoreProc.__init__,
    )


def test_all_flags_off_install_nothing(monkeypatch):
    for name in _FLAGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gc_at_waits, "ENABLED", False)
    before = _patched_targets()
    callbacks = list(gc.callbacks)
    threshold = gc.get_threshold()

    defer_fin.patch_defer_fin()
    assert fanin_late.patch_fanin_late() is False
    preproc_in_wait.patch_preproc_in_wait()
    gc_at_waits.patch_gc_at_waits()
    assert gc_worker.start(SimpleNamespace(rank=0, local_rank=0)) is None

    assert _patched_targets() == before
    assert gc.callbacks == callbacks
    assert gc.get_threshold() == threshold
    assert not hostdiet.any_enabled()
    assert not gc_worker.is_log_on()


# --- VLLM_TPU_FANIN_LATE against vLLM's collective_rpc -----------------------


class _MQ:
    def __init__(self):
        self.items = collections.deque()

    def dequeue(self, timeout=None):
        return self.items.popleft()

    def readable(self):
        return bool(self.items)


class _Broadcast:
    def enqueue(self, item):
        pass


def _executor(n_ranks):
    return SimpleNamespace(
        rpc_broadcast_mq=_Broadcast(),
        response_mqs=[_MQ() for _ in range(n_ranks)],
        futures_queue=collections.deque(),
        is_failed=False,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=1)
        ),
    )


# Per step, per rank: request ids whose KV send finished on that rank.
_FINISHED = [
    ({"a"}, {"a"}),
    ({"b"}, set()),
    (set(), {"b"}),
    ({"c"}, set()),
    (set(), {"c"}),
    (set(), set()),
]


def _reply(step, rank):
    ok = WorkerProc.ResponseStatus.SUCCESS
    kv = KVConnectorOutput(finished_sending=set(_FINISHED[step][rank]) or None)
    if rank == 0:
        return ok, ModelRunnerOutput(
            req_ids=["r"],
            req_id_to_index={"r": 0},
            sampled_token_ids=[[1000 + step]],
            kv_connector_output=kv,
        )
    return ok, ModelRunnerOutput(req_ids=[], req_id_to_index={}, kv_connector_output=kv)


def _run(rpc, n_steps):
    ex = _executor(2)
    for step in range(n_steps):
        for rank in range(2):
            ex.response_mqs[rank].items.append(_reply(step, rank))
    agg = KVOutputAggregator(expected_finished_count=2)
    tokens, finished = [], []
    for step in range(n_steps):
        method = "execute_model" if step % 2 == 0 else "sample_tokens"
        out = rpc(ex, method, unique_reply_rank=0, kv_output_aggregator=agg)
        tokens.append(out.sampled_token_ids)
        finished.append(set(out.kv_connector_output.finished_sending or ()))
    return ex, tokens, finished


def test_fanin_late_matches_vllm_collective_rpc():
    n = len(_FINISHED)
    stock_ex, stock_tokens, stock_fin = _run(MultiprocExecutor.collective_rpc, n)
    late_ex, late_tokens, late_fin = _run(fanin_late.make_collective_rpc(), n)

    # Sampled tokens: bitwise the same on every step.
    assert late_tokens == stock_tokens
    # Every KV completion arrives, at most one step later than with vLLM.
    assert set().union(*late_fin) == set().union(*stock_fin) == {"a", "b", "c"}
    stock_step = {r: i for i, s in enumerate(stock_fin) for r in s}
    late_step = {r: i for i, s in enumerate(late_fin) for r in s}
    for req, i in stock_step.items():
        assert late_step[req] - i in (0, 1), (req, i, late_step[req])
    # vLLM read every reply; the late path leaves rank 1's last one queued
    # and drains it before the next RPC's reply.
    assert all(not mq.items for mq in stock_ex.response_mqs)
    late_ex.response_mqs[0].items.append((WorkerProc.ResponseStatus.SUCCESS, "pong"))
    rpc = fanin_late.make_collective_rpc()
    assert rpc(late_ex, "ping", unique_reply_rank=0) == "pong"
    assert all(not mq.items for mq in late_ex.response_mqs)


def test_fanin_late_non_step_rpcs_match_vllm():
    ok = WorkerProc.ResponseStatus.SUCCESS
    results = []
    for rpc in (MultiprocExecutor.collective_rpc, fanin_late.make_collective_rpc()):
        ex = _executor(3)
        for rank, mq in enumerate(ex.response_mqs):
            mq.items.append((ok, f"all-{rank}"))
            mq.items.append((ok, f"one-{rank}"))
        everyone = rpc(ex, "get_kv_cache_spec")
        ex.response_mqs[1].items.popleft()
        ex.response_mqs[2].items.popleft()
        single = rpc(ex, "check_health", unique_reply_rank=0)
        results.append((everyone, single))
    assert results[0] == results[1] == (["all-0", "all-1", "all-2"], "one-0")


def test_fanin_late_worker_failure_raises_like_vllm():
    for rpc in (MultiprocExecutor.collective_rpc, fanin_late.make_collective_rpc()):
        ex = _executor(2)
        ex.response_mqs[0].items.append((WorkerProc.ResponseStatus.FAILURE, "boom"))
        ex.response_mqs[1].items.append((WorkerProc.ResponseStatus.SUCCESS, "x"))
        with pytest.raises(RuntimeError, match="Worker failed with error 'boom'"):
            rpc(ex, "load_model")


# --- VLLM_TPU_PREPROC_IN_WAIT against vLLM's block hasher --------------------


def _sha256(obj) -> bytes:
    return hashlib.sha256(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)).digest()


@pytest.mark.parametrize("num_tokens", [0, 63, 64, 2048, 5000, 9000])
def test_preproc_sliced_hashes_match_vllm_block_hasher(monkeypatch, num_tokens):
    monkeypatch.setenv("VLLM_TPU_PREPROC_IN_WAIT", "5")
    monkeypatch.setattr(preproc_in_wait, "YIELD_S", 0.0)
    preproc_in_wait.WINDOW.set()
    init_none_hash(_sha256)
    hasher = get_request_block_hasher(64, _sha256)
    ids = [(i * 7919) % 50000 for i in range(num_tokens)]

    def make():
        return Request(
            request_id="r",
            prompt_token_ids=list(ids),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
        )

    stock = make()
    stock_hashes = hasher(stock)
    gated = make()
    sliced = preproc_in_wait.sliced_hashes(
        hasher, gated, preproc_in_wait.Gate(5_000_000)
    )
    assert sliced == stock_hashes
    assert len(sliced) == num_tokens // 64
    preproc_in_wait.WINDOW.clear()


# --- VLLM_TPU_DEFER_FIN: every deferred free runs, in order ------------------


def test_defer_fin_frees_in_order_within_max_lag():
    defer_fin.PENDING.clear()
    defer_fin._state["in_update"] = 0
    defer_fin._state["seq"] = 0
    freed = []

    class _Sched:
        requests: dict = {}

        def _free_request_blocks(self, req):
            freed.append(req.request_id)

        def update_from_output(self, reqs):
            for r in reqs:
                self._free_request_blocks(r)

        def schedule(self):
            return list(freed)

    defer_fin._ORIG["free"] = _Sched._free_request_blocks
    _Sched._free_request_blocks = defer_fin.make_free_request_blocks(
        _Sched._free_request_blocks
    )
    _Sched.update_from_output = defer_fin.make_update_from_output(
        _Sched.update_from_output
    )
    _Sched.schedule = defer_fin.make_schedule(_Sched.schedule)
    sched = _Sched()

    order = []
    for step in range(6):
        reqs = [SimpleNamespace(request_id=f"s{step}-{i}") for i in range(3)]
        order += [r.request_id for r in reqs]
        sched.update_from_output(reqs)
        seen = sched.schedule()
        # No wait ran: a free deferred before schedule q is flushed by
        # schedule q + MAX_LAG - 1 at the latest.
        lagged = 3 * max(0, step + 2 - defer_fin.MAX_LAG)
        assert seen == order[:lagged]
    defer_fin.flush_all()
    assert freed == order
    assert not defer_fin.PENDING


# --- VLLM_TPU_HD_REQVEC helpers -------------------------------------------


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_batched_arange_matches_concatenate(dtype):
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = rng.integers(0, 6, size=int(rng.integers(1, 80))).astype(np.int32)
        ref = np.concatenate([np.arange(k, dtype=dtype) for k in n])
        got = hostdiet.batched_arange(n, dtype)
        assert got.dtype == ref.dtype
        np.testing.assert_array_equal(got, ref)

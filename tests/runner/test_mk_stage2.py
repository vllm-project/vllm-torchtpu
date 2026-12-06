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
"""Row quarantine, stage 2: a quarantined request is ended alone.

The scheduler half runs vLLM's real AsyncScheduler (prefix caching on, two
steps in flight as EngineCore.step_with_batch_queue keeps them) with the two
wraps of core/row_quarantine.py on it, and fake step outputs that name
requests as the runner does. The worker half drives the adapter's flags check
with the fakes of test_mk_quarantine.py: the stamp read, the ids on the
step's ModelRunnerOutput, and the raises stage 2 keeps. The engine core's
decision runs on a fake core. CPU only.
"""

import collections
import time
import types

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.runner.test_mk_quarantine import (
    RANKS,
    copy_state,
    gathered,
    quar_engine,
    union_rows,
)
from vllm_torchtpu.core import row_quarantine as RQ
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler
from vllm_torchtpu.runner import mk_engine
from vllm_torchtpu.runner import mk_tables as MT
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput

BLOCK = 16
TOK = 11

# ---------------------------------------------------------------- the scheduler


def _scheduler(num_blocks=200, max_seqs=8, defer=False, kind="stock"):
    """vLLM's AsyncScheduler as tests/v1/core builds it, prefix caching on.
    `defer`: blocks of a finished request that a step in flight scheduled go
    back to the pool once that step's result is applied, as on the decode
    (a consumer KV connector with two steps in flight). `kind` picks the
    served class (see the `kind` fixture): "stock", "decode" (the stock class
    with --max-num-active-seqs and --max-num-inflight-kv-loads 2) or
    "prefill" (PrefixAwareScheduler with short prompts first)."""
    cache_config = CacheConfig(
        block_size=BLOCK, gpu_memory_utilization=0.9, enable_prefix_caching=True
    )
    cache_config.kv_cache_layout = "LBNHC"
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_seqs,
            max_num_batched_tokens=1024,
            max_model_len=4096,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            async_scheduling=True,
            **(
                {"max_num_active_seqs": max_seqs, "max_num_inflight_kv_loads": 2}
                if kind == "decode"
                else {"long_prefill_token_threshold": 512}
                if kind == "prefill"
                else {}
            ),
        ),
        model_config=ModelConfig(
            model="facebook/opt-125m", trust_remote_code=True, dtype="float16", seed=42
        ),
        cache_config=cache_config,
        device_config=DeviceConfig("cpu"),
        attention_config=AttentionConfig(backend=None),
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            )
        ],
    )
    if kind == "prefill":
        vllm_config.compilation_config.compile_sizes = [512, 1024]
    cls = PrefixAwareScheduler if kind == "prefill" else AsyncScheduler
    sched = cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        log_stats=False,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK,
    )
    sched.defer_block_free = defer
    assert type(sched) is cls
    return sched


_hash_ready = False


def _request(rid, prompt=None, n=40, client=0, max_tokens=64) -> Request:
    global _hash_ready
    if not _hash_ready:
        init_none_hash(sha256)
        _hash_ready = True
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    params.update_from_generation_config({}, 50256)
    return Request(
        request_id=rid,
        prompt_token_ids=list(prompt)
        if prompt is not None
        else [hash(rid) % 30000 + i for i in range(n)],
        sampling_params=params,
        pooling_params=None,
        mm_features=None,
        client_index=client,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


class Core:
    """The engine core's step loop at a batch queue of 2
    (EngineCore.step_with_batch_queue): schedule a step, and once two are in
    flight apply the older one's result, with the wraps on the scheduler."""

    def __init__(self, sched, wraps=True):
        self.scheduler = sched
        self.batch_queue_size = 2
        self.batch_queue = collections.deque(maxlen=2)
        self.wraps = RQ.RowQuarantineWraps(self) if wraps else None

    def schedule(self):
        out = self.scheduler.schedule()
        self.batch_queue.appendleft((None, out, None))
        return out

    def update(self, quar=(), tokens=None, before=None):
        """Applies the oldest step's result: one token TOK for each scheduled
        request (`tokens` overrides it by id), `quar` the ids the runner
        ended. `before` runs first, as the engine core applies aborts."""
        _, out, _ = self.batch_queue.pop()
        if before is not None:
            before()
        return out, self.scheduler.update_from_output(out, output(out, quar, tokens))


def output(out, quar=(), tokens=None) -> ModelRunnerOutput:
    ids = list(out.num_scheduled_tokens)
    m = ModelRunnerOutput(
        req_ids=ids,
        sampled_token_ids=[[(tokens or {}).get(r, TOK)] for r in ids],
    )
    if quar:
        RQ.set_quarantined(m, list(quar))
    return m


def blocks_of(sched, rid):
    """The request's blocks now (one group)."""
    (blocks,) = sched.kv_cache_manager.coordinator.get_blocks(rid)
    return list(blocks)


def table_ids(sched) -> set[int]:
    """Block ids the prefix-cache table holds."""
    table = sched.kv_cache_manager.block_pool.cached_block_hash_to_block
    # A hash maps to one block id; further blocks with that hash sit in
    # `_dup_ids` (vLLM 0.34's BlockHashToBlockMap).
    out = set(table._cache.values())
    for ids in table._dup_ids.values():
        out.update(ids)
    return out


def free_ids(sched) -> set[int]:
    pool = sched.kv_cache_manager.block_pool
    return {b.block_id for b in pool.free_block_queue.get_all_free_blocks()}


def ended(outs, rid):
    """The ERROR outputs of `rid` in an update's outputs."""
    return [
        o
        for eco in outs.values()
        for o in eco.outputs
        if o.request_id == rid and o.finish_reason == FinishReason.ERROR
    ]


def tokens_of(outs, rid):
    return [
        t
        for eco in outs.values()
        for o in eco.outputs
        if o.request_id == rid
        for t in o.new_token_ids
    ]


def running(core, rids):
    """Admits `rids` (each its own prompt) and runs until each has decoded a
    token with two steps in flight: returns the step schedule in flight."""
    for r in rids:
        core.scheduler.add_request(r if isinstance(r, Request) else _request(r))
    core.schedule()
    core.schedule()
    core.update()
    core.schedule()
    return core


@pytest.fixture(params=[False, True], ids=["free", "defer"])
def defer(request):
    return request.param


@pytest.fixture(params=["stock", "decode", "prefill"])
def kind(request, monkeypatch):
    """The served scheduler classes the wraps compose with: the stock class,
    the decode's (the stock class with vLLM 0.34's in-flight KV load cap) and
    the prefill's (PrefixAwareScheduler, short prompts first in a short step,
    taking the oldest long chunk)."""
    if request.param == "prefill":
        monkeypatch.setenv("TPU_PREFIX_AWARE_SHORT_PROMPTS", "first-short-step")
        monkeypatch.setenv("TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK", "1")
    return request.param


def test_one_bit_ends_that_request_and_the_others_tokens_are_appended(defer, kind):
    """r1 named in step N's output: it ends with ERROR and no token of step N,
    r0 and r2 get theirs; its blocks leave the prefix-cache table and go back
    to the free queue (with deferred frees, once step N + 1's result is in);
    its repeat in step N + 1's output is skipped."""
    sched = _scheduler(defer=defer, kind=kind)
    core = running(Core(sched), ["r0", "r1", "r2"])
    mine = blocks_of(sched, "r1")
    assert len(mine) == 3 and any(b.block_hash is not None for b in mine)
    before = {r: sched.requests[r].num_output_tokens for r in ("r0", "r2")}
    out, outs = core.update(quar=["r1"])
    assert "r1" in out.num_scheduled_tokens
    (err,) = ended(outs, "r1")
    assert err.new_token_ids == [] and "r1" not in sched.requests
    assert tokens_of(outs, "r0") == [TOK] and tokens_of(outs, "r2") == [TOK]
    for r in ("r0", "r2"):
        assert sched.requests[r].num_output_tokens == before[r] + 1
        assert sched.requests[r].status == RequestStatus.RUNNING
    ids = {b.block_id for b in mine}
    assert all(b.block_hash is None for b in mine)
    assert not ids & table_ids(sched)
    assert core.wraps.ended == 1
    core.schedule()
    out2, outs2 = core.update(quar=["r1"])
    assert "r1" in out2.num_scheduled_tokens and ended(outs2, "r1") == []
    assert core.wraps.ended == 1
    assert ids <= free_ids(sched)
    assert all(b.ref_cnt == 0 for b in mine)


def test_two_requests_in_one_step(defer, kind):
    sched = _scheduler(defer=defer, kind=kind)
    core = running(Core(sched), ["r0", "r1", "r2", "r3"])
    mine = blocks_of(sched, "r1") + blocks_of(sched, "r3")
    _, outs = core.update(quar=["r3", "r1", "r3"])
    assert len(ended(outs, "r1")) == 1 and len(ended(outs, "r3")) == 1
    assert tokens_of(outs, "r0") == [TOK] and tokens_of(outs, "r2") == [TOK]
    assert set(sched.requests) == {"r0", "r2"}
    assert not {b.block_id for b in mine} & table_ids(sched)


def test_a_request_sharing_prefix_blocks_with_a_healthy_one(defer, kind):
    """r1 shares r0's two full prompt blocks through the prefix cache. Ending
    r1 drops the shared blocks from the table; r0 keeps running on them and
    every block it holds keeps r0's one reference (with deferred frees, r1's
    reference goes once the step in flight that scheduled r1 is applied)."""
    sched = _scheduler(defer=defer, kind=kind)
    shared = [7000 + i for i in range(32)]
    core = Core(sched)
    sched.add_request(_request("r0", shared + [1, 2, 3, 4, 5, 6, 7, 8]))
    core.schedule()
    sched.add_request(_request("r1", shared + [9, 9, 9, 9, 9]))
    core.schedule()
    core.update()
    core.schedule()
    core.update()
    core.schedule()
    r0, r1 = blocks_of(sched, "r0"), blocks_of(sched, "r1")
    common = [a for a, b in zip(r0, r1) if a is b]
    assert len(common) == 2 and all(b.ref_cnt == 2 for b in common)
    _, outs = core.update(quar=["r1"])
    assert len(ended(outs, "r1")) == 1 and tokens_of(outs, "r0") == [TOK]
    assert all(b.ref_cnt == (2 if defer else 1) for b in common)
    assert blocks_of(sched, "r0")[:2] == common
    assert not {b.block_id for b in r1} & table_ids(sched)
    for _ in range(3):
        core.schedule()
        _, outs = core.update()
        assert tokens_of(outs, "r0") == [TOK]
    assert sched.requests["r0"].status == RequestStatus.RUNNING
    assert all(b.ref_cnt == 1 for b in blocks_of(sched, "r0"))


def test_an_abort_in_flight_gets_the_eviction_and_no_output(defer, kind):
    """The client aborts r1 while step N runs: the engine core applies the
    abort before step N's result, which frees r1's blocks with their hashes
    in the table. The wrap evicts the step's record of them and adds no
    output for r1."""
    sched = _scheduler(defer=defer, kind=kind)
    core = running(Core(sched), ["r0", "r1", "r2"])
    mine = blocks_of(sched, "r1")
    hashed = {b.block_id for b in mine if b.block_hash is not None}
    assert hashed

    def abort():
        sched.finish_requests(["r1"], RequestStatus.FINISHED_ABORTED)
        assert hashed <= table_ids(sched)

    _, outs = core.update(quar=["r1"], before=abort)
    assert all(o.request_id != "r1" for eco in outs.values() for o in eco.outputs)
    assert not hashed & table_ids(sched)
    assert all(b.block_hash is None for b in mine)
    assert core.wraps.ended == 0


def test_a_preemption_in_flight_ends_the_request_and_drops_its_token(defer, kind):
    """Step N + 1's schedule preempts a request of step N under block
    pressure, freeing its blocks with their hashes in the table and keeping
    it PREEMPTED. Step N's output names it: it is finished with ERROR, its
    step N token is not appended, and the step's record of its blocks is
    evicted.

    Under deferred frees (the decode), vLLM 0.34 preempts no request whose
    blocks a step in flight holds (Scheduler.schedule's
    _request_blocks_can_be_freed check before it picks a victim): the case
    asserts that the check refuses such a victim under block pressure and no
    request in flight is preempted. A vLLM that preempts it again fails here,
    where the handling above then has to be checked on the decode."""
    sched = _scheduler(num_blocks=12, max_seqs=4, defer=defer, kind=kind)
    refused: list[str] = []
    can_be_freed = sched._request_blocks_can_be_freed

    def counted(request):
        # No request finishes within these steps (max_tokens=400), so every
        # refusal is the preemption check's.
        ok = can_be_freed(request)
        if not ok:
            refused.append(request.request_id)
        return ok

    sched._request_blocks_can_be_freed = counted
    core = Core(sched)
    for r in ("r0", "r1", "r2"):
        sched.add_request(_request(r, n=47, max_tokens=400))
    core.schedule()
    victim = None
    for _ in range(80):
        nxt = core.schedule()
        older = core.batch_queue[-1][1]
        pre = set(nxt.preempted_req_ids or ())
        hit = pre & set(older.num_scheduled_tokens)
        if hit:
            victim = sorted(hit)[0]
            break
        core.update()
    if defer:
        assert victim is None, f"{victim} preempted while a step in flight holds it"
        assert refused, "no block pressure reached the preemption check"
        return
    assert not refused
    assert victim is not None, "no preemption of a request in flight"
    req = sched.requests[victim]
    assert req.status == RequestStatus.PREEMPTED and blocks_of(sched, victim) == []
    record = core.wraps.steps[id(older)].blocks[victim][0]
    hashed = {b.block_id for b in record if b.block_hash is not None}
    n_out = req.num_output_tokens
    _, outs = core.update(quar=[victim], tokens={victim: 4242})
    (err,) = ended(outs, victim)
    assert err.new_token_ids == [] and victim not in sched.requests
    assert 4242 not in req.output_token_ids and req.num_output_tokens == n_out
    assert not hashed & table_ids(sched)
    assert core.wraps.ended == 1


def test_the_named_request_as_its_clients_only_one():
    """r1 is client 1's only request: the stock update makes no outputs for
    client 1, and the wrap creates them to carry r1's ERROR output."""
    sched = _scheduler()
    core = running(Core(sched), [_request("r0"), _request("r1", client=1)])
    _, outs = core.update(quar=["r1"])
    assert [o.request_id for o in outs[1].outputs] == ["r1"]
    assert outs[1].outputs[0].finish_reason == FinishReason.ERROR
    assert tokens_of(outs, "r0") == [TOK]


def test_a_hashed_block_freed_then_allocated_carries_no_hash():
    """vLLM v0.29.0's BlockPool: a block freed with its hash stays in the
    table and in the free queue; taken from the free queue for a new owner it
    loses the hash (get_new_blocks evicts it), so the new owner's block is
    found by no earlier prefix."""
    sched = _scheduler(num_blocks=8)
    core = Core(sched, wraps=False)
    sched.add_request(_request("a", n=64))
    core.schedule()
    core.schedule()
    core.update()
    mine = blocks_of(sched, "a")
    hashed = [b for b in mine if b.block_hash is not None]
    assert len(hashed) >= 3
    sched.finish_requests(["a"], RequestStatus.FINISHED_STOPPED)
    pool = sched.kv_cache_manager.block_pool
    assert {b.block_id for b in hashed} <= table_ids(sched)
    assert {b.block_id for b in hashed} <= free_ids(sched)
    got = pool.get_new_blocks(pool.get_num_free_blocks())
    assert {b.block_id for b in hashed} <= {b.block_id for b in got}
    assert all(b.block_hash is None for b in got)
    assert table_ids(sched) == set()


def test_a_named_id_the_step_did_not_schedule_raises():
    sched = _scheduler()
    core = running(Core(sched), ["r0", "r1"])
    with pytest.raises(RuntimeError, match="did not schedule it"):
        core.update(quar=["zz"])
    out = core.schedule()
    core.wraps.steps.pop(id(out))
    core.batch_queue.pop()
    with pytest.raises(RuntimeError, match="no record of that step"):
        sched.update_from_output(out, output(out, ["r0"]))


def test_the_records_are_pruned_to_the_batch_queue_past_4_x_its_size():
    sched = _scheduler()
    core = Core(sched)
    core.wraps.steps = {i: object() for i in range(8)}
    keep = types.SimpleNamespace()
    core.wraps.steps[id(keep)] = "kept"
    core.batch_queue.appendleft((None, keep, None))
    sched.add_request(_request("r0"))
    out = core.schedule()
    assert set(core.wraps.steps) == {id(keep), id(out)}


def test_the_wraps_come_off_and_report_when_not_outermost():
    sched = _scheduler()
    core = Core(sched)
    w = core.wraps
    assert w.installed()
    inner = sched.update_from_output
    sched.update_from_output = lambda *a, **k: inner(*a, **k)
    assert not w.installed()
    w.uninstall()
    sched.update_from_output = inner
    assert w.installed()
    w.uninstall()
    assert not w.installed() and "schedule" not in vars(sched)


# ---------------------------------------------------------------- the worker


def qrows(hits=(), width=8):
    """Every rank's quarantine row, `hits` (rank, mask, layer, point, stamp)."""
    a = np.zeros((RANKS, width), np.int32)
    for rank, mask, layer, point, st in hits:
        a[rank, : MT.QUAR_STAMP + 1] = [mask, layer, point, st]
    return a


def stage2_engine(monkeypatch, g, entry=None, live=12, stamp_calls=0):
    eng = quar_engine(monkeypatch, g, entry, live)
    eng.quar_stage2 = True
    eng.quar_ended, eng._quar_logged = 0, None
    eng.stamp_calls = {64: stamp_calls}
    return eng


def released(eng, n_req=4):
    """Runs one admitted step and releases its output: the ModelRunnerOutput
    as get_output hands it to the executor."""
    x = torch.ones(64, dtype=torch.int32)
    eng._mk_step(None, 64, x, x, None)
    cs = copy_state()
    eng.attach_host_read(cs)
    ids = [f"cmpl-{i}" for i in range(n_req)]
    mro = ModelRunnerOutput(req_ids=ids)
    return AsyncTPUModelRunnerOutput(mro, cs, []).get_output()


def test_stamp_delta_is_wrap_aware():
    M = MT.STAMP_MOD
    assert MT.stamp_delta(5, 5) == 0
    assert MT.stamp_delta(6, 5) == 1 and MT.stamp_delta(4, 5) == -1
    assert MT.stamp_delta(1, M) == 1 and MT.stamp_delta(M, 1) == -1
    assert MT.stamp_delta(MT.stamp(M + 2), MT.stamp(M - 3)) == 5


def test_stage2_puts_the_ids_on_the_steps_output_and_logs_each_once(monkeypatch):
    """Rank 2's row under the call's stamp (1): request 2 is named, nothing
    raises, its id goes on the step's ModelRunnerOutput; two requests in one
    step are both named."""
    g = gathered(union_rows(), qrows([(2, 0b1111, 40, 0, 1)]))
    eng = stage2_engine(monkeypatch, g)
    out = released(eng)
    assert RQ.quarantined(out) == ["cmpl-2"] and eng.quar_ended == 1
    assert out.sampled_token_ids == [[0], [0], [0], [0]]
    g = gathered(union_rows(), qrows([(2, 0b0001, 3, 1, 1), (9, 0b1000, 7, 0, 1)]))
    eng = stage2_engine(monkeypatch, g)
    assert RQ.quarantined(released(eng)) == ["cmpl-2", "cmpl-9"]
    assert eng._quar_count() == 2


def test_a_stamp_behind_is_ignored_and_one_ahead_stops(monkeypatch):
    """The call takes stamp 6. Rows under stamp 5 (an earlier call's, left in
    the operand) are passed over; a row under 7 or under 0 raises
    RowQuarantineDefect; at the wrap stamp 0x7FFFFFFF is behind stamp 1."""
    g = gathered(union_rows(), qrows([(2, 0b1111, 40, 0, 5)]))
    eng = stage2_engine(monkeypatch, g, stamp_calls=5)
    assert RQ.quarantined(released(eng)) == [] and eng.quar_ended == 0
    g = gathered(union_rows(), qrows([(2, 0b1111, 40, 0, 5), (3, 0b1, 2, 0, 7)]))
    eng = stage2_engine(monkeypatch, g, stamp_calls=5)
    with pytest.raises(MT.RowQuarantineDefect, match="stamp 7, ahead of the step's 6"):
        released(eng)
    g = gathered(union_rows(), qrows([(4, 0b1, 2, 0, 0)]))
    eng = stage2_engine(monkeypatch, g, stamp_calls=5)
    with pytest.raises(MT.RowQuarantineDefect, match="stamp 0, which no call writes"):
        released(eng)
    g = gathered(union_rows(), qrows([(2, 0b1111, 40, 0, MT.STAMP_MOD)]))
    eng = stage2_engine(monkeypatch, g, stamp_calls=MT.STAMP_MOD)
    assert RQ.quarantined(released(eng)) == []


def test_stage2_keeps_every_other_raise(monkeypatch):
    """A union row raised beside a quarantine bit stops the engine; a bit on
    a row past the live rows, in the kernel row or the entry mask, is a
    defect; a step without a copy state (a read left at begin_step) raises
    RowQuarantined."""
    import vllm_torchtpu.utils as U

    g = gathered(union_rows([5]), qrows([(2, 0b1111, 40, 0, 1)]))
    with pytest.raises(MT.UnionOverflow, match="row quarantine zeroed"):
        released(stage2_engine(monkeypatch, g))
    g = gathered(union_rows(), qrows([(13, 0b0001, 4, 1, 1)]))
    with pytest.raises(MT.RowQuarantineDefect, match="row 52 \\(rank 13\\)"):
        released(stage2_engine(monkeypatch, g))
    entry = torch.zeros(64, dtype=torch.int32)
    entry[50] = 1
    g = gathered(union_rows(), qrows())
    with pytest.raises(MT.RowQuarantineDefect, match="row 50 \\(layer 0's entry\\)"):
        released(stage2_engine(monkeypatch, g, entry))
    monkeypatch.setattr(U, "synchronize_tensors", lambda *a, **k: None)
    g = gathered(union_rows(), qrows([(7, 0b0100, 9, 1, 1)]))
    eng = stage2_engine(monkeypatch, g, live=16)
    x = torch.ones(64, dtype=torch.int32)
    eng._mk_step(None, 64, x, x, None)
    with pytest.raises(MT.RowQuarantined, match="cmpl-7"):
        eng.begin_step(None, None, 1)


def test_layer_0s_entry_mask_names_requests_under_stage2(monkeypatch):
    """A live row of layer 0's entry mask names its request (row 21, request
    5) beside the kernel row's own (request 2)."""
    entry = torch.zeros(64, dtype=torch.int32)
    entry[21] = 1
    g = gathered(union_rows(), qrows([(2, 0b0001, 3, 1, 1)]))
    out = released(stage2_engine(monkeypatch, g, entry))
    assert RQ.quarantined(out) == ["cmpl-2", "cmpl-5"]


def test_a_worker_not_told_raises_as_stage1(monkeypatch):
    """The wraps absent (stage 2 refused or never asked): the worker raises
    on the bit, its stamp current or not."""
    g = gathered(union_rows(), qrows([(2, 0b1111, 40, 0, 1)]))
    eng = stage2_engine(monkeypatch, g)
    eng.quar_stage2 = False
    with pytest.raises(MT.RowQuarantined, match="cmpl-2"):
        released(eng)
    g = gathered(union_rows(), qrows([(2, 0b1111, 40, 0, 9)]))
    eng = stage2_engine(monkeypatch, g)
    eng.quar_stage2 = False
    with pytest.raises(MT.RowQuarantined):
        released(eng)


def test_the_stage2_patch_installs_nothing_with_the_switch_off(monkeypatch):
    from vllm.v1.engine.core import EngineCore

    from vllm_torchtpu import mk_envs

    monkeypatch.setattr(mk_envs, "TPU_MK_QUAR_STAGE2", False, raising=False)
    init = EngineCore.__init__
    RQ.patch_engine_core_row_quarantine()
    assert EngineCore.__init__ is init
    assert not getattr(EngineCore, "_tpu_row_quarantine_patch", False)


# ---------------------------------------------------------------- the decision


class FakeExecutor:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def collective_rpc(self, method, args=()):
        self.calls.append((method, args))
        on, why = args
        return [
            {"rank": i, "on": on and a is None, "why": why if not on else a}
            for i, a in enumerate(self.answers)
        ]


def fake_core(monkeypatch, answers=(None, None), kv=None, offload=None):
    from vllm.v1.executor import multiproc_executor

    monkeypatch.setattr(multiproc_executor, "MultiprocExecutor", FakeExecutor)
    sched = _scheduler()
    cfg = types.SimpleNamespace(
        kv_transfer_config=kv,
        cache_config=types.SimpleNamespace(kv_offloading_size=offload),
    )
    return types.SimpleNamespace(
        scheduler=sched,
        batch_queue_size=2,
        batch_queue=collections.deque(),
        model_executor=FakeExecutor(list(answers)),
        vllm_config=cfg,
    )


def test_the_engine_core_turns_stage2_on_where_every_rank_agrees(monkeypatch):
    core = fake_core(monkeypatch)
    w = RQ.enable_stage2(core)
    assert w is not None and w.installed() and core._tpu_row_quarantine is w
    assert core.model_executor.calls == [(RQ.STAGE2_RPC, (True, None))]


def test_a_rank_refusing_turns_every_rank_off_and_takes_the_wraps_off(monkeypatch):
    core = fake_core(monkeypatch, answers=(None, "b64: no zero page"))
    assert RQ.enable_stage2(core) is None
    calls = core.model_executor.calls
    assert calls[0] == (RQ.STAGE2_RPC, (True, None))
    assert calls[1][1][0] is False and "rank 1: b64: no zero page" in calls[1][1][1]
    assert "schedule" not in vars(core.scheduler)


def _kv(name, role, extra):
    return types.SimpleNamespace(
        kv_connector=name, kv_role=role, kv_connector_extra_config=extra
    )


@pytest.mark.parametrize(
    "kv,offload,why",
    [
        (("TPURaidenConnector", "kv_producer", {}), None, "not read not to export"),
        (("TPURaidenOffloadingConnector", "kv_consumer", {}), None, "not read"),
        (("TPURaidenConnector", "kv_consumer", {"offload_tier": 1}), None, "offload"),
        (None, 4.0, "an offload tier is configured"),
        (("TPURaidenConnector", "kv_consumer", {}), None, None),
    ],
)
def test_the_engine_core_refusals(monkeypatch, kv, offload, why):
    core = fake_core(monkeypatch, kv=None if kv is None else _kv(*kv), offload=offload)
    w = RQ.RowQuarantineWraps(core)
    got = RQ.engine_refusal(core, w)
    assert (got is None) if why is None else (why in got)


def test_the_engine_core_refuses_the_flags_read_before_release(monkeypatch):
    from vllm_torchtpu import mk_envs

    core = fake_core(monkeypatch)
    w = RQ.RowQuarantineWraps(core)
    monkeypatch.setattr(mk_envs, "TPU_MK_CUT_FLAGS_AT_RELEASE", False, raising=False)
    assert "TPU_MK_CUT_FLAGS_AT_RELEASE" in RQ.engine_refusal(core, w)


def test_the_engine_core_refuses_an_executor_not_read(monkeypatch):
    core = fake_core(monkeypatch)
    core.model_executor = types.SimpleNamespace()
    w = RQ.RowQuarantineWraps(core)
    assert "is not read to carry" in RQ.engine_refusal(core, w)


def form_op(mla_read="gathered", sum_live="sum_live"):
    return types.SimpleNamespace(
        cfg={"mla_read": mla_read}, spec={"sum_live": sum_live} if sum_live else {}
    )


def test_the_workers_conditions(monkeypatch):
    """A rank refuses stage 2 without form A on a quarantine bucket's key (a
    read other than gathered, no stamp in the fill, a gather without the zero
    page) or with page 0 of a pool holding anything; with all of them it
    turns on."""
    import sys

    zero = types.ModuleType("bottomup.templates.sc_mlagather")
    zero.ZERO_TOKENS = 256
    monkeypatch.setitem(sys.modules, "bottomup.templates.sc_mlagather", zero)
    from vllm_torchtpu import mk_envs

    monkeypatch.setattr(mk_envs, "TPU_MK_CUT_FLAGS_AT_RELEASE", True, raising=False)
    eng = mk_engine.MkEngine.__new__(mk_engine.MkEngine)
    eng.rank, eng.unbound, eng.bound_why = 0, None, None
    eng.quar_buckets = frozenset({64})
    eng.geometry = types.SimpleNamespace(page=256)
    pools = {
        "nope": torch.zeros((4, 256, 8)),
        "index": torch.zeros((4, 256, 2), dtype=torch.uint8),
    }
    eng.layer_pools = [types.SimpleNamespace(layer=3, pools=pools)]
    eng.ops = {64: form_op()}
    assert eng.set_quar_stage2(True) == {"rank": 0, "on": True, "why": None}
    assert eng.quar_stage2
    eng.ops = {64: form_op(mla_read="span")}
    assert "not 'gathered'" in eng.set_quar_stage2(True)["why"] and not eng.quar_stage2
    eng.ops = {64: form_op(sum_live=None)}
    assert "no stamp" in eng.set_quar_stage2(True)["why"]
    eng.ops = {64: form_op()}
    del zero.ZERO_TOKENS
    assert "no zero page" in eng.set_quar_stage2(True)["why"]
    zero.ZERO_TOKENS = 256
    pools["nope"][0, 17, 3] = float("nan")
    pools["index"][0, 2, 1] = 1
    why = eng.set_quar_stage2(True)["why"]
    assert "page 0 holds non-zero words in 2 pools" in why and "3.nope 1" in why
    assert eng.page0_nonzero() == {"3.index": 1, "3.nope": 1}
    pools["nope"][0].zero_()
    pools["index"][0].zero_()
    assert eng.set_quar_stage2(False, "engine: no")["why"] == "engine: no"
    assert not eng.quar_stage2
    eng.layer_pools = [types.SimpleNamespace(layer=3, pools={"nope": None})]
    assert "could not be read" in eng.set_quar_stage2(True)["why"]
    assert not eng.quar_stage2
    eng.quar_buckets = frozenset()
    assert "no bucket has the row quarantine" in eng.set_quar_stage2(True)["why"]


# ---------------------------------------------------------------- cost (C6)


def test_the_wraps_and_the_stamp_cost_printed():
    """C6's host part: the schedule() wrap's record at 16 requests of 12,000
    blocks each, the update wrap on a step that ends nothing, the end of one
    request of 12,000 hashed blocks, and the stamp operand a call takes."""
    n_req, n_blk = 16, 12_000
    pool = BlockPool(n_req * n_blk + 1, enable_caching=True, hash_block_size=BLOCK)
    lists = {}
    for i in range(n_req):
        blk = pool.get_new_blocks(n_blk)
        for j, b in enumerate(blk):
            key = make_block_hash_with_group_id((i * n_blk + j).to_bytes(32, "big"), 0)
            b.set_block_hash(key)
            pool.cached_block_hash_to_block.insert(key, b)
        lists[f"r{i}"] = blk
    sout = types.SimpleNamespace(num_scheduled_tokens={r: 4 for r in lists})
    reqs = {}
    sched = types.SimpleNamespace(
        schedule=lambda: sout,
        update_from_output=lambda so, mro: {},
        kv_cache_manager=types.SimpleNamespace(
            coordinator=types.SimpleNamespace(get_blocks=lambda r: (lists.get(r, []),)),
            evict_blocks=pool.evict_blocks,
        ),
        requests=reqs,
    )
    core = types.SimpleNamespace(
        scheduler=sched, batch_queue_size=2, batch_queue=collections.deque()
    )
    w = RQ.RowQuarantineWraps(core)
    reps = 2000
    t = time.perf_counter()
    for _ in range(reps):
        sched.schedule()
    snap_us = (time.perf_counter() - t) / reps * 1e6
    empty = ModelRunnerOutput(req_ids=[])
    t = time.perf_counter()
    for _ in range(reps):
        sched.update_from_output(sout, empty)
    upd_us = (time.perf_counter() - t) / reps * 1e6
    w.steps[id(sout)] = RQ._Step(sout, {r: (lists[r],) for r in lists})
    mro = ModelRunnerOutput(req_ids=[])
    RQ.set_quarantined(mro, ["r3"])
    t = time.perf_counter()
    sched.update_from_output(sout, mro)
    end_ms = (time.perf_counter() - t) * 1e3
    assert all(b.block_hash is None for b in lists["r3"])
    assert all(b.block_hash is not None for b in lists["r4"])
    t = time.perf_counter()
    for n in range(reps):
        torch.tensor([MT.stamp(n)], dtype=torch.int32).to("cpu")
    stamp_us = (time.perf_counter() - t) / reps * 1e6
    print(
        f"\nC6 host: schedule() wrap record {snap_us:.2f} us a step "
        f"({n_req} requests x {n_blk} blocks); update wrap, nothing ended "
        f"{upd_us:.2f} us a step; end of one request "
        f"of {n_blk} hashed blocks {end_ms:.2f} ms; stamp operand "
        f"{stamp_us:.2f} us a call (CPU tensor)"
    )
    assert snap_us < 1000 and end_ms < 1000

# SPDX-License-Identifier: Apache-2.0
"""A decode's remote-KV admissions run in the engine core's token wait.

See `vllm_torchtpu.core.admit_off` (q38 SV-ADMIT ADMIT-OFF / ADMIT-AHEAD). A real vLLM ``Scheduler`` runs a KV-consumer
engine whose stand-in connector loads, asynchronously, every request that carries ``kv_transfer_params``, records
every registration / metadata build / finish, and (like the Raiden consumer) leaves a registered load in
``reqs_to_load`` when a request finishes before the next metadata build. The engine core is a real
``EngineCoreProc`` without ``__init__`` (its own ``_handle_client_request`` / ``add_request``) over a real input queue.

* Differential: the same arrivals, landings and finishes driven through a stock scheduler and through one whose
  admissions run in the wait give identical connector records (block ids included), scheduler outputs, queues,
  statuses, free and cached block counts after every pass, with and without the KV load pacing cap.
* Safety: back-outs leave nothing behind; the input queue is only taken from its head and only for ADDs; finishes of
  requests admitted in the wait are held until after the next ``schedule()``; in-wait starts are charged to the next
  pass's pacing cap; ineligible requests are left to ``schedule()``; no request is admitted twice.
* Window: only the main thread's waits that have lasted ``OPEN_AFTER_NS`` work; A/B windows follow the wall clock.
* Install: key off patches nothing; key on logs one engagement line from the engine core; the Car H patch stack keeps
  the KV decode fast path installed with the key on and off.
* Deferral (VLLM_TPU_ADMIT_OFF_DEFER): the note's unit cases and invariants, each against a control that breaks the part
  it covers.
"""

import collections
import os
import queue
import subprocess
import sys
import threading

import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.device_communicators import shm_broadcast
from vllm.distributed.device_communicators.shm_broadcast import SpinCondition
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu import envs

try:
    from vllm_torchtpu.core import admit_off as ao
except ImportError:
    pytest.skip("needs Q38_FORM=b1 (core/admit_off.py is in the b1 form)", allow_module_level=True)
if ao.check_fingerprints():
    pytest.skip(
        "the installed vLLM is not the release core/admit_off.py mirrors (v0.31.0, see check_fingerprints): the module "
        "does not install on it",
        allow_module_level=True,
    )
from vllm_torchtpu.core import kv_load_pacing  # noqa: E402

BLOCK_SIZE = 16
NUM_BLOCKS = 512
PROMPT_LEN = 40
KEYS = ("VLLM_TPU_ADMIT_OFF", "VLLM_TPU_ADMIT_OFF_AB_MS")
ADD = EngineCoreRequestType.ADD
ABORT = EngineCoreRequestType.ABORT


class AdmitTestConnector(KVConnectorBase_V1, SupportsHMA):
    """Scheduler half of a P/D consumer: loads ``params["num_tokens"]`` minus the local hit, async; records events."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        self.log: list[tuple] = []
        self.reqs_to_load: dict[str, tuple] = {}

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        params = request.kv_transfer_params
        if not params or params.get("_remote_kv_processed"):
            return 0, False
        if params.get("unknown"):
            return None, False
        count = max(params["num_tokens"] - num_computed_tokens, 0)
        return count, count > 0

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens > 0:
            ids = tuple(blocks.get_block_ids()[0])
            self.reqs_to_load[request.request_id] = ids
            self.log.append(("alloc", request.request_id, num_external_tokens, ids))
            request.kv_transfer_params["_remote_kv_processed"] = True

    def build_connector_meta(self, scheduler_output):
        self.log.append(("build", tuple(sorted(self.reqs_to_load))))
        self.reqs_to_load = {}
        return KVConnectorMetadata()

    def request_finished_all_groups(self, request, block_ids):
        # Like the Raiden consumer: a load registered but not yet built stays in reqs_to_load (a leak).
        self.log.append(("finish", request.request_id, request.request_id in self.reqs_to_load))
        return False, None

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


@pytest.fixture
def fresh(monkeypatch):
    """Restores every class attribute the patches touch and resets the module state."""
    for owner, names in ((Scheduler, ("schedule", "_handle_blocked_waiting_request", "finish_requests")),
                         (SpinCondition, ("wait", "record_read")), (EngineCoreProc, ("__init__",))):
        for name in names:
            monkeypatch.setattr(owner, name, owner.__dict__[name])
    for k in KEYS + ("VLLM_TPU_KV_LOAD_STARTS_PER_STEP",):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ao, "LIMIT", 4)
    monkeypatch.setattr(ao, "AB_MS", 0)
    monkeypatch.setattr(ao, "stats", {k: 0 for k in ao.stats})
    monkeypatch.setattr(ao, "_state", {"engine": None, "limit": 0, "seq": 0, "window_n": 0, "charge_due": 0,
                                       "stalled_seq": -1, "in_sched": False, "busy": False, "ab_window": None})
    ao.PENDING.clear()
    ao.HELD.clear()
    yield monkeypatch
    ao.PENDING.clear()
    ao.HELD.clear()


def _install(mp, limit=4, cap=0):
    if cap:
        mp.setenv("VLLM_TPU_KV_LOAD_STARTS_PER_STEP", str(cap))
        kv_load_pacing.patch_kv_load_pacing()
    mp.setattr(ao, "LIMIT", limit)
    ao.patch_admit_off()


def _vllm_config(max_num_seqs=16):
    return VllmConfig(
        scheduler_config=SchedulerConfig(max_num_seqs=max_num_seqs, max_num_batched_tokens=2048, max_model_len=2048,
                                         enable_chunked_prefill=True, is_encoder_decoder=False),
        model_config=ModelConfig(model="facebook/opt-125m", dtype="float16", seed=42, max_model_len=2048),
        cache_config=CacheConfig(block_size=BLOCK_SIZE, gpu_memory_utilization=0.9, cache_dtype="auto",
                                 enable_prefix_caching=True),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
    )


# Building a VllmConfig runs the TPU platform's check_and_update_config, which applies the platform_activation patches
# (the same-step prefix-hit patch among them: it wraps Scheduler.schedule). Do it once at import, so every fixture's
# snapshot of Scheduler.schedule already includes them; a fixture that restored the pre-activation attribute would
# leave the same-step patch half installed (its BlockPool wrappers without the per-pass reset).
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
_vllm_config()


def _scheduler(mp, *, max_num_seqs=16, num_blocks=NUM_BLOCKS, cls=Scheduler, role="kv_consumer"):
    mp.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    vllm_config = _vllm_config(max_num_seqs)
    vllm_config.kv_transfer_config = KVTransferConfig(kv_connector="AdmitTestConnector",
                                                      kv_connector_module_path=__name__, kv_role=role)
    kv_cache_config = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=[
        KVCacheGroupSpec(["layer"], FullAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=64,
                                                      dtype=torch.float16))])
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    init_none_hash(sha256)
    return cls(vllm_config=vllm_config, kv_cache_config=kv_cache_config,
               structured_output_manager=StructuredOutputManager(vllm_config), block_size=BLOCK_SIZE,
               hash_block_size=BLOCK_SIZE, log_stats=True)


def _req(i, *, n=PROMPT_LEN, remote=True, num_tokens=None, unknown=False, prompt_of=None):
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    if remote:
        p = {"num_tokens": n if num_tokens is None else num_tokens}
        if unknown:
            p["unknown"] = True
        params.extra_args = {"kv_transfer_params": p}
    j = i if prompt_of is None else prompt_of
    prompt = [1000 * (j + 1) + t for t in range(n)]
    return Request("r%02d" % i, prompt, params, None, block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256))


def _engine(sched):
    e = object.__new__(EngineCoreProc)
    e.scheduler = sched
    e.input_queue = queue.Queue()
    e.shutdown_state = EngineShutdownState.RUNNING
    return e


def _drain(e):
    """The busy loop's _process_input_queue after the wait."""
    while not e.input_queue.empty():
        e._handle_client_request(*e.input_queue.get_nowait())


def _window(calls=50):
    for _ in range(calls):
        ao.step_window()


def _summary(out):
    return ([r.req_id for r in out.scheduled_new_reqs], dict(out.num_scheduled_tokens), sorted(out.finished_req_ids))


def _snapshot(s):
    pool = s.kv_cache_manager.block_pool
    return dict(
        holding=[r.request_id for r in s.kv_holding_waiting], waiting=[r.request_id for r in s.waiting],
        running=[r.request_id for r in s.running], deferred=sorted(r.request_id for r in s.deferred_waiting),
        status={rid: (r.status, r.num_computed_tokens) for rid, r in sorted(s.requests.items())},
        free=pool.get_num_free_blocks(), cached=len(pool.cached_block_hash_to_block),
        inflight=sorted(r.request_id for r in s._inflight_prefills),
    )


def _land(s, ids):
    s._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving=set(ids)))


# Arrivals, landings (of the requests still loading) and finishes between passes. The prompts of r09 / r10 repeat
# r01 / r02's (local prefix hits on blocks hashed at least two passes before: an in-wait lookup treats the blocks the
# immediately preceding pass hashed as unwritten, see test_in_wait_lookup_treats_blocks_hashed_in_the_previous_pass_...).
SCRIPT = (
    ("arrive", (0, 1, 2)), ("pass",),
    ("arrive", (3,)), ("pass",),
    ("land", (0, 1)), ("pass",),
    ("arrive", (4, 5, 6, 7, 8)), ("pass",),
    ("pass",),
    ("land", (2, 3, 4)), ("finish", (0,)), ("pass",),
    ("pass",),
    ("arrive", (9, 10, 11)), ("pass",),
    ("land", (5, 6, 7, 8, 9, 10, 11)), ("pass",),
    ("finish", (1, 2)), ("arrive", (12,)), ("pass",),
    ("pass",),
)
PROMPT_OF = {9: 1, 10: 2}


def _drive(mp, lever, cls, cap):
    s = _scheduler(mp, cls=cls)
    e = _engine(s)
    if lever:
        ao.attach(e)
    rows = []
    for op in SCRIPT:
        if op[0] == "arrive":
            for i in op[1]:
                r = _req(i, prompt_of=PROMPT_OF.get(i))
                e.input_queue.put_nowait((ADD, (r, 0)))
            if not lever:
                _drain(e)
        elif op[0] == "land":
            ids = ["r%02d" % i for i in op[1]]
            _land(s, [x for x in ids if x in s.requests and s.requests[x].status == RequestStatus.WAITING_FOR_REMOTE_KVS])
        elif op[0] == "finish":
            s.finish_requests(["r%02d" % i for i in op[1]], RequestStatus.FINISHED_STOPPED)
        else:
            if lever:
                _window()
                _drain(e)
            out = s.schedule()
            rows.append((_summary(out), _snapshot(s), list(s.connector.log)))
    return rows


@pytest.mark.parametrize("cls,cap", [(Scheduler, 0), (AsyncScheduler, 0), (Scheduler, 2), (AsyncScheduler, 4)])
def test_differential_same_passes_as_schedule(fresh, cls, cap):
    _install(fresh, limit=4, cap=cap)
    stock = _drive(fresh, False, cls, cap)
    ao.PENDING.clear()
    lever = _drive(fresh, True, cls, cap)
    assert ao.stats["admitted"] >= 8, ao.stats
    for k, (a, b) in enumerate(zip(stock, lever)):
        assert a[0] == b[0], ("pass", k, "outputs")
        assert a[1] == b[1], ("pass", k, "state")
        assert a[2] == b[2], ("pass", k, "connector")
    assert len(stock) == len(lever)


def test_admitted_request_waits_for_its_load(fresh):
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    e.input_queue.put_nowait((ADD, (_req(1), 0)))
    _window()
    r = s.requests["r01"]
    assert r.status == RequestStatus.WAITING_FOR_REMOTE_KVS and r.num_computed_tokens == PROMPT_LEN
    assert [x.request_id for x in s.kv_holding_waiting] == ["r01"] and not s.waiting
    out = s.schedule()
    assert out.scheduled_new_reqs == [] and r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert s.connector.log == [("alloc", "r01", PROMPT_LEN, s.connector.log[0][3]), ("build", ("r01",))]
    _land(s, ["r01"])
    out = s.schedule()
    assert [x.req_id for x in out.scheduled_new_reqs] == ["r01"]


def test_no_double_admission(fresh):
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    for i in range(3):
        e.input_queue.put_nowait((ADD, (_req(i), 0)))
    _window()
    for _ in range(3):
        s.schedule()
        _window()
    allocs = [x[1] for x in s.connector.log if x[0] == "alloc"]
    assert allocs == ["r00", "r01", "r02"]
    ids = [r.request_id for r in s.kv_holding_waiting] + [r.request_id for r in s.waiting]
    assert sorted(ids) == ["r00", "r01", "r02"] and len(ids) == len(set(ids))


def test_abort_of_in_window_admission_is_held_until_after_next_schedule(fresh):
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    free0 = s.kv_cache_manager.block_pool.get_num_free_blocks()
    e.input_queue.put_nowait((ADD, (_req(1), 0)))
    _window()
    assert "r01" in ao.PENDING
    assert s.finish_requests(["r01"], RequestStatus.FINISHED_ABORTED) == []
    assert s.requests["r01"].status == RequestStatus.WAITING_FOR_REMOTE_KVS and ao.HELD
    s.schedule()
    kinds = [(x[0], x[1] if x[0] != "build" else x[1]) for x in s.connector.log]
    assert kinds == [("alloc", "r01"), ("build", ("r01",)), ("finish", "r01")]
    assert s.connector.log[-1] == ("finish", "r01", False)  # the load had gone out: no leak
    assert s.requests["r01"].status == RequestStatus.FINISHED_ABORTED and not ao.HELD and not ao.PENDING
    _land(s, ["r01"])
    assert "r01" not in s.requests and s.kv_cache_manager.block_pool.get_num_free_blocks() == free0


def test_pending_clears_at_schedule(fresh):
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    e.input_queue.put_nowait((ADD, (_req(1), 0)))
    _window()
    s.schedule()
    assert not ao.PENDING
    s.finish_requests(["r01"], RequestStatus.FINISHED_ABORTED)
    assert not ao.HELD and s.requests["r01"].status == RequestStatus.FINISHED_ABORTED


def test_pull_takes_only_a_head_add(fresh):
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    e.input_queue.put_nowait((ABORT, ["rxx"]))
    e.input_queue.put_nowait((ADD, (_req(1), 0)))
    _window()
    assert ao.stats["pulled"] == 0 and e.input_queue.qsize() == 2 and "r01" not in s.requests
    s.schedule()
    _drain(e)
    e.input_queue.put_nowait((ADD, (_req(2), 0)))
    e.input_queue.put_nowait((ABORT, ["r02"]))
    e.input_queue.put_nowait((ADD, (_req(3), 0)))
    _window()
    assert ao.stats["pulled"] == 1 and "r02" in s.requests and "r03" not in s.requests
    assert [x[0] for x in e.input_queue.queue] == [ABORT, ADD]


def test_backout_when_not_async_leaves_no_trace(fresh):
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    # r01 runs and finishes: its prompt's full blocks are cached.
    e.input_queue.put_nowait((ADD, (_req(1), 0)))
    _window()
    s.schedule()
    _land(s, ["r01"])
    s.schedule()
    s.finish_requests(["r01"], RequestStatus.FINISHED_STOPPED)
    s.schedule()
    # r02 repeats the prompt; its producer published only the 32 tokens the local hit covers: nothing to load.
    r = _req(2, prompt_of=1, num_tokens=32)
    before = _snapshot(s)
    log0 = len(s.connector.log)
    e.input_queue.put_nowait((ADD, (r, 0)))
    _window()
    after = _snapshot(s)
    assert ao.stats["backout"] == 1 and "r02" not in ao.PENDING, (ao.stats, r.status, s.connector.log[log0:])
    assert after["waiting"] == ["r02"] and after["holding"] == before["holding"]
    assert after["free"] == before["free"] and after["cached"] == before["cached"]
    assert r.status == RequestStatus.WAITING and r.num_computed_tokens == 0 and r not in s._inflight_prefills
    assert not [x for x in s.connector.log[log0:] if x[0] == "alloc"]


def test_in_wait_lookup_treats_blocks_hashed_in_the_previous_pass_as_unwritten(fresh):
    """Documented schedule-only difference: the same-step patch resets its unwritten set at the start of each pass, so a
    lookup in the wait right after a pass misses the blocks that pass hashed (the remote load covers them); one pass
    later they hit, as they would in schedule()."""
    from vllm.v1.core.block_pool import BlockPool

    assert getattr(BlockPool.get_cached_block, "_tpu_same_step_prefix_hit_patch", False)
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    e.input_queue.put_nowait((ADD, (_req(1), 0)))
    _window()
    s.schedule()
    _land(s, ["r01"])
    s.schedule()  # r01 lands and is scheduled: its prompt's full blocks are hashed in this pass
    e.input_queue.put_nowait((ADD, (_req(2, prompt_of=1), 0)))
    _window()
    s.schedule()
    e.input_queue.put_nowait((ADD, (_req(3, prompt_of=1), 0)))
    _window()
    allocs = {x[1]: x[2] for x in s.connector.log if x[0] == "alloc"}
    assert allocs == {"r01": PROMPT_LEN, "r02": PROMPT_LEN, "r03": PROMPT_LEN - 2 * BLOCK_SIZE}, allocs
    assert s.requests["r02"].status == s.requests["r03"].status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_unwritten_miss_counter_counts_a_real_miss_and_not_an_older_cached_block(fresh, monkeypatch):
    lines = []
    monkeypatch.setattr(ao.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    monkeypatch.setattr(ao, "LOG_EVERY", 1)
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    e.input_queue.put_nowait((ADD, (_req(1), 0)))
    _window()
    s.schedule()
    _land(s, ["r01"])
    s.schedule()  # pass k: A (r01) lands and is scheduled; its fresh prompt blocks are hashed in this pass
    e.input_queue.put_nowait((ADD, (_req(2, prompt_of=1), 0)))
    _window()  # B (r02), same fresh prefix, in the next wait: its hit stops at A's still-unwritten first block
    assert (ao.stats["unwritten_miss"], ao.stats["miss_tok"]) == (1, 2 * BLOCK_SIZE), ao.stats
    s.schedule()
    _land(s, ["r02"])
    s.schedule()  # B lands: its blocks re-insert the same hashes; the map keeps A's older block first
    e.input_queue.put_nowait((ADD, (_req(3, prompt_of=1), 0)))
    _window()  # control: the lookup gets A's older, written block, a hit, so no miss
    allocs = {x[1]: x[2] for x in s.connector.log if x[0] == "alloc"}
    assert allocs == {"r01": PROMPT_LEN, "r02": PROMPT_LEN, "r03": PROMPT_LEN - 2 * BLOCK_SIZE}, allocs
    assert (ao.stats["unwritten_miss"], ao.stats["miss_tok"], ao.stats["wait_tok"]) == (1, 2 * BLOCK_SIZE, 3 * PROMPT_LEN)
    runtime = [l for l in lines if l.startswith("ADMIT_AHEAD ")]
    assert len(runtime) == 3 and runtime[-1].endswith(" unwritten_miss=1 miss_tok=32 wait_tok=120"), runtime


def test_backout_when_blocks_do_not_fit_leaves_no_trace(fresh):
    _install(fresh)
    s = _scheduler(fresh, num_blocks=20)
    e = _engine(s)
    ao.attach(e)
    r = _req(1, n=400)
    free0 = s.kv_cache_manager.block_pool.get_num_free_blocks()
    e.input_queue.put_nowait((ADD, (r, 0)))
    _window()
    assert ao.stats["backout"] == 1 and ao.stats["admitted"] == 0
    assert [x.request_id for x in s.waiting] == ["r01"] and not s.kv_holding_waiting
    assert r.status == RequestStatus.WAITING and r.num_computed_tokens == 0
    assert s.kv_cache_manager.block_pool.get_num_free_blocks() == free0 and not s.connector.log


def test_backout_when_the_connector_cannot_match(fresh):
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    r = _req(1, unknown=True)
    e.input_queue.put_nowait((ADD, (r, 0)))
    _window()
    assert ao.stats["backout"] == 1 and [x.request_id for x in s.waiting] == ["r01"] and not s.connector.log


def test_in_window_starts_are_charged_to_the_next_pass(fresh):
    _install(fresh, limit=8, cap=2)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    assert ao._state["limit"] == 2
    for i in range(5):
        e.input_queue.put_nowait((ADD, (_req(i), 0)))
    _window()
    _drain(e)
    assert ao.stats["admitted"] == 2
    s.schedule()
    allocs = [x[1] for x in s.connector.log if x[0] == "alloc"]
    assert allocs == ["r00", "r01"], allocs
    assert ao.stats["charged"] == 2
    _window()
    s.schedule()
    allocs = [x[1] for x in s.connector.log if x[0] == "alloc"]
    assert allocs == ["r00", "r01", "r02", "r03"], allocs


def test_limit_caps_admissions_between_schedules(fresh):
    _install(fresh, limit=3)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    for i in range(5):
        e.input_queue.put_nowait((ADD, (_req(i), 0)))
    _window()
    assert ao.stats["admitted"] == 3 and e.input_queue.qsize() == 2


def test_ineligible_requests_are_left_to_schedule(fresh):
    _install(fresh)
    # No free running slot: the next pass could not start a load either.
    s = _scheduler(fresh, max_num_seqs=1)
    e = _engine(s)
    ao.attach(e)
    s.add_request(_req(0, remote=False))
    s.schedule()
    assert len(s.running) == 1
    e.input_queue.put_nowait((ADD, (_req(1), 0)))
    _window()
    assert ao.stats["admitted"] == 0 and ao.stats["ineligible"] == 1
    assert not [x for x in s.connector.log if x[0] == "alloc"]
    assert [x.request_id for x in s.waiting] == ["r01"]
    # A request without remote KV is not admitted in the wait.
    s2 = _scheduler(fresh)
    e2 = _engine(s2)
    ao.attach(e2)
    ao._state["stalled_seq"] = -1
    e2.input_queue.put_nowait((ADD, (_req(2, remote=False), 0)))
    _window()
    assert [x.request_id for x in s2.waiting] == ["r02"] and s2.requests["r02"].status == RequestStatus.WAITING


def test_engage_refuses_a_producer(fresh, monkeypatch):
    lines = []
    monkeypatch.setattr(ao.logger, "warning", lambda fmt, *a: lines.append(fmt % a))
    _install(fresh)
    s = _scheduler(fresh, role="kv_producer")
    ao.attach(_engine(s))
    assert ao._state["engine"] is None
    assert lines == ["ADMIT_OFF not engaged: not a KV consumer; admissions run in schedule() as before"], lines


class _Cond:
    pass


def test_only_long_main_thread_waits_admit(fresh, monkeypatch):
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    e.input_queue.put_nowait((ADD, (_req(1), 0)))
    clock = [10_000_000]
    monkeypatch.setattr(ao.time, "monotonic_ns", lambda: clock[0])
    c = _Cond()
    ao.note_wait(c)  # first wait() call of this wait: starts the clock
    clock[0] += ao.OPEN_AFTER_NS - 1
    ao.note_wait(c)
    assert ao.stats["pulled"] == 0
    # Another thread's wait never works, however long.
    t = threading.Thread(target=lambda: [ao.note_wait(c) for _ in range(3)])
    clock[0] += 10 * ao.OPEN_AFTER_NS
    t.start()
    t.join()
    assert ao.stats["pulled"] == 0
    ao.note_read(c)  # the read returned: the next wait starts afresh
    ao.note_wait(c)
    assert ao.stats["pulled"] == 0
    clock[0] += ao.OPEN_AFTER_NS
    ao.note_wait(c)
    assert ao.stats["pulled"] == 1 and ao.stats["admitted"] == 1


def test_ab_windows_follow_the_wall_clock(fresh, monkeypatch):
    _install(fresh)
    monkeypatch.setattr(ao, "AB_MS", 1000)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    now = [7 * 1_000_000_000]  # odd window: off
    monkeypatch.setattr(ao.time, "time_ns", lambda: now[0])
    e.input_queue.put_nowait((ADD, (_req(1), 0)))
    _window()
    assert ao.stats["admitted"] == 0 and ao.stats["pulled"] == 0 and ao.stats["ab_off"] > 0
    assert ao.ab_on(7 * 10**9) is False and ao.ab_on(8 * 10**9) is True
    now[0] = 8 * 1_000_000_000  # even window: on
    _window()
    assert ao.stats["admitted"] == 1


def test_key_off_patches_nothing(fresh, monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    assert envs.VLLM_TPU_ADMIT_OFF == 0 and envs.VLLM_TPU_ADMIT_OFF_AB_MS == 0
    monkeypatch.setattr(ao, "LIMIT", 0)
    before = (Scheduler.schedule, Scheduler._handle_blocked_waiting_request, Scheduler.finish_requests,
              SpinCondition.wait, SpinCondition.record_read, EngineCoreProc.__init__)
    ao.patch_admit_off()
    after = (Scheduler.schedule, Scheduler._handle_blocked_waiting_request, Scheduler.finish_requests,
             SpinCondition.wait, SpinCondition.record_read, EngineCoreProc.__init__)
    assert all(x is y for x, y in zip(before, after))


def test_key_on_installs_once_and_refuses_the_spinloop_extension(fresh, monkeypatch):
    orig = (Scheduler.schedule, Scheduler._handle_blocked_waiting_request, Scheduler.finish_requests)
    monkeypatch.setattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", True, raising=False)
    ao.patch_admit_off()
    assert (Scheduler.schedule, Scheduler._handle_blocked_waiting_request, Scheduler.finish_requests) == orig
    monkeypatch.setattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", False, raising=False)
    ao.patch_admit_off()
    ao.patch_admit_off()
    for fn in (Scheduler.schedule, Scheduler._handle_blocked_waiting_request, Scheduler.finish_requests,
               SpinCondition.wait, SpinCondition.record_read, EngineCoreProc.__init__):
        assert getattr(fn, ao._PATCH_FLAG, False)
    assert (Scheduler.schedule.__wrapped__, Scheduler._handle_blocked_waiting_request.__wrapped__,
            Scheduler.finish_requests.__wrapped__) == orig


def test_source_fingerprints_match_and_a_mismatch_refuses(fresh, monkeypatch):
    assert ao.check_fingerprints() == []
    monkeypatch.setitem(ao._FINGERPRINTS, "Scheduler.schedule", "0" * 16)
    orig = Scheduler.schedule
    ao.patch_admit_off()
    assert Scheduler.schedule is orig


def test_engine_core_logs_the_engagement_line(fresh, monkeypatch):
    lines = []
    monkeypatch.setattr(ao.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    s = _scheduler(fresh)

    def stub_init(self, *a, **k):
        self.scheduler = s
        self.input_queue = queue.Queue()
        self.shutdown_state = EngineShutdownState.RUNNING

    monkeypatch.setattr(EngineCoreProc, "__init__", stub_init)
    ao.patch_admit_off()
    lines.clear()
    eng = object.__new__(EngineCoreProc)
    EngineCoreProc.__init__(eng)
    assert lines == ["ADMIT_OFF engaged: remote-KV admissions run in the engine core's token wait "
                     "(up to 4 between schedules, after 2.0 ms of a wait; KV load pacing cap 0; AB 0 ms)"], lines
    assert ao._state["engine"] is eng


def test_runtime_line_at_the_first_admission_and_every_log_every(fresh, monkeypatch):
    lines = []
    monkeypatch.setattr(ao.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    monkeypatch.setattr(ao, "LOG_EVERY", 3)
    _install(fresh, limit=4)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    e.input_queue.put_nowait((ADD, (_req(90, unknown=True), 0)))  # backs out: no line
    _window()
    s.schedule()
    _drain(e)
    s.finish_requests(["r90"], RequestStatus.FINISHED_ABORTED)
    for i in range(7):
        e.input_queue.put_nowait((ADD, (_req(i), 0)))
    for _ in range(3):
        _window()
        s.schedule()
    runtime = [l for l in lines if l.startswith("ADMIT_AHEAD ")]
    assert [l.split()[1] for l in runtime] == ["ahead=1", "ahead=3", "ahead=6"], runtime
    assert all(" backout=1 " in l and " admit_ms_mean=" in l for l in runtime), runtime
    assert ao.stats["admitted"] == 7


def test_keys_are_registered_and_out_of_the_compile_key():
    import ast
    import pathlib

    assert all(k in envs.environment_variables for k in KEYS)
    src = pathlib.Path(ao.__file__).parents[1] / "compilation" / "tpu_compiler.py"
    ignored = None
    for node in ast.walk(ast.parse(src.read_text())):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_TPU_COMPILE_ENV_IGNORED" for t in node.targets
        ):
            ignored = {e.value for e in node.value.elts if isinstance(e, ast.Constant)}
    assert ignored is not None and all(k in ignored for k in KEYS)


def test_registry_installs_it_at_engine_core_after_pacing_and_defer_fin():
    from vllm_torchtpu import patch_registry

    targets = [p.target for p in patch_registry.PATCHES]
    t = "vllm_torchtpu.core.admit_off:patch_admit_off"
    assert patch_registry.PATCHES[targets.index(t)].stages == ("engine_core",)
    for earlier in ("vllm_torchtpu.core.kv_load_pacing:patch_kv_load_pacing",
                    "vllm_torchtpu.core.kv_decode_fast_path:patch_kv_decode_fast_path",
                    "vllm_torchtpu.core.defer_fin:patch_defer_fin"):
        assert targets.index(t) > targets.index(earlier)


STACK = r"""
import os, sys
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm_torchtpu import patch_registry
from vllm_torchtpu.core import kv_decode_fast_path as fp
WANT = ("vllm_torchtpu:_patch_vllm_same_step_prefix_hits", "vllm_torchtpu.core.kv_decode_fast_path:",
        "vllm_torchtpu.core.kv_load_pacing:", "vllm_torchtpu.core.preproc_in_wait:", "vllm_torchtpu.core.defer_fin:",
        "vllm_torchtpu.core.admit_off:")
names = ("allocate_slots", "cache_blocks", "free", "pop_blocks_for_free", "remove_skipped_blocks")
snap = None
before = None
order = []
for p in patch_registry.PATCHES:
    if not p.target.startswith(WANT):
        continue
    if p.target.startswith("vllm_torchtpu.core.kv_decode_fast_path:"):
        before = fp.check_fingerprints()
    patch_registry._invoke(p.target)
    order.append(p.target.split(":")[-1])
    if p.target.startswith("vllm_torchtpu.core.kv_decode_fast_path:"):
        snap = tuple(KVCacheManager.__dict__[n] for n in names)
from vllm_torchtpu.core import host_knobs
host_knobs.patch_engine_core_for_host_knobs()
order.append("host_knobs")
same = snap is not None and snap == tuple(KVCacheManager.__dict__[n] for n in names)
flag = bool(getattr(KVCacheManager.allocate_slots, fp._PATCH_FLAG, False))
from vllm.v1.core.sched.scheduler import Scheduler
from vllm_torchtpu.core import admit_off as ao
# check_fingerprints() hashes the installed KVCacheManager attributes, so after the fast path installs it lists its own
# wrappers; what matters is that it was empty when the fast path installed and that nothing replaced them since.
print("STACK order=%s fp_mismatch_at_install=%s fast_path_flag=%d kvm_unchanged=%d admit_off=%d fp_after=%s" % (
    ",".join(order), before, flag, same, int(getattr(Scheduler.finish_requests, ao._PATCH_FLAG, False)),
    fp.check_fingerprints()), flush=True)
"""


def _stack_env(admit):
    env = dict(os.environ, VLLM_TPU_KV_DECODE_FAST_PATH="1", VLLM_TPU_KV_LOAD_STARTS_PER_STEP="4",
               VLLM_TPU_PREPROC_IN_WAIT="30", VLLM_TPU_DEFER_FIN="1", VLLM_TPU_HOST_SWITCH_US="200",
               PYTHONDONTWRITEBYTECODE="1")
    env.pop("VLLM_TPU_ADMIT_OFF", None)
    if admit:
        env["VLLM_TPU_ADMIT_OFF"] = "4"
    return env


@pytest.mark.parametrize("admit", [True, False])
def test_car_h_stack_keeps_the_fast_path(admit):
    r = subprocess.run([sys.executable, "-c", STACK], env=_stack_env(admit), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True, timeout=600)
    line = [x for x in r.stdout.splitlines() if x.startswith("STACK ")]
    assert r.returncode == 0 and len(line) == 1, r.stdout[-3000:]
    assert "fp_mismatch_at_install=[] fast_path_flag=1 kvm_unchanged=1 admit_off=%d " % int(admit) in line[0], line[0]


# The deferral (VLLM_TPU_ADMIT_OFF_DEFER). Each check runs once under the rule and once under a control that breaks the
# part it covers; the check must hold under the rule and fail under the control.


@pytest.fixture
def dfr(fresh):
    """`fresh`, plus the deferral's key and state reset."""
    if not hasattr(ao, "DEFER"):
        pytest.skip("this form's core/admit_off.py has no deferral")
    fresh.setattr(ao, "DEFER", 0)
    fresh.setattr(ao, "_defer", {"k": 0, "cap": 0, "run": 0, "kind": "off", "skipped": False, "early_seq": {}})
    return fresh


def _defer_setup(mp, *, k=2, cap=4, limit=4, max_num_seqs=16, num_blocks=NUM_BLOCKS, queue_size=2):
    """A KV-consumer scheduler with the pacing cap and ADMIT_OFF installed, and an engine whose batch queue holds
    ``queue_size`` steps."""
    mp.setattr(ao, "DEFER", k)
    _install(mp, limit=limit, cap=cap)
    s = _scheduler(mp, max_num_seqs=max_num_seqs, num_blocks=num_blocks)
    e = _engine(s)
    e.batch_queue = collections.deque()
    e.batch_queue_size = queue_size
    ao.attach(e)
    return s, e


def _arrive(e, ids, **kw):
    for i in ids:
        e.input_queue.put_nowait((ADD, (_req(i, **kw), 0)))
    _drain(e)


def _pass(s, e, inflight=1):
    """One schedule() pass with ``inflight`` older steps in the engine's batch queue; returns the request ids whose
    loads the pass's connector metadata carries."""
    e.batch_queue.clear()
    e.batch_queue.extend(object() for _ in range(inflight))
    n = len(s.connector.log)
    s.schedule()
    builds = [x[1] for x in s.connector.log[n:] if x[0] == "build"]
    assert len(builds) == 1
    return builds[0]


def _allocs(s, start=0):
    return [x[1] for x in s.connector.log[start:] if x[0] == "alloc"]


def _ids(q):
    return [r.request_id for r in q]


def _rid(*ids):
    return tuple(f"r{i:02d}" for i in ids)


def _no_wait_reset(mp):
    """Control: an in-wait admission does not reset the count of deferring passes that skipped a request."""
    real = ao.step_window

    def step_window():
        run = ao._defer["run"]
        real()
        ao._defer["run"] = run

    mp.setattr(ao, "step_window", step_window)


def _no_empty_reset(mp):
    """Control: a pass with an empty waiting queue does not reset that count."""
    real = ao.pass_kind

    def pass_kind(sched):
        run = ao._defer["run"]
        kind = real(sched)
        ao._defer["run"] = run
        return kind

    mp.setattr(ao, "pass_kind", pass_kind)


def _defer_any_head(mp):
    """Control: D1 without its narrow-case condition on the head."""
    real = ao.pass_kind

    def pass_kind(sched):
        kind = real(sched)
        return "defer" if kind == "head" else kind

    mp.setattr(ao, "pass_kind", pass_kind)


@pytest.mark.parametrize("control", [None, "no_charge", "requeue_reversed"])
def test_defer_pass_starts_no_load_and_keeps_queue_order(dfr, control):
    """Section 6: a pass with a step in flight and an eligible head starts no load and keeps the queue order (I1)."""
    s, e = _defer_setup(dfr)
    if control == "no_charge":
        ao._defer["cap"] = 0  # the deferring pass is charged the in-wait count only
    elif control == "requeue_reversed":
        dfr.setattr(type(s.waiting), "prepend_requests", lambda self, reqs: self.extend(reqs))
    _arrive(e, range(4))
    build = _pass(s, e)
    order = _ids(s.waiting)
    fresh_after = all(r.status == RequestStatus.WAITING and r.num_computed_tokens == 0 for r in s.waiting)
    allocs_in_pass = _allocs(s)
    n = len(s.connector.log)
    _window()
    ok = (build == () and allocs_in_pass == [] and order == list(_rid(0, 1, 2, 3)) and fresh_after
          and _allocs(s, n) == list(_rid(0, 1, 2, 3)))
    assert ok is (control is None), (control, build, order, _allocs(s))
    if control is None:
        assert (ao.stats["defer"], ao.stats["defer_skip"], ao.stats["sched_admit_defer"]) == (1, 1, 0), ao.stats


@pytest.mark.parametrize("control", [None, "wait_backs_out"])
def test_next_wait_admits_the_deferred_head_and_its_load_rides_the_next_pass(dfr, control):
    """Section 6: the next wait admits the head; its load goes out one pass after a schedule admission would (I2)."""
    s, e = _defer_setup(dfr)
    if control == "wait_backs_out":
        dfr.setattr(ao, "admit_one", lambda sched, request: False)
    _arrive(e, [1])
    first = _pass(s, e)
    _window()
    r = s.requests["r01"]
    in_wait = r.status == RequestStatus.WAITING_FOR_REMOTE_KVS and "r01" in ao.PENDING and ao._defer["run"] == 0
    second = _pass(s, e)
    ok = first == () and in_wait and second == _rid(1) and _allocs(s) == ["r01"]
    assert ok is (control is None), (control, first, second, r.status, ao._defer)


def test_without_the_key_the_same_arrival_loads_in_the_first_pass(dfr):
    """The reference for the one-pass delay above: with the key at 0 the arrival's load goes out in the first pass."""
    s, e = _defer_setup(dfr, k=0)
    _arrive(e, [1])
    assert _pass(s, e) == _rid(1)
    assert ao.stats["defer"] == 0 and ao.stats["sched_admit_off"] == 1


@pytest.mark.parametrize("control", [None, "one_per_wait"])
def test_four_queued_are_admitted_in_one_wait_and_ride_one_pass(dfr, control):
    """Section 6 and I2b: a group of four deferred requests starts in one pass, as many start passes as without the
    key."""
    s, e = _defer_setup(dfr, limit=1 if control == "one_per_wait" else 4)
    _arrive(e, range(4))
    builds = [_pass(s, e)]
    for _ in range(5):
        _window()
        builds.append(_pass(s, e))
    starts = [b for b in builds if b]
    ok = builds[0] == () and builds[1] == _rid(0, 1, 2, 3) and len(starts) == 1
    assert ok is (control is None), (control, builds)


@pytest.mark.parametrize("control", [None, "no_fallback", "no_empty_reset"])
def test_after_k_deferring_passes_the_pass_admits_as_stock_up_to_the_cap(dfr, control):
    """Section 6 and I2's bound: with no in-wait admission, the K-th pass after the first deferral admits as stock, up to
    the cap; a pass with an empty waiting queue resets the count (D3)."""
    s, e = _defer_setup(dfr, k=2, cap=4)
    if control == "no_fallback":
        ao._defer["k"] = 10**9
    elif control == "no_empty_reset":
        _no_empty_reset(dfr)
    _arrive(e, range(6))
    builds = [_pass(s, e) for _ in range(5)]  # no wait opens between these passes
    _arrive(e, [6])
    builds.append(_pass(s, e))
    want = [(), (), _rid(0, 1, 2, 3), _rid(4, 5), (), ()]
    assert (builds == want) is (control is None), (control, builds)
    if control is None:
        assert (ao.stats["defer"], ao.stats["defer_skip"], ao.stats["fallback"]) == (3, 3, 2), ao.stats
        assert (ao.stats["sched_admit_fallback"], ao.stats["sched_admit_defer"]) == (6, 0), ao.stats
        assert [x.request_id for x in s.waiting] == ["r06"] and ao._defer["run"] == 1


@pytest.mark.parametrize("control", [None, "no_wait_reset"])
def test_in_wait_admissions_reset_the_fallback_count(dfr, control):
    """D3: each in-wait admission resets the count, so arrivals the wait serves keep being deferred, never falling back."""
    s, e = _defer_setup(dfr, k=2)
    if control == "no_wait_reset":
        _no_wait_reset(dfr)
    builds = []
    for i in range(3):
        _arrive(e, [i])
        builds.append(_pass(s, e))
        _window()
    builds.append(_pass(s, e))
    ok = builds == [(), _rid(0), _rid(1), _rid(2)] and ao.stats["fallback"] == 0 and ao.stats["sched_admit"] == 0
    assert ok is (control is None), (control, builds, ao.stats["fallback"])


@pytest.mark.parametrize("control", [None, "always_in_flight"])
@pytest.mark.parametrize("queue_size,inflight", [(2, 0), (0, 0), (3, 1)])
def test_a_pass_without_a_wait_after_its_send_is_stock(dfr, control, queue_size, inflight):
    """Section 6 and I7: an empty batch queue (start, idle), no batch queue, or a send that does not fill the queue
    leaves the pass stock."""
    s, e = _defer_setup(dfr, queue_size=queue_size)
    if queue_size == 0:
        e.batch_queue = None
    if control == "always_in_flight":
        dfr.setattr(ao, "step_in_flight", lambda engine: True)
    _arrive(e, range(3))
    if e.batch_queue is None:
        s.schedule()
        build = [x[1] for x in s.connector.log if x[0] == "build"][-1]
    else:
        build = _pass(s, e, inflight=inflight)
    ok = build == _rid(0, 1, 2) and ao.stats["defer"] == 0 and ao.stats["sched_admit_idle"] == 3
    assert ok is (control is None), (control, build, ao.stats["defer"])


def test_a_send_that_fills_a_deeper_batch_queue_defers(dfr):
    s, e = _defer_setup(dfr, queue_size=3)
    _arrive(e, range(3))
    assert _pass(s, e, inflight=2) == () and ao.stats["defer"] == 1


@pytest.mark.parametrize("control", [None, "no_charge"])
def test_the_cap_holds_with_in_wait_and_fallback_admissions_mixed(dfr, control):
    """Section 6 and I4: no pass's metadata starts more loads than the cap across deferring, fallback, in-wait and
    stock passes; the in-wait count is charged to the next pass whatever its kind."""
    if control == "no_charge":
        dfr.setattr(ao, "make_handle_blocked", lambda orig: orig)  # neither the in-wait nor the deferral charge
    s, e = _defer_setup(dfr, k=1, cap=4)
    _arrive(e, range(14))
    builds = [_pass(s, e)]  # defer
    builds.append(_pass(s, e))  # fallback: stock up to the cap
    _window()  # four in the wait
    builds.append(_pass(s, e, inflight=0))  # stock (no step in flight), charged the four
    builds.append(_pass(s, e))  # defer
    builds.append(_pass(s, e))  # fallback
    _window()
    builds.append(_pass(s, e, inflight=0))
    allocs = _allocs(s)
    ok = all(len(b) <= 4 for b in builds) and allocs == list(_rid(*range(14))) and sum(map(len, builds)) == 14
    assert ok is (control is None), (control, builds)
    if control is None:
        assert builds == [(), _rid(0, 1, 2, 3), _rid(4, 5, 6, 7), (), _rid(8, 9, 10, 11), _rid(12, 13)], builds


@pytest.mark.parametrize("control", [None, "no_hold"])
def test_abort_between_the_in_wait_admission_and_the_next_pass_is_held(dfr, control):
    """Section 6 and I5: a finish for a deferred request admitted in the wait is re-issued after the next pass, once its
    load is in the connector metadata."""
    if control == "no_hold":
        dfr.setattr(ao, "make_finish_requests", lambda orig: orig)
    s, e = _defer_setup(dfr)
    free0 = s.kv_cache_manager.block_pool.get_num_free_blocks()
    _arrive(e, [1])
    assert _pass(s, e) == ()
    _window()
    s.finish_requests(["r01"], RequestStatus.FINISHED_ABORTED)
    _pass(s, e)
    log = [x for x in s.connector.log if x[0] != "alloc"]
    ok = log[-2:] == [("build", _rid(1)), ("finish", "r01", False)]
    assert ok is (control is None), (control, log)
    if control is None:
        assert s.requests["r01"].status == RequestStatus.FINISHED_ABORTED and not ao.HELD
        _land(s, ["r01"])
        assert "r01" not in s.requests and s.kv_cache_manager.block_pool.get_num_free_blocks() == free0


def _head(kind, i):
    if kind == "no_remote_load":
        return _req(i, remote=False)
    r = _req(i)
    if kind == "kind":
        r.resumable = True
    else:
        r.num_preemptions = 1
    return r


@pytest.mark.parametrize("control", [None, "defer_any_head"])
@pytest.mark.parametrize("kind", ["kind", "not_fresh", "no_remote_load"])
def test_a_head_outside_the_narrow_case_is_not_deferred(dfr, control, kind):
    """Section 6: the pass is stock when the waiting queue's head is outside the narrow case."""
    s, e = _defer_setup(dfr)
    if control == "defer_any_head":
        _defer_any_head(dfr)
    head = _head(kind, 0)
    assert ao.ineligible(s, head) == kind
    e.input_queue.put_nowait((ADD, (head, 0)))
    _arrive(e, [1])
    build = _pass(s, e)
    scheduled = head.status == RequestStatus.RUNNING if kind == "no_remote_load" else "r00" in build
    ok = scheduled and ao.stats["defer"] == 0
    assert ok is (control is None), (control, kind, build, head.status)


@pytest.mark.parametrize("control", [None, "wait_without_slot_gate"])
def test_slot_gate_applies_to_the_deferral_and_the_wait(dfr, control):
    """I3: with no free running slot the pass is not deferred and the wait does not admit; once a slot frees, the
    head is deferred and the wait admits it through the same checks."""
    s, e = _defer_setup(dfr, max_num_seqs=1)
    if control == "wait_without_slot_gate":
        real = ao.ineligible
        dfr.setattr(ao, "ineligible", lambda sched, r: (lambda w: None if w == "no_slot" else w)(real(sched, r)))
    s.add_request(_req(0, remote=False))
    _pass(s, e, inflight=0)
    assert _ids(s.running) == ["r00"]
    _arrive(e, [1])
    blocked = _pass(s, e)
    _window()
    held_back = blocked == () and s.requests["r01"].status == RequestStatus.WAITING and ao.stats["defer"] == 0
    s.finish_requests(["r00"], RequestStatus.FINISHED_STOPPED)
    deferred = _pass(s, e)
    _window()
    admitted = _pass(s, e)
    ok = held_back and deferred == () and admitted == _rid(1) and ao.stats["inel_no_slot"] == 1
    assert ok is (control is None), (control, blocked, deferred, admitted, dict(ao.stats))


def _groups(mp, k, limit=4):
    """Arrivals between passes, each pass followed by a wait; returns (pass index, request ids) for every pass whose
    metadata starts loads, and each request's registered external tokens."""
    s, e = _defer_setup(mp, k=k, limit=limit)
    out = []
    for n, ids in enumerate(((0, 1, 2), (3,), (4, 5, 6, 7, 8), (), (), ())):
        _arrive(e, ids)
        b = _pass(s, e)
        if b:
            out.append((n, b))
        _window()
    return out, {x[1]: x[2] for x in s.connector.log if x[0] == "alloc"}


@pytest.mark.parametrize("control", [None, "one_per_wait"])
def test_workers_get_the_same_load_groups_one_pass_later(dfr, control):
    """I6 and I2b: the connector metadata carries the same groups of loads, with the same external tokens, as without
    the key, each one pass later; only the pass that carries a group moves."""
    stock, stock_tok = _groups(dfr, k=0)
    ao.PENDING.clear()
    dfr.setattr(ao, "stats", {k: 0 for k in ao.stats})
    dfr.setattr(ao, "_state", {"engine": None, "limit": 0, "seq": 0, "window_n": 0, "charge_due": 0,
                               "stalled_seq": -1, "in_sched": False, "busy": False, "ab_window": None})
    lever, lever_tok = _groups(dfr, k=2, limit=1 if control == "one_per_wait" else 4)
    assert [g for _, g in stock] == [_rid(0, 1, 2), _rid(3), _rid(4, 5, 6, 7), _rid(8)], stock
    ok = [g for _, g in lever] == [g for _, g in stock] and [n for n, _ in lever] == [n + 1 for n, _ in stock]
    assert ok is (control is None), (control, stock, lever)
    if control is None:
        assert lever_tok == stock_tok, (stock_tok, lever_tok)


def test_an_ab_window_that_is_off_leaves_the_pass_stock(dfr, monkeypatch):
    s, e = _defer_setup(dfr)
    monkeypatch.setattr(ao, "AB_MS", 1000)
    now = [7 * 1_000_000_000]
    monkeypatch.setattr(ao.time, "time_ns", lambda: now[0])
    _arrive(e, [0])
    assert _pass(s, e) == _rid(0) and ao.stats["sched_admit_off"] == 1
    now[0] = 8 * 1_000_000_000
    _arrive(e, [1])
    assert _pass(s, e) == () and ao.stats["defer"] == 1


def test_runtime_line_carries_the_deferral_counters(dfr, monkeypatch):
    """D4: deferring and fallback passes, schedule admissions by pass kind, early returns and ineligible reasons on the
    ADMIT_AHEAD line, before unwritten_miss / miss_tok / wait_tok."""
    lines = []
    monkeypatch.setattr(ao.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    monkeypatch.setattr(ao, "LOG_EVERY", 1)
    s, e = _defer_setup(dfr)
    _arrive(e, range(5))
    _pass(s, e)  # defer
    _window()  # r00..r03, then the limit
    _pass(s, e)  # defer (r04)
    _pass(s, e)  # defer
    _pass(s, e)  # fallback: r04 in schedule
    _pass(s, e)  # empty waiting queue: the count resets
    _arrive(e, [9], remote=False)
    _window()  # head r09 has no remote load: ineligible, then stalled
    _pass(s, e)  # head r09: stock
    _arrive(e, [6])
    _pass(s, e)  # defer
    _window()  # r06: the line
    line = [x for x in lines if x.startswith("ADMIT_AHEAD ")][-1]
    want = dict(defer=4, defer_skip=4, fallback=1, sched_admit=1, sched_admit_off=0, sched_admit_idle=0,
                sched_admit_head=0, sched_admit_fallback=1, sched_admit_defer=0, early_busy=0, early_in_sched=0,
                early_limit=1, early_stalled=1, inel_no_remote_load=1, inel_no_slot=0)
    got = dict(kv.split("=") for kv in line.split()[1:])
    assert {k: int(got[k]) for k in want} == want, line
    assert got["ahead"] == "5" and set("inel_" + r for r in ao.INELIGIBLE) <= set(got)
    assert line.endswith(" unwritten_miss=0 miss_tok=0 wait_tok=200"), line


def test_deferral_engagement_lines(dfr, monkeypatch):
    info, warn = [], []
    monkeypatch.setattr(ao.logger, "info", lambda fmt, *a: info.append(fmt % a))
    monkeypatch.setattr(ao.logger, "warning", lambda fmt, *a: warn.append(fmt % a))
    s, e = _defer_setup(dfr, k=2, cap=4)
    assert ao._defer["k"] == 2 and ao._defer["cap"] == 4
    assert info[-1].startswith("ADMIT_OFF deferral engaged: ") and "pacing cap 4" in info[-1] and "after 2 " in info[-1]
    # Without the pacing cap there is nothing to charge: not engaged, and a pass with a step in flight is stock.
    s2 = _scheduler(dfr)
    e2 = _engine(s2)
    e2.batch_queue = collections.deque()
    e2.batch_queue_size = 2
    monkeypatch.setattr(ao, "pacing_cap", lambda sched: 0)
    ao.attach(e2)
    assert ao._defer["k"] == 0 and warn[-1].startswith("ADMIT_OFF deferral not engaged: "), warn
    _arrive(e2, [0])
    assert _pass(s2, e2) == _rid(0) and ao.stats["defer"] == 0
    monkeypatch.setattr(ao, "LIMIT", 0)
    ao.patch_admit_off()
    assert warn[-1] == "VLLM_TPU_ADMIT_OFF_DEFER=2 ignored: VLLM_TPU_ADMIT_OFF is 0", warn


@pytest.mark.parametrize("control", [None, "not_excluded"])
def test_defer_key_is_registered_and_out_of_the_compile_key(monkeypatch, control):
    from vllm_torchtpu.compilation import tpu_compiler

    assert "VLLM_TPU_ADMIT_OFF_DEFER" in envs.environment_variables
    if control == "not_excluded":
        monkeypatch.setattr(tpu_compiler, "_TPU_COMPILE_ENV_IGNORED",
                            tpu_compiler._TPU_COMPILE_ENV_IGNORED - {"VLLM_TPU_ADMIT_OFF_DEFER"})
    monkeypatch.delenv("VLLM_TPU_ADMIT_OFF_DEFER", raising=False)
    off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv("VLLM_TPU_ADMIT_OFF_DEFER", "2")
    on = tpu_compiler._tpu_compile_env_factors()
    assert envs.VLLM_TPU_ADMIT_OFF_DEFER == 2
    assert (on == off) is (control is None)

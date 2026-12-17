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
"""A decode's remote-KV admissions run in the engine core's token wait.

See `vllm_torchtpu.core.admit_off`. A real vLLM ``Scheduler`` runs a KV-consumer engine
whose stand-in connector loads, asynchronously, every request that carries
``kv_transfer_params``, records every registration / metadata build / finish, and (like
the Raiden consumer) leaves a registered load in ``reqs_to_load`` when a request
finishes before the next metadata build. The engine core is a real ``EngineCoreProc``
without ``__init__`` (its own ``_handle_client_request`` / ``add_request``) over a real
input queue.

* Differential: the same arrivals, landings and finishes driven through a stock
  scheduler and through one whose admissions run in the wait give identical connector
  records (block ids included), scheduler outputs, queues, statuses, free and cached
  block counts after every pass, with and without the KV load pacing cap.
* Safety: back-outs leave nothing behind; the input queue is only taken from its head
  and only for ADDs; finishes of requests admitted in the wait are held until after the
  next ``schedule()``; in-wait starts are charged to the next pass's pacing cap;
  ineligible requests are left to ``schedule()``; no request is admitted twice.
* Window: only the main thread's waits that have lasted ``OPEN_AFTER_NS`` work.
* Install: key off patches nothing; key on logs one engagement line from the engine
  core.
* Deferral (VLLM_TPU_ADMIT_OFF_DEFER): the note's unit cases and invariants, each
  against a control that breaks the part it covers."""

import collections
import contextlib
import queue
import sys
import threading
from types import SimpleNamespace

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
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu import envs
from vllm_torchtpu.core import admit_off as ao
from vllm_torchtpu.core import kv_load_pacing

if ao.check_fingerprints():
    pytest.skip(
        "the installed vLLM is not the release core/admit_off.py mirrors (v0.34.0, "
        "see check_fingerprints): the module does not install on it",
        allow_module_level=True,
    )

BLOCK_SIZE = 16
NUM_BLOCKS = 512
PROMPT_LEN = 40
KEYS = ("VLLM_TPU_ADMIT_OFF", "VLLM_TPU_ADMIT_OFF_DEFER")
ADD = EngineCoreRequestType.ADD
ABORT = EngineCoreRequestType.ABORT


class AdmitTestConnector(KVConnectorBase_V1, SupportsHMA):
    """Scheduler half of a P/D consumer: loads ``params["num_tokens"]`` minus the local
    hit, async; records events."""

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
        # Like the Raiden consumer: a load registered but not yet built stays in
        # reqs_to_load (a leak).
        self.log.append(
            ("finish", request.request_id, request.request_id in self.reqs_to_load)
        )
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
    for owner, names in (
        (Scheduler, ("schedule", "_handle_blocked_waiting_request", "finish_requests")),
        (SpinCondition, ("wait", "record_read")),
        (EngineCoreProc, ("__init__",)),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, owner.__dict__[name])
    for k in KEYS + ("VLLM_TPU_KV_LOAD_STARTS_PER_STEP",):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_TPU_ADMIT_OFF", "4")
    monkeypatch.setattr(ao, "stats", {k: 0 for k in ao.stats})
    monkeypatch.setattr(
        ao,
        "_state",
        {
            "engine": None,
            "limit": 0,
            "seq": 0,
            "window_n": 0,
            "charge_due": 0,
            "stalled_seq": -1,
            "in_sched": False,
            "busy": False,
        },
    )
    ao.PENDING.clear()
    ao.HELD.clear()
    yield monkeypatch
    ao.PENDING.clear()
    ao.HELD.clear()


def _install(mp, limit=4, cap=0):
    if cap:
        mp.setenv("VLLM_TPU_KV_LOAD_STARTS_PER_STEP", str(cap))
        kv_load_pacing.patch_kv_load_pacing()
    mp.setenv("VLLM_TPU_ADMIT_OFF", str(limit))
    ao.patch_admit_off()


def _vllm_config(max_num_seqs=16):
    return VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=2048,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        model_config=ModelConfig(
            model="facebook/opt-125m", dtype="float16", seed=42, max_model_len=2048
        ),
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
    )


_SNAPSHOT_PREFIXES = ("vllm", "jax")
_MISSING = object()


def _namespaces():
    """(owner, copy of its namespace) for every loaded vllm / jax module and for each
    class it defines: everything the platform_activation patches rebind."""
    out = []
    seen = set()
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith(_SNAPSHOT_PREFIXES):
            continue
        out.append((mod, dict(vars(mod))))
        for value in list(vars(mod).values()):
            if (
                isinstance(value, type)
                and id(value) not in seen
                and getattr(value, "__module__", None) == name
            ):
                seen.add(id(value))
                out.append((value, dict(vars(value))))
    return out


def _restore(snapshot):
    """Put every snapshotted attribute back; drop the ones added since (patch markers
    included), except submodules a package gained by an import."""
    for owner, saved in snapshot:
        current = dict(vars(owner))
        for key, value in current.items():
            if key not in saved and not isinstance(value, type(sys)):
                with contextlib.suppress(AttributeError, TypeError):
                    delattr(owner, key)
        for key, value in saved.items():
            if current.get(key, _MISSING) is not value:
                with contextlib.suppress(AttributeError, TypeError):
                    setattr(owner, key, value)


@pytest.fixture(scope="module", autouse=True)
def _platform_activated():
    """Building a VllmConfig runs the TPU platform's check_and_update_config, which
    applies the platform_activation patches (the same-step prefix-hit patch among them:
    it wraps Scheduler.schedule). Do it once before this module's tests, so every
    fixture's snapshot of Scheduler.schedule already includes them (a fixture that
    restored the pre-activation attribute would leave the same-step patch half
    installed), and undo it afterwards: the patches would otherwise stay for every
    later module in the process."""
    from vllm_torchtpu import patch_registry

    snapshot = _namespaces()
    applied, declined = set(patch_registry._applied), set(patch_registry._declined)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
        _vllm_config()
        yield
    _restore(snapshot)
    patch_registry._applied.clear()
    patch_registry._applied.update(applied)
    patch_registry._declined.clear()
    patch_registry._declined.update(declined)


def _scheduler(
    mp, *, max_num_seqs=16, num_blocks=NUM_BLOCKS, cls=Scheduler, role="kv_consumer"
):
    mp.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    vllm_config = _vllm_config(max_num_seqs)
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="AdmitTestConnector",
        kv_connector_module_path=__name__,
        kv_role=role,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    init_none_hash(sha256)
    return cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        log_stats=True,
    )


def _req(
    i, *, n=PROMPT_LEN, remote=True, num_tokens=None, unknown=False, prompt_of=None
):
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    if remote:
        p = {"num_tokens": n if num_tokens is None else num_tokens}
        if unknown:
            p["unknown"] = True
        params.extra_args = {"kv_transfer_params": p}
    j = i if prompt_of is None else prompt_of
    prompt = [1000 * (j + 1) + t for t in range(n)]
    return Request(
        f"r{i:02d}",
        prompt,
        params,
        None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def _engine(sched):
    e = object.__new__(EngineCoreProc)
    e.scheduler = sched
    e.input_queue = queue.Queue()
    e.shutdown_state = EngineShutdownState.RUNNING
    e.reject_new_requests = False
    return e


def _drain(e):
    """The busy loop's _process_input_queue after the wait."""
    while not e.input_queue.empty():
        e._handle_client_request(*e.input_queue.get_nowait())


def _window(calls=50):
    for _ in range(calls):
        ao.step_window()


def _summary(out):
    return (
        [r.req_id for r in out.scheduled_new_reqs],
        dict(out.num_scheduled_tokens),
        sorted(out.finished_req_ids),
    )


def _snapshot(s):
    pool = s.kv_cache_manager.block_pool
    return dict(
        holding=[r.request_id for r in s.kv_holding_waiting],
        waiting=[r.request_id for r in s.waiting],
        async_kv=[r.request_id for r in s.async_kv_waiting],
        running=[r.request_id for r in s.running],
        deferred=sorted(r.request_id for r in s.deferred_waiting),
        status={
            rid: (r.status, r.num_computed_tokens)
            for rid, r in sorted(s.requests.items())
        },
        free=pool.get_num_free_blocks(),
        cached=len(pool.cached_block_hash_to_block),
        inflight=sorted(r.request_id for r in s._inflight_prefills),
    )


def _land(s, ids):
    s._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving=set(ids)))


# Arrivals, landings (of the requests still loading) and finishes between passes. The
# prompts of r09 / r10 repeat r01 / r02's (local prefix hits on blocks hashed at least
# two passes before: an in-wait lookup treats the blocks the immediately preceding pass
# hashed as unwritten, see
# test_in_wait_lookup_treats_blocks_hashed_in_the_previous_pass_...).
SCRIPT = (
    ("arrive", (0, 1, 2)),
    ("pass",),
    ("arrive", (3,)),
    ("pass",),
    ("land", (0, 1)),
    ("pass",),
    ("arrive", (4, 5, 6, 7, 8)),
    ("pass",),
    ("pass",),
    ("land", (2, 3, 4)),
    ("finish", (0,)),
    ("pass",),
    ("pass",),
    ("arrive", (9, 10, 11)),
    ("pass",),
    ("land", (5, 6, 7, 8, 9, 10, 11)),
    ("pass",),
    ("finish", (1, 2)),
    ("arrive", (12,)),
    ("pass",),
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
            ids = [f"r{i:02d}" for i in op[1]]
            _land(
                s,
                [
                    x
                    for x in ids
                    if x in s.requests
                    and s.requests[x].status == RequestStatus.WAITING_FOR_REMOTE_KVS
                ],
            )
        elif op[0] == "finish":
            s.finish_requests(
                [f"r{i:02d}" for i in op[1]], RequestStatus.FINISHED_STOPPED
            )
        else:
            if lever:
                _window()
                _drain(e)
            out = s.schedule()
            rows.append((_summary(out), _snapshot(s), list(s.connector.log)))
    return rows


@pytest.mark.parametrize(
    "cls,cap",
    [(Scheduler, 0), (AsyncScheduler, 0), (Scheduler, 2), (AsyncScheduler, 4)],
)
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
    assert (
        r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        and r.num_computed_tokens == PROMPT_LEN
    )
    assert [x.request_id for x in s.kv_holding_waiting] == ["r01"] and not s.waiting
    out = s.schedule()
    assert (
        out.scheduled_new_reqs == []
        and r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    )
    assert s.connector.log == [
        ("alloc", "r01", PROMPT_LEN, s.connector.log[0][3]),
        ("build", ("r01",)),
    ]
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
    ids = [r.request_id for r in s.kv_holding_waiting] + [
        r.request_id for r in s.waiting
    ]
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
    assert s.connector.log[-1] == (
        "finish",
        "r01",
        False,
    )  # the load had gone out: no leak
    assert (
        s.requests["r01"].status == RequestStatus.FINISHED_ABORTED
        and not ao.HELD
        and not ao.PENDING
    )
    _land(s, ["r01"])
    assert (
        "r01" not in s.requests
        and s.kv_cache_manager.block_pool.get_num_free_blocks() == free0
    )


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
    assert (
        ao.stats["pulled"] == 0
        and e.input_queue.qsize() == 2
        and "r01" not in s.requests
    )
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
    # r02 repeats the prompt; its producer published only the 32 tokens the local hit
    # covers: nothing to load.
    r = _req(2, prompt_of=1, num_tokens=32)
    before = _snapshot(s)
    log0 = len(s.connector.log)
    e.input_queue.put_nowait((ADD, (r, 0)))
    _window()
    after = _snapshot(s)
    assert ao.stats["backout"] == 1 and "r02" not in ao.PENDING, (
        ao.stats,
        r.status,
        s.connector.log[log0:],
    )
    assert after["waiting"] == ["r02"] and after["holding"] == before["holding"]
    assert after["free"] == before["free"] and after["cached"] == before["cached"]
    assert (
        r.status == RequestStatus.WAITING
        and r.num_computed_tokens == 0
        and r not in s._inflight_prefills
    )
    assert not [x for x in s.connector.log[log0:] if x[0] == "alloc"]


def test_in_wait_lookup_treats_blocks_hashed_in_the_previous_pass_as_unwritten(fresh):
    """Documented schedule-only difference: the same-step patch resets its unwritten set
    at the start of each pass, so a lookup in the wait right after a pass misses the
    blocks that pass hashed (the remote load covers them); one pass later they hit, as
    they would in schedule()."""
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
    # r01 lands and is scheduled: its prompt's full blocks are hashed in this pass
    s.schedule()
    e.input_queue.put_nowait((ADD, (_req(2, prompt_of=1), 0)))
    _window()
    s.schedule()
    e.input_queue.put_nowait((ADD, (_req(3, prompt_of=1), 0)))
    _window()
    allocs = {x[1]: x[2] for x in s.connector.log if x[0] == "alloc"}
    assert allocs == {
        "r01": PROMPT_LEN,
        "r02": PROMPT_LEN,
        "r03": PROMPT_LEN - 2 * BLOCK_SIZE,
    }, allocs
    assert (
        s.requests["r02"].status
        == s.requests["r03"].status
        == RequestStatus.WAITING_FOR_REMOTE_KVS
    )


def test_unwritten_miss_counter_counts_a_real_miss_and_not_an_older_cached_block(
    fresh, monkeypatch
):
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
    # pass k: A (r01) lands and is scheduled; its fresh prompt blocks are hashed in this
    # pass
    s.schedule()
    e.input_queue.put_nowait((ADD, (_req(2, prompt_of=1), 0)))
    # B (r02), same fresh prefix, in the next wait: its hit stops at A's still-unwritten
    # first block
    _window()
    assert (ao.stats["unwritten_miss"], ao.stats["miss_tok"]) == (1, 2 * BLOCK_SIZE), (
        ao.stats
    )
    s.schedule()
    _land(s, ["r02"])
    # B lands: its blocks re-insert the same hashes; the map keeps A's older block first
    s.schedule()
    e.input_queue.put_nowait((ADD, (_req(3, prompt_of=1), 0)))
    _window()  # control: the lookup gets A's older, written block, a hit, so no miss
    allocs = {x[1]: x[2] for x in s.connector.log if x[0] == "alloc"}
    assert allocs == {
        "r01": PROMPT_LEN,
        "r02": PROMPT_LEN,
        "r03": PROMPT_LEN - 2 * BLOCK_SIZE,
    }, allocs
    assert (ao.stats["unwritten_miss"], ao.stats["miss_tok"], ao.stats["wait_tok"]) == (
        1,
        2 * BLOCK_SIZE,
        3 * PROMPT_LEN,
    )
    runtime = [x for x in lines if x.startswith("ADMIT_AHEAD ")]
    assert len(runtime) == 3 and runtime[-1].endswith(
        " unwritten_miss=1 miss_tok=32 wait_tok=120"
    ), runtime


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
    assert (
        s.kv_cache_manager.block_pool.get_num_free_blocks() == free0
        and not s.connector.log
    )


def test_backout_when_the_connector_cannot_match(fresh):
    _install(fresh)
    s = _scheduler(fresh)
    e = _engine(s)
    ao.attach(e)
    r = _req(1, unknown=True)
    e.input_queue.put_nowait((ADD, (r, 0)))
    _window()
    assert (
        ao.stats["backout"] == 1
        and [x.request_id for x in s.waiting] == ["r01"]
        and not s.connector.log
    )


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
    assert [x.request_id for x in s2.waiting] == ["r02"] and s2.requests[
        "r02"
    ].status == RequestStatus.WAITING


def test_engage_refuses_a_producer(fresh, monkeypatch):
    lines = []
    monkeypatch.setattr(ao.logger, "warning", lambda fmt, *a: lines.append(fmt % a))
    _install(fresh)
    s = _scheduler(fresh, role="kv_producer")
    ao.attach(_engine(s))
    assert ao._state["engine"] is None
    assert lines == [
        (
            "ADMIT_OFF not engaged: not a KV consumer; "
            "admissions run in schedule() as before"
        )
    ], lines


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


def test_key_off_patches_nothing(fresh, monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    assert envs.VLLM_TPU_ADMIT_OFF == 0 and envs.VLLM_TPU_ADMIT_OFF_DEFER == 0
    before = (
        Scheduler.schedule,
        Scheduler._handle_blocked_waiting_request,
        Scheduler.finish_requests,
        SpinCondition.wait,
        SpinCondition.record_read,
        EngineCoreProc.__init__,
    )
    ao.patch_admit_off()
    after = (
        Scheduler.schedule,
        Scheduler._handle_blocked_waiting_request,
        Scheduler.finish_requests,
        SpinCondition.wait,
        SpinCondition.record_read,
        EngineCoreProc.__init__,
    )
    assert all(x is y for x, y in zip(before, after))


def test_key_on_installs_once_and_refuses_the_spinloop_extension(fresh, monkeypatch):
    orig = (
        Scheduler.schedule,
        Scheduler._handle_blocked_waiting_request,
        Scheduler.finish_requests,
    )
    monkeypatch.setattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", True, raising=False)
    ao.patch_admit_off()
    assert (
        Scheduler.schedule,
        Scheduler._handle_blocked_waiting_request,
        Scheduler.finish_requests,
    ) == orig
    monkeypatch.setattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", False, raising=False)
    ao.patch_admit_off()
    ao.patch_admit_off()
    for fn in (
        Scheduler.schedule,
        Scheduler._handle_blocked_waiting_request,
        Scheduler.finish_requests,
        SpinCondition.wait,
        SpinCondition.record_read,
        EngineCoreProc.__init__,
    ):
        assert getattr(fn, ao._PATCH_FLAG, False)
    assert (
        Scheduler.schedule.__wrapped__,
        Scheduler._handle_blocked_waiting_request.__wrapped__,
        Scheduler.finish_requests.__wrapped__,
    ) == orig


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
        self.reject_new_requests = False

    monkeypatch.setattr(EngineCoreProc, "__init__", stub_init)
    ao.patch_admit_off()
    lines.clear()
    eng = object.__new__(EngineCoreProc)
    EngineCoreProc.__init__(eng)
    assert lines == [
        (
            "ADMIT_OFF engaged: remote-KV admissions run in the engine core's "
            "token wait (up to 4 between schedules, after 2.0 ms; KV load pacing cap 0)"
        )
    ], lines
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
    runtime = [x for x in lines if x.startswith("ADMIT_AHEAD ")]
    assert [x.split()[1] for x in runtime] == ["ahead=1", "ahead=3", "ahead=6"], runtime
    assert all(" backout=1 " in x and " admit_ms_mean=" in x for x in runtime), runtime
    assert ao.stats["admitted"] == 7


def test_keys_are_registered_and_out_of_the_compile_key():
    import ast
    import pathlib

    assert all(k in envs.environment_variables for k in KEYS)
    src = pathlib.Path(ao.__file__).parents[1] / "compilation" / "tpu_compiler.py"
    ignored = None
    for node in ast.walk(ast.parse(src.read_text())):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_TPU_COMPILE_ENV_IGNORED"
            for t in node.targets
        ):
            ignored = {e.value for e in node.value.elts if isinstance(e, ast.Constant)}
    assert ignored is not None and all(k in ignored for k in KEYS)


# The deferral (VLLM_TPU_ADMIT_OFF_DEFER, design-engine-admit-3). Each check runs once
# under the rule and once under a control that breaks the part it covers; the check must
# hold under the rule and fail under the control.


def _defer_state():
    return {
        "k": 0,
        "cap": 0,
        "run": 0,
        "kind": "off",
        "skipped": False,
        "extra": 0,
        "not_async": None,
        "early_seq": {},
    }


# The class attributes the patches replace, as `fresh` leaves them (unpatched).
_UNPATCHED = {}


@pytest.fixture
def dfr(fresh):
    """`fresh`, plus the deferral's key and state reset."""
    fresh.setenv("VLLM_TPU_ADMIT_OFF_DEFER", "0")
    fresh.setattr(ao, "_defer", _defer_state())
    _UNPATCHED.clear()
    for owner, names in (
        (Scheduler, ("schedule", "_handle_blocked_waiting_request", "finish_requests")),
        (SpinCondition, ("wait", "record_read")),
        (EngineCoreProc, ("__init__",)),
    ):
        _UNPATCHED.update(((owner, name), owner.__dict__[name]) for name in names)
    return fresh


def _reset_module(mp):
    """Unpatched classes and module state as the fixtures leave them, for a second
    sequence in one test (`fresh` restores the class attributes at teardown)."""
    for (owner, name), fn in _UNPATCHED.items():
        setattr(owner, name, fn)
    ao.PENDING.clear()
    ao.HELD.clear()
    mp.setattr(ao, "stats", {k: 0 for k in ao.stats})
    mp.setattr(
        ao,
        "_state",
        {
            "engine": None,
            "limit": 0,
            "seq": 0,
            "window_n": 0,
            "charge_due": 0,
            "stalled_seq": -1,
            "in_sched": False,
            "busy": False,
        },
    )
    mp.setattr(ao, "_defer", _defer_state())


def _defer_setup(
    mp, *, k=2, cap=4, limit=4, max_num_seqs=16, num_blocks=NUM_BLOCKS, queue_size=2
):
    """A KV-consumer scheduler with the pacing cap and ADMIT_OFF installed, and an
    engine whose batch queue holds ``queue_size`` steps."""
    mp.setenv("VLLM_TPU_ADMIT_OFF_DEFER", str(k))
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


def _queue_only(e, ids):
    """Arrivals left in the input queue, for the wait to pull."""
    for i in ids:
        e.input_queue.put_nowait((ADD, (_req(i), 0)))


def _pass(s, e, inflight=1, tokens=1):
    """One schedule() pass with ``inflight`` older steps of ``tokens`` scheduled tokens
    in the engine's batch queue (entries as ``step_with_batch_queue`` appends them);
    returns the request ids whose loads the pass's connector metadata carries."""
    e.batch_queue.clear()
    for _ in range(inflight):
        e.batch_queue.appendleft(
            (None, SimpleNamespace(total_num_scheduled_tokens=tokens), None)
        )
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


def _wrap_pass_kind(mp, around):
    real = ao.pass_kind
    mp.setattr(ao, "pass_kind", lambda sched: around(real, sched))


def _no_condition_c(mp):
    """Control: D1 without condition c (a pass after a wait that admitted may defer)."""

    def around(real, sched):
        n = ao._state["window_n"]
        ao._state["window_n"] = 0
        try:
            return real(sched)
        finally:
            ao._state["window_n"] = n

    _wrap_pass_kind(mp, around)


def _no_fallback_reset(mp):
    """Control: a fallback pass does not reset D3's count."""

    def around(real, sched):
        run = ao._defer["run"]
        kind = real(sched)
        if kind == "fallback":
            ao._defer["run"] = run
        return kind

    _wrap_pass_kind(mp, around)


def _no_empty_reset(mp):
    """Control: a pass with an empty waiting queue does not reset D3's count."""

    def around(real, sched):
        run = ao._defer["run"]
        kind = real(sched)
        if kind == "empty":
            ao._defer["run"] = run
        return kind

    _wrap_pass_kind(mp, around)


def _defer_any_head(mp):
    """Control: D1 without condition d's narrow-case check on the head."""
    _wrap_pass_kind(
        mp, lambda real, sched: (lambda k: "defer" if k == "head" else k)(real(sched))
    )


def _no_wait_reset(mp):
    """Control: an in-wait admission does not reset D3's count."""
    real = ao.step_window

    def step_window():
        run = ao._defer["run"]
        real()
        ao._defer["run"] = run

    mp.setattr(ao, "step_window", step_window)


@pytest.mark.parametrize("control", [None, "no_charge", "requeue_reversed"])
def test_defer_pass_starts_no_load_and_keeps_queue_order(dfr, control):
    """Kept case: a pass with a step in flight and an eligible head starts no load and
    keeps the queue order (I1)."""
    s, e = _defer_setup(dfr)
    if control == "no_charge":
        ao._defer["cap"] = 0  # the deferring pass is charged the in-wait count only
    elif control == "requeue_reversed":
        dfr.setattr(
            type(s.waiting), "prepend_requests", lambda self, reqs: self.extend(reqs)
        )
    _arrive(e, range(4))
    build = _pass(s, e)
    order = _ids(s.waiting)
    fresh_after = all(
        r.status == RequestStatus.WAITING and r.num_computed_tokens == 0
        for r in s.waiting
    )
    allocs_in_pass = _allocs(s)
    n = len(s.connector.log)
    _window()
    ok = (
        build == ()
        and allocs_in_pass == []
        and order == list(_rid(0, 1, 2, 3))
        and fresh_after
        and _allocs(s, n) == list(_rid(0, 1, 2, 3))
    )
    assert ok is (control is None), (control, build, order, _allocs(s))
    if control is None:
        assert (ao.stats["defer"], ao.stats["defer_skip"], ao.stats["defer_req"]) == (
            1,
            1,
            4,
        ), ao.stats
        assert ao.stats["sched_admit_defer"] == 0


@pytest.mark.parametrize("control", [None, "wait_backs_out"])
def test_next_wait_admits_the_deferred_head_and_its_load_rides_the_next_pass(
    dfr, control
):
    """Kept case: the next wait admits the head; its load goes out one pass after a
    schedule admission would (I2)."""
    s, e = _defer_setup(dfr)
    if control == "wait_backs_out":
        dfr.setattr(ao, "admit_one", lambda sched, request, request_queue=None: False)
    _arrive(e, [1])
    first = _pass(s, e)
    _window()
    r = s.requests["r01"]
    in_wait = (
        r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        and "r01" in ao.PENDING
        and ao._defer["run"] == 0
    )
    second = _pass(s, e)
    ok = first == () and in_wait and second == _rid(1) and _allocs(s) == ["r01"]
    assert ok is (control is None), (control, first, second, r.status, ao._defer)


def test_without_the_key_the_same_arrival_loads_in_the_first_pass(dfr):
    """The reference for the one-pass delay above: with the key at 0 the arrival's load
    goes out in the first pass."""
    s, e = _defer_setup(dfr, k=0)
    _arrive(e, [1])
    assert _pass(s, e) == _rid(1)
    # With the key at 0 the deferral's counters do not run either.
    assert (
        ao.stats["defer"] == 0
        and ao.stats["sched_admit"] == 0
        and ao.stats["sched_admit_off"] == 0
    )


@pytest.mark.parametrize(
    "limit,control", [(1, None), (2, None), (4, None), (2, "no_condition_c")]
)
def test_a_group_the_wait_does_not_finish_starts_in_one_pass(dfr, limit, control):
    """Case 1 (I2b, condition c): four queued at a wait limit below four: the wait
    admits some, the next pass's scan admits the rest, all in one start pass."""
    s, e = _defer_setup(dfr, limit=limit)
    if control == "no_condition_c":
        _no_condition_c(dfr)
    _arrive(e, range(4))
    builds = [_pass(s, e)]
    for _ in range(4):
        _window()
        builds.append(_pass(s, e))
    starts = [b for b in builds if b]
    ok = builds[0] == () and starts == [_rid(0, 1, 2, 3)]
    assert ok is (control is None), (control, builds)
    if control is None:
        assert (
            ao.stats["sched_admit_waited"] == 4 - limit
            and ao.stats["admitted"] == limit
        ), ao.stats


@pytest.mark.parametrize("control", [None, "no_fallback_reset", "no_fallback"])
def test_waits_that_admit_nothing_alternate_two_deferrals_and_a_fallback(dfr, control):
    """Case 2 (D3, I2's bound): eight queued and no wait admitting: defer, defer,
    fallback of 4, defer, defer, fallback of 4."""
    s, e = _defer_setup(dfr, k=2, cap=4)
    if control == "no_fallback_reset":
        _no_fallback_reset(dfr)
    elif control == "no_fallback":
        ao._defer["k"] = 10**9
    _arrive(e, range(8))
    builds = [_pass(s, e) for _ in range(6)]
    want = [(), (), _rid(0, 1, 2, 3), (), (), _rid(4, 5, 6, 7)]
    assert (builds == want) is (control is None), (control, builds)
    if control is None:
        assert (ao.stats["defer"], ao.stats["defer_skip"], ao.stats["fallback"]) == (
            4,
            4,
            2,
        ), ao.stats
        assert (
            ao.stats["sched_admit_fallback"],
            ao.stats["sched_admit_defer"],
            ao.stats["defer_req"],
        ) == (8, 0, 8)


@pytest.mark.parametrize("control", [None, "no_empty_reset"])
def test_an_empty_waiting_queue_resets_the_count(dfr, control):
    """D3: a pass with an empty waiting queue resets the count a deferral left."""
    s, e = _defer_setup(dfr, k=2)
    if control == "no_empty_reset":
        _no_empty_reset(dfr)
    _arrive(e, [0])
    builds = [
        _pass(s, e),
        _pass(s, e, inflight=0),
        _pass(s, e),
    ]  # defer; no device wait: stock; empty
    _arrive(e, [1])
    builds += [_pass(s, e), _pass(s, e), _pass(s, e)]
    want = [(), _rid(0), (), (), (), _rid(1)]
    assert (builds == want) is (control is None), (control, builds)


@pytest.mark.parametrize("control", [None, "no_wait_reset"])
def test_an_in_wait_admission_resets_the_count(dfr, control):
    """D3: the count resets at an in-wait admission, so the queue's rest is deferred
    again, not taken by a fallback."""
    s, e = _defer_setup(dfr, k=2, limit=1)
    if control == "no_wait_reset":
        _no_wait_reset(dfr)
    _arrive(e, range(6))
    builds = [_pass(s, e), _pass(s, e)]  # two deferrals, no wait between
    _window()  # admits r00 (wait limit 1)
    builds.append(
        _pass(s, e)
    )  # stock after a wait that admitted: r00, and r01..r03 up to the cap
    builds.append(_pass(s, e))  # r04, r05 still queued
    ok = builds == [(), (), _rid(0, 1, 2, 3), ()] and ao.stats["fallback"] == 0
    assert ok is (control is None), (control, builds, ao.stats["fallback"])


@pytest.mark.parametrize("control", [None, "always_in_flight"])
@pytest.mark.parametrize(
    "queue_size,inflight,tokens", [(2, 0, 1), (0, 0, 1), (3, 1, 1), (2, 1, 0)]
)
def test_a_pass_without_a_device_wait_after_its_send_is_stock(
    dfr, control, queue_size, inflight, tokens
):
    """Kept case and case 3 (I7, condition b): an empty batch queue, no batch queue, a
    queue of 3 holding one step, and a 0-token step at the queue's right end leave the
    pass stock."""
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
        build = _pass(s, e, inflight=inflight, tokens=tokens)
    ok = (
        build == _rid(0, 1, 2)
        and ao.stats["defer"] == 0
        and ao.stats["sched_admit_idle"] == 3
    )
    assert ok is (control is None), (control, build, ao.stats["defer"])


@pytest.mark.parametrize("queue_size,inflight", [(2, 1), (3, 2)])
def test_a_device_wait_reads_the_step_at_the_queue_right_end(dfr, queue_size, inflight):
    """Condition b reads the step the wait blocks on: ``step_with_batch_queue`` appends
    at the left and pops at the right, so a 0-token step at the left end with a step of
    tokens at the right end defers, and the reverse does not."""
    s, e = _defer_setup(dfr, queue_size=queue_size)
    _arrive(e, range(3))
    assert _pass(s, e, inflight=inflight) == () and ao.stats["defer"] == 1
    e.batch_queue.clear()
    if inflight == 2:
        e.batch_queue.appendleft(
            (None, SimpleNamespace(total_num_scheduled_tokens=0), None)
        )
        e.batch_queue.appendleft(
            (None, SimpleNamespace(total_num_scheduled_tokens=5), None)
        )
        assert not ao.step_in_flight(e)  # right end: 0 tokens
        e.batch_queue.reverse()
        assert ao.step_in_flight(e)  # right end: 5 tokens


@pytest.mark.parametrize("control", [None, "no_charge"])
def test_the_cap_holds_with_in_wait_fallback_and_stock_passes_mixed(dfr, control):
    """Kept case (I4): no pass's metadata starts more loads than the cap across
    deferring, fallback, after-wait and no-wait passes; a pass is charged the full cap
    with no in-wait load, or the in-wait count."""
    if control == "no_charge":
        dfr.setattr(
            ao, "make_handle_blocked", lambda orig: orig
        )  # neither the in-wait nor the deferral charge
    s, e = _defer_setup(dfr, k=1, cap=4)
    _arrive(e, range(14))
    builds = [_pass(s, e)]  # defer
    builds.append(_pass(s, e))  # fallback: stock up to the cap
    _window()  # four in the wait
    builds.append(_pass(s, e))  # after a wait that admitted: stock, charged the four
    builds.append(_pass(s, e))  # defer
    builds.append(_pass(s, e))  # fallback
    _window()
    builds.append(_pass(s, e, inflight=0))  # no device wait: stock, charged the two
    allocs = _allocs(s)
    ok = (
        all(len(b) <= 4 for b in builds)
        and allocs == list(_rid(*range(14)))
        and sum(map(len, builds)) == 14
    )
    assert ok is (control is None), (control, builds)
    if control is None:
        assert builds == [
            (),
            _rid(0, 1, 2, 3),
            _rid(4, 5, 6, 7),
            (),
            _rid(8, 9, 10, 11),
            _rid(12, 13),
        ], builds


@pytest.mark.parametrize("control", [None, "no_hold"])
def test_abort_between_the_in_wait_admission_and_the_next_pass_is_held(dfr, control):
    """Kept case (I5): a finish for a deferred request admitted in the wait is re-issued
    after the next pass, once its load is in the connector metadata."""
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
        assert (
            s.requests["r01"].status == RequestStatus.FINISHED_ABORTED and not ao.HELD
        )
        _land(s, ["r01"])
        assert (
            "r01" not in s.requests
            and s.kv_cache_manager.block_pool.get_num_free_blocks() == free0
        )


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
    """Kept case (condition d): the pass is stock when the waiting queue's head is
    outside the narrow case."""
    s, e = _defer_setup(dfr)
    if control == "defer_any_head":
        _defer_any_head(dfr)
    head = _head(kind, 0)
    assert ao.ineligible(s, head) == kind
    e.input_queue.put_nowait((ADD, (head, 0)))
    _arrive(e, [1])
    build = _pass(s, e)
    scheduled = (
        head.status == RequestStatus.RUNNING
        if kind == "no_remote_load"
        else "r00" in build
    )
    ok = scheduled and ao.stats["defer"] == 0
    assert ok is (control is None), (control, kind, build, head.status)


def _not_async_head(mp):
    """r01 loads, runs and finishes (its prompt's blocks stay cached); r02 repeats the
    prompt and its producer published only the 32 tokens the local hit covers. r02 is
    deferred once and backs out of the wait as not_async."""
    s, e = _defer_setup(mp)
    _queue_only(e, [1])
    _window()
    _pass(s, e)
    _land(s, ["r01"])
    _pass(s, e)
    s.finish_requests(["r01"], RequestStatus.FINISHED_STOPPED)
    _pass(s, e)
    r = _req(2, prompt_of=1, num_tokens=32)
    e.input_queue.put_nowait((ADD, (r, 0)))
    _drain(e)
    assert _pass(s, e) == () and ao.stats["defer"] == 1
    _window()
    assert ao.stats["backout"] == 1 and ao._defer["not_async"] == "r02", (
        ao.stats,
        ao._defer,
    )
    return s, e, r


@pytest.mark.parametrize("control", [None, "no_record"])
def test_a_not_async_head_is_not_deferred_again(dfr, control):
    """Case 4 (condition d): after its not_async back-out the head's next pass is stock
    and schedules it."""
    s, e, r = _not_async_head(dfr)
    if control == "no_record":
        ao._defer["not_async"] = None
    _pass(s, e)
    ok = r.status == RequestStatus.RUNNING and ao.stats["defer"] == 1
    assert ok is (control is None), (control, r.status, ao.stats["defer"])


@pytest.mark.parametrize("control", [None, "lookup_repeated"])
def test_a_not_async_head_is_not_looked_up_again_in_the_next_wait(dfr, control):
    """Case 4: while that head stays at the head of the queue (here a pause keeps the
    pass from scheduling it), the next wait refuses it without repeating its lookup."""
    from vllm.v1.core.sched.interface import PauseState

    s, e, r = _not_async_head(dfr)
    s.set_pause_state(PauseState.PAUSED_NEW)
    _pass(s, e)
    s.set_pause_state(PauseState.UNPAUSED)
    assert _ids(s.waiting) == ["r02"]
    if control == "lookup_repeated":
        ao._defer["not_async"] = None
    _window()
    ok = (
        ao.stats["backout"] == 1
        and ao.stats["inel_not_async"] == 1
        and r.status == RequestStatus.WAITING
    )
    assert ok is (control is None), (control, dict(ao.stats))


@pytest.mark.parametrize("control", [None, "any_false_counts"])
def test_a_loading_request_refusal_is_not_a_pacing_skip(dfr, control):
    """Case 5 (D3): a False from vLLM's blocked-request check for a still-loading
    request does not add to the count. Here the landed load takes the last slot, so the
    scan never reaches the deferred head."""
    s, e = _defer_setup(dfr, max_num_seqs=2)
    if control == "any_false_counts":
        dfr.setattr(ao, "fresh_remote_load", lambda request, waiting: True)
    s.add_request(_req(0, remote=False))
    _pass(s, e, inflight=0)
    _queue_only(e, [1, 2])
    _window()  # r01 and r02 pulled and admitted in the wait
    assert _pass(s, e) == _rid(1, 2)
    _land(s, ["r02"])
    _arrive(e, [3])
    _pass(
        s,
        e,
        # defer: r01 still loading (refused by vLLM's check), r02 promoted into the last
        # slot
    )
    ok = (
        ao.stats["defer"] == 1
        and ao._defer["run"] == 0
        and ao.stats["defer_skip"] == 0
        and s.requests["r02"].status == RequestStatus.RUNNING
        and s.requests["r03"].status == RequestStatus.WAITING
    )
    assert ok is (control is None), (control, ao._defer, dict(ao.stats))


def _charged_sequence(mp, k):
    s, e = _defer_setup(mp, k=k)
    _queue_only(e, [0])
    _window()  # the same in-wait admission with the key at 0 and on
    builds = [_pass(s, e)]
    _arrive(e, [1, 2, 3])
    builds += [
        _pass(s, e) for _ in range(3)
    ]  # key 0: stock; key 2: defer, defer, fallback
    return ao.stats["charged"], builds


@pytest.mark.parametrize("control", [None, "deferral_charged"])
def test_the_deferral_adds_nothing_to_charged(dfr, control):
    """Case 5: ``charged`` (the in-wait starts charged to the next pass) reads the same
    with the key at 0 and at 2."""
    off, off_builds = _charged_sequence(dfr, 0)
    _reset_module(dfr)
    if control == "deferral_charged":

        def around(real, sched):
            kind = real(sched)
            if kind == "defer":
                ao._state["window_n"] = ao._defer[
                    "cap"
                ]  # the deferral's charge goes through the in-wait count
            return kind

        _wrap_pass_kind(dfr, around)
    on, on_builds = _charged_sequence(dfr, 2)
    assert off_builds == [_rid(0), _rid(1, 2, 3), (), ()] and on_builds == [
        _rid(0),
        (),
        (),
        _rid(1, 2, 3),
    ]
    assert (on == off == 1) is (control is None), (control, off, on)


@pytest.mark.parametrize("control", [None, "guard_ignored"])
@pytest.mark.parametrize("guard", ["engine", "cap"])
def test_guards_leave_the_pass_stock(dfr, monkeypatch, control, guard):
    """Case 6 (condition a): no engine attached or a pacing cap of 0: stock passes."""
    s, e = _defer_setup(dfr, cap=0 if guard == "cap" else 4)
    if guard == "engine":
        if control is None:
            ao._state["engine"] = None
    else:
        assert ao._defer["k"] == 0
        if control:
            ao._defer["k"] = 2
    _arrive(e, range(3))
    build = _pass(s, e)
    ok = build == _rid(0, 1, 2) and ao.stats["defer"] == 0
    assert ok is (control is None), (control, guard, build, ao.stats["defer"])


def _uncounted_at(mp, site):
    """Control: the refusal at one ineligible() call site does not end the deferred
    request's tracking."""
    real = getattr(ao, site)

    def call(*args):
        refused = ao._refused
        ao._refused = lambda request, why: None
        try:
            return real(*args)
        finally:
            ao._refused = refused

    mp.setattr(ao, site, call)


@pytest.mark.parametrize("control", [None, "no_landing", "site_not_counted"])
@pytest.mark.parametrize("site", ["wait", "pass"])
def test_a_landing_that_takes_the_last_slot_counts_as_lost_slot(dfr, site, control):
    """Case 7 (I2's condition, D4): one free slot, a deferring pass, a wait that admits
    nothing, and a landing promoted in the next pass (after that pass's D1 check): the
    deferred request's next refusal is no_slot, seen by the wait after that pass or by
    the D1 check of the pass after it, and lost_slot reads 1."""
    s, e = _defer_setup(dfr, max_num_seqs=2)
    if control == "site_not_counted":
        _uncounted_at(dfr, "step_window" if site == "wait" else "pass_kind")
    s.add_request(_req(0, remote=False))
    _pass(s, e, inflight=0)
    _queue_only(e, [5])
    _window()
    assert _pass(s, e) == _rid(5)
    _arrive(e, [1])
    assert _pass(s, e) == () and ao.stats["defer_req"] == 1  # one slot free: deferred
    if control != "no_landing":
        _land(s, ["r05"])
    _pass(
        s, e
    )  # D1 sees the free slot and defers; the scan then promotes the landing into it
    if site == "wait":
        _window()
    else:
        _pass(s, e)
    refused = (
        ao.stats["inel_no_slot"] == 1 if site == "wait" else ao._defer["kind"] == "head"
    )
    ok = (
        ao.stats["lost_slot"] == 1
        and refused
        and s.requests["r01"].status == RequestStatus.WAITING
    )
    assert ok is (control is None), (
        control,
        site,
        dict(ao.stats),
        ao._defer["kind"],
        s.requests["r01"].status,
    )
    if control is None:
        assert not s.requests["r01"].__dict__.get(
            ao._DEFERRED
        )  # counted once: tracking ends at the refusal


@pytest.mark.parametrize("control", [None, "wait_without_slot_gate"])
def test_slot_gate_applies_to_the_deferral_and_the_wait(dfr, control):
    """I3: with no free running slot the pass is not deferred and the wait does not
    admit; once a slot frees, the head is deferred and the wait admits it through the
    same checks."""
    s, e = _defer_setup(dfr, max_num_seqs=1)
    if control == "wait_without_slot_gate":
        real = ao.ineligible
        dfr.setattr(
            ao,
            "ineligible",
            lambda sched, r: (lambda w: None if w == "no_slot" else w)(real(sched, r)),
        )
    s.add_request(_req(0, remote=False))
    _pass(s, e, inflight=0)
    assert _ids(s.running) == ["r00"]
    _arrive(e, [1])
    blocked = _pass(s, e)
    _window()
    held_back = (
        blocked == ()
        and s.requests["r01"].status == RequestStatus.WAITING
        and ao.stats["defer"] == 0
    )
    s.finish_requests(["r00"], RequestStatus.FINISHED_STOPPED)
    deferred = _pass(s, e)
    _window()
    admitted = _pass(s, e)
    ok = (
        held_back
        and deferred == ()
        and admitted == _rid(1)
        and ao.stats["inel_no_slot"] == 1
    )
    assert ok is (control is None), (
        control,
        blocked,
        deferred,
        admitted,
        dict(ao.stats),
    )
    if control is None:
        assert ao.stats["lost_slot"] == 0


def _load_passes(mp, k, limit=4):
    """Arrivals between passes, each pass followed by a wait; returns the pass index
    that carries each request's load, the number of passes that start loads, and each
    request's registered external tokens."""
    s, e = _defer_setup(mp, k=k, limit=limit)
    at, starts = {}, 0
    for n, ids in enumerate(((0, 1, 2), (3,), (4, 5, 6, 7, 8), (), (), ())):
        _arrive(e, ids)
        b = _pass(s, e)
        starts += bool(b)
        at.update((r, n) for r in b)
        _window()
    return at, starts, {x[1]: x[2] for x in s.connector.log if x[0] == "alloc"}


@pytest.mark.parametrize("limit,control", [(4, None), (1, None), (1, "no_condition_c")])
def test_workers_get_the_same_loads_at_most_one_pass_later_on_no_more_rows(
    dfr, limit, control
):
    """I6 and I2b: the connector metadata carries the same loads, with the same external
    tokens, as with the key at 0; each starts at most one pass later, and no more passes
    start loads."""
    stock, stock_starts, stock_tok = _load_passes(dfr, k=0)
    _reset_module(dfr)
    if control == "no_condition_c":
        _no_condition_c(dfr)
    lever, lever_starts, lever_tok = _load_passes(dfr, k=2, limit=limit)
    assert stock_starts == 4 and len(stock) == 9, stock
    ok = (
        set(lever) == set(stock)
        and all(lever[r] - stock[r] in (0, 1) for r in stock)
        and lever_starts <= stock_starts
    )
    assert ok is (control is None), (control, stock, lever)
    if control is None:
        assert lever_tok == stock_tok, (stock_tok, lever_tok)


def test_runtime_line_carries_the_deferral_counters(dfr, monkeypatch):
    """D4: deferring and fallback passes, deferred requests and lost_slot, schedule
    admissions by pass kind, early returns and the wait's refusals on the ADMIT_AHEAD
    line, before unwritten_miss / miss_tok / wait_tok."""
    lines = []
    monkeypatch.setattr(ao.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    monkeypatch.setattr(ao, "LOG_EVERY", 1)
    s, e = _defer_setup(dfr)
    _arrive(e, range(5))
    _pass(s, e)  # defer: five deferred
    _window()  # r00..r03, then the limit
    _pass(s, e)  # after a wait that admitted: stock, cap full, r04 skipped
    _pass(s, e)  # defer (r04)
    _pass(s, e)  # defer
    _pass(s, e)  # fallback: r04 in schedule
    _pass(s, e)  # empty waiting queue
    _arrive(e, [9], remote=False)
    _window()  # head r09 has no remote load: refused, then stalled
    _pass(s, e)  # head r09: stock
    _arrive(e, [6])
    _pass(s, e)  # defer
    _window()  # r06: the line
    line = [x for x in lines if x.startswith("ADMIT_AHEAD ")][-1]
    want = dict(
        defer=4,
        defer_skip=4,
        fallback=1,
        defer_req=6,
        lost_slot=0,
        sched_admit=1,
        sched_admit_idle=0,
        sched_admit_waited=0,
        sched_admit_head=0,
        sched_admit_fallback=1,
        sched_admit_defer=0,
        early_busy=0,
        early_in_sched=0,
        early_limit=1,
        early_stalled=1,
        inel_no_remote_load=1,
        inel_no_slot=0,
        inel_not_async=0,
    )
    got = dict(kv.split("=") for kv in line.split()[1:])
    assert {k: int(got[k]) for k in want} == want, line
    assert (
        got["ahead"] == "5"
        and got["charged"] == "4"
        and set("inel_" + r for r in ao.WAIT_REFUSALS) <= set(got)
    )
    assert line.endswith(" unwritten_miss=0 miss_tok=0 wait_tok=200"), line


def test_deferral_engagement_lines(dfr, monkeypatch):
    info, warn = [], []
    monkeypatch.setattr(ao.logger, "info", lambda fmt, *a: info.append(fmt % a))
    monkeypatch.setattr(ao.logger, "warning", lambda fmt, *a: warn.append(fmt % a))
    s, e = _defer_setup(dfr, k=2, cap=4)
    assert ao._defer["k"] == 2 and ao._defer["cap"] == 4
    assert (
        info[-1].startswith("ADMIT_OFF deferral engaged: ")
        and "pacing cap 4" in info[-1]
        and "after 2 " in info[-1]
    )
    # Without the pacing cap there is nothing to charge: not engaged, and a pass with a
    # step in flight is stock.
    s2 = _scheduler(dfr)
    e2 = _engine(s2)
    e2.batch_queue = collections.deque()
    e2.batch_queue_size = 2
    monkeypatch.setattr(ao, "pacing_cap", lambda sched: 0)
    ao.attach(e2)
    assert ao._defer["k"] == 0 and warn[-1].startswith(
        "ADMIT_OFF deferral not engaged: "
    ), warn
    _arrive(e2, [0])
    assert _pass(s2, e2) == _rid(0) and ao.stats["defer"] == 0
    monkeypatch.setenv("VLLM_TPU_ADMIT_OFF", "0")
    ao.patch_admit_off()
    assert warn[-1] == "VLLM_TPU_ADMIT_OFF_DEFER=2 ignored: VLLM_TPU_ADMIT_OFF is 0", (
        warn
    )


@pytest.mark.parametrize("control", [None, "not_excluded"])
def test_defer_key_is_registered_and_out_of_the_compile_key(monkeypatch, control):
    from vllm_torchtpu.compilation import tpu_compiler

    assert "VLLM_TPU_ADMIT_OFF_DEFER" in envs.environment_variables
    if control == "not_excluded":
        monkeypatch.setattr(
            tpu_compiler,
            "_TPU_COMPILE_ENV_IGNORED",
            tpu_compiler._TPU_COMPILE_ENV_IGNORED - {"VLLM_TPU_ADMIT_OFF_DEFER"},
        )
    monkeypatch.delenv("VLLM_TPU_ADMIT_OFF_DEFER", raising=False)
    off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv("VLLM_TPU_ADMIT_OFF_DEFER", "2")
    on = tpu_compiler._tpu_compile_env_factors()
    assert envs.VLLM_TPU_ADMIT_OFF_DEFER == 2
    assert (on == off) is (control is None)

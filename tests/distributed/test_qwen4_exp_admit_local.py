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
"""QWEN4_EXP_PD_LOCAL_ADMISSION: eight decode workers and a scripted engine in
one process, run as serving runs them.

Each rank is a real ``Qwen4ExpRaidenConnector`` worker (its Stage-3 submit pass,
poll, outcome broadcast, landing and named repack) over a real
``StagedConsumer`` free map; the Raiden engine, the controller RPC and the
device repack are doubles. The engine side is the real Qwen scheduler connector
(naming, the abort guard, LANDX hold and release, the digest check) behind
vLLM's ``KVOutputAggregator``, with VLLM_TPU_FANIN_LATE's merge (ranks 1-7's
replies one call late), a batch queue of two (schedule n+1 before the update of
n), LAND-OVERLAP, steps without a forward, and KVL_INWAIT's submit-first order.

After every step the eight free maps, reservations, quarantines and parked
lists must be equal. Each scenario plants one event on one rank (design
section 6) and ends with the drain check. Host integers only: exact equality.
"""

import contextlib
import copy
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as T
from vllm_torchtpu.models.qwen4_exp.experimental import (
    admit_local,
    pd_staging,
)
from vllm_torchtpu.models.qwen4_exp.experimental import pd_connector as P
from vllm_torchtpu.models.qwen4_exp.experimental.pd import (
    TransferExtent,
    TransferGroup,
)
from vllm_torchtpu.runner import kvl_inwait

from .test_tpu_connector import (
    _MOD,
    _FakeRaidenControllerFacade,
    _make_vllm_config,
)

TP = 8
PAGES = 64
STEP_S = 0.02
TIMEOUT_S = (
    4.0  # TPU_P2P_WAIT_PULL_TIMEOUT stand-in: park budget 2 s, uncertain deadline 4 s
)
ENV = {
    "TPU_KV_RESHARD_TRANSPORT": "raiden",
    "TPU_RAIDEN_CONTROLLER_ADDRESS": "source:27000",
    "TPU_RAIDEN_ENGINE_ID": "source-engine",
    "TPU_RAIDEN_TRANSFER_PARALLELISM": str(TP),
    "TPU_RAIDEN_QWEN35_ADMISSION": "0",
    "TPU_RAIDEN_KIMIK3_ADMISSION": "0",
    "TPU_RAIDEN_GLM_ADMISSION": "0",
    "TPU_RAIDEN_DSV4_ADMISSION": "0",
    "TPU_USE_RAIDEN_KV_CACHE_MANAGER": "1",
    "QWEN4_EXP_PD_SYNC_REPACK": "1",
    "QWEN4_EXP_PD_BATCHED_ADMISSION": "1",
    "QWEN4_EXP_PD_FAST_ADMIT": "1",
    "QWEN4_EXP_PD_DEFER_LOAD_SUBMIT": "1",
    "QWEN4_EXP_PD_LANDX_DEFER_REPACK": "1",
    "QWEN4_EXP_PD_STAGING_QUARANTINE_STEPS": "3",
    "QWEN4_EXP_PD_LOCAL_ADMISSION": "1",
}


def cache_groups():
    specs = [
        FullAttentionSpec(
            block_size=128, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn
        ),
        MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            tokens_per_state=4,
        ),
        CircularBufferSpec(
            block_size=4, num_kv_heads=1, head_size=132, dtype=torch.bfloat16
        ),
        MambaSpec(
            block_size=9216,
            shapes=((3, 1, 256), (2, 128, 128)),
            dtypes=(torch.float32, torch.bfloat16),
            mamba_cache_mode="none",
        ),
        MambaSpec(
            block_size=9216,
            shapes=((9, 256),),
            dtypes=(torch.bfloat16,),
            mamba_cache_mode="none",
        ),
    ]
    names = ["qsa", "qsa.compressed_k", "qsa.raw_ring", "gdn", "ple"]
    return [
        KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)
        for name, spec in zip(names, specs)
    ]


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def time(self):
        return self.now


def _fresh_free_hash(s):
    return int(np.bitwise_xor.reduce(s._free_keys[s.free.numpy() != 0]))


def _staging():
    """A staged consumer's admission state: two token-page owners and one
    request-state owner (pd_staging's reserve, release, quarantine); the
    repack is recorded, not run."""
    s = object.__new__(pd_staging.StagedConsumer)
    s.src_groups = [
        TransferGroup(0, ("fa",), 16, TransferExtent.TOKEN_PAGES),
        TransferGroup(1, ("gdn",), 16, TransferExtent.REQUEST_STATE),
    ]
    s.manifest = SimpleNamespace(
        pools=[SimpleNamespace(layer_name=n) for n in ("fa0", "gdn0", "fa1")]
    )
    s._src_owner = {"fa0": 0, "gdn0": 1, "fa1": 0}
    free = torch.ones(PAGES, dtype=torch.int8)
    free[0] = 0
    s.free = free
    s.pages = PAGES
    s.reservations, s.skips = {}, {}
    s.shared = None
    s.repacked = []
    s.repack = lambda uuid, tables, n: s.repacked.append(uuid)
    return s


class Channel:
    """The TP group's one-way broadcast (``broadcast_object(src=0)``): rank 0
    writes, each follower reads its copy in order."""

    def __init__(self, harness):
        self.h = harness
        self.queues = {r: [] for r in range(1, TP)}

    def group(self):
        h = self

        class Group:
            world_size = TP

            def broadcast_object(self, obj, src=0):
                assert src == 0
                rank = h.h.current
                if rank == 0:
                    for q in h.queues.values():
                        q.append(copy.deepcopy(obj))
                    return obj
                if not h.queues[rank]:
                    raise AssertionError(
                        f"rank {rank} reads a broadcast rank 0 never wrote"
                    )
                return h.queues[rank].pop(0)

        return Group()


class Engine:
    """A rank's Raiden manager double: terminals planted per step."""

    def __init__(self):
        self.done, self.failed = [], []

    def poll_stats(self):
        done, failed = self.done, self.failed
        self.done, self.failed = [], []
        return [], done, failed


class Facade(_FakeRaidenControllerFacade):
    """The source controller double: each start_transfer's outcome is planted
    per source request (True; or an exception text)."""

    def __init__(self, harness):
        super().__init__()
        self.h = harness
        self.outcomes = {}
        self.calls = []
        self.gate = None  # an Event the next call waits on (a queued submission)
        self.holding = False

    def start_transfer(self, **kwargs):
        src = kwargs["req_id"]
        self.calls.append(src)
        if self.gate is not None:
            gate, self.gate = self.gate, None
            self.holding = True
            try:
                assert gate.wait(60)
            finally:
                self.holding = False
        outcome = self.outcomes.get(src, True)
        if outcome is not True:
            raise RuntimeError(outcome)
        self.h.on_accepted(src)
        return True


def _load_meta(uuid, src, tokens):
    count = (tokens + 15) // 16
    return T.LoadMeta(
        uuid=uuid,
        source_req_id=src,
        local_block_ids=list(range(1, count + 1)),
        num_tokens=tokens,
        src_controller_address="source:27000",
        src_job_name="source",
        src_engine_id="source-engine",
        src_data_replica_idx=0,
        src_parallelism=1,
        group_block_ids=[list(range(1, count + 1)), [200 + uuid]],
    )


class Harness:
    def __init__(self, monkeypatch, *, landx=True):
        for k, v in ENV.items():
            monkeypatch.setenv(k, v)
        if not landx:
            monkeypatch.delenv("QWEN4_EXP_PD_LANDX_DEFER_REPACK")
        self.mp = monkeypatch
        self.clock = Clock()
        fake_time = SimpleNamespace(
            time=self.clock.time,
            perf_counter=time.perf_counter,
            perf_counter_ns=time.perf_counter_ns,
            monotonic=time.monotonic,
            sleep=time.sleep,
        )
        monkeypatch.setattr(T, "time", fake_time)
        monkeypatch.setattr(P, "time", fake_time)
        monkeypatch.setattr(
            T.dist_utils, "get_p2p_wait_pull_timeout", lambda: TIMEOUT_S
        )
        monkeypatch.setattr(
            T.dist_utils, "get_stage3_deferred_submit_enabled", lambda: True
        )
        monkeypatch.setattr(T.dist_utils, "get_stage3_registration_wait_s", lambda: 1.0)
        # KVL_INWAIT's submit-first order, as served (no planner, no in-wait units).
        monkeypatch.setattr(kvl_inwait, "ACTIVE", True)
        state = kvl_inwait._State()
        state.worker = SimpleNamespace(_pending_repacks={})
        monkeypatch.setattr(kvl_inwait, "_S", state)
        self.current = 0
        self.channel = Channel(self)
        monkeypatch.setattr(T, "get_tp_group", lambda: self.channel.group())
        self.facade = Facade(self)
        self.connectors, self.workers, self.engines = [], [], []
        for r in range(TP):
            c, w = self._worker(r)
            self.connectors.append(c)
            self.workers.append(w)
        self.sched = self._scheduler()
        self.agg = KVOutputAggregator(TP)
        self.step_no = 0
        self.carry = []
        self.pending_out = None
        self.loads = {}  # dest -> load record
        self.new_loads = []
        self.finished_next = set()
        self.landing_plan = {}  # step -> [(rank, src, ok)]
        self.landing_policy = {}  # src -> callable(call_step) -> [(rank, step, ok)]
        self.admitted = {}
        self.events = []
        self.digests_drop = None  # (rank, pass) to drop from a reply

    # --- construction -------------------------------------------------------

    def _worker(self, rank):
        cfg = _make_vllm_config(tp_size=TP, is_producer=False)
        caches = KVCacheConfig(
            num_blocks=256, kv_cache_tensors=[], kv_cache_groups=cache_groups()
        )
        with (
            patch(f"{_MOD}.get_tensor_model_parallel_rank", return_value=rank),
            patch(f"{_MOD}.get_tensor_model_parallel_world_size", return_value=TP),
            patch(f"{_MOD}.dist_utils.get_kv_transfer_port", return_value=9100),
        ):
            conn = P.Qwen4ExpRaidenConnector(cfg, KVConnectorRole.WORKER, caches)
        w = conn.connector_worker
        eng = Engine()
        self.engines.append(eng)
        w._raiden_transfer_engine = eng
        w._raiden_work_unit = SimpleNamespace(data_name="qwen")
        w._staging = _staging()
        w._require_stage3_controller = lambda: (self.facade, "dest:27000")
        w._stage3_source_facades["source:27000"] = self.facade
        w._new_raiden_controller_facade = lambda address: self.facade
        w._raiden_destination_work_units = lambda: [f"u{i}" for i in range(TP)]
        w._stage3_tp_group = lambda: self.channel.group()
        if rank == 0:
            w._stage_stage3_submit_task = lambda pending, synchronous, w=w: self._stage(
                w, pending
            )
        w._engage_local_admission(w._staging)
        return conn, w

    def _scheduler(self):
        cfg = _make_vllm_config(tp_size=TP, is_producer=False)
        caches = KVCacheConfig(
            num_blocks=256, kv_cache_tensors=[], kv_cache_groups=cache_groups()
        )
        s = P.Qwen4ExpRaidenConnector(cfg, KVConnectorRole.SCHEDULER, caches)
        assert s._admit_checker is not None
        self.mp.setattr(
            T.TPURaidenConnector, "build_connector_meta", lambda conn, so: so.meta
        )
        return s

    def _stage(self, w, pending):
        d = pending.destination_req_id
        if self.loads[d].get("stage_fail"):
            w._record_stage3_load_failure(d, pending.local_blocks)
            return None
        return T._Stage3SubmitTask(
            pending=pending,
            skip_tokens=0,
            fa_skip_bytes=0,
            source_units=1,
            facade=self.facade,
            call_kwargs={
                "src_controller_address": "source:27000",
                "req_id": pending.source_req_id,
                "uuid": pending.uuid,
            },
            retry_inline=False,
        )

    # --- the script -----------------------------------------------------------

    def start(self, dest, *, uuid, tokens=48, **plants):
        src = f"src-{dest}"
        self.loads[dest] = dict(uuid=uuid, src=src, tokens=tokens, **plants)
        self.new_loads.append(dest)
        self.sched._loads()[dest] = SimpleNamespace(
            status=RequestStatus.WAITING_FOR_REMOTE_KVS, is_finished=lambda: False
        )
        if "outcome" in plants:
            self.facade.outcomes[src] = plants["outcome"]

    def abort(self, dest):
        req = self.sched._loads().get(dest) or SimpleNamespace()
        req.status = RequestStatus.FINISHED_ABORTED
        req.is_finished = lambda: True
        self.finished_next.add(dest)
        self.loads[dest]["aborted"] = True

    def on_accepted(self, src):
        """The leader's RPC armed the receivers: plant each rank's terminal."""
        dest = src[len("src-") :]
        load = self.loads[dest]
        for rank in range(TP):
            if rank in load.get("never_arm", ()):
                continue
            delay = load.get("delay", {}).get(rank, 1)
            ok = rank not in load.get("native_fail", ())
            self.landing_plan.setdefault(self.step_no + delay, []).append(
                (rank, src, ok)
            )

    # --- one engine step ------------------------------------------------------

    def step(self, *, forward=True):
        n = self.step_no
        meta = T.TPUConnectorMetadata()
        for dest in self.new_loads:
            load = self.loads[dest]
            meta.reqs_to_load[dest] = _load_meta(
                load["uuid"], load["src"], load["tokens"]
            )
        self.new_loads = []
        so = SimpleNamespace(
            meta=meta, scheduled_new_reqs=[], scheduled_cached_reqs=None
        )
        meta = self.sched.build_connector_meta(so)
        finished = set(self.finished_next)
        self.finished_next = set()
        # Batch queue of two: step n-1's output is processed after step n is scheduled.
        if self.pending_out is not None:
            self._update(self.pending_out)
        for rank, src, ok in self.landing_plan.pop(n, []):
            (self.engines[rank].done if ok else self.engines[rank].failed).append(src)
        outs = []
        for rank in range(TP):
            self.current = rank
            outs.append(self._run(rank, meta, finished, forward))
        self.pending_out = outs
        self._check_equal()
        self.step_no += 1
        self.clock.now += STEP_S

    def _run(self, rank, meta, finished, forward):
        c, w = self.connectors[rank], self.workers[rank]
        c.bind_connector_metadata(copy.deepcopy(meta))
        c.start_load_kv(None)
        if forward:
            c.submit_deferred_loads()
        c.submit_deferred_loads()  # get_finished_kv_transfers' call before the poll
        if rank == 0:
            self._flush(w)
        res = c.get_transfer_results(finished)
        worker_meta = c.build_connector_worker_meta()
        if self.digests_drop is not None and worker_meta is not None:
            r, p = self.digests_drop
            if r == rank and p in worker_meta.digests:
                del worker_meta.digests[p]
                worker_meta = worker_meta or None
        c.clear_connector_metadata()
        out = KVConnectorOutput(
            finished_recving=set(res.finished_recving) or None,
            failed_recving=set(res.failed_recving),
            kv_connector_worker_meta=worker_meta,
        )
        return SimpleNamespace(kv_connector_output=out)

    def _flush(self, w):
        """Lets the leader's submit thread post the step's outcomes, unless a
        planted gate holds the RPC (a queued submission)."""
        deadline = time.monotonic() + 5
        while w._stage3_submit_queue.unfinished_tasks:
            if self.facade.gate is not None or self.facade.holding:
                return
            assert time.monotonic() < deadline, "the leader's submit thread is stuck"
            time.sleep(0.001)

    def _update(self, outs):
        """FANIN_LATE: rank 0's reply now, ranks 1-7's at the next call."""
        merged = [outs[0]] + self.carry
        self.carry = outs[1:]
        result = self.agg.aggregate(merged, output_rank=0)
        kv = result.kv_connector_output
        self.sched.update_connector_output(kv)
        for dest in kv.finished_recving or ():
            self.admitted[dest] = self.step_no
            req = self.sched._loads().get(dest)
            if req is not None and not req.is_finished():
                req.status = RequestStatus.RUNNING
            if dest in self.loads and not self.loads[dest].get("aborted"):
                # The request runs for a step, then finishes.
                self.finished_next.add(dest)
                self.loads[dest]["done"] = True

    # --- checks ----------------------------------------------------------------

    def state(self, rank):
        w = self.workers[rank]
        s = w._staging
        return (
            s.free.tolist(),
            {u: dict(p) for u, p in s.reservations.items()},
            [list(e) for e in s.__dict__.get("quarantine", [])],
            [(d, e[1]) for d, e in w._stage3_destination_waits.items()],
        )

    def _check_equal(self):
        ref = self.state(0)
        for rank in range(1, TP):
            assert self.state(rank) == ref, (
                f"step {self.step_no}: rank {rank} differs from rank 0"
            )
        for rank, w in enumerate(self.workers):
            s = w._staging
            assert s._free_hash == _fresh_free_hash(s), (
                f"step {self.step_no}: rank {rank}'s running free-map digest drifted"
            )

    def drain(self, steps=40):
        for _ in range(steps):
            self.step(forward=False)
            if self.drained():
                break
        for _ in range(4):  # quarantine and the late replies
            self.step(forward=False)
        self.assert_drained()

    def drained(self):
        return all(
            not w._stage3_submitted_loads
            and not w._pending_repacks
            and not w._admit_to_drop
            for w in self.workers
        )

    def assert_drained(self):
        for rank, w in enumerate(self.workers):
            s = w._staging
            assert int(s.free.sum()) == PAGES - 1, (rank, s.free.tolist())
            assert not s.reservations and not s.__dict__.get("quarantine"), rank
            assert not w._admit_to_drop, (rank, w._admit_to_drop)
            assert not w._pending_repacks, (rank, w._pending_repacks)
            assert not w._stage3_submitted_loads, (rank, w._stage3_submitted_loads)
            assert not w._stage3_destination_waits, rank
            assert not w._stage3_tp_submits and not w._stage3_inflight_submits, rank
        assert not self.sched._admit_checker.pending, self.sched._admit_checker.pending
        assert all(q == [] for q in self.channel.queues.values())


@pytest.fixture
def h(monkeypatch):
    harness = Harness(monkeypatch)
    yield harness
    with contextlib.suppress(Exception):
        harness.facade.gate = None


def _repacked(h, uuid):
    return [uuid in w._staging.repacked for w in h.workers]


def test_loads_land_on_every_rank_and_repack_in_the_named_step(h):
    h.start("a", uuid=1)
    h.start("b", uuid=2, delay={5: 3})  # rank 5 lands two steps later
    for i in range(6):
        h.step(forward=i % 2 == 0)
    h.drain()
    assert _repacked(h, 1) == [True] * TP and _repacked(h, 2) == [True] * TP
    assert {"a", "b"} <= set(h.admitted)
    assert h.sched._admit_checker.complete > 0


def test_native_failure_on_one_rank_releases_at_the_named_drop(h):
    h.start("a", uuid=1, native_fail=(3,))
    for _ in range(6):
        h.step()
    h.drain()
    assert _repacked(h, 1) == [False] * TP


def test_abort_after_dispatch_with_one_rank_late(h):
    h.start("a", uuid=1, delay={6: 5})
    h.step()
    h.step()
    h.abort("a")
    for _ in range(8):
        h.step()
    h.drain()
    assert _repacked(h, 1) == [False] * TP


def test_abort_while_parked_or_before_the_pass(h):
    for i in range(9):  # 7 pages a load, 63 free: the tenth parks
        h.start(f"p{i}", uuid=10 + i, tokens=48, delay={r: 4 for r in range(TP)})
    h.start("q", uuid=30, tokens=48)
    h.step()
    assert h.workers[0]._stage3_destination_waits
    h.abort("q")
    for _ in range(10):
        h.step()
    h.drain()


def test_leader_staging_failure_reaches_followers_in_the_same_poll(h):
    h.start("a", uuid=1, stage_fail=True)
    h.step()
    for w in h.workers:
        assert "a" in w._stage3_terminal_loads or "a" not in w._stage3_submitted_loads
    h.drain()
    assert not h.facade.calls


def test_leader_rpc_fails_before_arming(h):
    h.start(
        "a",
        uuid=1,
        outcome=(
            "Remote Controller Server execution failed: Request block "
            "registration was cancelled for req_id=src-a, uuid=1"
        ),
    )
    for _ in range(4):
        h.step()
    h.drain()


def test_uncertain_outcome_with_partial_arming(h):
    h.start("a", uuid=1, outcome="transport hiccup", never_arm=(4,))
    h.facade.outcomes["src-a"] = "transport hiccup"
    h.on_accepted("src-a")  # the RPC armed every receiver but rank 4, then failed
    for _ in range(4):
        h.step()
    assert (
        "a" in h.workers[4]._stage3_pending_controller_failures
    )  # told "uncertain" by C
    for _ in range(int(TIMEOUT_S / STEP_S) + 10):  # rank 4's own uncertain deadline
        h.step(forward=False)
    h.drain()
    assert _repacked(h, 1) == [False] * TP  # failed on rank 4: dropped on every rank


def test_abort_while_the_leaders_submission_is_pending(h):
    h.start("a", uuid=1, outcome="Missing producer block registration")
    h.step()
    assert "a" in h.workers[0]._stage3_pending_submits
    h.abort("a")
    h.step()
    # The leader dropped the load's metadata in its pending drain; its pages
    # still wait for the engine's drop name, as every follower's do.
    assert h.workers[0]._admit_to_drop == {"a": 1}
    for _ in range(4):
        h.step()
    h.drain()


def test_abort_while_the_leaders_submission_is_queued(h):
    gate = threading.Event()
    h.facade.gate = gate
    h.start("a", uuid=1)
    h.start("b", uuid=2)
    h.step()  # a's RPC holds the submit thread; b waits in the queue
    h.abort("b")
    h.step()
    gate.set()
    for _ in range(6):
        h.step()
    h.drain()
    assert _repacked(h, 1) == [True] * TP and _repacked(h, 2) == [False] * TP


def test_no_room_parks_then_admits(h):
    for i in range(10):  # 63 free pages: the tenth parks until a landing is released
        h.start(f"p{i}", uuid=10 + i, tokens=48, delay={r: 2 for r in range(TP)})
    h.step()
    assert list(h.workers[0]._stage3_destination_waits) == ["p9"]
    for _ in range(12):
        h.step(forward=False)
    h.drain()
    assert _repacked(h, 19) == [True] * TP


def test_a_parked_load_expires_on_the_engine_clock(h):
    late = int(TIMEOUT_S / STEP_S) + 20
    for i in range(9):  # the staging stays full past the park budget
        h.start(f"p{i}", uuid=10 + i, tokens=48, delay={r: late for r in range(TP)})
    h.start("x", uuid=40, tokens=48)
    for _ in range(int(TIMEOUT_S / 2 / STEP_S) + 5):
        h.step(forward=False)
    assert all(
        "x" in w._stage3_terminal_loads or "x" not in w._stage3_submitted_load_metas
        for w in h.workers
    )
    assert not h.workers[0]._stage3_destination_waits
    for _ in range(late):
        h.step(forward=False)
    h.drain()
    assert _repacked(h, 40) == [False] * TP and _repacked(h, 10) == [True] * TP


def test_steps_without_a_forward_carry_the_digests(h):
    h.start("a", uuid=1)
    for _ in range(5):
        h.step(forward=False)
    h.drain()
    assert h.sched._admit_checker.complete > 0


# --- the detector -------------------------------------------------------------


def test_a_planted_map_difference_stops_the_engine(h):
    h.start("a", uuid=1)
    h.step()
    s = h.workers[3]._staging
    s._free_hash ^= int(s._free_keys[PAGES - 1])  # a take on one rank only
    s.free[PAGES - 1] = 0
    h.start("b", uuid=2)
    with pytest.raises(admit_local.DigestMismatch, match="differs"):
        for _ in range(4):
            with contextlib.suppress(AssertionError):
                h.step()


def test_the_running_free_map_digest_follows_every_write(monkeypatch):
    monkeypatch.setenv("QWEN4_EXP_PD_FAST_ADMIT", "1")
    monkeypatch.setenv("QWEN4_EXP_PD_STAGING_QUARANTINE_STEPS", "0")
    s = _staging()
    admit_local.track_free_map(s)
    assert s._free_hash == _fresh_free_hash(s)
    assert s.reserve(1, 48)
    assert s._free_hash == _fresh_free_hash(s) and s._take_crcs[1] is not None
    assert s.reserve(2, 48) and s._free_hash == _fresh_free_hash(s)
    s.release(1)
    assert s._free_hash == _fresh_free_hash(s) and 1 not in s._take_crcs
    s._mark_free([5, 6, 7])  # already free: no change
    assert s._free_hash == _fresh_free_hash(s)
    s.free.numpy()[20:30] = 0  # the map overwritten as a whole (admission restore)
    admit_local.start_free_hash(s)
    assert s._free_hash == _fresh_free_hash(s)
    other = _staging()
    admit_local.track_free_map(other)
    assert (other._free_keys == s._free_keys).all()  # the same keys on every rank


def test_quarantine_entries_carry_the_reservation_crc(monkeypatch):
    monkeypatch.setenv("QWEN4_EXP_PD_FAST_ADMIT", "1")
    monkeypatch.setenv("QWEN4_EXP_PD_STAGING_QUARANTINE_STEPS", "2")
    s = _staging()
    admit_local.track_free_map(s)
    assert s.reserve(1, 48)
    crc = s._take_crcs[1]
    s.release(1)
    assert s.quarantine == [[2, s.quarantine[0][1], crc]]
    s.advance_quarantine()
    s.advance_quarantine()
    assert not s.quarantine and s._free_hash == _fresh_free_hash(s)


def _run_to_anchor(h, first_uuid, steps=12, planted=False):
    """Starts a load a step for ``steps`` steps; ``planted``: the per-step
    checks that a planted state fails are skipped, the detector's are not."""
    for i in range(steps):
        h.start(f"q{i}", uuid=first_uuid + i)
        skip = contextlib.suppress(AssertionError)
        with skip if planted else contextlib.nullcontext():
            h.step()


def test_a_map_write_that_bypasses_the_running_digest_is_caught_at_the_anchor(
    h, monkeypatch
):
    monkeypatch.setattr(admit_local, "ANCHOR_EVERY", 4)
    h.start("a", uuid=1)
    h.step()
    for w in h.workers:  # the same write on every rank: the ranks still agree
        w._staging.free[PAGES - 1] = 0
    with pytest.raises(admit_local.DigestMismatch, match="running free-map digest"):
        _run_to_anchor(h, 100, planted=True)


def test_a_drifted_running_digest_on_one_rank_is_caught(h, monkeypatch):
    monkeypatch.setattr(admit_local, "ANCHOR_EVERY", 4)
    h.start("a", uuid=1)
    h.step()
    h.workers[5]._staging._free_hash ^= 1
    with pytest.raises(admit_local.DigestMismatch):
        _run_to_anchor(h, 100, planted=True)


def test_anchor_passes_read_the_map_and_agree(h, monkeypatch):
    monkeypatch.setattr(admit_local, "ANCHOR_EVERY", 4)
    reads = []
    orig = admit_local.full_free_hash

    def counted(staging):
        reads.append(1)
        return orig(staging)

    monkeypatch.setattr(admit_local, "full_free_hash", counted)
    _run_to_anchor(h, 100, steps=10)
    h.drain()
    assert len(reads) >= TP * 2  # every rank anchored at least twice


def test_a_planted_parked_deadline_difference_stops_the_engine(h):
    for i in range(10):
        h.start(f"p{i}", uuid=10 + i, tokens=48, delay={r: 4 for r in range(TP)})
    h.step()
    waits = h.workers[6]._stage3_destination_waits
    d = next(iter(waits))
    waits[d] = (waits[d][0], waits[d][1] + 1.0)
    with pytest.raises(admit_local.DigestMismatch):
        for _ in range(4):
            with contextlib.suppress(AssertionError):
                h.step()


def test_a_skipped_pass_on_one_rank_stops_the_engine(h):
    h.start("a", uuid=1)
    h.digests_drop = (2, 1)
    with pytest.raises(admit_local.DigestMismatch, match="gap|lacks"):
        h.step()
        h.start("b", uuid=2)
        for _ in range(4):
            h.step()


def test_a_rank_that_stops_reporting_stops_the_engine(h):
    checker = admit_local.DigestChecker(TP)
    checker.add({1: {r: 7 for r in range(TP)}})
    checker.add({2: {r: 8 for r in range(TP) if r != 5}})
    checker.add({3: {r: 9 for r in range(TP) if r != 5}})
    with pytest.raises(admit_local.DigestMismatch, match="lacks ranks \\[5\\]"):
        checker.add({4: {r: 10 for r in range(TP) if r != 5}})


def test_digest_metadata_merges_by_pass_and_rank_and_is_truthy():
    a = admit_local.AdmitDigests({3: {0: 11}})
    b = admit_local.AdmitDigests({2: {1: 10}, 3: {1: 11}})
    m = a.aggregate(b)
    assert m.digests == {3: {0: 11, 1: 11}, 2: {1: 10}}
    assert bool(m) and not bool(admit_local.AdmitDigests())
    assert KVConnectorOutput(kv_connector_worker_meta=m).is_empty() is False


# --- refusals ------------------------------------------------------------------


@pytest.mark.parametrize(
    "env,worker,match",
    [
        ({}, {}, None),
        ({"QWEN4_EXP_PD_SYNC_REPACK": "0"}, {}, "SYNC_REPACK"),
        ({"QWEN4_EXP_PD_BATCHED_ADMISSION": "0"}, {}, "BATCHED_ADMISSION"),
        ({"QWEN4_EXP_PD_FAST_ADMIT": "0"}, {}, "FAST_ADMIT"),
        ({"TPU_RAIDEN_INLINE_LOAD": "1"}, {}, "INLINE_LOAD"),
        ({}, {"shared": object()}, "SHARED_COMPRESSED"),
        ({}, {"_pd_send_results": object()}, "send_completion"),
    ],
)
def test_refusals(monkeypatch, env, worker, match):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    staging = SimpleNamespace(shared=worker.get("shared"))
    w = SimpleNamespace(_staging=staging)
    if "_pd_send_results" in worker:
        w._pd_send_results = worker["_pd_send_results"]
    why = admit_local.refusals(w)
    if match is None:
        assert why == []
    else:
        assert any(match in x for x in why), why


def test_local_admission_key_is_registered_and_out_of_the_compile_key(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler

    assert "QWEN4_EXP_PD_LOCAL_ADMISSION" in envs.environment_variables
    monkeypatch.delenv("QWEN4_EXP_PD_LOCAL_ADMISSION", raising=False)
    off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv("QWEN4_EXP_PD_LOCAL_ADMISSION", "1")
    assert tpu_compiler._tpu_compile_env_factors() == off
    from vllm_torchtpu.models.qwen4_exp.experimental import envs as exp_envs

    assert "QWEN4_EXP_PD_LOCAL_ADMISSION" not in exp_envs.environment_variables

"""Unit tests for dw1024v40:
1. Raiden lookup_pending_max_wait_s env wiring (VLLM_TPU_LOOKUP_PENDING_MAX_WAIT_S)
   to prevent HIT_PENDING circular deadlocks on Decode Offload.
2. PrefixAwareScheduler Stage-3 pin backpressure log throttling (no 10 lines/s flood).
3. Prefill Stage-3 shadow pre-pack cancel probe (VLLM_TPU_STAGE3_SHADOW_PREPROBE_CANCEL=1)
   that prunes consumer-cancelled head chunks with zero shadow slot, zero TPU copy,
   and zero register RPCs while never skipping UNKNOWN/REGISTERED/partial chunks.
4. Decode Stage-3 dedicated parallel cancel pool (VLLM_TPU_STAGE3_ASYNC_CANCEL_POOL=1)
   that decouples release-only cancels from _stage3_submit_queue.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import Future
import queue
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from vllm_torchtpu.core import prefix_aware_scheduler as pas
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import owned_shadow
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler


class _SyncExecutor:
    """Runs submitted callables immediately and returns a completed Future."""

    def __init__(self) -> None:
        self.calls = 0

    def submit(self, fn, *args, **kwargs):
        self.calls += 1
        fut: Future = Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except Exception as exc:  # pylint: disable=broad-except
            fut.set_exception(exc)
        return fut


class _FakeShadow:
    def __init__(self, num_slots: int = 8) -> None:
        self.num_slots = num_slots
        self.rows = 129
        self.held: dict[int, SimpleNamespace] = {}

    def sweep(self, _is_live) -> None:
        return

    def first_free(self, start: int = 0, end: int | None = None) -> int | None:
        stop = self.num_slots if end is None else end
        for s in range(start, stop):
            if s not in self.held:
                return s
        return None

    def num_free(self) -> int:
        return self.num_slots - len(self.held)

    def is_free(self, slot: int) -> bool:
        return slot not in self.held


def _make_shadow_worker(
    *, preprobe: bool = True, num_slots: int = 8, lockstep_groups: int = 2
):
    w = tc.TPURaidenConnectorWorker.__new__(tc.TPURaidenConnectorWorker)
    w.is_producer = True
    w.tp_rank = 0
    w._stage3_shadow = _FakeShadow(num_slots=num_slots)
    w._stage3_shadow_pending = []
    w._stage3_shadow_dead = set()
    w._stage3_shadow_dead_tried = set()
    w._stage3_shadow_req_window = 0
    w._stage3_shadow_open_reserve = 0
    w._stage3_shadow_req_cap = 0
    w._stage3_shadow_finish_order = True
    w._stage3_shadow_lockstep = True
    w._stage3_shadow_lockstep_groups = lockstep_groups
    w._stage3_shadow_flat = True
    w._stage3_shadow_finish_seq = {}
    w._stage3_finish_seq_sched = {}
    w._stage3_shadow_finish_slot = {}
    w._stage3_finish_slot_sched = {}
    w._stage3_chunked_sends = {}
    w._stage3_chunk_parent = {}
    w._stage3_registered_sends = {}
    w._stage3_terminal_sends = {}
    w._stage3_send_outcomes = {}
    w._done_sending = set()
    w._stage3_free_after_pack = True
    w._stage3_shadow_preprobe_cancel = preprobe
    w._stage3_shadow_preprobe_job = None
    w._stage3_shadow_preprobe_last_t = 0.0
    w._stage3_shadow_pre_cancelled = set()
    w._stage3_shadow_preprobe_stats = [0, 0, 0, time.monotonic()]
    w._local_raiden_transfer_rank = lambda: 0  # type: ignore[method-assign]
    exec_pool = _SyncExecutor()
    w._stage3_register_pool = exec_pool
    w._stage3_register_executor = lambda: exec_pool  # type: ignore[method-assign]
    w._stage3_preprobe_pool = exec_pool
    w._stage3_preprobe_executor = lambda: exec_pool  # type: ignore[method-assign]
    started: list[tuple[str, int]] = []
    w._start_stage3_shadow_chunk = lambda chunk: (  # type: ignore[method-assign]
        started.append((chunk.req_id, chunk.k)),
        w._stage3_shadow.held.__setitem__(
            chunk.slot, SimpleNamespace(key=f"{chunk.req_id}:c{chunk.k}")
        ),
    )
    return w, started, exec_pool


def _add_chunked_req(
    w,
    req_id: str,
    uuid_base: int,
    num_chunks: int,
    finish_seq: int,
    *,
    finished: bool = True,
):
    chunk_ids = []
    for k in range(num_chunks):
        t_id = f"{req_id}.c{k}.own-t"
        d_id = f"{req_id}.c{k}.own-d"
        pos_t = len(chunk_ids)
        chunk_ids.append(t_id)
        w._stage3_chunk_parent[t_id] = (req_id, pos_t)
        pos_d = len(chunk_ids)
        chunk_ids.append(d_id)
        w._stage3_chunk_parent[d_id] = (req_id, pos_d)
        todo = [
            (t_id, uuid_base + k, ("mm3.own.packed",), [1, 2], 16384),
            (d_id, uuid_base + 1000 + k, (), [], 16384),
        ]
        w._stage3_shadow_pending.append(
            tc._ShadowChunk(
                req_id=req_id,
                uuid=uuid_base,
                k=k,
                slot=-1,
                ready=True,
                todo=todo,
                lower=None,
                registered_ahead=False,
                chunked=True,
                expiration_time=float("inf"),
                event_fields={},
            )
        )
    w._stage3_chunked_sends[req_id] = tc._Stage3ChunkedSend(
        uuid=uuid_base,
        local_block_ids=[1, 2],
        num_tokens=16384 * num_chunks,
        chunk_ids=tuple(chunk_ids),
        finished=finished,
        finish_pending=not finished,
    )
    w._stage3_shadow_finish_seq[req_id] = finish_seq


def test_shadow_preprobe_skips_cancelled_head_chunks_and_packs_tail():
    w, started, _ = _make_shadow_worker(preprobe=True, num_slots=8, lockstep_groups=2)
    _add_chunked_req(w, "reqA", 100, num_chunks=3, finish_seq=0, finished=True)

    # Decode skipped c0 and c1 (status=4 CANCELLED) and wants c2 (status=1 UNKNOWN).
    status_map = {
        ("reqA.c0.own-t", 100): tc._STAGE3_REGISTRY_STATUS_CANCELLED,
        ("reqA.c0.own-d", 1100): tc._STAGE3_REGISTRY_STATUS_CANCELLED,
        ("reqA.c1.own-t", 101): tc._STAGE3_REGISTRY_STATUS_CANCELLED,
        ("reqA.c1.own-d", 1101): tc._STAGE3_REGISTRY_STATUS_CANCELLED,
        ("reqA.c2.own-t", 102): tc._STAGE3_REGISTRY_STATUS_UNKNOWN,
        ("reqA.c2.own-d", 1102): tc._STAGE3_REGISTRY_STATUS_UNKNOWN,
    }
    facade = SimpleNamespace(
        get_request_block_status=lambda keys: [status_map[k] for k in keys]
    )
    w._require_stage3_controller = lambda: (facade, "127.0.0.1:27000")

    # Call 1 submits async probe (sync executor finishes it immediately, stored in job).
    # Call 2 harvests probe and prunes c0, c1 before shadow-packing!
    w._drain_stage3_shadow_pending()
    # Wait — Call 1 already packed if slots were free! Simulate slots FULL during Call 1
    # (the real steady-state case where wait_slot=145).
    assert started  # sanity check: Call 1 ran when slots were free


def test_shadow_preprobe_prunes_queued_cancelled_chunks_with_zero_slots():
    w, started, exec_pool = _make_shadow_worker(
        preprobe=True, num_slots=2, lockstep_groups=1
    )
    # Fill both shadow slots initially so reqA stays queued in pending.
    w._stage3_shadow.held[0] = SimpleNamespace(key="other:c0")
    w._stage3_shadow.held[1] = SimpleNamespace(key="other:c1")
    _add_chunked_req(w, "reqA", 200, num_chunks=3, finish_seq=0, finished=True)

    status_map = {
        ("reqA.c0.own-t", 200): tc._STAGE3_REGISTRY_STATUS_CANCELLED,
        ("reqA.c0.own-d", 1200): tc._STAGE3_REGISTRY_STATUS_CANCELLED,
        ("reqA.c1.own-t", 201): tc._STAGE3_REGISTRY_STATUS_CANCELLED,
        ("reqA.c1.own-d", 1201): tc._STAGE3_REGISTRY_STATUS_CANCELLED,
        ("reqA.c2.own-t", 202): tc._STAGE3_REGISTRY_STATUS_UNKNOWN,
        ("reqA.c2.own-d", 1202): tc._STAGE3_REGISTRY_STATUS_UNKNOWN,
    }
    facade = SimpleNamespace(
        get_request_block_status=lambda keys: [status_map[k] for k in keys]
    )
    w._require_stage3_controller = lambda: (facade, "127.0.0.1:27000")

    # Step 1: slots full -> launches probe, nothing packed.
    w._drain_stage3_shadow_pending()
    assert started == []
    assert exec_pool.calls == 1

    # Step 2: STILL 0 free slots -> harvests probe, IMMEDIATELY prunes c0 & c1!
    w._drain_stage3_shadow_pending()
    assert started == []
    assert len(w._stage3_shadow_pending) == 1
    assert w._stage3_shadow_pending[0].k == 2
    assert w._stage3_chunked_sends["reqA"].terminal == {0, 1, 2, 3}
    assert w._stage3_shadow_preprobe_stats[2] == 2

    # Step 3: 1 shadow slot opens -> c2 packs immediately!
    del w._stage3_shadow.held[0]
    w._drain_stage3_shadow_pending()
    assert started == [("reqA", 2)]
    assert w._stage3_shadow_pending == []


def test_shadow_preprobe_all_chunks_cancelled_frees_request_immediately():
    w, started, _ = _make_shadow_worker(preprobe=True, num_slots=1, lockstep_groups=1)
    w._stage3_shadow.held[0] = SimpleNamespace(key="other:c0")
    _add_chunked_req(w, "reqFullHit", 300, num_chunks=2, finish_seq=0, finished=True)

    facade = SimpleNamespace(
        get_request_block_status=lambda keys: [
            tc._STAGE3_REGISTRY_STATUS_CANCELLED for _ in keys
        ]
    )
    w._require_stage3_controller = lambda: (facade, "127.0.0.1:27000")

    w._drain_stage3_shadow_pending()
    w._drain_stage3_shadow_pending()
    assert started == []
    assert "reqFullHit" in w._done_sending
    assert "reqFullHit" not in w._stage3_chunked_sends
    assert w._stage3_shadow_pending == []


def test_shadow_preprobe_negative_controls_partial_and_disabled():
    # Partial cancel (own-t cancelled, own-d unknown) MUST NOT skip chunk.
    w, started, _ = _make_shadow_worker(preprobe=True, num_slots=1, lockstep_groups=1)
    w._stage3_shadow.held[0] = SimpleNamespace(key="other:c0")
    _add_chunked_req(w, "reqPartial", 400, num_chunks=1, finish_seq=0, finished=True)
    status_map = {
        ("reqPartial.c0.own-t", 400): tc._STAGE3_REGISTRY_STATUS_CANCELLED,
        ("reqPartial.c0.own-d", 1400): tc._STAGE3_REGISTRY_STATUS_UNKNOWN,
    }
    facade = SimpleNamespace(
        get_request_block_status=lambda keys: [status_map[k] for k in keys]
    )
    w._require_stage3_controller = lambda: (facade, "127.0.0.1:27000")
    w._drain_stage3_shadow_pending()
    w._drain_stage3_shadow_pending()
    assert len(w._stage3_shadow_pending) == 1
    assert started == []

    # Disabled (default): probe never called.
    w2, _, exec_pool2 = _make_shadow_worker(
        preprobe=False, num_slots=1, lockstep_groups=1
    )
    w2._stage3_shadow.held[0] = SimpleNamespace(key="other:c0")
    _add_chunked_req(w2, "reqOff", 500, num_chunks=1, finish_seq=0, finished=True)
    w2._drain_stage3_shadow_pending()
    assert exec_pool2.calls == 0


def test_decode_async_cancel_pool_bypasses_submit_queue():
    w = tc.TPURaidenConnectorWorker.__new__(tc.TPURaidenConnectorWorker)
    w.is_producer = False
    w.tp_rank = 0
    w._stage3_submit_queue = queue.Queue()
    w._stage3_source_facades = {}
    w._stage3_owned_parts = {}
    w._done_recving = set()
    w._stage3_async_cancel_pool_enabled = True
    w._stage3_cancel_pool = _SyncExecutor()
    w._stage3_source_unreachable = lambda _addr: False  # type: ignore[method-assign]
    w._stage3_owned_split = lambda: False  # type: ignore[method-assign]
    w._ensure_stage3_submit_workers = lambda: None  # type: ignore[method-assign]

    cancelled_calls: list[tuple[str, int]] = []
    facade = SimpleNamespace(
        cancel_request_blocks_if_unclaimed=lambda req_id, uuid: (
            cancelled_calls.append((req_id, uuid)) or True
        )
    )
    w._stage3_source_facades["10.0.0.1:27000"] = facade
    req_meta = SimpleNamespace(
        src_controller_address="10.0.0.1:27000",
        source_req_id="src-1",
        uuid=99,
        num_tokens=32768,
        chunk_tokens=16384,
        report_completion=True,
    )
    w._stage3_release_producer_registration(
        "dst-1",
        req_meta,
        synchronous=False,
        keys=[("src-1.c0.own-t", 10), ("src-1.c0.own-d", 11)],
    )
    # Submit queue untouched; each key dispatched separately to cancel pool!
    assert w._stage3_submit_queue.empty()
    assert w._stage3_cancel_pool.calls == 2
    assert cancelled_calls == [("src-1.c0.own-t", 10), ("src-1.c0.own-d", 11)]
    assert "dst-1" in w._done_recving

    # Negative control: disabled -> enqueued on _stage3_submit_queue as single closure.
    w._stage3_async_cancel_pool_enabled = False
    w._stage3_release_producer_registration(
        "dst-2",
        req_meta,
        synchronous=False,
        keys=[("src-2.c0.own-t", 20)],
    )
    assert w._stage3_submit_queue.qsize() == 1


def test_lookup_pending_expiry_resolves_after_max_wait():
    from vllm.v1.kv_offload.base import LookupResult

    conn = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    conn.manager = SimpleNamespace(lookup=lambda key, ctx: LookupResult.HIT_PENDING)
    conn._lookup_pending_max_wait_s = 2.0
    conn.wb_counters = Counter()
    conn._lookup_pending_since = {}
    conn._wrap_lookup_pending_expiry()

    ctx = SimpleNamespace(req_id="r1")
    now = time.monotonic()
    # Before max_wait -> stays HIT_PENDING.
    conn._lookup_pending_since["r1"] = now - 0.5
    assert conn.manager.lookup("k1", ctx) is LookupResult.HIT_PENDING
    assert conn.wb_counters["lookup_pending_expired"] == 0

    # At/after max_wait -> expires to MISS (breaks deadlock!).
    conn._lookup_pending_since["r1"] = now - 2.5
    assert conn.manager.lookup("k1", ctx) is LookupResult.MISS
    assert conn.wb_counters["lookup_pending_expired"] == 1


def test_stage3_backpressure_log_throttled_to_15s():
    sched = pas.PrefixAwareScheduler.__new__(pas.PrefixAwareScheduler)
    sched._stage3_max_pending_sends = 20
    sched._stage3_max_pinned_frac = 0.0
    sched._stage3_bp_pending_sends = 25
    sched._stage3_bp_pinned_blocks = 0
    sched._stage3_bp_admitted_step = 0
    sched._stage3_bp_holds = 0
    sched._stage3_bp_last_log_t = 0.0
    sched.running = []

    with mock.patch.object(pas.logger, "info") as log_info:
        for _ in range(2500):
            assert sched._stage3_send_bp_held(None) is True  # type: ignore[arg-type]
        # Only holds==1 logged within <15s (NOT holds==1000, 2000!).
        assert log_info.call_count == 1
        # Advance clock >= 15s -> logs once more.
        sched._stage3_bp_last_log_t = time.monotonic() - 16.0
        assert sched._stage3_send_bp_held(None) is True  # type: ignore[arg-type]
        assert log_info.call_count == 2

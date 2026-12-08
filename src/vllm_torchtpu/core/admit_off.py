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
"""Runs a decode engine's remote-KV admissions in the engine core's token wait.

Controlled by ``VLLM_TPU_ADMIT_OFF=<N>`` (0 = off, default: nothing patched).

On a disaggregated decode engine (KV consumer), every new request begins with
an async remote-KV load. By default vLLM admits it inside ``Scheduler.schedule``
on the engine core's main thread, on the critical path between a step's sampled
tokens and the next dispatch. With this flag enabled, once the main thread's
message-queue wait has lasted ``OPEN_AFTER_NS``, each ``SpinCondition.wait()``
call performs at most one unit of admission work:

* if the waiting queues are empty, pulls the input queue's head item only when
  it is an ADD (preserving strict queue order across aborts and utility calls)
  and passes it to ``_handle_client_request``;
* if the head waiting request is a fresh request whose remote KV loads
  asynchronously, runs vLLM's WAITING-loop admission for it (``admit_one``,
  source-fingerprinted against vLLM ``Scheduler``) and moves it to
  ``kv_holding_waiting`` in ``WAITING_FOR_REMOTE_KVS``.

At most ``VLLM_TPU_ADMIT_OFF`` requests (and at most any active KV-load pacing
cap) are admitted between two ``schedule()`` passes. Any ineligible request or
failed allocation backs out before its first side effect and is left for
``schedule()``. Client aborts for requests admitted since the last ``schedule()``
are held and re-issued right after the next ``schedule()`` returns so the
connector observes them through the standard in-flight load abort path.

``VLLM_TPU_ADMIT_OFF_DEFER=<K>`` (0 = off, default) adds a deferral. The
admission in the wait is best effort: a request it misses (one that arrives
after the wait, a wait with no read past ``OPEN_AFTER_NS``, no free slot until
the step's output, a full cap) is admitted by the next ``schedule()``, on the
path from a step's tokens to the next dispatch. With ``K > 0``, ``pass_kind``
classes each pass before its scan, and a ``defer`` pass is charged the full KV
load pacing cap, so the pacing check lets no fresh remote-load request through
and vLLM's skip path keeps them at the head of their waiting queue in order. A
pass defers when all of these hold:

a. K > 0, the engine is attached and the pacing cap is above 0;
b. a device wait follows this pass's send (``step_in_flight``: the batch queue
   is full but for this pass's step, and the step the wait reads has tokens);
c. the wait before this pass admitted no load (``window_n == 0``);
d. the head of the next waiting queue is the narrow case (``ineligible`` is
   None) and is not the request that last backed out of a wait as
   ``not_async``;
e. fewer than K deferring passes have skipped a request since the last in-wait
   admission, pass with empty waiting queues or fallback pass.

A deferring pass starts no load: by c the wait added none, and the charge lets
the scan add none. The wait that follows admits the head as above; by c the
pass after a wait that admitted is stock, so its connector metadata carries the
wait's loads and its scan admits what is still queued, up to the cap, on the
same row. When a to d hold and the count of e has reached K, the pass is a
``fallback``: stock, and it resets the count. Every other pass is stock,
charged the in-wait count. A deferring pass's charge does not enter
``charged``. With the deferral on, the wait skips the ``not_async`` head of d
instead of repeating its lookup, and the ``ADMIT_AHEAD`` line carries the
counters in ``LINE_COUNTERS`` between ``admit_ms_mean`` and
``unwritten_miss``: ``defer`` passes charged the full cap and ``defer_skip`` of
them that skipped a request, ``fallback`` passes, ``defer_req`` requests a
deferring pass skipped at least once and ``lost_slot`` of them whose next
refusal is ``no_slot``, ``sched_admit`` fresh remote-load requests the pacing
check let through in ``schedule()``, in all and by the pass's kind,
``early_<reason>`` windows between two passes in which ``step_window``
returned early for that reason, and ``inel_<reason>`` the wait's refusals of
the head by reason. With K = 0 none of this runs.

Host-only scheduling optimization; both keys are excluded from the compile
cache key.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import sys
import textwrap
import threading
import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# A message-queue wait starts admitting once it has lasted this long.
OPEN_AFTER_NS = 2_000_000
LOG_EVERY = 200

_PATCH_FLAG = "_tpu_admit_off_patch"
_WAIT_START = "_tpu_admit_off_wait_start_ns"
_MAIN = threading.main_thread()

# sha1 prefixes of the dedented sources of the vLLM v0.34.0 Scheduler methods
# whose behavior admit_one and the abort hold mirror. A mismatch refuses install.
_FINGERPRINTS = {
    "Scheduler.schedule": "23dda463b9274de1",
    "Scheduler._get_local_prefix_cache_hit": "e9f4c73e4fb8e2f7",
    "Scheduler._handle_blocked_waiting_request": "055f08464e564990",
    "Scheduler.finish_requests": "abdb9cb21a55081a",
    "Scheduler._holds_kv_blocks": "75cbfdbf49b09de4",
}

# Request ids admitted in the wait since the last schedule() began -> schedule seq.
PENDING: dict[str, int] = {}
# finish_requests calls held for PENDING ids: (ids, status), re-issued after schedule().
HELD: list[tuple[tuple[str, ...], Any]] = []
_state: dict[str, Any] = {
    "engine": None,
    "limit": 0,
    "seq": 0,
    "window_n": 0,
    "charge_due": 0,
    "stalled_seq": -1,
    "in_sched": False,
    "busy": False,
}
stats: dict[str, int] = {
    "pulled": 0,
    "admitted": 0,
    "backout": 0,
    "ineligible": 0,
    "held": 0,
    "reissued": 0,
    "charged": 0,
    "admit_ns": 0,
    "unwritten_miss": 0,
    "miss_tok": 0,
    "wait_tok": 0,
}
# ineligible() reasons, step_window early returns and pass kinds, as counted
# on the runtime line under the deferral.
INELIGIBLE = (
    "status",
    "not_fresh",
    "kind",
    "stale_or_skip",
    "no_remote_load",
    "pending",
    "holds_blocks",
    "paused",
    "inflight_load_cap",
    "no_slot",
    "no_budget",
)
EARLY = ("busy", "in_sched", "limit", "stalled")
PASS_KINDS = ("off", "empty", "idle", "waited", "head", "fallback", "defer")
# The wait's refusals of the head: ineligible()'s reasons, and the not_async
# head under the deferral.
WAIT_REFUSALS = INELIGIBLE + ("not_async",)
stats.update(
    {
        "defer": 0,
        "defer_skip": 0,
        "fallback": 0,
        "defer_req": 0,
        "lost_slot": 0,
        "sched_admit": 0,
        **{"sched_admit_" + k: 0 for k in PASS_KINDS},
        **{"early_" + r: 0 for r in EARLY},
        **{"inel_" + r: 0 for r in WAIT_REFUSALS},
    }
)
# Deferral counters on the runtime line between admit_ms_mean and unwritten_miss.
LINE_COUNTERS = (
    ("defer", "defer_skip", "fallback", "defer_req", "lost_slot", "sched_admit")
    + tuple("sched_admit_" + k for k in ("idle", "waited", "head", "fallback", "defer"))
    + tuple("early_" + r for r in EARLY)
    + tuple("inel_" + r for r in WAIT_REFUSALS)
)
# The deferral, set by attach(): k = K (0 = off), cap = the KV load pacing cap
# a deferring pass is charged, run = deferring passes that skipped a request
# since the last in-wait admission, pass with empty waiting queues or fallback
# pass, kind = this pass's pass_kind, skipped = whether this pass's pacing check
# skipped a fresh remote-load request, extra = this pass's charge beyond the
# in-wait count (not counted in ``charged``), not_async = id of the request
# that last backed out of a wait as not_async, early_seq = the pass (``seq``)
# of each early return's last count.
_defer: dict[str, Any] = {
    "k": 0,
    "cap": 0,
    "run": 0,
    "kind": "off",
    "skipped": False,
    "extra": 0,
    "not_async": None,
    "early_seq": {},
}
# Request attribute: a deferring pass skipped it, and no refusal or admission
# has followed yet.
_DEFERRED = "_tpu_admit_off_deferred"


def limit() -> int:
    return envs.VLLM_TPU_ADMIT_OFF


def enabled() -> bool:
    return limit() > 0


def defer_limit() -> int:
    return envs.VLLM_TPU_ADMIT_OFF_DEFER


def starts_remote_load(request: Any) -> bool:
    """Whether the waiting scan would query the connector for a remote load."""
    if request.num_computed_tokens or request.skip_reading_external_kv:
        return False
    params = request.kv_transfer_params
    return (
        isinstance(params, dict)
        and bool(params)
        and not params.get("_remote_kv_processed")
    )


def source_fingerprints() -> dict[str, str]:
    """Return ``{qualname: sha1[:16]}`` for Scheduler methods in ``_FINGERPRINTS``."""
    from vllm.v1.core.sched import scheduler as mod

    src = inspect.getsource(sys.modules[mod.__name__])
    lines = src.split("\n")
    out: dict[str, str] = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ClassDef) and node.name == "Scheduler":
            for fn in node.body:
                key = "Scheduler." + getattr(fn, "name", "")
                if key in _FINGERPRINTS and fn.end_lineno is not None:
                    seg = textwrap.dedent(
                        "\n".join(lines[fn.lineno - 1 : fn.end_lineno]) + "\n"
                    )
                    out[key] = hashlib.sha1(seg.encode()).hexdigest()[:16]
    return out


def check_fingerprints() -> list[str]:
    got = source_fingerprints()
    return sorted(k for k, v in _FINGERPRINTS.items() if got.get(k) != v)


def pull_add(q: Any) -> Any:
    """Pop the input queue's head item if it is an ADD, else None."""
    from vllm.v1.engine import EngineCoreRequestType

    with q.mutex:
        if not q.queue or q.queue[0][0] != EngineCoreRequestType.ADD:
            return None
        item = q._get()
        q.not_full.notify()
    return item


def _next_candidate_queue(sched: Any) -> Any:
    """Select the next waiting queue (``waiting`` or ``async_kv_waiting``)."""
    next_q = getattr(sched, "_next_waiting_queue", None)
    if callable(next_q):
        return next_q(True)
    return sched.waiting


def ineligible(sched: Any, request: Any) -> str | None:
    """Return why ``request`` is outside the narrow async-load admission case,
    or ``None`` if it is eligible. Has no side effects."""
    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.request import RequestStatus

    if request.status != RequestStatus.WAITING:
        return "status"
    if request.num_computed_tokens or request.num_preemptions:
        return "not_fresh"
    if (
        request.resumable
        or request.has_encoder_inputs
        or request.lora_request is not None
        or request.use_structured_output
        or request.pooling_params is not None
    ):
        return "kind"
    if request.num_stale_output_tokens or request.skip_reading_external_kv:
        return "stale_or_skip"
    if not starts_remote_load(request):
        return "no_remote_load"
    if request.request_id in PENDING:
        return "pending"
    if any(
        m.req_to_blocks.get(request.request_id)
        for m in sched.kv_cache_manager.coordinator.single_type_managers
    ):
        return "holds_blocks"
    if sched.pause_state != PauseState.UNPAUSED:
        return "paused"
    admits_load = getattr(sched, "_admits_inflight_kv_load", None)
    if callable(admits_load) and not admits_load():
        return "inflight_load_cap"
    if (
        len(sched.running) + sched.num_waiting_for_streaming_input
        >= sched.max_num_active_reqs
    ):
        return "no_slot"
    spec = sched.vllm_config.speculative_config
    draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
    n = len(sched.running)
    if (
        n * (1 + sched.num_spec_tokens) >= sched.max_num_scheduled_tokens
        or n * (1 + sched.num_spec_tokens + draft_slots)
        >= sched.scheduler_config.max_num_batched_tokens - draft_slots
    ):
        return "no_budget"
    return None


def _attention_group(sched: Any) -> tuple[int | None, int]:
    """Return ``(group_id, block_size)`` of the first full-attention KV group."""
    g = sched.__dict__.get("_tpu_admit_off_attn_group")
    if g is None:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        g = (None, 0)
        for i, m in enumerate(sched.kv_cache_manager.coordinator.single_type_managers):
            if isinstance(m, FullAttentionManager):
                g = (i, m.block_size)
                break
        sched.__dict__["_tpu_admit_off_attn_group"] = g
    return g


def unwritten_miss_tokens(sched: Any, request: Any, num_hit_tokens: int) -> int | None:
    """Estimate tokens missed because the next cached block is still unwritten."""
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    pool = sched.kv_cache_manager.block_pool
    unwritten = pool.__dict__.get("_tpu_unwritten_block_ids")
    if not unwritten:
        return None
    gid, bsize = _attention_group(sched)
    if gid is None or bsize % pool.hash_block_size:
        return None
    scale = bsize // pool.hash_block_size
    hashes = request.block_hashes
    get = pool.cached_block_hash_to_block.get_one_block

    def cached(i: int) -> Any:
        j = (i + 1) * scale - 1
        return (
            get(make_block_hash_with_group_id(hashes[j], gid))
            if j < len(hashes)
            else None
        )

    i = num_hit_tokens // bsize
    first = cached(i)
    if first is None or first.block_id not in unwritten:
        return None
    n = 1
    while cached(i + n) is not None:
        n += 1
    return min(n * bsize, max(0, request.num_tokens - 1 - num_hit_tokens))


def _back_out(request: Any, boundary_before: Any, why: str) -> bool:
    request.shared_prefix_boundary = boundary_before
    stats["backout"] += 1
    if why == "not_async" and _defer["k"]:
        _defer["not_async"] = request.request_id
    logger.debug("ADMIT_OFF back-out req_id=%s (%s)", request.request_id, why)
    return False


def admit_one(sched: Any, request: Any, request_queue: Any = None) -> bool:
    """Mirror vLLM's WAITING-loop async remote-KV admission for one request.

    Returns True once the async remote-KV load is registered; returns False
    with nothing changed if the load would not be async or blocks do not fit.
    """
    from vllm.v1.core.sched.scheduler import KV_FETCH_IN_PROGRESS
    from vllm.v1.request import RequestStatus

    if request_queue is None:
        request_queue = sched.waiting
    kvm = sched.kv_cache_manager
    connector = sched.connector
    request_id = request.request_id
    boundary_before = request.shared_prefix_boundary

    num_external_computed_tokens = 0
    load_kv_async = False
    (
        new_computed_blocks,
        num_new_local_computed_tokens,
        request.shared_prefix_boundary,
        _hit_diverged,
    ) = sched._get_local_prefix_cache_hit(request, None)
    miss = unwritten_miss_tokens(sched, request, num_new_local_computed_tokens)

    partial_tail = num_new_local_computed_tokens % sched.block_size
    block_aligned_local = num_new_local_computed_tokens - partial_tail
    ext_tokens, load_kv_async = connector.get_num_new_matched_tokens(
        request, block_aligned_local
    )
    if getattr(request, "skip_reading_external_kv", False):
        ext_tokens, load_kv_async = 0, False
    if ext_tokens is None:
        return _back_out(request, boundary_before, "ext_none")
    if partial_tail and ext_tokens > partial_tail:
        new_computed_blocks = kvm.truncate_computed_blocks(
            new_computed_blocks, block_aligned_local
        )
        num_new_local_computed_tokens = block_aligned_local
        num_external_computed_tokens = ext_tokens
    elif partial_tail:
        num_external_computed_tokens = 0
        load_kv_async = False
    else:
        num_external_computed_tokens = ext_tokens
    if not load_kv_async or num_external_computed_tokens <= 0:
        return _back_out(request, boundary_before, "not_async")
    connector_prefix_cache_queries = request.num_tokens - num_new_local_computed_tokens
    connector_prefix_cache_hits = num_external_computed_tokens

    num_computed_tokens = num_new_local_computed_tokens + num_external_computed_tokens
    assert num_computed_tokens <= request.num_tokens

    spec_step_blocks = sched._spec_decode_step_blocks
    if callable(spec_step_blocks):
        spec_step_blocks = spec_step_blocks()
    reserved_blocks = sched._inflight_prefill_reserved_blocks() + spec_step_blocks
    new_blocks = kvm.allocate_slots(
        request,
        0,
        num_new_computed_tokens=num_new_local_computed_tokens,
        new_computed_blocks=new_computed_blocks,
        num_lookahead_tokens=0,
        num_external_computed_tokens=num_external_computed_tokens,
        delay_cache_blocks=True,
        skip_zeroing_group_ids=connector.get_loaded_kv_cache_group_ids(request),
        num_encoder_tokens=0,
        full_sequence_must_fit=sched.scheduler_reserve_full_isl,
        reserved_blocks=reserved_blocks,
        has_scheduled_reqs=bool(sched.running),
    )
    if new_blocks is None:
        return _back_out(request, boundary_before, "no_blocks")

    # Committed from here on.
    if request.prefill_stats and request.num_preemptions <= 0:
        assert num_computed_tokens <= request.num_prompt_tokens
        request.prefill_stats.set(
            num_prompt_tokens=request.num_prompt_tokens,
            num_local_cached_tokens=num_new_local_computed_tokens,
            num_external_cached_tokens=num_external_computed_tokens,
        )
    connector.update_state_after_alloc(
        request, kvm.get_blocks(request_id), num_external_computed_tokens
    )
    if (
        sched.connector_prefix_cache_stats is not None
        and connector_prefix_cache_queries != 0
    ):
        preempted = request.num_preemptions > 0
        hits_by_source = (
            connector.get_external_cache_hit_sources(
                request, connector_prefix_cache_hits
            )
            if connector_prefix_cache_hits and not preempted
            else None
        )
        sched.connector_prefix_cache_stats.record(
            num_tokens=connector_prefix_cache_queries,
            num_hits=connector_prefix_cache_hits,
            preempted=preempted,
            hits_by_source=hits_by_source,
        )
    kvm.record_prefix_cache_stats(request, num_new_local_computed_tokens)
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    request.num_computed_tokens = num_computed_tokens
    sched._reserve_parked(request)
    sched._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
    popped = request_queue.pop_request()
    assert popped is request
    sched.deferred_waiting.add(request)
    sched.kv_holding_waiting.add_request(request)
    stats["wait_tok"] += request.num_prompt_tokens
    if miss is not None:
        stats["unwritten_miss"] += 1
        stats["miss_tok"] += miss
    return True


def _refused(request: Any, why: str) -> None:
    """End a deferred request's tracking at its next refusal; lost_slot counts
    those refused for no free slot."""
    if request.__dict__.pop(_DEFERRED, False) and why == "no_slot":
        stats["lost_slot"] += 1


def _early_reason() -> str | None:
    """Return why step_window does no work in this call, or ``None``."""
    if _state["busy"]:
        return "busy"
    if _state["in_sched"]:
        return "in_sched"
    if _state["window_n"] >= _state["limit"]:
        return "limit"
    if _state["stalled_seq"] == _state["seq"]:
        return "stalled"
    return None


def _early(reason: str) -> None:
    """Count a step_window early return, once per window between two passes."""
    if _defer["early_seq"].get(reason) != _state["seq"]:
        _defer["early_seq"][reason] = _state["seq"]
        stats["early_" + reason] += 1


def step_window() -> None:
    """Perform at most one unit of admission work during the main thread's wait."""
    engine = _state["engine"]
    if engine is None:
        return
    early = _early_reason()
    if early is not None:
        if _defer["k"]:
            _early(early)
        return
    sched = engine.scheduler
    _state["busy"] = True
    try:
        q = _next_candidate_queue(sched)
        if not q:
            item = pull_add(engine.input_queue)
            if item is None:
                return
            stats["pulled"] += 1
            engine._handle_client_request(*item)
            q = _next_candidate_queue(sched)
            if not q:
                return
        request = q.peek_request()
        why = ineligible(sched, request)
        deferral = bool(_defer["k"])
        if why is None and deferral and request.request_id == _defer["not_async"]:
            why = "not_async"
        if why is not None:
            stats["ineligible"] += 1
            if deferral:
                stats["inel_" + why] += 1
                _refused(request, why)
            _state["stalled_seq"] = _state["seq"]
            return
        t0 = time.perf_counter_ns()
        if not admit_one(sched, request, request_queue=q):
            _state["stalled_seq"] = _state["seq"]
            return
        stats["admit_ns"] += time.perf_counter_ns() - t0
        PENDING[request.request_id] = _state["seq"]
        _state["window_n"] += 1
        if deferral:
            _defer["run"] = 0
            request.__dict__.pop(_DEFERRED, None)
        stats["admitted"] += 1
        if stats["admitted"] == 1 or stats["admitted"] % LOG_EVERY == 0:
            counters = (
                " ".join(f"{k}={stats[k]}" for k in LINE_COUNTERS) + " "
                if deferral
                else ""
            )
            logger.info(
                "ADMIT_AHEAD ahead=%d pulled=%d backout=%d ineligible=%d "
                "held=%d reissued=%d charged=%d admit_ms_mean=%.3f "
                "%sunwritten_miss=%d miss_tok=%d wait_tok=%d",
                stats["admitted"],
                stats["pulled"],
                stats["backout"],
                stats["ineligible"],
                stats["held"],
                stats["reissued"],
                stats["charged"],
                stats["admit_ns"] / stats["admitted"] / 1e6,
                counters,
                stats["unwritten_miss"],
                stats["miss_tok"],
                stats["wait_tok"],
            )
    finally:
        _state["busy"] = False


def note_wait(cond: Any) -> None:
    """Trigger one admission step once the main thread wait reaches OPEN_AFTER_NS."""
    if threading.current_thread() is not _MAIN:
        return
    now = time.monotonic_ns()
    start = getattr(cond, _WAIT_START, 0)
    if not start:
        setattr(cond, _WAIT_START, now)
    elif now - start >= OPEN_AFTER_NS:
        step_window()


def note_read(cond: Any) -> None:
    if threading.current_thread() is _MAIN:
        setattr(cond, _WAIT_START, 0)


def step_in_flight(engine: Any) -> bool:
    """Whether a device wait follows this pass's send.

    ``EngineCore.step_with_batch_queue`` appends each sent step at the left of
    the batch queue and, once the queue is full, blocks on the step at its
    right end; a step without tokens returns at once.
    """
    queue = engine.batch_queue
    return (
        bool(queue)
        and len(queue) >= engine.batch_queue_size - 1
        and queue[-1][1].total_num_scheduled_tokens > 0
    )


def pass_kind(sched: Any) -> str:
    """Class this schedule() pass for the deferral, before its scan.

    Conditions a to e of the module docstring. Empty waiting queues and a
    fallback pass reset the count of deferring passes that skipped a request.
    """
    engine = _state["engine"]
    if not _defer["k"] or engine is None:
        return "off"
    q = _next_candidate_queue(sched)
    if not q:
        _defer["run"] = 0
        _defer["not_async"] = None
        return "empty"
    if not step_in_flight(engine):
        return "idle"
    if _state["window_n"]:
        return "waited"
    head = q.peek_request()
    why = ineligible(sched, head)
    if why is not None:
        _refused(head, why)
        return "head"
    if head.request_id == _defer["not_async"]:
        return "head"
    if _defer["run"] >= _defer["k"]:
        _defer["run"] = 0
        return "fallback"
    return "defer"


def make_schedule(orig: Any) -> Any:
    def schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
        _state["in_sched"] = True
        _state["seq"] += 1
        kind = _defer["kind"] = pass_kind(self)
        _defer["skipped"] = False
        _state["charge_due"] = _state["window_n"]
        # A deferring pass is charged up to the full cap: the pacing check
        # lets no fresh remote load through.
        _defer["extra"] = (
            max(_defer["cap"] - _state["window_n"], 0) if kind == "defer" else 0
        )
        if kind in ("defer", "fallback"):
            stats[kind] += 1
        _state["window_n"] = 0
        try:
            out = orig(self, *args, **kwargs)
        finally:
            _state["in_sched"] = False
            _state["charge_due"] = 0
            _defer["extra"] = 0
            PENDING.clear()
        if kind == "defer" and _defer["skipped"]:
            _defer["run"] += 1
            stats["defer_skip"] += 1
        if HELD:
            held = list(HELD)
            HELD.clear()
            for ids, status in held:
                stats["reissued"] += len(ids)
                self.finish_requests(list(ids), status)
        return out

    setattr(schedule, _PATCH_FLAG, True)
    schedule.__dict__["__wrapped__"] = orig
    return schedule


def fresh_remote_load(request: Any, waiting: Any) -> bool:
    """Whether the scan looks ``request`` up for a remote load.

    WAITING, and ``starts_remote_load``. vLLM's own blocked check passes such a
    request, so a refusal of it is the pacing cap's skip (a loading request's
    refusal is not).
    """
    return request.status == waiting and starts_remote_load(request)


def make_handle_blocked(orig: Any) -> Any:
    from vllm.v1.request import RequestStatus

    waiting = RequestStatus.WAITING

    def _handle_blocked_waiting_request(self: Any, request: Any) -> bool:
        due = _state["charge_due"]
        extra = _defer["extra"]
        if due or extra:
            _state["charge_due"] = 0
            _defer["extra"] = 0
            pacing = sys.modules.get("vllm_torchtpu.core.kv_load_pacing")
            state_key = getattr(pacing, "_STATE", "_tpu_kv_load_pacing")
            state = self.__dict__.get(state_key)
            if state and state[0]:
                state[1] += due + extra
                stats["charged"] += due
        ready = orig(self, request)
        if _defer["k"] and fresh_remote_load(request, waiting):
            if ready:
                stats["sched_admit"] += 1
                stats["sched_admit_" + _defer["kind"]] += 1
                request.__dict__.pop(_DEFERRED, None)
            elif _defer["kind"] == "defer":
                _defer["skipped"] = True
                if not request.__dict__.get(_DEFERRED):
                    request.__dict__[_DEFERRED] = True
                    stats["defer_req"] += 1
        return ready

    setattr(_handle_blocked_waiting_request, _PATCH_FLAG, True)
    _handle_blocked_waiting_request.__dict__["__wrapped__"] = orig
    return _handle_blocked_waiting_request


def make_finish_requests(orig: Any) -> Any:
    def finish_requests(self: Any, request_ids: Any, finished_status: Any) -> Any:
        if PENDING and request_ids is not None:
            ids = [request_ids] if isinstance(request_ids, str) else list(request_ids)
            held = tuple(i for i in ids if i in PENDING)
            if held:
                HELD.append((held, finished_status))
                stats["held"] += len(held)
                rest = [i for i in ids if i not in PENDING]
                return orig(self, rest, finished_status) if rest else []
        return orig(self, request_ids, finished_status)

    setattr(finish_requests, _PATCH_FLAG, True)
    finish_requests.__dict__["__wrapped__"] = orig
    return finish_requests


def engage_reason(engine: Any) -> str | None:
    """Return why this engine core declines ADMIT_OFF, or ``None`` if eligible."""
    import queue

    from vllm.v1.core.sched.request_queue import SchedulingPolicy
    from vllm.v1.core.sched.scheduler import Scheduler

    sched: Any = getattr(engine, "scheduler", None)
    if sched is None or not isinstance(sched, Scheduler):
        return "scheduler is not vLLM's Scheduler"
    for name in (
        "schedule",
        "finish_requests",
        "_handle_blocked_waiting_request",
        "_get_local_prefix_cache_hit",
    ):
        if getattr(type(sched), name) is not getattr(Scheduler, name):
            return f"{type(sched).__name__} overrides Scheduler.{name}"
    transfer = sched.vllm_config.kv_transfer_config
    if sched.connector is None or transfer is None or transfer.kv_role != "kv_consumer":
        return "not a KV consumer"
    if getattr(sched, "defer_async_loads", False):
        return "deferred async KV loads enabled"
    if getattr(sched, "aux_output_connector", None) is not None:
        return "auxiliary output connector enabled"
    if sched.vllm_config.parallel_config.data_parallel_size != 1:
        return "data parallel engine"
    if sched.policy != SchedulingPolicy.FCFS:
        return "scheduling policy is not FCFS"
    if (
        sched.prefix_replay_tokens
        or sched.is_encoder_decoder
        or sched.ec_connector is not None
    ):
        return "replay window, encoder-decoder or EC connector"
    if not isinstance(getattr(engine, "input_queue", None), queue.Queue):
        return "no input queue"
    return None


def pacing_cap(sched: Any) -> int:
    """Return any active KV-load pacing cap on ``sched``, or 0 if none."""
    pacing = sys.modules.get("vllm_torchtpu.core.kv_load_pacing")
    if pacing is None:
        return 0
    flag = getattr(pacing, "_PATCH_FLAG", "_tpu_kv_load_pacing_patch")
    cap_fn = getattr(pacing, "_scheduler_cap", None)
    if not callable(cap_fn):
        return 0
    fn: Any = type(sched)._handle_blocked_waiting_request
    seen: list[Any] = []
    while fn is not None and fn not in seen:
        if getattr(fn, flag, False):
            env_cap = getattr(envs, "VLLM_TPU_KV_LOAD_STARTS_PER_STEP", 0)
            return int(cap_fn(sched, env_cap))
        seen.append(fn)
        fn = getattr(fn, "__wrapped__", None)
    return 0


def attach(engine: Any) -> None:
    """Register the engine core and log the engagement status once."""
    why = engage_reason(engine)
    if why is not None:
        logger.warning(
            "ADMIT_OFF not engaged: %s; admissions run in schedule() as before",
            why,
        )
        return
    sched = engine.scheduler
    lim = limit()
    pcap = pacing_cap(sched)
    _state["limit"] = min(lim, pcap) if pcap else lim
    _state["engine"] = engine
    k = defer_limit()
    _defer.update(
        k=k if pcap else 0,
        cap=pcap,
        run=0,
        kind="off",
        skipped=False,
        extra=0,
        not_async=None,
        early_seq={},
    )
    logger.info(
        "ADMIT_OFF engaged: remote-KV admissions run in the engine core's token "
        "wait (up to %d between schedules, after %.1f ms; KV load pacing cap %d)",
        _state["limit"],
        OPEN_AFTER_NS / 1e6,
        pcap,
    )
    if k and not pcap:
        logger.warning(
            "ADMIT_OFF deferral not engaged: VLLM_TPU_ADMIT_OFF_DEFER=%d needs "
            "the KV load pacing cap (VLLM_TPU_KV_LOAD_STARTS_PER_STEP); passes "
            "admit as without it",
            k,
        )
    elif k:
        logger.info(
            "ADMIT_OFF deferral engaged: while a step is in flight, a pass whose "
            "waiting head the wait can admit is charged the pacing cap %d and "
            "starts no remote load; after %d such passes with no in-wait "
            "admission, passes admit as without it (batch queue size %d)",
            pcap,
            k,
            engine.batch_queue_size,
        )


def patch_admit_off() -> None:
    """Install the engine_core patch; a no-op unless VLLM_TPU_ADMIT_OFF > 0."""
    if not enabled():
        if defer_limit():
            logger.warning(
                "VLLM_TPU_ADMIT_OFF_DEFER=%d ignored: VLLM_TPU_ADMIT_OFF is 0",
                defer_limit(),
            )
        return
    from vllm.distributed.device_communicators import shm_broadcast
    from vllm.distributed.device_communicators.shm_broadcast import SpinCondition
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCoreProc

    if getattr(Scheduler.finish_requests, _PATCH_FLAG, False):
        return
    if getattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", False):
        logger.warning(
            "VLLM_TPU_ADMIT_OFF refused: VLLM_USE_SPINLOOP_EXT is on; "
            "admissions run in schedule() as before"
        )
        return
    mismatched = check_fingerprints()
    if mismatched:
        logger.warning(
            "VLLM_TPU_ADMIT_OFF refused: vLLM source changed for %s; "
            "admissions run in schedule() as before",
            ", ".join(mismatched),
        )
        return
    Scheduler.schedule = make_schedule(Scheduler.schedule)  # type: ignore[method-assign]
    Scheduler._handle_blocked_waiting_request = make_handle_blocked(  # type: ignore[method-assign]
        Scheduler._handle_blocked_waiting_request
    )
    Scheduler.finish_requests = make_finish_requests(Scheduler.finish_requests)  # type: ignore[method-assign]

    orig_wait = SpinCondition.wait
    orig_record_read = SpinCondition.record_read

    def wait(self: Any, timeout_ms: Any = None) -> Any:
        note_wait(self)
        return orig_wait(self, timeout_ms)

    def record_read(self: Any) -> Any:
        note_read(self)
        return orig_record_read(self)

    for fn, orig in ((wait, orig_wait), (record_read, orig_record_read)):
        setattr(fn, _PATCH_FLAG, True)
        fn.__dict__["__wrapped__"] = orig
    SpinCondition.wait = wait  # type: ignore[method-assign]
    SpinCondition.record_read = record_read  # type: ignore[method-assign]

    init = EngineCoreProc.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        attach(self)

    setattr(__init__, _PATCH_FLAG, True)
    __init__.__dict__["__wrapped__"] = init
    EngineCoreProc.__init__ = __init__  # type: ignore[method-assign]
    logger.info(
        "VLLM_TPU_ADMIT_OFF=%d: remote-KV admissions run in the engine core's "
        "token wait (after %.1f ms)",
        limit(),
        OPEN_AFTER_NS / 1e6,
    )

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
"""A decode engine's remote-KV admissions, run while the engine core waits.

Controlled by ``VLLM_TPU_ADMIT_OFF=<N>`` (0, the default: nothing patched).

On a disaggregated decode engine (KV consumer) every new request starts with
an asynchronous remote-KV load. vLLM admits it inside ``Scheduler.schedule``:
the local prefix-cache lookup over the request's whole prompt, the
connector's match, ``allocate_slots`` over every KV cache group and the
connector's load plan, a few milliseconds for a 100k-token prompt, on the
engine loop between a step's output and the next step being sent. A
data-parallel decode's workers all wait for the slowest rank's next step.

With this flag the engine core's main thread does that work while it waits
for a step's output (each ``SpinCondition.wait`` of the reply queue inside
``_process_engine_step``, once the wait has lasted ``OPEN_AFTER_NS``), one
unit per call:

* when no request is waiting, it takes the input queue's head item, only if
  it is an ADD of the current DP wave, and hands it to the engine core as
  ``_process_input_queue`` would;
* when the head waiting request is fresh and its KV loads asynchronously,
  ``admit_one`` runs ``Scheduler.schedule``'s waiting-loop admission for it
  and parks it in ``kv_holding_waiting`` as ``WAITING_FOR_REMOTE_KVS``.

At most N requests are admitted between two ``schedule()`` calls. A request
outside that narrow case, or whose blocks do not fit, is left untouched for
``schedule()``. The next ``schedule()`` sends the load plan with that step,
as when ``schedule()`` admits it. A client abort (``FINISHED_ABORTED`` with
request ids) of a request admitted since the last ``schedule()`` is held and
issued right after the next one, so the connector sees it through its
in-flight load path; other finishes run at once. An engine core that is not
eligible (not a KV consumer, among others) logs why and runs unchanged.
``admit_one`` mirrors the vLLM source pinned in ``_FINGERPRINTS``; with any
other vLLM, or vLLM's C spin loop on, the flag logs an error saying why and
does nothing; engaging logs "ADMIT_OFF engaged" once per engine core.
Port of the same mechanism for vLLM 0.34 (vllm-torchtpu PR 4850) to the
pinned vLLM, with data-parallel engines admitted in steady state.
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

# A reply-queue wait starts admitting once it has lasted this long.
OPEN_AFTER_NS = 2_000_000
# Above this KV pool usage admissions stay in schedule(), which allocates for
# the running requests first: one admitted early could make it preempt one.
MAX_POOL_USAGE = 0.9
LOG_EVERY = 500

_PATCH_FLAG = "_tpu_admit_off_patch"
_WAIT_START = "_tpu_admit_off_wait_start_ns"
_MAIN = threading.main_thread()

# sha1[:16] of the dedented sources of the vLLM 0.31.1rc0 Scheduler methods whose
# behavior admit_one and the abort hold mirror, as released and, for schedule(),
# also as the P/D deployment patches it at start-up
# (scripts/dsv41_pd/apply_venv_patches.py): the replay-rounding test asks the
# connector first (``_connector_skips_prefix_replay``; admit_one follows
# whichever the running scheduler has), and a spent token budget still starts
# async loads (``loads_only``), which leaves an async load's admission as it is.
_FINGERPRINTS: dict[str, tuple[str, ...]] = {
    "Scheduler.schedule": (
        "3755b51789663323",
        "292cdde48d6a5ea5",
        "28aa2f2bd886a109",
    ),
    "Scheduler._get_local_prefix_cache_hit": ("e8b009d6b1163b34",),
    "Scheduler.finish_requests": ("bf10870dd66bba4d",),
}

# Request ids admitted in a wait since the last schedule() began.
PENDING: set[str] = set()
# finish_requests calls held for PENDING ids, issued after the next schedule().
HELD: list[tuple[tuple[str, ...], Any]] = []
_state: dict[str, Any] = {
    "engine": None,
    "limit": 0,
    "window_n": 0,
    "stalled": False,
    "in_sched": False,
    "in_step": False,
    "busy": False,
}
stats: dict[str, int] = {
    "pulled": 0,
    "admitted": 0,
    "backout": 0,
    "ineligible": 0,
    "held": 0,
    "admit_ns": 0,
}


def limit() -> int:
    return envs.VLLM_TPU_ADMIT_OFF


def source_fingerprints() -> dict[str, str]:
    """``{qualname: sha1[:16]}`` of the Scheduler methods in ``_FINGERPRINTS``."""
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


def mismatched_fingerprints() -> list[str]:
    got = source_fingerprints()
    return sorted(k for k, v in _FINGERPRINTS.items() if got.get(k) not in v)


def starts_remote_load(request: Any) -> bool:
    """Whether the connector would be asked for this request's remote KV.

    The scheduler asks the connector about every request it admits;
    ``admit_one`` then backs out unless the connector loads asynchronously.
    The P/D proxy forwards the producer's own params, which carry no
    ``do_remote_prefill``: only an explicit False rules a request out.
    """
    params = request.kv_transfer_params
    return (
        isinstance(params, dict)
        and bool(params)
        and params.get("do_remote_prefill", True) is not False
        and not params.get("_remote_kv_processed")
    )


def pull_add(engine: Any) -> Any:
    """Pop the input queue's head item if it is an ADD of the current wave."""
    from vllm.v1.engine import EngineCoreRequestType

    q = engine.input_queue
    with q.mutex:
        if not q.queue or q.queue[0][0] != EngineCoreRequestType.ADD:
            return None
        _, wave = q.queue[0][1]
        # A DP engine handles another wave's ADD in the loop (wave bookkeeping).
        if hasattr(engine, "current_wave") and (
            wave != engine.current_wave or not engine.engines_running
        ):
            return None
        item = q._get()
        q.not_full.notify()
    return item


def ineligible(sched: Any, request: Any) -> str | None:
    """Why ``request`` is outside the async remote-load admission case, or None."""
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
    if request.num_stale_output_tokens or request.skip_reading_prefix_cache:
        return "stale_or_skip"
    if not starts_remote_load(request):
        return "no_remote_load"
    if request.request_id in PENDING or sched._holds_kv_blocks(request):
        return "holds_blocks"
    if sched.pause_state != PauseState.UNPAUSED:
        return "paused"
    # Not max_num_active_reqs: a load takes no row of the step, so the next
    # request's KV can arrive while every row is busy. schedule() gives it a row.
    if (
        len(sched.running) + sched.num_waiting_for_streaming_input
        >= sched.max_num_running_reqs
    ):
        return "no_slot"
    if sched.kv_cache_manager.usage > MAX_POOL_USAGE:
        return "pool_pressure"
    return None


def _back_out(request: Any, boundary_before: Any, why: str) -> bool:
    request.shared_prefix_boundary = boundary_before
    stats["backout"] += 1
    logger.debug("ADMIT_OFF back-out req_id=%s (%s)", request.request_id, why)
    return False


def _connector_skips_prefix_replay(sched: Any, request: Any) -> bool:
    """schedule()'s replay-rounding exemption: the patched scheduler's own
    check where it has one (see ``_FINGERPRINTS``), none on released vLLM."""
    skips = getattr(sched, "_connector_skips_prefix_replay", None)
    return bool(skips is not None and skips(request))


def admit_one(sched: Any, request: Any) -> bool:
    """Schedule()'s waiting-loop admission of one fresh async remote-KV load.

    True once the load is planned and the request parked in
    ``kv_holding_waiting``; False, with nothing changed, if the load would not
    be async or its blocks do not fit.
    """
    from vllm.v1.core.sched.scheduler import KV_FETCH_IN_PROGRESS
    from vllm.v1.request import RequestStatus

    kvm = sched.kv_cache_manager
    connector = sched.connector
    request_id = request.request_id
    boundary_before = request.shared_prefix_boundary

    # schedule() does this before its lookups: the last step is sent, so the
    # blocks it fills are written before this request runs and count as hits.
    kvm.new_step_starts()
    (
        new_computed_blocks,
        num_new_local_computed_tokens,
        request.shared_prefix_boundary,
        _hit_diverged,
    ) = sched._get_local_prefix_cache_hit(request)
    partial_tail = num_new_local_computed_tokens % sched.block_size
    block_aligned_local = num_new_local_computed_tokens - partial_tail
    ext_tokens, load_kv_async = connector.get_num_new_matched_tokens(
        request, block_aligned_local
    )
    if ext_tokens is None:
        return _back_out(request, boundary_before, "ext_none")
    if sched.prefix_replay_tokens and not _connector_skips_prefix_replay(
        sched, request
    ):
        # SWA bounded replay: a hit ends on a block boundary (schedule()).
        ext_tokens -= ext_tokens % sched.block_size
        load_kv_async = load_kv_async and ext_tokens > 0
    if partial_tail and ext_tokens > partial_tail:
        new_computed_blocks = kvm.truncate_computed_blocks(
            new_computed_blocks, block_aligned_local
        )
        num_new_local_computed_tokens = block_aligned_local
        num_external_computed_tokens = ext_tokens
    elif partial_tail:
        return _back_out(request, boundary_before, "local_tail")
    else:
        num_external_computed_tokens = ext_tokens
    if not load_kv_async or num_external_computed_tokens <= 0:
        return _back_out(request, boundary_before, "not_async")
    num_computed_tokens = num_new_local_computed_tokens + num_external_computed_tokens
    assert num_computed_tokens <= request.num_tokens
    if num_computed_tokens <= sched.prefix_replay_tokens:
        # schedule() recomputes a hit no longer than the replay window in full.
        return _back_out(request, boundary_before, "within_replay_window")

    reserved_blocks = (
        sched._inflight_prefill_reserved_blocks() + sched._spec_decode_step_blocks()
    )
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

    # Committed from here on, in schedule()'s order.
    if request.prefill_stats and request.num_preemptions <= 0:
        request.prefill_stats.set(
            num_prompt_tokens=request.num_prompt_tokens,
            num_local_cached_tokens=num_new_local_computed_tokens,
            num_external_cached_tokens=num_external_computed_tokens,
        )
    connector.update_state_after_alloc(
        request, kvm.get_blocks(request_id), num_external_computed_tokens
    )
    queries = request.num_tokens - num_new_local_computed_tokens
    if sched.connector_prefix_cache_stats is not None and queries != 0:
        sched.connector_prefix_cache_stats.record(
            num_tokens=queries,
            num_hits=num_external_computed_tokens,
            preempted=False,
            hits_by_source=connector.get_external_cache_hit_sources(
                request, num_external_computed_tokens
            ),
        )
    kvm.record_prefix_cache_stats(request, num_new_local_computed_tokens)
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    request.num_computed_tokens = num_computed_tokens
    sched._inflight_prefills.add(request)
    sched._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
    popped = sched.waiting.pop_request()
    assert popped is request
    sched.deferred_waiting.add(request)
    sched.kv_holding_waiting.add_request(request)
    return True


def step_window() -> None:
    """At most one unit of admission work, in the main thread's wait."""
    engine = _state["engine"]
    if engine is None or _state["busy"] or _state["in_sched"] or _state["stalled"]:
        return
    if not _state["in_step"]:
        return  # a wait outside an engine step, e.g. a utility call's RPC
    if _state["window_n"] >= _state["limit"]:
        return
    sched = engine.scheduler
    _state["busy"] = True
    try:
        if not sched.waiting:
            item = pull_add(engine)
            if item is None:
                return
            stats["pulled"] += 1
            engine._handle_client_request(*item)
            if not sched.waiting:
                return
        request = sched.waiting.peek_request()
        if ineligible(sched, request) is not None:
            stats["ineligible"] += 1
            _state["stalled"] = True
            return
        t0 = time.perf_counter_ns()
        if not admit_one(sched, request):
            _state["stalled"] = True
            return
        stats["admit_ns"] += time.perf_counter_ns() - t0
        PENDING.add(request.request_id)
        _state["window_n"] += 1
        stats["admitted"] += 1
        if stats["admitted"] == 1 or stats["admitted"] % LOG_EVERY == 0:
            logger.info(
                "ADMIT_OFF admitted=%d pulled=%d backout=%d ineligible=%d held=%d "
                "admit_ms_mean=%.3f",
                stats["admitted"],
                stats["pulled"],
                stats["backout"],
                stats["ineligible"],
                stats["held"],
                stats["admit_ns"] / stats["admitted"] / 1e6,
            )
    finally:
        _state["busy"] = False


def note_wait(cond: Any) -> None:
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


def make_schedule(orig: Any) -> Any:
    def schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
        _state["in_sched"] = True
        _state["window_n"] = 0
        _state["stalled"] = False
        try:
            out = orig(self, *args, **kwargs)
        finally:
            _state["in_sched"] = False
            PENDING.clear()
        if HELD:
            held = list(HELD)
            HELD.clear()
            for ids, status in held:
                self.finish_requests(list(ids), status)
        return out

    setattr(schedule, _PATCH_FLAG, True)
    return schedule


def make_finish_requests(orig: Any) -> Any:
    from vllm.v1.request import RequestStatus

    def finish_requests(self: Any, request_ids: Any, finished_status: Any) -> Any:
        # Only client aborts are held: their callers send no output for the
        # returned requests. A finish whose output the caller builds from the
        # returned requests (FINISHED_ERROR) runs now.
        if (
            PENDING
            and request_ids is not None
            and finished_status == RequestStatus.FINISHED_ABORTED
        ):
            ids = [request_ids] if isinstance(request_ids, str) else list(request_ids)
            held = tuple(i for i in ids if i in PENDING)
            if held:
                HELD.append((held, finished_status))
                stats["held"] += len(held)
                rest = [i for i in ids if i not in PENDING]
                return orig(self, rest, finished_status) if rest else []
        return orig(self, request_ids, finished_status)

    setattr(finish_requests, _PATCH_FLAG, True)
    return finish_requests


def engage_reason(engine: Any) -> str | None:
    """Why this engine core declines VLLM_TPU_ADMIT_OFF, or None."""
    import queue

    from vllm.v1.core.sched.request_queue import SchedulingPolicy
    from vllm.v1.core.sched.scheduler import Scheduler

    sched: Any = getattr(engine, "scheduler", None)
    if not isinstance(sched, Scheduler):
        return "scheduler is not vLLM's Scheduler"
    for name in ("schedule", "finish_requests", "_get_local_prefix_cache_hit"):
        if getattr(type(sched), name) is not getattr(Scheduler, name):
            return f"{type(sched).__name__} overrides Scheduler.{name}"
    transfer = sched.vllm_config.kv_transfer_config
    if sched.connector is None or transfer is None or transfer.kv_role != "kv_consumer":
        return "not a KV consumer"
    if sched.policy != SchedulingPolicy.FCFS:
        return "scheduling policy is not FCFS"
    if sched.is_encoder_decoder:
        return "encoder-decoder model"
    if sched.ec_connector is not None:
        return "EC connector"
    if sched.lora_config is not None:
        return "LoRA"
    if not isinstance(getattr(engine, "input_queue", None), queue.Queue):
        return "no input queue"
    return None


def attach(engine: Any) -> None:
    why = engage_reason(engine)
    if why is not None:
        # A deployment may export the flag to every engine; only decode
        # (KV consumer) engines take it.
        # Loud: a run that sets the flag would otherwise measure nothing.
        log = logger.warning if why == "not a KV consumer" else logger.error
        log("VLLM_TPU_ADMIT_OFF=%d NOT ENGAGED on this engine core: %s", limit(), why)
        return
    _state["limit"] = limit()
    _state["engine"] = engine
    logger.info(
        "ADMIT_OFF engaged: remote-KV admissions run in the engine core's wait "
        "(up to %d between schedules, after %.1f ms of a wait)",
        _state["limit"],
        OPEN_AFTER_NS / 1e6,
    )


def install() -> None:
    """Engine-core patch; a no-op unless VLLM_TPU_ADMIT_OFF > 0."""
    if limit() <= 0:
        return
    from vllm.distributed.device_communicators import shm_broadcast
    from vllm.distributed.device_communicators.shm_broadcast import SpinCondition
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCoreProc

    if getattr(Scheduler.finish_requests, _PATCH_FLAG, False):
        return
    if getattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", False):
        # The C spin loop never calls SpinCondition.wait while it spins.
        logger.error(
            "VLLM_TPU_ADMIT_OFF NOT ENGAGED: VLLM_USE_SPINLOOP_EXT is on; "
            "admissions run in schedule() as before"
        )
        return
    mismatched = mismatched_fingerprints()
    if mismatched:
        logger.error(
            "VLLM_TPU_ADMIT_OFF NOT ENGAGED: it mirrors vLLM 0.31.1rc0's "
            "Scheduler and this vLLM differs in %s; admissions run in schedule() "
            "as before",
            ", ".join(mismatched),
        )
        return
    Scheduler.schedule = make_schedule(Scheduler.schedule)  # type: ignore[method-assign]
    Scheduler.finish_requests = make_finish_requests(Scheduler.finish_requests)  # type: ignore[method-assign]

    orig_wait = SpinCondition.wait
    orig_record_read = SpinCondition.record_read

    def wait(self: Any, timeout_ms: Any = None) -> Any:
        note_wait(self)
        return orig_wait(self, timeout_ms)

    def record_read(self: Any) -> Any:
        note_read(self)
        return orig_record_read(self)

    SpinCondition.wait = wait  # type: ignore[method-assign]
    SpinCondition.record_read = record_read  # type: ignore[method-assign]

    process_step = EngineCoreProc._process_engine_step

    def _process_engine_step(self: Any, *args: Any, **kwargs: Any) -> Any:
        _state["in_step"] = True
        try:
            return process_step(self, *args, **kwargs)
        finally:
            _state["in_step"] = False

    EngineCoreProc._process_engine_step = _process_engine_step  # type: ignore[method-assign]

    init = EngineCoreProc.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        attach(self)

    EngineCoreProc.__init__ = __init__  # type: ignore[method-assign]

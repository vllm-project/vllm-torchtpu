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
"""Runs a decode engine's remote-KV admissions in the engine core's step wait.

Controlled by ``additional_config['tpu_admit_in_wait']`` (bool, default off).
During ``MessageQueue.spin_until_readable``, pulls head ``ADD`` requests (only
when ``_deferred_inputs`` is empty) and runs vLLM's async remote-KV admission
up to ``MAX_ADMITS_PER_WINDOW`` per schedule while reserving next-step decode
headroom for running requests. Host-only; excluded from compile cache.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import queue
import sys
import textwrap
import time
from typing import Any

from vllm_torchtpu.additional_config_flags import (
    ADMIT_IN_WAIT_KEY,
    additional_config_bool,
)
from vllm_torchtpu.core import spin_wait
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# TODO(https://github.com/vllm-project/vllm/pull/79571): Remove this module
# once vLLM supports wait-overlapped async remote-KV admissions natively.

OPEN_AFTER_NS = 2_000_000
MAX_ADMITS_PER_WINDOW = 8
LOG_EVERY = 200

_PATCH_FLAG = "_tpu_admit_in_wait_patch"

# sha1 prefixes of dedented vLLM v0.34.0 Scheduler methods mirrored by admit_one.
_FINGERPRINTS = {
    "Scheduler.schedule": "23dda463b9274de1",
    "Scheduler._get_local_prefix_cache_hit": "e9f4c73e4fb8e2f7",
    "Scheduler._holds_kv_blocks": "75cbfdbf49b09de4",
}

_state: dict[str, Any] = {
    "engine": None,
    "limit": MAX_ADMITS_PER_WINDOW,
    "seq": 0,
    "window_n": 0,
    "stalled_seq": -1,
    "in_sched": False,
    "busy": False,
}
stats: dict[str, int] = {
    "pulled": 0,
    "admitted": 0,
    "backout": 0,
    "ineligible": 0,
    "admit_ns": 0,
}


def enabled(vllm_config: Any) -> bool:
    return additional_config_bool(vllm_config, ADMIT_IN_WAIT_KEY)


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
                if not isinstance(fn, ast.FunctionDef):
                    continue
                key = "Scheduler." + fn.name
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
    return sched._next_waiting_queue(True)


def _has_offloading_connector(connector: Any) -> bool:
    """Return True if ``connector`` is or wraps an ``OffloadingConnector``."""
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    if isinstance(connector, OffloadingConnector):
        return True
    if isinstance(connector, MultiConnector):
        return any(_has_offloading_connector(c) for c in connector._connectors)
    return False


def _running_decode_headroom_blocks(sched: Any) -> int:
    """Next-step decode blocks reserved for running reqs outside _inflight_prefills."""
    decode_step_tokens = 1 + sched.num_spec_tokens + sched.num_lookahead_tokens
    per_req = sum(
        (decode_step_tokens + m.block_size - 1) // m.block_size
        for m in sched.kv_cache_manager.coordinator.single_type_managers
    )
    inflight = sched._inflight_prefills
    non_prefill_running = sum(1 for r in sched.running if r not in inflight)
    return non_prefill_running * per_req


def ineligible(sched: Any, request: Any) -> str | None:
    """Return why ``request`` is outside the narrow async-load case, or None."""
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
    if any(
        m.req_to_blocks.get(request.request_id)
        for m in sched.kv_cache_manager.coordinator.single_type_managers
    ):
        return "holds_blocks"
    if sched.pause_state != PauseState.UNPAUSED:
        return "paused"
    if not sched._admits_inflight_kv_load():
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


def _back_out(request: Any, boundary_before: Any, why: str) -> bool:
    request.shared_prefix_boundary = boundary_before
    stats["backout"] += 1
    logger.debug("ADMIT_IN_WAIT back-out req_id=%s (%s)", request.request_id, why)
    return False


def admit_one(sched: Any, request: Any, request_queue: Any = None) -> bool:
    """Mirror vLLM's WAITING-loop async remote-KV admission for one request."""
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

    partial_tail = num_new_local_computed_tokens % sched.block_size
    block_aligned_local = num_new_local_computed_tokens - partial_tail
    ext_tokens, load_kv_async = connector.get_num_new_matched_tokens(
        request, block_aligned_local
    )
    if request.skip_reading_external_kv:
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

    reserved_blocks = (
        sched._inflight_prefill_reserved_blocks()
        + sched._spec_decode_step_blocks
        + _running_decode_headroom_blocks(sched)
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
    return True


def step_window(_cond: Any = None) -> None:
    """Perform at most one unit of admission work during the step-output spin."""
    engine = _state["engine"]
    if engine is None or _state["busy"] or _state["in_sched"]:
        return
    if _state["window_n"] >= _state["limit"] or _state["stalled_seq"] == _state["seq"]:
        return
    sched = engine.scheduler
    _state["busy"] = True
    try:
        q = _next_candidate_queue(sched)
        if not q:
            if engine._deferred_inputs:
                return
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
        if why is not None:
            stats["ineligible"] += 1
            _state["stalled_seq"] = _state["seq"]
            return
        t0 = time.perf_counter_ns()
        if not admit_one(sched, request, request_queue=q):
            _state["stalled_seq"] = _state["seq"]
            return
        stats["admit_ns"] += time.perf_counter_ns() - t0
        _state["window_n"] += 1
        stats["admitted"] += 1
        if stats["admitted"] == 1 or stats["admitted"] % LOG_EVERY == 0:
            mean_ms = stats["admit_ns"] / stats["admitted"] / 1e6
            logger.info(
                "ADMIT_IN_WAIT admitted=%d pulled=%d backout=%d ineligible=%d "
                "admit_ms_mean=%.3f",
                stats["admitted"],
                stats["pulled"],
                stats["backout"],
                stats["ineligible"],
                mean_ms,
            )
    finally:
        _state["busy"] = False


def make_schedule(orig: Any) -> Any:
    def schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
        _state["in_sched"] = True
        _state["seq"] += 1
        _state["window_n"] = 0
        try:
            return orig(self, *args, **kwargs)
        finally:
            _state["in_sched"] = False

    setattr(schedule, _PATCH_FLAG, True)
    schedule.__dict__["__wrapped__"] = orig
    return schedule


def engage_reason(engine: Any) -> str | None:
    """Return why this engine core declines tpu_admit_in_wait, or None if eligible."""
    from vllm.v1.core.sched.request_queue import SchedulingPolicy
    from vllm.v1.core.sched.scheduler import Scheduler

    if not spin_wait.is_multiproc_engine(engine):
        return (
            f"executor {type(engine.model_executor).__name__} is not a non-Ray "
            "MultiprocExecutor"
        )
    sched: Any = getattr(engine, "scheduler", None)
    if sched is None or not isinstance(sched, Scheduler):
        return "scheduler is not vLLM's Scheduler"
    for name in ("schedule", "_get_local_prefix_cache_hit"):
        if (
            getattr(type(sched), name) is not getattr(Scheduler, name)
            or name in sched.__dict__
        ):
            return f"{type(sched).__name__} overrides Scheduler.{name}"
    transfer = sched.vllm_config.kv_transfer_config
    if sched.connector is None or transfer is None or transfer.kv_role != "kv_consumer":
        return "not a KV consumer"
    if _has_offloading_connector(sched.connector):
        return "OffloadingConnector enabled"
    if sched.defer_async_loads:
        return "deferred async KV loads enabled"
    if sched.aux_output_connector is not None:
        return "auxiliary output connector enabled"
    if sched.vllm_config.parallel_config.data_parallel_size != 1:
        return "data parallel engine"
    if sched.policy != SchedulingPolicy.FCFS:
        return "scheduling policy is not FCFS"
    if sched.cache_aware_window:
        return "cache-aware waiting reorder enabled"
    if (
        sched.prefix_replay_tokens
        or sched.is_encoder_decoder
        or sched.ec_connector is not None
    ):
        return "replay window, encoder-decoder or EC connector"
    if not isinstance(getattr(engine, "input_queue", None), queue.Queue):
        return "no input queue"
    return None


def _install_scheduler_hooks() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler.schedule, _PATCH_FLAG, False):
        return
    wrapped_sched = make_schedule(Scheduler.schedule)
    Scheduler.schedule = wrapped_sched  # type: ignore[method-assign]


def attach(engine: Any) -> None:
    """Engage wait-overlapped admissions for ``engine`` when configured."""
    if not enabled(engine.vllm_config):
        return
    mismatched = check_fingerprints()
    if mismatched:
        logger.warning(
            "tpu_admit_in_wait refused: vLLM source changed for %s; "
            "admissions run in schedule() as before",
            ", ".join(mismatched),
        )
        return
    why = engage_reason(engine)
    if why is not None:
        logger.warning(
            "tpu_admit_in_wait not engaged: %s; admissions run in schedule() as before",
            why,
        )
        return
    if not spin_wait.ensure_spin_wait_installed(require_spin=True):
        logger.warning(
            "tpu_admit_in_wait not engaged: step-output spin wrapper unavailable; "
            "admissions run in schedule() as before"
        )
        return
    _install_scheduler_hooks()
    _state["engine"] = engine
    spin_wait.register_wait_hooks(
        on_wait=step_window,
        min_wait_ns=OPEN_AFTER_NS,
        spin_only=True,
    )
    logger.info(
        "tpu_admit_in_wait engaged: remote-KV admissions run in the engine core's "
        "step-output wait (up to %d between schedules, after %.1f ms)",
        _state["limit"],
        OPEN_AFTER_NS / 1e6,
    )


def patch_admit_in_wait() -> None:
    """Register the engine-core init hook; inert unless tpu_admit_in_wait is True."""
    spin_wait.register_wait_hooks(on_engine_init=attach)

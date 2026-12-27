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
"""Engine-core remote KV load pacing for P/D decode schedulers.

A request that starts an async remote KV load leaves vLLM's waiting scan in
WAITING_FOR_REMOTE_KVS without taking a running slot, so one schedule pass can
start a load for every waiting request the pool holds. On a P/D decode engine
each start incurs engine-core setup (``allocate_slots``, local prefix lookup,
``update_state_after_alloc``) plus worker submission inside a single step, so a
burst of arrivals stalls that decode step.

``VLLM_TPU_KV_LOAD_STARTS_PER_STEP`` (> 0) caps remote-load starts per schedule
pass on ``kv_consumer`` engines via
``Scheduler._handle_blocked_waiting_request``; skipped requests are re-queued
at the head in scan order for the next pass.

``additional_config["kv_max_remote_pulls"]`` (> 0) caps the remote loads in
flight on a ``kv_consumer`` engine: a request that would start one while that
many loads this patch let through are still in WAITING_FOR_REMOTE_KVS stays
WAITING at its queue place with no blocks allocated, so the KV of a pull that
has not started takes no seat. On its first hold a request is reported to
the connector's ``note_pull_pending(request)`` (when it has one), so the
producer can keep that request's registered KV claimed while it waits.
Scheduling only.
"""

from __future__ import annotations

from functools import wraps

import vllm_torchtpu.envs as tpu_envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_kv_load_pacing_patch"
# Per-Scheduler [per_step_cap, started_this_step, max_inflight_cap, inflight_at_step_start].
_STATE = "_tpu_kv_load_pacing"
# Per-Scheduler [in-flight cap, ids of the loads it let through, holds,
# ids of held requests already reported via connector.note_pull_pending].
_PULLS = "_tpu_kv_remote_pulls"
_CAP = 0
_MAX_INFLIGHT = 0
_LOG_EVERY = 1000


def _scheduler_cap(scheduler, cap: int) -> int:
    """Return the cap for this scheduler: 0 unless it consumes remote KV."""
    transfer = scheduler.vllm_config.kv_transfer_config
    if scheduler.connector is None or transfer is None:
        return 0
    return cap if transfer.kv_role == "kv_consumer" else 0


def _pull_cap(scheduler) -> int:
    """additional_config kv_max_remote_pulls on a kv_consumer engine, else 0."""
    from vllm_torchtpu.runner.utils import KV_MAX_REMOTE_PULLS_KEY

    if not _scheduler_cap(scheduler, 1):
        return 0
    additional = getattr(scheduler.vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        return 0
    raw = additional.get(KV_MAX_REMOTE_PULLS_KEY, 0)
    if isinstance(raw, bool) or int(raw) < 0:
        raise ValueError(
            f"additional_config[{KV_MAX_REMOTE_PULLS_KEY!r}] must be an integer "
            f">= 0, got {raw!r}"
        )
    return int(raw)


def _live_pulls(scheduler, ids: set) -> None:
    """Keep the ids still loading (WAITING_FOR_REMOTE_KVS, not yet received)."""
    from vllm.v1.request import RequestStatus

    requests = getattr(scheduler, "requests", {})
    done = getattr(scheduler, "finished_recving_kv_req_ids", ())
    ids.intersection_update(
        {
            rid
            for rid in ids
            if (r := requests.get(rid)) is not None
            and r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and rid not in done
        }
    )


def _held_waiting(scheduler, noted: set) -> None:
    """Keep the noted ids whose request is still WAITING (still held)."""
    from vllm.v1.request import RequestStatus

    requests = getattr(scheduler, "requests", {})
    noted.intersection_update(
        {
            rid
            for rid in noted
            if (r := requests.get(rid)) is not None
            and r.status == RequestStatus.WAITING
        }
    )


def _note_pull_pending(scheduler, request, noted: set) -> None:
    """Report a held request once to connector.note_pull_pending, if any."""
    rid = request.request_id
    if rid in noted:
        return
    noted.add(rid)
    note = getattr(scheduler.connector, "note_pull_pending", None)
    if note is not None:
        note(request)


def _count_inflight_remote_loads(scheduler) -> int:
    """Count WAITING_FOR_REMOTE_KVS requests still transferring (not yet landed)."""
    from vllm.v1.request import RequestStatus

    finished = getattr(scheduler, "finished_recving_kv_req_ids", ())
    seen: set[str] = set()
    for q_name in ("kv_holding_waiting", "skipped_waiting", "waiting"):
        q = getattr(scheduler, q_name, None)
        if not q:
            continue
        for req in q:
            if (
                req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and req.request_id not in finished
            ):
                seen.add(req.request_id)
    return len(seen)


def starts_remote_load(request) -> bool:
    """Whether the waiting scan would query the connector for a remote load.

    Returns True only when no tokens have been computed yet and remote-KV
    params have not been marked ``_remote_kv_processed`` (set once a load is
    recorded, so preempted and landed requests do not count).
    """
    if request.num_computed_tokens or request.skip_reading_prefix_cache:
        return False
    params = request.kv_transfer_params
    return (
        isinstance(params, dict)
        and bool(params)
        and not params.get("_remote_kv_processed")
    )


def enable_kv_load_pacing(cap: int, max_inflight: int = 0) -> None:
    """Install per-pass and/or in-flight remote-load caps (both env
    `VLLM_TPU_KV_MAX_INFLIGHT_LOADS` and `additional_config["kv_max_remote_pulls"]`)
    in the engine-core process."""
    global _CAP, _MAX_INFLIGHT
    if cap < 0:
        raise ValueError(f"kv load starts per step must be >= 0, got {cap}")
    if max_inflight < 0:
        raise ValueError(f"kv max inflight loads must be >= 0, got {max_inflight}")
    _CAP = cap
    _MAX_INFLIGHT = max_inflight
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler._handle_blocked_waiting_request, _PATCH_FLAG, False):
        return

    original_schedule = Scheduler.schedule
    original_handle = Scheduler._handle_blocked_waiting_request

    @wraps(original_schedule)
    def schedule(self, *args, **kwargs):
        state = self.__dict__.get(_STATE)
        desired = _scheduler_cap(self, _CAP)
        desired_inflight = _scheduler_cap(self, _MAX_INFLIGHT)
        inflight = (
            _count_inflight_remote_loads(self) if desired_inflight > 0 else 0
        )
        if state is None:
            state = self.__dict__[_STATE] = [desired, 0, desired_inflight, inflight]
        else:
            state[0] = desired
            state[1] = 0
            if len(state) >= 4:
                state[2] = desired_inflight
                state[3] = inflight
            else:
                state.extend([desired_inflight, inflight])
        pulls = self.__dict__.get(_PULLS)
        if pulls is None:
            pulls = self.__dict__[_PULLS] = [_pull_cap(self), set(), 0, set()]
            if pulls[0]:
                logger.info(
                    "KV load pacing: at most %d remote loads in flight "
                    "(kv_max_remote_pulls); blocks allocated at load start.",
                    pulls[0],
                )
        if pulls[0]:
            _live_pulls(self, pulls[1])
            _held_waiting(self, pulls[3])
        return original_schedule(self, *args, **kwargs)

    @wraps(original_handle)
    def _handle_blocked_waiting_request(self, request) -> bool:
        if not original_handle(self, request):
            return False
        if not starts_remote_load(request):
            return True
        pulls = self.__dict__.get(_PULLS)
        if pulls and pulls[0] and len(pulls[1]) >= pulls[0]:
            pulls[2] += 1
            _note_pull_pending(self, request, pulls[3])
            if pulls[2] % _LOG_EVERY == 0:
                logger.info(
                    "KV load pacing: %d holds at %d remote loads in flight",
                    pulls[2],
                    len(pulls[1]),
                )
            return False
        state = self.__dict__.get(_STATE)
        if state:
            per_step_cap = state[0]
            max_inf = state[2] if len(state) >= 4 else 0
            inflight = state[3] if len(state) >= 4 else 0
            if per_step_cap and state[1] >= per_step_cap:
                return False
            if max_inf and (inflight + state[1]) >= max_inf:
                return False
            if per_step_cap or max_inf:
                state[1] += 1
        if pulls and pulls[0]:
            # A request upstream skips after this (no free blocks) stays
            # WAITING and is pruned at the next pass.
            pulls[1].add(request.request_id)
        return True

    for fn in (schedule, _handle_blocked_waiting_request):
        setattr(fn, _PATCH_FLAG, True)
    Scheduler.schedule = schedule
    Scheduler._handle_blocked_waiting_request = _handle_blocked_waiting_request
    if cap or max_inflight:
        logger.info(
            "KV load pacing: starts_per_step=%d, max_inflight=%d.",
            cap,
            max_inflight,
        )


def apply_engine_core_pacing() -> None:
    """Patch-registry entry point for engine-core KV load pacing."""
    # Installed even at 0 starts per pass: kv_max_remote_pulls (a per-engine
    # additional_config key) is read when a scheduler first schedules; with
    # both off the wrappers pass through.
    enable_kv_load_pacing(
        max(tpu_envs.VLLM_TPU_KV_LOAD_STARTS_PER_STEP, 0),
        max_inflight=max(tpu_envs.VLLM_TPU_KV_MAX_INFLIGHT_LOADS, 0),
    )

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
"""

from __future__ import annotations

from functools import wraps

import vllm_torchtpu.envs as tpu_envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_kv_load_pacing_patch"
# Per-Scheduler [cap, requests let through in the current pass].
_STATE = "_tpu_kv_load_pacing"
_CAP = 0


def _scheduler_cap(scheduler, cap: int) -> int:
    """Return the cap for this scheduler: 0 unless it consumes remote KV."""
    transfer = scheduler.vllm_config.kv_transfer_config
    if scheduler.connector is None or transfer is None:
        return 0
    return cap if transfer.kv_role == "kv_consumer" else 0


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


def enable_kv_load_pacing(cap: int) -> None:
    """Install the per-pass remote-load cap in the engine-core process."""
    global _CAP
    if cap < 0:
        raise ValueError(f"kv load starts per step must be >= 0, got {cap}")
    _CAP = cap
    if not cap:
        return
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler._handle_blocked_waiting_request, _PATCH_FLAG, False):
        return

    original_schedule = Scheduler.schedule
    original_handle = Scheduler._handle_blocked_waiting_request

    @wraps(original_schedule)
    def schedule(self, *args, **kwargs):
        state = self.__dict__.get(_STATE)
        desired = _scheduler_cap(self, _CAP)
        if state is None:
            state = self.__dict__[_STATE] = [desired, 0]
        else:
            state[0] = desired
            state[1] = 0
        return original_schedule(self, *args, **kwargs)

    @wraps(original_handle)
    def _handle_blocked_waiting_request(self, request) -> bool:
        if not original_handle(self, request):
            return False
        state = self.__dict__.get(_STATE)
        if not state or not state[0] or not starts_remote_load(request):
            return True
        if state[1] >= state[0]:
            return False
        state[1] += 1
        return True

    for fn in (schedule, _handle_blocked_waiting_request):
        setattr(fn, _PATCH_FLAG, True)
    Scheduler.schedule = schedule
    Scheduler._handle_blocked_waiting_request = _handle_blocked_waiting_request
    logger.info("KV load pacing: a schedule pass starts at most %d remote loads.", cap)


def apply_engine_core_pacing() -> None:
    """Patch-registry entry point for engine-core KV load pacing."""
    cap = tpu_envs.VLLM_TPU_KV_LOAD_STARTS_PER_STEP
    if cap > 0:
        enable_kv_load_pacing(cap)

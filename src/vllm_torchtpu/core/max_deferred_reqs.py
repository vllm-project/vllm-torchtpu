# SPDX-License-Identifier: Apache-2.0
"""Bounds in-flight WAITING_FOR_REMOTE_KVS requests (VLLM_TPU_MAX_DEFERRED_REQS).

When a host offload or remote-KV transfer takes multiple scheduler steps, vLLM's
waiting loop moves newly admitted requests to ``WAITING_FOR_REMOTE_KVS`` without
counting them toward ``max_num_seqs`` and moves on to admit more waiting requests.
Each deferred request holds allocated HBM KV blocks and offload staging slots
across steps; under sustained bursts, unbounded deferrals hoard KV HBM / FP4
slots and trigger preemptions or drain stalls.

With ``VLLM_TPU_MAX_DEFERRED_REQS=N`` (default 0 = off, nothing patched):
- Already-deferred ``WAITING_FOR_REMOTE_KVS`` requests and preempted requests
  (``num_computed_tokens > 0``) always pass cleanly.
- Fresh ``WAITING`` requests that could initiate an offload / remote KV load
  stop admitting once ``N`` requests are currently in ``WAITING_FOR_REMOTE_KVS``.
"""

from __future__ import annotations

import inspect
from functools import wraps

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_max_deferred_reqs_patch"
_STATE = "_tpu_max_deferred_reqs_tracked"


def _deferred_count(tracked: dict) -> int:
    from vllm.v1.request import RequestStatus

    return sum(
        1 for req in tracked.values() if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    )


def patch_max_deferred_reqs() -> None:
    cap = int(envs.VLLM_TPU_MAX_DEFERRED_REQS)
    if cap <= 0:
        return
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    if getattr(Scheduler._handle_blocked_waiting_request, _PATCH_FLAG, False):
        return
    scan = inspect.unwrap(Scheduler.schedule)
    if "_handle_blocked_waiting_request" not in scan.__code__.co_names:
        logger.warning(
            "Max deferred reqs not installed: Scheduler.schedule does not call "
            "_handle_blocked_waiting_request."
        )
        return

    original_schedule = Scheduler.schedule
    original_handle = Scheduler._handle_blocked_waiting_request

    @wraps(original_schedule)
    def schedule(self, *args, **kwargs):
        tracked = {
            id(req): req
            for req in getattr(self, "waiting", ())
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        }
        self.__dict__[_STATE] = tracked
        return original_schedule(self, *args, **kwargs)

    @wraps(original_handle)
    def _handle_blocked_waiting_request(self, request) -> bool:
        if not original_handle(self, request):
            return False
        if (
            self.connector is None
            or request.status != RequestStatus.WAITING
            or getattr(request, "num_computed_tokens", 0)
            or getattr(request, "skip_reading_prefix_cache", False)
        ):
            return True
        tracked = self.__dict__.get(_STATE)
        if tracked is None:
            tracked = {}
            self.__dict__[_STATE] = tracked
        if _deferred_count(tracked) >= cap:
            return False
        tracked[id(request)] = request
        return True

    for fn in (schedule, _handle_blocked_waiting_request):
        setattr(fn, _PATCH_FLAG, True)
    Scheduler.schedule = schedule
    Scheduler._handle_blocked_waiting_request = _handle_blocked_waiting_request
    logger.info(
        "Applied TPU patch: at most %d concurrent WAITING_FOR_REMOTE_KVS requests "
        "(VLLM_TPU_MAX_DEFERRED_REQS).",
        cap,
    )

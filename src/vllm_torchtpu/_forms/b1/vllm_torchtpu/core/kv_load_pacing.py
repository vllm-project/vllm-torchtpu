# SPDX-License-Identifier: Apache-2.0
"""Caps the remote KV loads one schedule pass starts (engine core).

A request that starts an async KV load leaves vLLM's waiting scan in
WAITING_FOR_REMOTE_KVS without taking a running slot, so the scan moves on
to the next waiting request. Once a slot is free, one pass starts a load for
every waiting request the KV pool can hold. On the P/D decode engine each
start costs the engine core about 3 ms (``allocate_slots``, the local
prefix lookup, the connector's ``update_state_after_alloc``) and every
worker its submit, all inside one step.

With ``VLLM_TPU_KV_LOAD_STARTS_PER_STEP=N`` on a KV-consumer engine, a pass
lets at most N requests that would start a remote load through
``Scheduler._handle_blocked_waiting_request``, the scan's first check, and
skips the rest before any lookup. vLLM's skip path re-queues skipped
requests at the head of their queue in scan order, so the next pass starts
the next N in queue order. A request counts against N once it passes the
check; on the decode every such request starts a load (a local prefix hit
never covers the whole transfer), and a pass that fails to allocate for one
stops scanning anyway.

VLLM_TPU_KV_LOAD_LOOKAHEAD=L (unset: no bound) also bounds how many
requests the decode holds KV for beyond its running slots: a load starts
only while the running requests plus the waiting ones that hold KV (a load
in flight, or landed and waiting for a slot) number fewer than
``max_num_seqs`` plus L (``LOOKAHEAD`` is 16). Without that bound,
every pass with a free running slot starts loads for the waiting queue
until the KV pool is full; a running request that then cannot grow is
preempted, comes back from its local prefix with a prefill chunk, and
VLLM_TPU_GDN_DECODE_BATCHED_ONLY refuses that step (2P1D legs with 96 and
124 seats, KV 99.8% at 70-120 running and 100-140 waiting). admit_off's
in-wait admissions check the same bound (``load_room``).

VLLM_TPU_KV_LOAD_MAX_HELD=M (0 unset: no cap) caps the KV-holding
waiting requests at M whatever the running count. The seats-plus-lookahead
bound lets them reach max_num_seqs plus the lookahead when few requests run;
the stage-3 staging buffer moves about 20 loads at a time and the rest park
holding their KV blocks, which evicts the decode's cached prefixes and makes
every later load longer (2P1D c256 at 128 seats with lookahead 16: 45
running, 100 held, KV 85-94%, local prefix hit 0.07-0.10).

Loads start only in passes that have a free running slot (as without the
cap), and requests whose load has landed, preempted requests and requests
without remote-KV parameters are scheduled as before. N = 0 leaves the
scheduler unpatched, and with neither L nor M set the cap is the only
change.
"""

import inspect
from functools import wraps

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_kv_load_pacing_patch"
# Per-Scheduler [cap, requests let through in the current pass, waiting
# requests holding KV], in the instance __dict__; created by the first
# schedule() call.
_STATE = "_tpu_kv_load_pacing"
# A lookahead of about one second of landings at 2P1D rates (8-12 a second),
# so a freed slot finds a landed request.
LOOKAHEAD = 16
# The lookahead in force (VLLM_TPU_KV_LOAD_LOOKAHEAD, read once at the patch);
# negative: no seats-plus-lookahead bound.
_lookahead = -1
# The cap on KV-holding waiting requests (VLLM_TPU_KV_LOAD_MAX_HELD, read once
# at the patch); 0 is no cap.
_max_held = 0


def set_lookahead(n: int) -> None:
    global _lookahead
    _lookahead = int(n)


def set_max_held(n: int) -> None:
    global _max_held
    _max_held = int(n)


def _scheduler_cap(scheduler, cap: int) -> int:
    """The cap for this scheduler: 0 unless it consumes remote KV."""
    transfer = scheduler.vllm_config.kv_transfer_config
    if scheduler.connector is None or transfer is None:
        return 0
    return cap if transfer.kv_role == "kv_consumer" else 0


def starts_remote_load(request) -> bool:
    """Whether the waiting scan would query the connector for a remote load.

    Mirrors the scan and ``TPUConnectorScheduler.get_num_new_matched_tokens``:
    only a request with no computed tokens is looked up, and the connector
    loads for parameters it has not marked ``_remote_kv_processed`` (set
    when a load is recorded, so preempted and landed requests do not count).
    """
    if request.num_computed_tokens or request.skip_reading_prefix_cache:
        return False
    params = request.kv_transfer_params
    return (
        isinstance(params, dict)
        and bool(params)
        and not params.get("_remote_kv_processed")
    )


def bound_active() -> bool:
    """Whether a KV-holding bound is set (the lookahead or the held cap)."""
    return _lookahead >= 0 or _max_held > 0


def held_requests(scheduler) -> int:
    """Waiting requests that hold KV blocks: a remote load in flight, or a
    landed load waiting for a running slot."""
    from vllm.v1.request import RequestStatus

    loading = RequestStatus.WAITING_FOR_REMOTE_KVS
    # The queue vLLM's scan moves a loading request into is kv_holding_waiting
    # in the release admit_off mirrors and skipped_waiting in later ones; each
    # vLLM has one of the two.
    queues = (
        scheduler.waiting,
        getattr(scheduler, "kv_holding_waiting", ()),
        getattr(scheduler, "skipped_waiting", ()),
    )
    return sum(
        1 for q in queues for r in q if r.status == loading or r.num_computed_tokens
    )


def load_room(scheduler, held: int | None = None) -> bool:
    """Whether one more remote load keeps the running and KV-holding waiting
    requests under ``max_num_seqs`` plus the lookahead, and the KV-holding
    waiting ones under the held cap; always with neither set."""
    if not bound_active():
        return True
    if held is None:
        held = held_requests(scheduler)
    if _max_held and held >= _max_held:
        return False
    if _lookahead < 0:
        return True
    limit = scheduler.scheduler_config.max_num_seqs + _lookahead
    return len(scheduler.running) + held < limit


def patch_kv_load_pacing() -> None:
    cap = envs.VLLM_TPU_KV_LOAD_STARTS_PER_STEP
    if not cap:
        return
    set_lookahead(envs.VLLM_TPU_KV_LOAD_LOOKAHEAD)
    set_max_held(envs.VLLM_TPU_KV_LOAD_MAX_HELD)
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler._handle_blocked_waiting_request, _PATCH_FLAG, False):
        return
    scan = inspect.unwrap(Scheduler.schedule)
    if "_handle_blocked_waiting_request" not in scan.__code__.co_names:
        logger.warning(
            "KV load pacing not installed: Scheduler.schedule does not call "
            "_handle_blocked_waiting_request."
        )
        return

    original_schedule = Scheduler.schedule
    original_handle = Scheduler._handle_blocked_waiting_request

    @wraps(original_schedule)
    def schedule(self, *args, **kwargs):
        state = self.__dict__.get(_STATE)
        if state is None:
            state = self.__dict__[_STATE] = [_scheduler_cap(self, cap), 0, 0]
        state[1] = 0
        state[2] = held_requests(self) if state[0] and bound_active() else 0
        return original_schedule(self, *args, **kwargs)

    @wraps(original_handle)
    def _handle_blocked_waiting_request(self, request) -> bool:
        if not original_handle(self, request):
            return False
        state = self.__dict__.get(_STATE)
        if not state or not state[0] or not starts_remote_load(request):
            return True
        if state[1] >= state[0] or not load_room(self, state[2]):
            return False
        state[1] += 1
        state[2] += 1
        return True

    for fn in (schedule, _handle_blocked_waiting_request):
        setattr(fn, _PATCH_FLAG, True)
    Scheduler.schedule = schedule
    Scheduler._handle_blocked_waiting_request = _handle_blocked_waiting_request
    logger.info(
        "Applied TPU patch: a schedule pass starts at most %d remote KV loads, "
        "and loads start while running + KV-holding waiting requests < "
        "max_num_seqs + %s and KV-holding waiting requests < %s "
        "(VLLM_TPU_KV_LOAD_STARTS_PER_STEP, VLLM_TPU_KV_LOAD_LOOKAHEAD, "
        "VLLM_TPU_KV_LOAD_MAX_HELD).",
        cap,
        _lookahead if _lookahead >= 0 else "any (no bound)",
        _max_held or "no cap",
    )

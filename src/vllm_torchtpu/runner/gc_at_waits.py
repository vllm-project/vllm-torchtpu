# SPDX-License-Identifier: Apache-2.0
"""Runs due garbage collections while the main thread waits (VLLM_TPU_GC_AT_WAITS).

CPython collects generation 0 when its allocation count passes the threshold,
wherever that allocation happens. In the decode, that is mostly on the
critical path between a step's output and the next step's forward, and every
young long-prompt list in memory makes each collection longer. Both processes on that
path also wait every step: the engine core for the worker's output, a worker
for the next SchedulerOutput and for the previous step's sampled-token copy.

At each of those waits, when the generation-0 count has reached half the
threshold, this runs a generation-0 collection, or a generation-1 collection
when the generation-1 count is one short of its threshold. Generation 2 follows
the same rule one level up: when that generation-1 collection would also bring
the generation-2 count to its threshold, the wait runs a full collection
instead. The waits keep the count below the threshold, so automatic
collections become rare, and without the last rule generation 2 would never
be collected. Automatic collections stay enabled. Only the main thread
collects: a collection on another thread holds the GIL against the main thread.

Waits: ``SpinCondition.wait`` (a shared-memory message queue reader with no
message ready; engine core and workers, patched here) and, on workers,
``AsyncTPUCopyState.wait`` when its ready event has not fired (it calls
``collect_due`` itself).
"""

import functools
import gc
import threading

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENABLED = envs.VLLM_TPU_GC_AT_WAITS
_PATCH_FLAG = "_tpu_gc_at_waits_patch"
_MAIN = threading.main_thread()


def collect_due() -> None:
    """Runs the next due collection when called on the main thread."""
    c0, c1, c2 = gc.get_count()
    t0, t1, t2 = gc.get_threshold()
    if t0 == 0 or c0 < t0 // 2 or threading.current_thread() is not _MAIN:
        return
    if c1 + 1 < t1:
        gc.collect(0)
    elif c2 + 1 < t2:
        gc.collect(1)
    else:
        gc.collect(2)


def event_pending(event) -> bool:
    """Whether a torch.tpu.Event has not completed; False when unknown."""
    try:
        return not event.query()
    except Exception as e:
        logger.warning_once(
            "VLLM_TPU_GC_AT_WAITS: event query failed (%s); the sampled-token "
            "copy wait does not collect",
            type(e).__name__,
        )
        return False


def patch_gc_at_waits() -> None:
    if not ENABLED:
        return
    from vllm.distributed.device_communicators.shm_broadcast import SpinCondition

    if getattr(SpinCondition.wait, _PATCH_FLAG, False):
        return
    orig_wait = SpinCondition.wait

    def wait(self, timeout_ms=None):
        collect_due()
        return orig_wait(self, timeout_ms)

    functools.update_wrapper(wait, orig_wait)
    setattr(wait, _PATCH_FLAG, True)
    SpinCondition.wait = wait
    logger.info("VLLM_TPU_GC_AT_WAITS: due collections run at message-queue waits")

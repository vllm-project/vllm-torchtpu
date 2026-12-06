# SPDX-License-Identifier: Apache-2.0
"""Orders host-tier loads behind the passes that may still write their destination
blocks (``VLLM_TPU_OFFLOAD_LOAD_FENCE``; engine-core process).

The rule: a tier load's DMA is submitted only after every pass submitted before the
last free of each of its destination blocks has finished on every stage. A block
freed while such a pass is in flight may still be written by it: by the freer's own
step (a request preempted or aborted with a step out), or by an earlier owner's
step when the block was taken and freed again by a request that never ran one. A
load DMA is not ordered against any stage's stream, so the last stage's write of
that pass can land on top of the restored bytes.

Positions. Each ``build_connector_meta`` call is one pass, numbered from 0 in build
order; the engine submits the pass right after it is built.
``Scheduler.update_from_output`` takes each pass's model output once, in pass order,
after every worker has replied for it; the last stage replies after its copy gate
and each earlier stage hands a pass on only after its own fence, so ``done``, one
past the newest pass whose output was taken, bounds the passes finished on every
stage. A block's free stamp is the number of passes built when the block entered the
free queue, so the passes built before the free are those below the stamp. A
destination is young while its stamp is above ``done``. A block that has not entered
the free queue since start-up never had an owner and is not young. The predicate
compares positions only: it holds whoever freed the block and at any number of
passes in flight.

Stamps are taken where every free path ends (``FreeKVCacheBlockQueue`` ``append``,
``append_n``, ``prepend_n``), except inside ``requeue()``: there the connector puts
back blocks it held out of the free queue at reference count 0, which no owner wrote
since their last free, and they keep that stamp.

Modes:

* ``on`` (default): a load with a young destination parks behind the device fence
  store jobs wait on (``fence_job_ids``: each worker records a stream event after the
  pass that carries the id and acknowledges once it has retired). It is submitted
  when every worker has acknowledged. The acknowledgements arrive with the output of
  a pass at or after the one the load was built in, and its destinations were
  allocated in that pass's schedule, so at submission ``done`` is above every
  destination's stamp. Every other load submits at once.
* ``count``: every load submits at once; one submitted with a young destination is
  counted (``loads_violating``), which is how often the rule would have held a load.
* ``off``: nothing is installed.
"""

from __future__ import annotations

import contextlib
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

MODES = ("on", "count", "off")


@dataclass
class LoadFence:
    """Pass positions of one scheduler connector and each block's free stamp."""

    mode: str = "on"
    # Passes built; every pass below ``done`` has had its model output taken.
    built: int = 0
    done: int = 0
    # Passes built and not yet taken, oldest first, as (scheduler output, pass).
    outstanding: deque = field(default_factory=deque)
    freed_at: dict[int, int] = field(default_factory=dict)
    requeue_depth: int = 0

    @property
    def parks(self) -> bool:
        return self.mode == "on"

    def tag(self, scheduler_output) -> None:
        """Records ``scheduler_output`` as the scheduler output of pass ``built``."""
        self.outstanding.append((scheduler_output, self.built))

    def end_pass(self) -> None:
        self.built += 1

    def on_output(self, scheduler_output) -> None:
        """Marks the pass of ``scheduler_output`` and every earlier one taken. An
        output this fence did not tag changes nothing."""
        for i, (tagged, n) in enumerate(self.outstanding):
            if tagged is scheduler_output:
                for _ in range(i + 1):
                    self.outstanding.popleft()
                self.done = max(self.done, n + 1)
                return

    def on_freed(self, block_ids: Iterable[int]) -> None:
        if self.requeue_depth:
            return
        built = self.built
        for block_id in block_ids:
            self.freed_at[block_id] = built

    def young(self, block_ids: Iterable[int]) -> int:
        """How many of ``block_ids`` were freed while a pass built before the free
        had not had its output taken."""
        freed_at, done = self.freed_at, self.done
        return sum(1 for b in block_ids if freed_at.get(b, -1) > done)


_FENCE: LoadFence | None = None


def activate(fence: LoadFence) -> None:
    """Gives ``fence`` the hooks. An engine-core process has one scheduler
    connector; a later one (a test building several) takes them over."""
    global _FENCE
    _FENCE = fence


def deactivate(fence: LoadFence | None = None) -> None:
    global _FENCE
    if fence is None or _FENCE is fence:
        _FENCE = None


def active() -> LoadFence | None:
    return _FENCE


@contextlib.contextmanager
def requeue() -> Iterator[None]:
    """Blocks entering the free queue inside this block keep their free stamp."""
    fence = _FENCE
    if fence is None:
        yield
        return
    fence.requeue_depth += 1
    try:
        yield
    finally:
        fence.requeue_depth -= 1


def patch_engine_core() -> None:
    """Installs the free-queue stamps and the pass-output hook at class level.
    Idempotent; inert unless a fence is active."""
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
    from vllm.v1.core.sched.scheduler import Scheduler

    if not FreeKVCacheBlockQueue.__dict__.get("_q38_load_fence_stamp", False):
        for name in ("append", "append_n", "prepend_n"):
            orig = FreeKVCacheBlockQueue.__dict__.get(name)
            if orig is None:
                continue

            def wrapped(self, arg, _orig=orig, _many=name != "append"):
                out = _orig(self, arg)
                fence = _FENCE
                if fence is not None:
                    fence.on_freed(
                        b.block_id for b in (arg if _many else (arg,)) if not b.is_null
                    )
                return out

            setattr(FreeKVCacheBlockQueue, name, wrapped)
        FreeKVCacheBlockQueue._q38_load_fence_stamp = True
    if not Scheduler.__dict__.get("_q38_load_fence_output", False):
        orig_update = Scheduler.update_from_output

        def update_from_output(self, scheduler_output, *args, **kwargs):
            fence = _FENCE
            if fence is not None:
                fence.on_output(scheduler_output)
            return orig_update(self, scheduler_output, *args, **kwargs)

        Scheduler.update_from_output = update_from_output
        Scheduler._q38_load_fence_output = True

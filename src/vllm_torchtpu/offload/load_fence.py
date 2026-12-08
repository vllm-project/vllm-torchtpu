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
"""Orders host-tier loads behind the passes that may still touch their destination
blocks (``VLLM_TPU_OFFLOAD_LOAD_FENCE``; engine-core process).

The rule: a tier load's DMA is submitted only after the last pass that scheduled any
request holding one of its destination blocks has finished on every stage. A load
DMA is not ordered against any stage's stream, so a pass still in flight that writes
the block (or reads it for an output that is used) would land on top of the
restored bytes, or read them. Every device writer of a pool block on the step stream
runs in a pass that schedules a holder of the block: the forward, the copy-on-write
and crossing copies, new-block zeroing, and the last stage's async drafter, whose
reply follows its write.

Positions. Each ``build_connector_meta`` call is one pass, numbered from 0 in build
order; the engine submits the pass right after it is built.
``Scheduler.update_from_output`` takes each pass's model output once, in pass order,
after every worker has replied for it; the last stage replies after its copy gate
and each earlier stage hands a pass on only after its own fence, so ``done``, one
past the newest pass whose output was taken, bounds the passes finished on every
stage.

The block's stamp (``used_at``) is the last pass that scheduled any request holding
it, kept as a maximum across frees: whenever a request releases a block
(``BlockPool.free_blocks`` under ``KVCacheCoordinator.free`` or
``remove_skipped_blocks``), the block takes that request's last scheduled pass if it
is later. A request that held the block and never ran a step adds nothing, so a
block freed by X with X's pass out, then taken and freed by B, still carries X's
pass. A release no request is named for (a copy-on-write source, a pin, a retired
checkpoint) takes the pass being built, which holds a load until that pass is taken.
A destination is young while its stamp is a pass not yet taken (``used_at >=
done``); a block no request ever released is not young.

``freed_at`` keeps the wider stamp: the passes built when the block last entered the
free queue (``FreeKVCacheBlockQueue`` ``append``, ``append_n``, ``prepend_n``; inside
``requeue()`` the connector returns blocks it held out of the queue at reference
count 0, which keep that stamp). ``wide_young`` is what holding every load into a
block freed while any earlier pass was out would hold; it only feeds a counter.

Modes:

* ``on``: a load with a young destination parks behind the device fence
  store jobs wait on (``fence_job_ids``: each worker records a stream event after the
  pass that carries the id and acknowledges once it has retired). It is submitted
  when every worker has acknowledged. The acknowledgements arrive with the output of
  a pass at or after the one the load was built in, and every destination's stamp is
  a pass at or before that one (the load's request holds the blocks from then on and
  is not scheduled until the load is done), so at submission ``done`` is above every
  stamp. Every other load submits at once.
* ``count``: every load submits at once; one submitted with a young destination is
  counted (``loads_violating``).
* ``off`` (default): nothing is installed.

vLLM's own ``Scheduler.defer_block_free`` (a KV consumer with more than one batch
in flight) holds a finished request's blocks out of the pool until its last step
is processed, then returns them through ``BlockPool.free_blocks`` with no request
named; such a release takes the pass being built, which holds a load into those
blocks until that pass is taken. A producer, the Stage-3 prefill, does not defer.
"""

from __future__ import annotations

import contextlib
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

MODES = ("on", "count", "off")


@dataclass
class LoadFence:
    """Pass positions of one scheduler connector and each block's stamps."""

    mode: str = "on"
    # Passes built; every pass below ``done`` has had its model output taken.
    built: int = 0
    done: int = 0
    # Passes built and not yet taken, oldest first, as (scheduler output, pass).
    outstanding: deque = field(default_factory=deque)
    # request id -> the last pass that scheduled it.
    last_pass: dict[str, int] = field(default_factory=dict)
    # block id -> the last pass that scheduled a request holding it.
    used_at: dict[int, int] = field(default_factory=dict)
    # The request whose blocks are being released, while one is.
    releasing: str | None = None
    # block id -> passes built when it last entered the free queue (wide stamp).
    freed_at: dict[int, int] = field(default_factory=dict)
    requeue_depth: int = 0

    @property
    def parks(self) -> bool:
        return self.mode == "on"

    def tag(self, scheduler_output) -> None:
        """Records ``scheduler_output`` as pass ``built`` and the requests it
        schedules."""
        self.outstanding.append((scheduler_output, self.built))
        last = self.last_pass
        for req_id in scheduler_output.num_scheduled_tokens:
            last[req_id] = self.built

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

    def on_released(self, block_ids: Iterable[int]) -> None:
        req_id = self.releasing
        last = self.built if req_id is None else self.last_pass.get(req_id, -1)
        if last < 0:
            return
        used = self.used_at
        for block_id in block_ids:
            if used.get(block_id, -1) < last:
                used[block_id] = last

    def on_request_freed(self, req_id: str) -> None:
        self.last_pass.pop(req_id, None)

    def on_freed(self, block_ids: Iterable[int]) -> None:
        if self.requeue_depth:
            return
        built = self.built
        for block_id in block_ids:
            self.freed_at[block_id] = built

    def young(self, block_ids: Iterable[int]) -> int:
        """How many of ``block_ids`` a request scheduled in a pass not yet taken
        held."""
        used, done = self.used_at, self.done
        return sum(1 for b in block_ids if used.get(b, -1) >= done)

    def wide_young(self, block_ids: Iterable[int]) -> int:
        """How many of ``block_ids`` entered the free queue while a pass built
        before then had not been taken."""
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
    """Blocks entering the free queue inside this block keep their wide stamp."""
    fence = _FENCE
    if fence is None:
        yield
        return
    fence.requeue_depth += 1
    try:
        yield
    finally:
        fence.requeue_depth -= 1


def watch_pool(pool) -> None:
    """Stamps every block ``pool.free_blocks`` releases. Installed on the
    instance and calling the class's ``free_blocks`` as it is at each call, so a
    later replacement of the class method (the served engine's LIFO free patch)
    keeps both the stamps and its own behaviour. Idempotent."""
    if "free_blocks" in pool.__dict__:
        return

    def free_blocks(ordered_blocks, *args, **kwargs):
        blocks = list(ordered_blocks)
        fence = _FENCE
        if fence is not None:
            fence.on_released(b.block_id for b in blocks if not b.is_null)
        return type(pool).free_blocks(pool, blocks, *args, **kwargs)

    pool.free_blocks = free_blocks


def patch_engine_core() -> None:
    """Installs the stamps and the pass-output hook at class level. Idempotent;
    inert unless a fence is active."""
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
    from vllm.v1.core.sched.scheduler import Scheduler

    if not FreeKVCacheBlockQueue.__dict__.get("_tpu_load_fence_stamp", False):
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
        FreeKVCacheBlockQueue._tpu_load_fence_stamp = True
    if not BlockPool.__dict__.get("_tpu_load_fence_pool", False):
        orig_init = BlockPool.__init__

        def __init__(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            watch_pool(self)

        BlockPool.__init__ = __init__
        BlockPool._tpu_load_fence_pool = True
    if not KVCacheCoordinator.__dict__.get("_tpu_load_fence_release", False):
        for name in ("free", "remove_skipped_blocks"):
            orig = KVCacheCoordinator.__dict__.get(name)
            if orig is None:
                continue

            def releasing(
                self, request_id, *args, _orig=orig, _done=name == "free", **kwargs
            ):
                fence = _FENCE
                if fence is None:
                    return _orig(self, request_id, *args, **kwargs)
                watch_pool(self.block_pool)
                prev, fence.releasing = fence.releasing, request_id
                try:
                    return _orig(self, request_id, *args, **kwargs)
                finally:
                    fence.releasing = prev
                    if _done:
                        fence.on_request_freed(request_id)

            setattr(KVCacheCoordinator, name, releasing)
        KVCacheCoordinator._tpu_load_fence_release = True
    if not Scheduler.__dict__.get("_tpu_load_fence_output", False):
        orig_update = Scheduler.update_from_output

        def update_from_output(self, scheduler_output, *args, **kwargs):
            fence = _FENCE
            if fence is not None:
                fence.on_output(scheduler_output)
            return orig_update(self, scheduler_output, *args, **kwargs)

        Scheduler.update_from_output = update_from_output
        Scheduler._tpu_load_fence_output = True

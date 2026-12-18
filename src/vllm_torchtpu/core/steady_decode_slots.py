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
"""Skip `KVCacheManager.allocate_slots` for a running request whose call
would change nothing.

`Scheduler.schedule` calls `allocate_slots` for every running request every
step. Each call walks every KV cache group several times (skipped-block
removal, the block count, the allocation, caching), even though a decoding
request needs a new block only once per `block_size` tokens and leaves a
sliding window block behind as rarely. On hybrid models the group count
multiplies the walk: Inkling2 has 12 groups (one full-attention, five
sliding-window, six runner-slot mamba). On a CPU replay of its scheduler
(32 running requests, 5k-token contexts) `schedule()` takes 1.31 ms per decode
step, 1.1 ms of it in `allocate_slots`; under async scheduling that time sits
between one step's output and the dispatch of the step after next.

The shortcut returns the empty allocation, as the full call does, when for
every group that holds blocks:

- the request's blocks already cover every slot the step needs (no block to
  allocate), and
- the last block before the window is already the null block (no block to
  free: the full call's removal walks back from there and stops at the first
  null block).

It applies only where the full call does nothing else: a running request with
no new computed, external or encoder tokens, prefix caching off (nothing to
cache as blocks fill), and only full-attention, sliding-window and runner-slot
mamba groups (whose allocation and removal depend on nothing but the token
counts checked here).

That a skipped call has no other effect is vLLM's internals as of its 0.34
pin (the watermark applies only to waiting requests, `cache_blocks` does
nothing without prefix caching, the removal walk stops at the first null
block); tests/test_steady_decode_slots.py compares against vLLM's own call
and must pass on every vLLM pin bump.
"""

import functools

from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu.core.runner_slot_mamba import RunnerSlotMambaManager

# Managers that allocate `cdiv(num_tokens, block_size)` minus the blocks the
# request holds, and free only the blocks before `get_num_skipped_tokens`.
_SLOT_COUNTED = (FullAttentionManager, SlidingWindowManager)
# Managers that never allocate.
_NO_BLOCKS = (RunnerSlotMambaManager,)


def _slot_counted_managers(manager: KVCacheManager) -> tuple | None:
    """(manager, req_to_blocks, block_size, windowed) of every group that
    holds blocks, or None when some group's call depends on more than the
    token counts."""
    groups = []
    for m in manager.coordinator.single_type_managers:
        if type(m) in _NO_BLOCKS:
            continue
        if type(m) not in _SLOT_COUNTED or m.enable_caching:
            return None
        groups.append(
            (m, m.req_to_blocks, m.block_size, type(m) is SlidingWindowManager)
        )
    return tuple(groups)


def _changes_nothing(
    groups: tuple, request: Request, num_slots: int, processed: int
) -> bool:
    rid = request.request_id
    for m, req_to_blocks, block_size, windowed in groups:
        blocks = req_to_blocks.get(rid)
        if blocks is None or len(blocks) * block_size < num_slots:
            return False
        if windowed:
            skipped = min(
                m.get_num_skipped_tokens(processed) // block_size, len(blocks)
            )
            if skipped > 0 and not blocks[skipped - 1].is_null:
                return False
    return True


def patch_allocate_slots() -> None:
    """Wraps `KVCacheManager.allocate_slots` with the steady-decode shortcut."""
    if getattr(KVCacheManager.allocate_slots, "_tpu_steady_decode_slots", False):
        return
    original = KVCacheManager.allocate_slots

    @functools.wraps(original)
    def allocate_slots(
        self: KVCacheManager,
        request: Request,
        num_new_tokens: int,
        *args,
        **kwargs,
    ) -> KVCacheBlocks | None:
        if (
            args
            or kwargs.keys() - {"num_lookahead_tokens"}
            or request.status != RequestStatus.RUNNING
        ):
            return original(self, request, num_new_tokens, *args, **kwargs)
        groups = self.__dict__.get("_tpu_slot_counted_groups", False)
        if groups is False:
            groups = _slot_counted_managers(self)
            self.__dict__["_tpu_slot_counted_groups"] = groups
        if groups:
            max_len = self.max_model_len
            computed = min(request.num_computed_tokens, max_len)
            num_slots = min(
                computed + num_new_tokens + kwargs.get("num_lookahead_tokens", 0),
                max_len,
            )
            # What the full call frees up to (`remove_skipped_blocks`).
            processed = max(0, computed - request.num_in_flight_tokens)
            if _changes_nothing(groups, request, num_slots, processed):
                return self.empty_kv_cache_blocks
        return original(self, request, num_new_tokens, **kwargs)

    allocate_slots._tpu_steady_decode_slots = True  # type: ignore[attr-defined]
    KVCacheManager.allocate_slots = allocate_slots

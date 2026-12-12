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
from collections.abc import Iterator
from itertools import chain

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request

logger = init_logger(__name__)


def iter_unblocked_waiting(scheduler: AsyncScheduler) -> Iterator[Request]:
    """Yield waiting requests in admission order, skipping blocked statuses."""
    return (
        r
        for r in chain(scheduler.kv_holding_waiting, scheduler.waiting)
        if not scheduler._is_blocked_waiting_status(r.status)
    )


def next_unblocked_waiting(scheduler: AsyncScheduler) -> Request | None:
    """Return the request upstream's WAITING pass admits next."""
    return next(iter_unblocked_waiting(scheduler), None)


def prefix_hit(
    scheduler: AsyncScheduler, request: Request
) -> tuple[KVCacheBlocks, int]:
    """Return ``(computed_blocks, num_hit_tokens)`` for ``request``."""
    if request.num_computed_tokens > 0:
        return (
            scheduler.kv_cache_manager.empty_kv_cache_blocks,
            request.num_computed_tokens,
        )
    blocks, num_hit_tokens, _, _ = scheduler._get_local_prefix_cache_hit(request)
    return blocks, num_hit_tokens


def blocks_to_allocate(
    scheduler: AsyncScheduler,
    request: Request,
    computed_tokens: int,
    total_tokens: int,
    computed_blocks: tuple,
    *,
    num_tokens_main_model: int | None = None,
    apply_admission_cap: bool = False,
) -> int:
    """Count additional KV blocks needed for ``request`` at ``total_tokens``."""
    if num_tokens_main_model is None:
        num_tokens_main_model = total_tokens
    return scheduler.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
        request_id=request.request_id,
        num_tokens=total_tokens,
        new_computed_blocks=computed_blocks,
        num_encoder_tokens=0,
        total_computed_tokens=computed_tokens,
        num_local_computed_tokens=computed_tokens,
        num_tokens_main_model=num_tokens_main_model,
        apply_admission_cap=apply_admission_cap,
        prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
    )


class TpuDpScheduler(AsyncScheduler):
    """Scheduler that aligns prefill admission across DP ranks.

    vLLM passes a DP-synchronized scheduling signal through ``throttle_prefills``.
    This scheduler uses that signal only to decide when to admit new prefill
    requests until all pending prefills are drained.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._drain_prefill = False
        logger.info("TpuDpScheduler active")

    def _schedule_paused_new(self) -> SchedulerOutput:
        """Run one step while keeping newly prefills buffered."""
        prev_pause_state = self._pause_state
        if prev_pause_state == PauseState.UNPAUSED:
            self._pause_state = PauseState.PAUSED_NEW
        try:
            return super().schedule(False)
        finally:
            self._pause_state = prev_pause_state

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.prefill_capacity_bound = True
        if not throttle_prefills:
            # Open window for draining accumulated prefills.
            self._drain_prefill = True
        if self._drain_prefill and not (
            self.waiting or getattr(self, "kv_holding_waiting", None)
        ):
            # In drain mode until all accumulated prefills are scheduled.
            self._drain_prefill = False
        if self._drain_prefill:
            return super().schedule(False)
        return self._schedule_paused_new()

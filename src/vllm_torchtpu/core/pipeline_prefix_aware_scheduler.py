# SPDX-License-Identifier: Apache-2.0
"""PrefixAwareScheduler for a pipeline, with time-budget chunks.

A pipeline configured with PrefixAwareScheduler gets this class from the
platform (``platforms/tpu_platform.py``). The two schedulers hook into
different places: PrefixAwareScheduler picks which waiting prompt is
admitted and caps the running prefills' share of a step
(``_reserve_prefill_lookahead`` and the queue holds around ``schedule``);
TpuPipelineChunkScheduler sizes each chunk to the step's time budget and the
attention kernel's schedule (``_mamba_block_aligned_split``). vLLM calls the
split hook before the lookahead hook, so the smaller of the two caps wins,
and the step's chunk accounting is corrected to the chunk the lookahead hook
leaves.

The method order is PrefixAwareScheduler, ShortPromptsFirstScheduler,
AsyncScheduler, TpuPipelineChunkScheduler, Scheduler. A pipeline runs
without async scheduling, and ShortPromptsFirstScheduler then skips
AsyncScheduler's bookkeeping for the next class in that order.

Following shared prefixes (VLLM_TPU_FOLLOW_SHARED_PREFIX) is off here. Its
stall check compares a follower's cached prefix between steps, and the
step-fill estimate, which sizes chunks by tokens alone, would reset that
check whenever its chunk ends past the cached prefix while the step's
time-sized chunk does not. Following also preempts on purpose, which frees
the blocks of chunks still in the pipeline.
"""

from typing import Any

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request

from vllm_torchtpu.core.pp_chunk_scheduler import TpuPipelineChunkScheduler
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

SCHEDULER_CLS = (
    "vllm_torchtpu.core.pipeline_prefix_aware_scheduler.PipelinePrefixAwareScheduler"
)
PREFIX_AWARE_CLS = "vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler"


class PipelinePrefixAwareScheduler(PrefixAwareScheduler, TpuPipelineChunkScheduler):
    def __init__(self, *args, **kwargs) -> None:
        self._estimating = False
        # The last chunk the split hook sized this step: (request id, its
        # start, its size, the step's chunk totals before it).
        self._sized: tuple[str, int, int, tuple] | None = None
        super().__init__(*args, **kwargs)
        if self.follow_shared_prefix:
            logger.warning(
                "PipelinePrefixAwareScheduler: following shared prefixes is "
                "off under a pipeline; VLLM_TPU_FOLLOW_SHARED_PREFIX is ignored."
            )
            self.follow_shared_prefix = False

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self._sized = None
        try:
            return super().schedule(throttle_prefills)
        finally:
            self._sized = None

    def _chunk_totals(self) -> tuple:
        return (
            self._step_tokens,
            self._step_pairs,
            self._step_squares,
            self._step_prefill_tokens,
            self._step_schedule,
        )

    def _step_fill_slots(
        self, running_long: list[Request], defer_prefills: bool
    ) -> tuple[int, int]:
        # The step-fill estimate walks the running requests through the split
        # hook before this step's schedule() has reset the chunk accounting,
        # so the chunk scheduler would size them against the last step's
        # totals. The estimate sizes chunks by tokens alone, as
        # PrefixAwareScheduler does on its own.
        self._estimating = True
        try:
            return super()._step_fill_slots(running_long, defer_prefills)
        finally:
            self._estimating = False

    def _mamba_block_aligned_split(
        self,
        request: Any,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        if self._estimating:
            if not self._mamba_split:
                return num_new_tokens
            return Scheduler._mamba_block_aligned_split(
                self,
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        before = self._chunk_totals()
        num_new_tokens = super()._mamba_block_aligned_split(
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
        # Only a prefill chunk is accounted with its prefix; a decode token
        # is never shortened by the lookahead hook.
        is_prefill = start < max(request.num_prompt_tokens, request.num_tokens - 1)
        self._sized = (
            (request.request_id, start, num_new_tokens, before) if is_prefill else None
        )
        return num_new_tokens

    def _reserve_prefill_lookahead(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        num_new_tokens = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )
        sized, self._sized = self._sized, None
        if (
            sized is None
            or sized[0] != request.request_id
            or num_new_tokens >= sized[2]
        ):
            return num_new_tokens
        # The short-prompt reservation, a follower or the base lookahead cut
        # the chunk the split hook accounted: count the chunk that runs, so
        # the requests after it are sized against the real step.
        _, start, _, before = sized
        (
            self._step_tokens,
            self._step_pairs,
            self._step_squares,
            self._step_prefill_tokens,
            self._step_schedule,
        ) = before
        self._account(num_new_tokens, start)
        self._step_prefill_tokens += num_new_tokens
        if self._cost is not None:
            self._step_schedule += self._cost.pairs(num_new_tokens, start)
        return num_new_tokens

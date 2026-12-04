# SPDX-License-Identifier: Apache-2.0
"""PrefixAwareScheduler for a pipeline, with time-budget chunks.

A pipeline configured with PrefixAwareScheduler gets this class from the
platform (``platforms/tpu_platform.py``). The two schedulers hook into
different places: PrefixAwareScheduler picks which waiting prompt is
admitted and caps the running prefills' share of a step
(``_reserve_prefill_lookahead`` and the queue holds around ``schedule``);
TpuPipelineChunkScheduler sizes each chunk to the step's time budget and the
attention kernel's schedule (``_mamba_block_aligned_split``). vLLM calls the
split hook before the lookahead hook, so the smaller of the two caps wins.

The method order is PrefixAwareScheduler, ShortPromptsFirstScheduler,
AsyncScheduler, TpuPipelineChunkScheduler, Scheduler. A pipeline runs
without async scheduling, and ShortPromptsFirstScheduler then skips
AsyncScheduler's bookkeeping for the next class in that order.
"""

from typing import Any

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request

from vllm_torchtpu.core.pp_chunk_scheduler import TpuPipelineChunkScheduler
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler

SCHEDULER_CLS = (
    "vllm_torchtpu.core.pipeline_prefix_aware_scheduler.PipelinePrefixAwareScheduler"
)
PREFIX_AWARE_CLS = "vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler"


class PipelinePrefixAwareScheduler(PrefixAwareScheduler, TpuPipelineChunkScheduler):
    def __init__(self, *args, **kwargs) -> None:
        self._estimating = False
        super().__init__(*args, **kwargs)

    def _step_fill_slots(
        self, running_long: list[Request], defer_prefills: bool
    ) -> tuple[int, int]:
        # The step-fill estimate walks the running requests through the split
        # hook before this step's schedule() has reset the chunk accounting.
        # It sizes chunks by tokens alone, as PrefixAwareScheduler does on its
        # own, and leaves the accounting to the step it estimates.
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
        if not self._estimating:
            return super()._mamba_block_aligned_split(
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        if not self._mamba_split:
            return num_new_tokens
        return Scheduler._mamba_block_aligned_split(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )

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
"""Keep a prefill step's decode rows from pushing it into a larger bucket.

The runner pads every step to the next compiled token bucket, and padded
rows of a prefill step cost about what real ones do. Prompts that fill a
bucket exactly plus the decode rows of the requests already running spill
the step into the next bucket for a handful of rows. When this step takes
all the pending prompt work and spills a bucket by fewer rows than the
prompts it finishes, that many of those prompts leave their last token to
the next step. There it is a one-token row, as the request's first decode
row would have been, so the next step keeps its size and only those
requests start their output one step later; this step runs at the smaller
bucket. No running request leaves a step.
"""

import bisect
from typing import Any

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def prefill_buckets(vllm_config: Any) -> list[int] | None:
    """The token buckets a step with prompt tokens can pad to, ascending;
    None where the runner pads by another rule (data-parallel lockstep,
    prefill or decode context parallelism, pipeline parallelism)."""
    parallel_config = vllm_config.parallel_config
    if (
        parallel_config.data_parallel_size > 1
        or parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
        or parallel_config.pipeline_parallel_size > 1
    ):
        return None
    sizes = sorted(int(size) for size in vllm_config.compilation_config.compile_sizes)
    if envs.TPU_DECODE_ONLY_BUCKETS:
        # The runner's bound: its max_num_reqs, which it raises to
        # MIN_NUM_SEQS (runner/utils.py), a module this process need not load.
        bound = max(vllm_config.scheduler_config.max_num_seqs, 8)
        sizes = [size for size in sizes if size > bound]
    return sizes or None


def rows_past_bucket(num_tokens: int, buckets: list[int]) -> int:
    """How many of ``num_tokens`` lie past the largest bucket below it; 0
    when ``num_tokens`` is a bucket or below the smallest one."""
    index = bisect.bisect_left(buckets, num_tokens)
    if index == 0 or (index < len(buckets) and buckets[index] == num_tokens):
        return 0
    return num_tokens - buckets[index - 1]


def _prefill_end(request: Any) -> int:
    return max(request.num_prompt_tokens, request.num_tokens - 1)


class BucketFitScheduler(Scheduler):
    """Applies the module's rule before each step; a base for the TPU
    schedulers, composed ahead of vLLM's scheduler class.

    The step's tokens are predicted from the running and waiting queues as
    vLLM's scheduler fills a step: every running request past its prompt
    decodes one token, then prompt work in queue order up to the token
    budget and the admission cap. Every chunk passes through
    ``_mamba_block_aligned_split``, vLLM's one point that clips a chunk,
    which trims the chosen prompts. When the step comes out at another size
    (a prefix-cache hit, no KV room for a prompt), the rule rests until
    another request heads the waiting queue.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._fit_buckets = prefill_buckets(self.vllm_config)
        self._mamba_split = self.need_mamba_block_aligned_split
        if (
            self.scheduler_config.long_prefill_token_threshold > 0
            or self.local_prefill_interval > 1
            or self.policy != SchedulingPolicy.FCFS
            or not self.scheduler_config.enable_chunked_prefill
            # Block-aligned Mamba chunks cannot end one token short.
            or self._mamba_split
        ):
            # Chunk caps, prefill holds and admission orders other than the
            # waiting queue's are not predicted below; without chunked
            # prefill a prompt must not be split.
            self._fit_buckets = None
        if self._fit_buckets is not None:
            self.need_mamba_block_aligned_split = True
        self._trimmed: set[str] = set()
        self._missed_head: str | None = None
        self._num_trimmed = 0

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        target = None
        if self._fit_buckets is not None:
            target = self._pick_prompts_to_trim(self._fit_buckets)
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self._trimmed = set()
        if target is not None and output.total_num_scheduled_tokens != target:
            self._missed_head = self._waiting_head()
        return output

    def _waiting_head(self) -> str | None:
        return self.waiting.peek_request().request_id if self.waiting else None

    def _pick_prompts_to_trim(self, buckets: list[int]) -> int | None:
        """Choose the prompts that leave their last token to the next step;
        the step's predicted size when there are any."""
        if (
            self._pause_state != PauseState.UNPAUSED
            or self.kv_holding_waiting
            or self.async_kv_waiting
            or (
                self._missed_head is not None
                and self._missed_head == self._waiting_head()
            )
        ):
            return None
        self._missed_head = None
        step = self.current_step + 1  # schedule() counts the step it builds
        num_tokens = 0
        prompts = []  # requests whose prompt this step finishes, in queue order
        for request in self.running:
            computed = request.num_computed_tokens
            if computed < _prefill_end(request):
                num_tokens += request.num_tokens - computed
                prompts.append(request)
            elif (
                step >= request.next_decode_eligible_step
                and request.num_tokens_with_spec + request.num_output_placeholders
                > computed
                and not self._reaches_max_tokens(request)
            ):
                num_tokens += 1
        # vLLM's admission bound (Scheduler.schedule, waiting loop).
        free_slots = self.max_num_active_reqs - (
            len(self.running) + self.num_waiting_for_streaming_input
        )
        for request in self.waiting:
            if free_slots <= 0:
                break
            free_slots -= 1
            num_tokens += request.num_tokens - request.num_computed_tokens
            prompts.append(request)
        if not prompts or num_tokens >= self.max_num_scheduled_tokens:
            return None
        spill = rows_past_bucket(num_tokens, buckets)
        # A one-token prompt has no last token to spare.
        movable = [r for r in prompts if r.num_tokens - r.num_computed_tokens > 1]
        if spill == 0 or spill > len(movable):
            return None
        # The last-admitted prompts wait: their requests are the newest.
        self._trimmed = {r.request_id for r in movable[-spill:]}
        if self._num_trimmed == 0:
            logger.info(
                "Bucket fit: %d prompts leave their last token to the next "
                "step, which keeps this one at its %d-token bucket",
                spill,
                num_tokens - spill,
            )
        self._num_trimmed += spill
        return num_tokens - spill

    def _mamba_block_aligned_split(
        self,
        request: Any,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        if request.request_id in self._trimmed and num_new_tokens > 1:
            start = (
                request.num_computed_tokens
                + num_new_local_computed_tokens
                + num_external_computed_tokens
            )
            if start + num_new_tokens >= request.num_tokens:
                num_new_tokens -= 1
        if not self._mamba_split:
            return num_new_tokens
        return super()._mamba_block_aligned_split(
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )

    @staticmethod
    def _reaches_max_tokens(request: Any) -> bool:
        # vLLM's own skip of a request whose steps in flight already reach
        # max_tokens (Scheduler.schedule, running loop).
        return (
            request.num_output_placeholders > 0
            and request.num_computed_tokens + 2 - request.num_output_placeholders
            >= request.num_prompt_tokens + request.max_tokens
        )

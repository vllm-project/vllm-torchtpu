# SPDX-License-Identifier: Apache-2.0
"""Scheduler that finishes prompts together, for a prefill server running CED.

CED runs its decoder layers only on the last window of each prompt. DP ranks
run in lockstep, so one rank finishing a prompt makes every rank run the
decoder: with 8 ranks, 19 of 20 steps did, for 22 of their 86 ms. This class
computes prompt tails only on every ``--prefill-schedule-interval``-th step,
which vLLM's DP engine loop counts identically on all ranks. On the other
steps a prompt stops where its tail begins and the budget goes to the prompts
behind it, so the encoder stays full and the decoder does not run.
"""

from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The decoder's row bucket is the largest over the ranks. Two 128-token tails
# fill its 256-row bucket; a third moves every rank to 2,048 rows (42 vs 14 ms).
MAX_TAILS_PER_STEP = 2


class PromptTailScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        config = self.vllm_config.kv_transfer_config
        if config is None or not config.is_kv_producer or config.is_kv_consumer:
            raise ValueError("PromptTailScheduler is for prefill servers only")
        if not self.prefix_replay_tokens or self.has_mamba_layers:
            raise ValueError("PromptTailScheduler needs a model with a replay window")
        # The base scheduler sizes every chunk through this hook.
        self.need_mamba_block_aligned_split = True
        self._tails_left = 0
        logger.info(
            "Prompt tails of %d tokens run every %d steps",
            self.prefix_replay_tokens,
            self.scheduler_config.prefill_schedule_interval,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self._tails_left = 0 if throttle_prefills else MAX_TAILS_PER_STEP
        return super().schedule(False)

    def _mamba_block_aligned_split(
        self,
        request: Any,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        prompt = request.num_prompt_tokens
        if start >= prompt:
            return num_new_tokens
        if start + num_new_tokens >= prompt and self._tails_left:
            self._tails_left -= 1
            return num_new_tokens
        # A tail also never splits over two steps: both would run the decoder.
        tail = prompt - self.prefix_replay_tokens
        return min(num_new_tokens, max(tail - start, 0))

# SPDX-License-Identifier: Apache-2.0
"""Shortest prompt first, prompts finish together: for a prefill server running CED.

CED runs its decoder layers only on the last window of each prompt. DP ranks
run in lockstep, so one rank finishing a prompt makes every rank run the
decoder: with 8 ranks, 19 of 20 steps did, for 22 of their 86 ms. This class
computes prompt tails only on every ``--prefill-schedule-interval``-th step,
which vLLM's DP engine loop counts identically on all ranks. On the other
steps a prompt stops where its tail begins and the budget goes to the prompts
behind it, so the encoder stays full and the decoder does not run.

The budget of a step goes to the prompt with the fewest tokens left. In arrival
order one long prompt takes every step until it is done: on AgentX 3% of the
prompts carry 45% of the tokens, and the median one waited 3.4 s for 2,200.
"""

from itertools import chain
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The decoder's row bucket is the largest over the ranks. Two 128-token tails
# fill its 256-row bucket; a third moves every rank to 2,048 rows (42 vs 14 ms).
MAX_TAILS_PER_STEP = 2
# A second of waiting counts as this many tokens less to go. A rank computes ~25,000
# tokens/s, so short prompts still go first, and a 60,000-token one waits at most
# a minute for newcomers.
AGING_TOKENS_PER_S = 1000
# Set aside for a new prompt: only the base scheduler's lookup, which needs budget,
# tells how much of it is cached. Once it runs, it is ordered like the others.
NEW_PROMPT_TOKENS = 16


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
        self._shares: dict[str, int] = {}
        logger.info(
            "Prompt tails of %d tokens run every %d steps",
            self.prefix_replay_tokens,
            self.scheduler_config.prefill_schedule_interval,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self._tails_left = 0 if throttle_prefills else MAX_TAILS_PER_STEP
        self._share_budget()
        return super().schedule(False)

    def _share_budget(self) -> None:
        """Splits the step's tokens over the prompts that can run, fewest left first."""
        spec = self.vllm_config.speculative_config
        # The base scheduler charges every scheduled request its draft slots.
        slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        budget = self.max_num_scheduled_tokens
        ready = [r for r in self.running if r.num_computed_tokens < r.num_prompt_tokens]
        for request in chain(self.kv_holding_waiting, self.waiting):
            if not super()._handle_blocked_waiting_request(request):
                continue  # Its cached KV is still loading.
            if request.num_computed_tokens:
                ready.append(request)
            else:
                budget = self.max_num_scheduled_tokens - NEW_PROMPT_TOKENS - slots
        ready.sort(
            key=lambda r: (
                r.num_prompt_tokens
                - r.num_computed_tokens
                + AGING_TOKENS_PER_S * r.arrival_time
            )
        )
        self._shares = {}
        for request in ready:
            left = request.num_prompt_tokens - request.num_computed_tokens
            share = self._chunk(left, budget - slots)
            self._shares[request.request_id] = share
            if share:
                budget -= share + slots

    def _chunk(self, left: int, budget: int) -> int:
        """Tokens to run of a prompt with ``left`` to go. Its tail is never split."""
        if left <= budget and self._tails_left:
            self._tails_left -= 1
            return left
        return max(min(budget, left - self.prefix_replay_tokens), 0)

    def _handle_blocked_waiting_request(self, request: Any) -> bool:
        # A loaded prompt without a share must not keep the ones behind it from loading.
        return (
            super()._handle_blocked_waiting_request(request)
            and self._shares.get(request.request_id) != 0
        )

    def _mamba_block_aligned_split(
        self,
        request: Any,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        share = self._shares.get(request.request_id)
        if share is not None:
            return min(num_new_tokens, share)
        if request.num_computed_tokens >= request.num_prompt_tokens:
            return num_new_tokens
        # A new prompt, just looked up. The last window of its hit is computed again.
        return self._chunk(
            request.num_prompt_tokens - request.replay_start, num_new_tokens
        )

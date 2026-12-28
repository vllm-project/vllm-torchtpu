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
"""Prefix-aware admission scheduler.

Promotes the waiting request with the fewest uncached prompt tokens within a
lookahead window. On a decode leg (``kv_role`` ``kv_consumer``) it also runs
decoders ahead of partial prefills and promotes in both waiting queues; see
docs/user_guide/disaggregated_serving.md. Enable with
``--scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler``;
not on a pipeline-parallel (PP > 1) leg, where it turns pipeline chunk sizing
off.
"""

from itertools import islice
from typing import cast

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.request import Request

logger = init_logger("vllm." + __name__)

_LOG_EVERY = 1000

# Priority tiers: lower values admit earlier.
_TIER_PREEMPTED = 1
_TIER_NORMAL = 2


class PrefixAwareScheduler(AsyncScheduler):
    """Admit ready requests prioritizing fewest uncached prompt tokens."""

    #: Lookahead window of ready requests to evaluate for cached prefix length.
    WINDOW = 64

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._paw_n = 0
        self._paw_cold_tokens = 0
        self._paw_prompt_tokens = 0
        self._paw_scoring_broken = False
        kv_transfer_config = self.vllm_config.kv_transfer_config
        # The decode-leg levers run only on a KV consumer; kv_both is also a
        # producer and keeps the admission alone.
        self._is_kv_consumer = (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_consumer
            and not kv_transfer_config.is_kv_producer
        )

        logger.info(
            "PrefixAwareScheduler ACTIVE (window=%d, decode-leg levers=%s)",
            self.WINDOW,
            self._is_kv_consumer,
        )

    def schedule(self, throttle_prefills: bool = False):
        if not self._is_kv_consumer:
            # Off a decode leg: the warmest-first admission alone.
            self._promote_warmest(self.kv_holding_waiting or self.waiting)
            return super().schedule(throttle_prefills)
        # Decoders first (stable): a prefill ahead of a decoder can take the
        # step's token budget, and FCFS preemption then takes a prefill first.
        # A decoder is what vLLM counts as one: not in a prefill chunk.
        decoding = [r for r in self.running if not r.is_prefill_chunk]
        prefilling = [r for r in self.running if r.is_prefill_chunk]
        if prefilling and decoding:
            self.running[:] = decoding + prefilling
        # Warmest-first promotion, once per step, before vLLM's waiting scan
        # (vLLM's own reorder runs only with cache_aware_window set).
        self._select_waiting_queue_for_scheduling()
        return super().schedule(throttle_prefills)

    def _prefix_warmth(self, request: Request) -> int:
        """Prompt tokens of ``request`` resident in the KV cache."""
        kvm = self.kv_cache_manager
        # Bounded by the request's prefix cache hit limit (0 when it skips
        # prefix cache reads) and by the last token, which is always recomputed.
        max_hit = request.get_max_cache_hit_length()
        if not kvm.enable_caching or max_hit <= 0:
            return 0
        if request.num_computed_tokens > 0:
            return request.num_computed_tokens
        try:
            result = kvm.coordinator.find_longest_cache_hit(
                request.block_hashes, max_hit
            )
            return int(result[1])
        except Exception:
            if not self._paw_scoring_broken:
                self._paw_scoring_broken = True
                logger.exception(
                    "PrefixAwareScheduler: warmth scoring failed; falling back to FCFS."
                )
            return 0

    def _rank_and_warmth(
        self, request: Request
    ) -> tuple[tuple[int, float, float], int]:
        """Return (sort_key, warmth). Lower sort_key is admitted first."""
        warmth = self._prefix_warmth(request)
        cold_tokens = float(request.num_tokens - warmth)
        tier = _TIER_PREEMPTED if request.num_preemptions > 0 else _TIER_NORMAL
        return (tier, cold_tokens, request.arrival_time), warmth

    def _select_waiting_queue_for_scheduling(self) -> RequestQueue | None:
        """Promotes the warmest request of ``kv_holding_waiting`` and of
        ``waiting``; returns the queue vLLM's scan reads first.
        """
        if self.kv_holding_waiting:
            self._promote_warmest(self.kv_holding_waiting)
        if self.waiting:
            self._promote_warmest(self.waiting)
        return self.kv_holding_waiting or self.waiting

    def _promote_warmest(self, queue: RequestQueue) -> None:
        """Promote the request with the fewest uncached tokens within WINDOW."""
        if len(queue) < 2 or self.policy != SchedulingPolicy.FCFS:
            return

        window = list(islice(queue, self.WINDOW))
        head = window[0]
        scored = [(self._rank_and_warmth(r), r) for r in window]
        (best_rank, best_warmth), best = min(scored, key=lambda t: t[0][0])

        if best is not head and best_rank < scored[0][0][0]:
            # Only FCFS reaches here (see the early return above).
            cast(FCFSRequestQueue, queue).remove(best)
            queue.prepend_request(best)

        self._paw_n += 1
        self._paw_cold_tokens += max(best.num_tokens - best_warmth, 0)
        self._paw_prompt_tokens += best.num_tokens

        if self._paw_n % _LOG_EVERY == 0:
            logger.info(
                "warmest-first: n=%d mean_cold_tokens=%.0f "
                "cold_frac=%.3f queue_depth=%d",
                self._paw_n,
                self._paw_cold_tokens / self._paw_n,
                self._paw_cold_tokens / max(self._paw_prompt_tokens, 1),
                len(queue),
            )

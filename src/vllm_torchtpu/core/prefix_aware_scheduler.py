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
decoders ahead of partial prefills, promotes in both waiting queues and logs
telemetry; see docs/user_guide/disaggregated_serving.md. Enable with
``--scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler``;
not on a pipeline-parallel (PP > 1) leg, where it turns pipeline chunk sizing
off.
"""

import time
from itertools import islice
from typing import Any, cast

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.request import Request, RequestStatus

logger = init_logger("vllm." + __name__)

_LOG_EVERY = 1000
# Telemetry counts a step of at most this many Mamba blocks of tokens, taken
# while requests wait, as a small step.
_SMALL_STEP_BLOCKS = 2

# Priority tiers: lower values admit earlier.
_TIER_PREEMPTED = 1
_TIER_NORMAL = 2


_WAITING_STATUSES = (RequestStatus.WAITING, RequestStatus.PREEMPTED)


def is_waiting_status(request: Request) -> bool:
    """Returns whether ``request`` sits in the waiting queue (WAITING or PREEMPTED)."""
    return request.status in _WAITING_STATUSES


def format_counts(counts: dict[str, int]) -> str:
    """Formats a reason -> count map as ``a:1,b:2`` for a telemetry field."""
    return ",".join(f"{k}:{v}" for k, v in counts.items()) or "-"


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

    def _note_waiting_stop(self, request: Request, reason: str) -> None:
        """Records why the waiting loop stopped at ``request`` (first stop of
        the step wins; running requests are ignored)."""
        if (
            self._is_kv_consumer
            and getattr(self, "_step_wait_event", None) is None
            and is_waiting_status(request)
        ):
            self._step_wait_event = reason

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
        self._step_wait_event = None
        # Every waiting queue, async_kv_waiting included.
        waiting_at_start = self.get_request_counts()[1]
        try:
            # Warmest-first promotion, once per step, before vLLM's waiting
            # scan (vLLM's own reorder runs only with cache_aware_window set).
            self._select_waiting_queue_for_scheduling()
            out = super().schedule(throttle_prefills)
            stop = self._waiting_loop_stop_reason(out, waiting_at_start)
            self._record_step_telemetry(out, waiting_at_start, stop)
            now = time.monotonic()
            if now - getattr(self, "_last_sched_log_t", 0.0) >= 60.0:
                self._last_sched_log_t = now
                # Counted after the step.
                num_decoding = sum(1 for r in self.running if not r.is_prefill_chunk)
                logger.info(
                    "prefix-scheduler telemetry: decoding=%d prefilling=%d "
                    "sched_tokens=%d %s",
                    num_decoding,
                    len(self.running) - num_decoding,
                    out.total_num_scheduled_tokens,
                    self._admission_telemetry(stop),
                )
            return out
        finally:
            self._step_wait_event = None

    def _waiting_loop_stop_reason(self, out, waiting_at_start: int) -> str:
        """Names what ended vLLM's waiting loop on this step: ``align0`` (a
        zero Mamba-aligned chunk), ``idle``, ``preempted``, ``max_running``,
        ``budget``, ``drained`` or ``other``.
        """
        event = getattr(self, "_step_wait_event", None)
        if event is not None:
            return event
        if waiting_at_start == 0 and not self.kv_holding_waiting:
            return "idle"
        if out.preempted_req_ids:
            return "preempted"
        # The admission check the scan stops at.
        num_active = len(self.running) + self.num_waiting_for_streaming_input
        if num_active >= self.max_num_active_reqs:
            return "max_running"
        if out.total_num_scheduled_tokens >= self.max_num_scheduled_tokens:
            return "budget"
        if not self._has_undeferred_waiting():
            return "drained"
        return "other"

    def _has_undeferred_waiting(self) -> bool:
        """Whether a waiting queue holds a request vLLM has not deferred."""
        return any(
            r not in self.deferred_waiting
            for queue in (self.waiting, self.kv_holding_waiting, self.async_kv_waiting)
            for r in queue
        )

    def _record_step_telemetry(self, out, waiting_at_start: int, stop: str) -> None:
        """Accumulates the per-minute step counters; a small step counts only
        when a request still waits after it.
        """
        tm: dict[str, Any] | None = getattr(self, "_tm", None)
        if tm is None:
            tm = self._tm = cast(
                dict[str, Any],
                {
                    "steps": 0,
                    "small_steps_waiting": 0,
                    "stops": {},
                },
            )
        tm["steps"] += 1
        if waiting_at_start > 0:
            tokens = out.total_num_scheduled_tokens
            if (
                tokens <= _SMALL_STEP_BLOCKS * self._get_block_size()
                and self._has_undeferred_waiting()
            ):
                tm["small_steps_waiting"] += 1
            stops = tm["stops"]
            stops[stop] = stops.get(stop, 0) + 1

    def _admission_telemetry(self, stop: str) -> str:
        """Formats the sampled step's admission state plus the per-minute step
        counters, and resets the counters."""
        tm = getattr(self, "_tm", None) or {}
        stops = dict(sorted((tm.get("stops") or {}).items(), key=lambda kv: -kv[1]))
        text = (
            f"stop={stop} "
            f"min_steps={tm.get('steps', 0)} "
            f"min_small_steps_waiting={tm.get('small_steps_waiting', 0)} "
            f"min_stops={format_counts(stops)}"
        )
        tm["steps"] = 0
        tm["small_steps_waiting"] = 0
        tm["stops"] = {}
        return text

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        aligned = super()._mamba_block_aligned_split(
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
        if aligned <= 0:
            self._note_waiting_stop(request, "align0")
        return aligned

    def _get_block_size(self) -> int:
        """The scheduler's KV cache block size in tokens."""
        return self.block_size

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

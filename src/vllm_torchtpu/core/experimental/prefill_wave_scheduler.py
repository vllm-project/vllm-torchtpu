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
"""KV-bounded prefill-then-decode wave scheduler.

Holds completed prefills in the current wave via ``next_decode_eligible_step``
until the KV-bounded wave fills, so chunked-prefill steps stay pure prefill and
all requests in the wave enter full-concurrency decode together to avoid KV
preemption. Once the locked decode wave shrinks to at most
1/``_WAVE_TAIL_RELEASE_DIVISOR`` of its peak size, the lock releases to admit
the next wave while letting remaining prior-wave stragglers continue decoding
so they finish and free KV blocks. A request whose worst-case KV footprint
exceeds the empty-pool wave budget is admitted individually when idle.

Prerequisites:
  - Requires ``speculative_config=None``, ``pipeline_parallel_size=1``, and
    ``policy=SchedulingPolicy.FCFS`` (otherwise logs a warning once and falls
    back to ``AsyncScheduler.schedule``).
  - Does not use ``throttle_prefills`` and does not require ``DP_SCHED_ENABLED``.

Wave KV sizing rule:
  - ``_max_wave_tokens()`` reserves ``prompt + max_tokens`` (capped by
    ``max_model_len``) per request. Note that vLLM sets ``max_tokens`` to
    ``max_model_len - prompt`` when the client omits ``max_tokens``, which
    reserves up to ``max_model_len`` tokens per request.

Latency trade-off:
  - Designed for KV-constrained bursty or batch workloads: trades higher TTFT
    (and potentially higher p99 ITL under steady arrival) to reduce decode ITL
    interference from chunked prefills and avoid KV preemption.

Select with ``--scheduler-cls``
``vllm_torchtpu.core.experimental.prefill_wave_scheduler.PrefillWaveScheduler``.
"""

from collections.abc import Iterator
from itertools import chain

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu.core.tpu_scheduler import blocks_to_allocate, prefix_hit
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# A locked decode wave is released once its running set has shrunk to at most
# 1/_WAVE_TAIL_RELEASE_DIVISOR of its peak size.
_WAVE_TAIL_RELEASE_DIVISOR = 4


class PrefillWaveScheduler(AsyncScheduler):
    """Fill KV-bounded prefill waves, then decode each wave to its tail."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._prefill_wave_enabled = bool(
            self.vllm_config.speculative_config is None
            and not self.use_pp
            and self.policy == SchedulingPolicy.FCFS
        )
        if not self._prefill_wave_enabled:
            logger.warning_once(
                "PrefillWaveScheduler disabled: requires speculative_config=None, "
                "pipeline_parallel_size=1, and FCFS scheduling policy (got "
                "speculative_config=%s, use_pp=%s, policy=%s); falling back to "
                "AsyncScheduler.",
                self.vllm_config.speculative_config is not None,
                self.use_pp,
                self.policy,
            )
        self._decode_wave_locked = False
        self._wave_peak_running = 0
        self._straggler_req_ids: set[str] = set()
        self._prev_step_scheduled_req_ids: set[str] = set()
        logger.info(
            "PrefillWaveScheduler active (enabled=%s)",
            self._prefill_wave_enabled,
        )

    def _is_wave_candidate(self, request: Request) -> bool:
        """Whether ``request`` can be admitted or promoted in an unpaused step."""
        return (
            not self._is_blocked_waiting_status(request.status)
            or request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        )

    def _iter_wave_candidates(self) -> Iterator[Request]:
        return (
            r
            for r in chain(self.kv_holding_waiting, self.waiting)
            if self._is_wave_candidate(r)
        )

    def _next_wave_candidate(self) -> Request | None:
        return next(self._iter_wave_candidates(), None)

    def _schedule_paused_new(self) -> SchedulerOutput:
        """Run one step while keeping new prefills buffered."""
        prev_pause_state = self._pause_state
        if prev_pause_state == PauseState.UNPAUSED:
            self._pause_state = PauseState.PAUSED_NEW
        try:
            return super().schedule(False)
        finally:
            self._pause_state = prev_pause_state

    @staticmethod
    def _restrict_queue(queue: RequestQueue, approved_ids: set[str]) -> list[Request]:
        """Keep only ``approved_ids`` in ``queue`` and return removed tail."""
        items = list(queue)
        kept = [r for r in items if r.request_id in approved_ids]
        removed = [r for r in items if r.request_id not in approved_ids]
        if not removed:
            return []
        queue.clear()
        for r in kept:
            queue.add_request(r)
        return removed

    @staticmethod
    def _restore_queue(queue: RequestQueue, removed: list[Request]) -> None:
        if not removed:
            return
        for r in removed:
            queue.add_request(r)

    def _schedule_with_approved_requests(
        self, approved_ids: set[str]
    ) -> SchedulerOutput:
        """Run one unpaused step allowing admission only from ``approved_ids``."""
        removed_kv_holding = self._restrict_queue(self.kv_holding_waiting, approved_ids)
        removed_waiting = self._restrict_queue(self.waiting, approved_ids)
        try:
            return super().schedule(False)
        finally:
            self._restore_queue(self.kv_holding_waiting, removed_kv_holding)
            self._restore_queue(self.waiting, removed_waiting)

    def _max_wave_tokens(self, request: Request) -> int:
        max_req_tokens = self.max_model_len
        if request.max_tokens is not None:
            max_req_tokens = min(
                max_req_tokens,
                max(
                    request.num_prompt_tokens + request.max_tokens - 1,
                    request.num_tokens,
                ),
            )
        return min(max_req_tokens + self.num_lookahead_tokens, self.max_model_len)

    def _select_admissible_into_wave(self) -> tuple[set[str], int, int, int]:
        """Select waiting requests that fit cumulatively in the wave KV budget.

        Returns ``(approved_ids, slot_room, first_required_blocks, available_blocks)``.
        """
        slot_room = min(self.max_num_active_reqs, self.max_num_running_reqs) - (
            len(self.running) + self.num_waiting_for_streaming_input
        )
        available_blocks = (
            self.kv_cache_manager.block_pool.get_num_free_blocks()
            - self._spec_decode_step_blocks
        )
        if slot_room <= 0:
            return set(), slot_room, 0, available_blocks

        empty_blocks = self.kv_cache_manager.empty_kv_cache_blocks.blocks
        prefill_running_blocks = sum(
            blocks_to_allocate(
                self,
                r,
                r.num_computed_tokens,
                min(r.num_tokens, self.max_model_len),
                empty_blocks,
                apply_admission_cap=True,
            )
            for r in self.running
            if r.is_prefill_chunk
        )
        wave_running_blocks = sum(
            blocks_to_allocate(
                self,
                r,
                r.num_computed_tokens,
                self._max_wave_tokens(r),
                empty_blocks,
                apply_admission_cap=True,
            )
            for r in self.running
        )

        approved_ids: set[str] = set()
        cum_isl_blocks = 0
        cum_wave_blocks = 0
        cum_uncached_tokens = 0
        first_required_blocks = 0
        lptt = self.scheduler_config.long_prefill_token_threshold

        for idx, req in enumerate(self._iter_wave_candidates()):
            if idx >= slot_room:
                break
            hit_blocks_obj, hit_tokens = prefix_hit(self, req)
            hit_blocks = hit_blocks_obj.blocks

            req_isl_blocks = blocks_to_allocate(
                self,
                req,
                hit_tokens,
                min(req.num_tokens, self.max_model_len),
                hit_blocks,
                apply_admission_cap=True,
            )
            req_wave_blocks = blocks_to_allocate(
                self,
                req,
                hit_tokens,
                self._max_wave_tokens(req),
                hit_blocks,
                apply_admission_cap=True,
            )
            need_admission = (
                prefill_running_blocks
                + cum_isl_blocks
                + req_isl_blocks
                + self.kv_cache_manager.watermark_blocks
            )
            need_full_wave = wave_running_blocks + cum_wave_blocks + req_wave_blocks
            required_blocks = max(need_admission, need_full_wave)
            if idx == 0:
                first_required_blocks = required_blocks
            if available_blocks < required_blocks:
                break
            cum_isl_blocks += req_isl_blocks
            cum_wave_blocks += req_wave_blocks
            approved_ids.add(req.request_id)

            uncached_tokens = max(req.num_tokens - hit_tokens, 1)
            if lptt > 0:
                uncached_tokens = min(uncached_tokens, lptt)
            cum_uncached_tokens += uncached_tokens
            if cum_uncached_tokens >= self.max_num_scheduled_tokens:
                break

        return approved_ids, slot_room, first_required_blocks, available_blocks

    def _has_unflushed_disjoint_placeholder(self) -> bool:
        prev_scheduled = self._prev_step_scheduled_req_ids
        return any(
            not r.is_prefill_chunk
            and r.request_id not in self._straggler_req_ids
            and r.num_output_placeholders > 0
            and r.request_id not in prev_scheduled
            for r in self.running
        )

    def _hold_decoding_requests_for_next_step(self) -> bool:
        hold_until = self.current_step + 2
        held_any = False
        for r in self.running:
            if (
                not r.is_prefill_chunk
                and r.request_id not in self._straggler_req_ids
                and r.next_decode_eligible_step < hold_until
            ):
                r.next_decode_eligible_step = hold_until
                held_any = True
        return held_any

    def _lock_decode_wave(self) -> None:
        """Transition into a locked decode wave, recording its peak size once."""
        if not self._decode_wave_locked:
            self._decode_wave_locked = True
            self._wave_peak_running = len(self.running)
            self._straggler_req_ids.clear()

    def _schedule_prefill_wave(self) -> SchedulerOutput:
        if not self.running:
            self._decode_wave_locked = False
            self._wave_peak_running = 0
            self._straggler_req_ids.clear()
        elif self._straggler_req_ids:
            running_ids = {r.request_id for r in self.running}
            self._straggler_req_ids.intersection_update(running_ids)

        if (
            self._decode_wave_locked
            and len(self.running) * _WAVE_TAIL_RELEASE_DIVISOR
            <= self._wave_peak_running
        ):
            # Only a straggler tail of the wave is left decoding: release the
            # lock so waiting requests can start the next wave, while exempting
            # remaining stragglers from decode hold so they finish and free KV.
            self._decode_wave_locked = False
            self._straggler_req_ids = {r.request_id for r in self.running}

        has_prefilling = any(r.is_prefill_chunk for r in self.running)
        target = None if self._decode_wave_locked else self._next_wave_candidate()
        approved_ids: set[str] = set()
        slot_room = 0
        first_required_blocks = 0
        available_blocks = 0
        if self._pause_state == PauseState.UNPAUSED and target is not None:
            (
                approved_ids,
                slot_room,
                first_required_blocks,
                available_blocks,
            ) = self._select_admissible_into_wave()

        if (
            not approved_ids
            and slot_room > 0
            and not self.running
            and target is not None
            and self._pause_state == PauseState.UNPAUSED
        ):
            # Nothing is running and a request slot is open, so waiting for KV
            # to free up can never succeed: admit this oversized request alone.
            logger.warning_once(
                "PrefillWaveScheduler: request %s requires %d KV blocks "
                "(exceeding %d available KV blocks); falling back to single-request "
                "admission.",
                target.request_id,
                first_required_blocks,
                available_blocks,
            )
            return self._schedule_with_approved_requests({target.request_id})

        if has_prefilling or approved_ids:
            held_any = self._hold_decoding_requests_for_next_step()
            running_before = len(self.running)
            if approved_ids:
                output = self._schedule_with_approved_requests(approved_ids)
            else:
                output = self._schedule_paused_new()
            if len(self.running) <= running_before and held_any and not has_prefilling:
                # Target was rejected upstream (e.g. connector/encoder/grammar
                # gate): lock the decode wave so the next step releases held
                # decodes even if an exempt prior-wave straggler decoded.
                self._lock_decode_wave()
            return output

        if self._has_unflushed_disjoint_placeholder():
            # Drain in-flight batch_queue entry before snapshotting all_token_ids
            # for held requests whose final prefill step has not popped yet.
            self._hold_decoding_requests_for_next_step()
            return self._schedule_paused_new()

        has_non_straggler = any(
            r.request_id not in self._straggler_req_ids for r in self.running
        )
        if (
            self._pause_state == PauseState.UNPAUSED
            and has_non_straggler
            and (
                self._next_wave_candidate() is not None
                or len(self.running)
                >= min(self.max_num_active_reqs, self.max_num_running_reqs)
            )
        ):
            self._lock_decode_wave()
        return self._schedule_paused_new()

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if not self._prefill_wave_enabled:
            return super().schedule(throttle_prefills)
        output = self._schedule_prefill_wave()
        self._prev_step_scheduled_req_ids = set(output.num_scheduled_tokens)
        return output

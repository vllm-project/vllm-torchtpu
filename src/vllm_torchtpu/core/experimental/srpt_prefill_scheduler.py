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
"""Shortest-remaining-first ordering and hold-back of running prefill chunks.

vLLM schedules RUNNING in admission order before WAITING, so an in-progress
long prefill chunk can take the step's token budget before a short waiting
request is reached. Each step (FCFS policy, prefills not throttled) this
scheduler:

* orders RUNNING as decodes first, in their existing order, then prefill
  chunks by remaining prompt tokens, fewest first, with stalled chunks (below)
  ahead of the rest;
* holds back, for this step, the longest running prefill chunks needed for the
  request upstream admits next (the first admissible request in
  ``kv_holding_waiting``, then ``waiting``) to fit in the remaining budget,
  when that request has fewer uncached tokens and free KV blocks cover the
  kept requests plus it, so a hold does not cause preemption.

Held chunks keep their KV blocks; ``max_num_running_reqs`` and
``max_num_active_reqs`` are lowered by the number held during the step so
admission never exceeds ``max_num_seqs``. A hold whose target is not
admitted backs off exponentially for that target.

Anti-starvation: a running prefill chunk that goes
``VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS`` steps in a row without getting at least
one KV block of tokens in a step, whether it was held or crowded out by shorter
prefills, is stalled: it moves ahead of the other prefill chunks and is not
held until it gets a block. Decodes still go first, so a stalled chunk can
still wait while decodes fill the budget.

With ``VLLM_TPU_SRPT_ATTN_WORK_CAP=W`` (default 0, off) a step's attention work,
``sum(n * (c + n / 2))`` over the chunks it schedules (``n`` new tokens after
``c`` computed ones, decodes included), is kept under ``W`` by shrinking prefill
chunks. Under expert-parallel DP lockstep, one rank's deep-context chunk
otherwise stretches every rank's step and the decodes in it. A shrunk chunk's
end, not its length, is rounded down to a multiple of
``VLLM_TPU_SRPT_ATTN_TILE_TOKENS`` (default 32, the query tile of the TPU
attention kernels), so a chunk that starts off that grid still ends on it. The
step's first prefill chunk always advances to the next multiple, so a chunk
whose context alone exceeds ``W`` still advances. A chunk the cap shrank counts
as progress for the anti-starvation rule above.

The cap only protects decodes, so it applies while this rank decodes in the
step being scheduled or, under EP lockstep (``DP > 1`` and expert parallel),
while another DP rank decoded in the last step the runner reported
(``TPUModelRunner`` adds the highest and the lowest decoding rank to the DP
metadata all-reduce it runs under ``_dp_lockstep_enabled``; with plain DP,
``_other_rank_decoding`` stays ``False`` and the cap applies only while this
rank decodes). While no rank decodes, prefill chunks are not shrunk.

Under KV pressure upstream preempts ``running[-1]``, which is the longest
non-stalled prefill chunk, so a long prompt can be preempted repeatedly.

Select with ``--scheduler-cls``
``vllm_torchtpu.core.experimental.srpt_prefill_scheduler.SrptPrefillScheduler``.
"""

import math
from itertools import chain

from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_MAX_BACKOFF_SHIFT = 6
_ATTN_CAP_LOG_EVERY = 10000


class SrptPrefillScheduler(AsyncScheduler):
    """Order RUNNING prefill chunks by fewest remaining tokens and hold back
    longer ones for a shorter waiting request."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.max_consecutive_holds = envs.VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS
        # Running prefill request id -> consecutive steps with less than one
        # block of progress.
        self._stalled_steps: dict[str, int] = {}
        # Target request id -> (failed holds, first step a hold may retry).
        self._hold_backoff: dict[str, tuple[int, int]] = {}
        self.attn_work_cap = envs.VLLM_TPU_SRPT_ATTN_WORK_CAP
        tile = max(envs.VLLM_TPU_SRPT_ATTN_TILE_TOKENS, 1)
        if (
            self.need_mamba_block_aligned_split
            and self.block_size > 0
            and tile % self.block_size != 0
        ):
            # Hybrid mamba_cache_mode=align requires non-final prefill splits
            # on Scheduler.block_size boundaries; round up unaligned tiles.
            aligned = (
                (tile + self.block_size - 1) // self.block_size
            ) * self.block_size
            logger.info(
                "SrptPrefillScheduler: aligning attn_tile_tokens %d -> %d "
                "to match Mamba scheduler block_size=%d",
                tile,
                aligned,
                self.block_size,
            )
            tile = aligned
        self.attn_tile_tokens = tile
        # Whether another DP rank decoded in the last step the runner reported,
        # and whether the cap applies to the step being scheduled.
        self._other_rank_decoding = False
        self._attn_cap_on = False
        # Attention work and whether a prefill chunk was scheduled so far in
        # this step's Scheduler.schedule(), and the requests the cap shrank.
        self._in_schedule = False
        self._attn_work = 0.0
        self._attn_prefill_scheduled = False
        self._attn_capped: set[str] = set()
        self._attn_steps = 0
        self._attn_cap_on_steps = 0
        self._attn_capped_chunks = 0
        logger.info(
            "SrptPrefillScheduler active (max_consecutive_holds=%d, "
            "attn_work_cap=%d, attn_tile_tokens=%d)",
            self.max_consecutive_holds,
            self.attn_work_cap,
            self.attn_tile_tokens,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        # The cap only protects decodes: it applies while this rank decodes in
        # this step or another rank decoded in the last reported step.
        self._attn_cap_on = bool(self.attn_work_cap) and (
            self._other_rank_decoding
            or any(not r.is_prefill_chunk for r in self.running)
        )
        held: list[Request] = []
        target = None
        prefilling: list[Request] = []
        if not throttle_prefills and self.policy == SchedulingPolicy.FCFS:
            self._prune_hold_state()
            self._order_running()
            prefilling = [r for r in self.running if r.is_prefill_chunk]
            held, target = self._select_chunks_to_hold()

        held_ids = {r.request_id for r in held}
        self.running[:] = [r for r in self.running if r.request_id not in held_ids]
        self.max_num_running_reqs -= len(held)
        self.max_num_active_reqs -= len(held)
        self._attn_work = 0.0
        self._attn_prefill_scheduled = False
        self._attn_capped.clear()
        self._in_schedule = True
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self._in_schedule = False
            self.max_num_running_reqs += len(held)
            self.max_num_active_reqs += len(held)
            self.running.extend(held)

        # One KV cache block of the main attention group; not self.block_size,
        # which for hybrid models is the LCM of all group block sizes and can
        # exceed a whole chunk.
        progress_tokens = self.cache_config.block_size
        for r in prefilling:
            n = output.num_scheduled_tokens.get(r.request_id, 0)
            if (
                n >= progress_tokens
                # Got all the attention work cap allowed this step.
                or (n > 0 and r.request_id in self._attn_capped)
                or not r.is_prefill_chunk
            ):
                self._stalled_steps.pop(r.request_id, None)
            else:
                self._stalled_steps[r.request_id] = (
                    self._stalled_steps.get(r.request_id, 0) + 1
                )
        if target is not None:
            self._record_hold_outcome(target)
        if self.attn_work_cap:
            self._attn_steps += 1
            self._attn_cap_on_steps += self._attn_cap_on
            self._attn_capped_chunks += len(self._attn_capped)
            if self._attn_steps % _ATTN_CAP_LOG_EVERY == 0:
                logger.info(
                    "SrptPrefillScheduler attention work cap: steps=%d "
                    "cap_on_steps=%d capped_chunks=%d",
                    self._attn_steps,
                    self._attn_cap_on_steps,
                    self._attn_capped_chunks,
                )
        return output

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        # TPUModelRunner sets this on the outputs of the steps it samples; the
        # shared empty output of a step without tokens and idle DP dummy steps
        # produce no output, so the last report stands until the next sampled
        # step on this rank.
        decoding = getattr(model_runner_output, "other_rank_decoding", None)
        if decoding is not None:
            self._other_rank_decoding = decoding
        return super().update_from_output(scheduler_output, model_runner_output)

    def _attn_cap_tokens(
        self, context: int, num_new_tokens: int, work: float, prefill_scheduled: bool
    ) -> int:
        """Tokens of a prefill chunk of ``num_new_tokens`` after ``context``
        computed ones that fit the attention work left after ``work``, with
        the chunk's end rounded down to the attention tile."""
        room = self.attn_work_cap - work
        fit = int(math.sqrt(context * context + 2 * room) - context) if room > 0 else 0
        if fit >= num_new_tokens:
            return num_new_tokens
        # Rounding the end rather than the length lets a chunk that starts off
        # the tile grid end on it; rounding down keeps the step under the cap.
        tile = self.attn_tile_tokens
        end = (context + fit) // tile * tile
        if end > context:
            return end - context
        if not prefill_scheduled:
            return min(num_new_tokens, self._tokens_to_next_tile(context))
        return 0

    def _tokens_to_next_tile(self, context: int) -> int:
        """Tokens from ``context`` to the next multiple of the attention tile."""
        return self.attn_tile_tokens - context % self.attn_tile_tokens

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        # On hybrid models with mamba_cache_mode="align", Scheduler.schedule()
        # runs this hook before _reserve_prefill_lookahead(). Apply the cap
        # here so Mamba alignment and early-stop boundaries run on the capped
        # chunk, and defer _attn_work accounting to _reserve_prefill_lookahead()
        # so each scheduled chunk is counted exactly once.
        if self._in_schedule and self._attn_cap_on and num_new_tokens > 0:
            start = (
                request.num_computed_tokens
                + num_new_local_computed_tokens
                + num_external_computed_tokens
            )
            if start < request.num_prompt_tokens:
                capped = self._attn_cap_tokens(
                    start,
                    num_new_tokens,
                    self._attn_work,
                    self._attn_prefill_scheduled,
                )
                if capped < num_new_tokens:
                    self._attn_capped.add(request.request_id)
                    num_new_tokens = capped
                if num_new_tokens == 0:
                    return 0
        return super()._mamba_block_aligned_split(
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )

    def _reserve_prefill_lookahead(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        # Scheduler.schedule() calls this on every request it is about to
        # schedule, in both queues, after its token budget limits, so it is
        # where the step's attention work is tracked and capped (for hybrid
        # Mamba models, capping already ran in _mamba_block_aligned_split()).
        if not (self._in_schedule and self._attn_cap_on):
            return super()._reserve_prefill_lookahead(
                request, num_computed_tokens, num_new_tokens
            )
        prefill = num_computed_tokens < request.num_prompt_tokens
        if not self.need_mamba_block_aligned_split and prefill and num_new_tokens > 0:
            capped = self._attn_cap_tokens(
                num_computed_tokens,
                num_new_tokens,
                self._attn_work,
                self._attn_prefill_scheduled,
            )
            if capped < num_new_tokens:
                self._attn_capped.add(request.request_id)
                num_new_tokens = capped
        num_new_tokens = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )
        if num_new_tokens > 0:
            self._attn_work += num_new_tokens * (
                num_computed_tokens + num_new_tokens / 2
            )
            self._attn_prefill_scheduled |= prefill
        return num_new_tokens

    @staticmethod
    def _remaining(request: Request) -> int:
        return request.num_tokens - request.num_computed_tokens

    def _is_stalled(self, request: Request) -> bool:
        return (
            self._stalled_steps.get(request.request_id, 0) >= self.max_consecutive_holds
        )

    def _order_running(self) -> None:
        decoding = [r for r in self.running if not r.is_prefill_chunk]
        prefilling = sorted(
            (r for r in self.running if r.is_prefill_chunk),
            key=lambda r: (not self._is_stalled(r), self._remaining(r)),
        )
        self.running[:] = decoding + prefilling

    def _prune_hold_state(self) -> None:
        prefilling = {r.request_id for r in self.running if r.is_prefill_chunk}
        self._stalled_steps = {
            k: v for k, v in self._stalled_steps.items() if k in prefilling
        }
        if self._hold_backoff:
            waiting = {
                r.request_id for r in chain(self.kv_holding_waiting, self.waiting)
            }
            self._hold_backoff = {
                k: v for k, v in self._hold_backoff.items() if k in waiting
            }

    def _record_hold_outcome(self, target: Request) -> None:
        # Admission either runs the target or starts its KV load; both move it
        # out of WAITING / PREEMPTED.
        if target.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
            self._hold_backoff.pop(target.request_id, None)
            return
        failures = self._hold_backoff.get(target.request_id, (0, 0))[0] + 1
        delay = 1 << min(failures - 1, _MAX_BACKOFF_SHIFT)
        self._hold_backoff[target.request_id] = (
            failures,
            self.current_step + 1 + delay,
        )

    def _long_prefill_threshold(self, num_eligible_reqs: int) -> int:
        # Mirrors the long_prefill_token_threshold computation inline in
        # Scheduler.schedule() (vLLM v0.33.0, scheduler.py ~L754-769). Re-sync
        # on vLLM upgrades.
        lptt = (
            self.scheduler_config.long_prefill_token_threshold
            if num_eligible_reqs > 1
            else 0
        )
        if lptt > 0 and self.adaptive_long_prefill_threshold:
            lptt = max(
                lptt,
                self.scheduler_config.max_num_batched_tokens // num_eligible_reqs,
            )
        return lptt

    def _plan_running(
        self, reqs: list[Request], lptt: int
    ) -> tuple[dict[str, int], int, float, bool]:
        """Tokens the RUNNING pass of Scheduler.schedule() would give ``reqs``,
        the budget it leaves for WAITING, and (with the attention work cap)
        the attention work it uses and whether it schedules a prefill chunk.

        Mirrors the per-request ``num_new_tokens`` math inline in that pass
        (vLLM v0.33.0, scheduler.py ~L793-887); re-sync on vLLM upgrades.
        Encoder, Mamba-alignment and KV-allocation limits are not modelled, so
        a misestimate only makes a hold miss, which the backoff absorbs.
        """
        next_step = self.current_step + 1
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        token_budget = self.max_num_scheduled_tokens
        input_budget = self.scheduler_config.max_num_batched_tokens
        alloc: dict[str, int] = {}
        work = 0.0
        prefill_scheduled = False
        for r in reqs:
            if token_budget <= 0 or input_budget <= draft_slots:
                break
            if (
                r.num_output_placeholders > 0
                and r.num_computed_tokens + 2 - r.num_output_placeholders
                >= r.num_prompt_tokens + r.max_tokens
            ) or next_step < r.next_decode_eligible_step:
                continue
            n = (
                r.num_tokens_with_spec
                + r.num_output_placeholders
                - r.num_computed_tokens
            )
            if 0 < lptt < n:
                n = lptt
            n = min(
                n,
                token_budget,
                input_budget - draft_slots,
                self.max_model_len
                - r.num_computed_tokens
                - self.num_sampled_tokens_per_step,
            )
            prefill = r.num_computed_tokens < r.num_prompt_tokens
            if self._attn_cap_on and prefill and n > 0:
                n = self._attn_cap_tokens(
                    r.num_computed_tokens, n, work, prefill_scheduled
                )
            n = self._reserve_prefill_lookahead(r, r.num_computed_tokens, n)
            if n <= 0:
                continue
            alloc[r.request_id] = n
            token_budget -= n
            input_budget -= n + draft_slots
            work += n * (r.num_computed_tokens + n / 2)
            prefill_scheduled |= prefill
        return (
            alloc,
            min(token_budget, input_budget - draft_slots),
            work,
            prefill_scheduled,
        )

    def _next_waiting(self) -> Request | None:
        """The request upstream's WAITING pass admits next."""
        return next(
            (
                r
                for r in chain(self.kv_holding_waiting, self.waiting)
                if not self._is_blocked_waiting_status(r.status)
            ),
            None,
        )

    def _prefix_hit(self, request: Request) -> tuple[KVCacheBlocks, int]:
        if request.num_computed_tokens > 0:
            return (
                self.kv_cache_manager.empty_kv_cache_blocks,
                request.num_computed_tokens,
            )
        blocks, num_hit_tokens, _, _ = self._get_local_prefix_cache_hit(request)
        return blocks, num_hit_tokens

    def _select_chunks_to_hold(self) -> tuple[list[Request], Request | None]:
        """Return ``(chunks_to_hold, target_waiting_request)``."""
        if not any(r.is_prefill_chunk for r in self.running):
            return [], None
        if (
            len(self.running) + self.num_waiting_for_streaming_input
            >= self.max_num_active_reqs
        ):
            return [], None
        target = self._next_waiting()
        if target is None:
            return [], None
        _, retry_step = self._hold_backoff.get(target.request_id, (0, 0))
        if self.current_step + 1 < retry_step:
            return [], None

        hit_blocks, hit_tokens = self._prefix_hit(target)
        target_remaining = max(target.num_tokens - hit_tokens, 1)
        _, num_waiting = self.get_request_counts()
        kept = list(self.running)
        held: list[Request] = []
        while True:
            lptt = self._long_prefill_threshold(len(kept) + num_waiting)
            alloc, left, work, prefill_scheduled = self._plan_running(kept, lptt)
            need = min(target_remaining, lptt) if lptt > 0 else target_remaining
            admit = min(need, left)
            if self._attn_cap_on and admit > 0:
                admit = self._attn_cap_tokens(
                    hit_tokens, admit, work, prefill_scheduled
                )
            # Enough budget, and the cap lets the target reach the next tile.
            if left >= need and admit >= min(
                need, self._tokens_to_next_tile(hit_tokens)
            ):
                break
            # Non-stalled prefill chunks sit last in `kept`, ordered by
            # remaining tokens; when `left >= need`, the cap is what shrank
            # `admit`, so hold the candidate that frees the most attention work.
            candidates = [
                r
                for r in reversed(kept)
                if r.request_id in alloc
                and r.is_prefill_chunk
                and self._remaining(r) > target_remaining
                and not self._is_stalled(r)
            ]
            if not candidates:
                break
            candidate = (
                max(
                    candidates,
                    key=lambda r: (
                        alloc[r.request_id]
                        * (r.num_computed_tokens + alloc[r.request_id] / 2)
                    ),
                )
                if left >= need
                else candidates[0]
            )
            kept.remove(candidate)
            held.append(candidate)
        if not held or admit <= 0:
            return [], None
        if not self._kv_fits_hold(kept, alloc, target, hit_blocks, hit_tokens, admit):
            return [], None
        return held, target

    def _kv_fits_hold(
        self,
        kept: list[Request],
        alloc: dict[str, int],
        target: Request,
        hit_blocks: KVCacheBlocks,
        hit_tokens: int,
        target_tokens: int,
    ) -> bool:
        """Whether free KV blocks cover ``kept`` running requests plus
        ``target``, counted as KVCacheManager.allocate_slots() counts them,
        so a hold never forces a preemption."""
        coordinator = self.kv_cache_manager.coordinator
        empty_blocks = self.kv_cache_manager.empty_kv_cache_blocks.blocks

        def blocks_for(
            request: Request,
            computed_tokens: int,
            num_new_tokens: int,
            computed_blocks: tuple,
        ) -> int:
            num_tokens_main = computed_tokens + num_new_tokens
            return coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=min(
                    num_tokens_main + self.num_lookahead_tokens, self.max_model_len
                ),
                new_computed_blocks=computed_blocks,
                num_encoder_tokens=0,
                total_computed_tokens=computed_tokens,
                num_local_computed_tokens=computed_tokens,
                num_tokens_main_model=num_tokens_main,
                prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
            )

        needed = sum(
            blocks_for(r, r.num_computed_tokens, alloc[r.request_id], empty_blocks)
            for r in kept
            # In-flight prefills are covered by the reservation below.
            if r.request_id in alloc and r not in self._inflight_prefills
        )
        target_blocks = blocks_for(target, hit_tokens, target_tokens, hit_blocks.blocks)
        if self.scheduler_reserve_full_isl:
            full_num_tokens = min(target.num_tokens, self.max_model_len)
            target_blocks = max(
                target_blocks,
                coordinator.get_num_blocks_to_allocate(
                    request_id=target.request_id,
                    num_tokens=full_num_tokens,
                    new_computed_blocks=hit_blocks.blocks,
                    num_encoder_tokens=0,
                    total_computed_tokens=hit_tokens,
                    num_local_computed_tokens=hit_tokens,
                    num_tokens_main_model=full_num_tokens,
                    apply_admission_cap=True,
                    prefill_end=max(target.num_prompt_tokens, target.num_tokens - 1),
                ),
            )
        needed += target_blocks
        if kept:
            # allocate_slots() adds the watermark when others are scheduled.
            needed += self.kv_cache_manager.watermark_blocks
        reserved = (
            self._inflight_prefill_reserved_blocks() + self._spec_decode_step_blocks
        )
        free = self.kv_cache_manager.block_pool.get_num_free_blocks()
        return free - reserved >= needed

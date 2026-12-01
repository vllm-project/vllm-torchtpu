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

Under KV pressure upstream preempts ``running[-1]``, which is the longest
non-stalled prefill chunk, so a long prompt can be preempted repeatedly.

Decoder cadence (``VLLM_TPU_SRPT_CED_DECODER_CADENCE`` = K > 1, DeepSeek-V4.1
CED execution only): the CED decoder stage runs in a step only when some
scheduled row lies in the last ``window`` (sliding window, 128) tokens of its
prompt, and under DP every rank then runs it, padded to the same row bucket
(``ced.coordinate_decoder_replay``). Its cost is mostly one pass over the
decoder layers' weights, so it costs about the same for one prompt tail as for
eight. A saturated prefill instance finishes a prompt on some rank in nearly
every step, so it runs the decoder in nearly every step. With the cadence, a
step whose DP-lockstep counter is not a multiple of K stops every prompt
``window`` tokens short of its end; those tails run in the next step whose
counter is a multiple of K, together with the tails of the other ranks, so the
decoder runs about once in K steps. The cap applies only when the running
prefill chunks hold at least one step of tokens outside their tails, so a
capped step still fills its token budget; waiting prompts count when free KV
blocks can hold them. A prompt being admitted whose uncached part lies wholly
in its tail is not capped, because a zero-token admission would end
upstream's WAITING pass. Example with K=4 and window 128: a
running 1,000-token prompt at 0 computed tokens gets at most 872 tokens in step
5 and its last 128 tokens in step 8. A prompt finishes at most K-1 steps later.

Select with ``--scheduler-cls``
``vllm_torchtpu.core.experimental.srpt_prefill_scheduler.SrptPrefillScheduler``.
"""

from itertools import chain

from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_MAX_BACKOFF_SHIFT = 6
# The DP engine core's lockstep step counter of the current step (equal on
# every DP rank; reset with each wave), recorded by _install_dp_step_probe.
# None when the engine is not a DP engine core.
_DP_STEP: dict[str, int | None] = {"counter": None}


def _install_dp_step_probe() -> None:
    """Record ``DPEngineCoreProc.step_counter`` each time a step schedules.

    The engine core passes the scheduler only ``throttle_prefills``. Its
    ``_should_throttle_prefills()`` runs in the same process just before
    every ``schedule()`` call and reads the step counter, so wrapping it is
    where the scheduler can see the counter.
    """
    from vllm.v1.engine.core import DPEngineCoreProc

    original = DPEngineCoreProc._should_throttle_prefills
    if getattr(original, "_tpu_dp_step_probe", False):
        return

    def probe(self) -> bool:
        _DP_STEP["counter"] = int(self.step_counter)
        return original(self)

    probe._tpu_dp_step_probe = True  # type: ignore[attr-defined]
    DPEngineCoreProc._should_throttle_prefills = probe  # type: ignore[method-assign]


def _ced_decoder_window(vllm_config) -> int:
    """The CED decoder's prompt-tail window in tokens, or 0 without CED."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    v41 = extra.get("deepseek_v41") if isinstance(extra, dict) else None
    if not isinstance(v41, dict) or v41.get("execution") != "ced":
        return 0
    hf = vllm_config.model_config.hf_text_config
    return int(getattr(hf, "sliding_window", 0) or 0)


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
        logger.info(
            "SrptPrefillScheduler active (max_consecutive_holds=%d)",
            self.max_consecutive_holds,
        )
        # Decoder cadence (module docstring): K, the prompt-tail window, and
        # whether the current step caps prompt tails.
        self.ced_decoder_cadence = envs.VLLM_TPU_SRPT_CED_DECODER_CADENCE
        self.ced_window = _ced_decoder_window(self.vllm_config)
        self._cap_tails = False
        self._tail_capped: set[str] = set()
        self._cadence_steps = [0, 0]  # [capped steps, steps]
        if self.ced_decoder_cadence > 1 and self.ced_window > 0:
            _install_dp_step_probe()
            logger.info(
                "SrptPrefillScheduler CED decoder cadence %d (window %d)",
                self.ced_decoder_cadence,
                self.ced_window,
            )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        held: list[Request] = []
        target = None
        prefilling: list[Request] = []
        # Decided before the hold plan, which then sees the capped chunks.
        self._cap_tails = not throttle_prefills and self._caps_prompt_tails()
        self._tail_capped.clear()
        if not throttle_prefills and self.policy == SchedulingPolicy.FCFS:
            self._prune_hold_state()
            self._order_running()
            prefilling = [r for r in self.running if r.is_prefill_chunk]
            held, target = self._select_chunks_to_hold()

        held_ids = {r.request_id for r in held}
        self.running[:] = [r for r in self.running if r.request_id not in held_ids]
        self.max_num_running_reqs -= len(held)
        self.max_num_active_reqs -= len(held)
        self._tail_capped.clear()  # The hold plan may have recorded some.
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self.max_num_running_reqs += len(held)
            self.max_num_active_reqs += len(held)
            self.running.extend(held)
            self._cap_tails = False
        self._log_cadence()

        # One KV cache block of the main attention group; not self.block_size,
        # which for hybrid models is the LCM of all group block sizes and can
        # exceed a whole chunk.
        progress_tokens = self.cache_config.block_size
        for r in prefilling:
            if (
                output.num_scheduled_tokens.get(r.request_id, 0) >= progress_tokens
                or not r.is_prefill_chunk
                # A capped prompt tail waits for the decoder step by design.
                or r.request_id in self._tail_capped
            ):
                self._stalled_steps.pop(r.request_id, None)
            else:
                self._stalled_steps[r.request_id] = (
                    self._stalled_steps.get(r.request_id, 0) + 1
                )
        if target is not None:
            self._record_hold_outcome(target)
        return output

    def _caps_prompt_tails(self) -> bool:
        """Whether this step stops prompts ``ced_window`` tokens short.

        Every DP rank takes the same decision from the shared step counter;
        only the work check below is local. A rank that would leave budget
        unused by capping does not cap, and the decoder then runs this step.
        """
        self._read_cadence_file()
        k = self.ced_decoder_cadence
        if k <= 1 or self.ced_window <= 0:
            return False
        counter = _DP_STEP["counter"]
        step = counter if counter is not None else self.current_step + 1
        if step % k == 0:
            return False
        budget = self.max_num_scheduled_tokens
        running = sum(
            max(0, r.num_prompt_tokens - self.ced_window - r.num_computed_tokens)
            for r in self.running
            if r.is_prefill_chunk
        )
        if running >= budget:
            return True
        # Waiting prompts can fill the rest only if free KV blocks hold it.
        # Their prefix hits are not known yet, so this may overcount.
        free_tokens = (
            self.kv_cache_manager.block_pool.get_num_free_blocks()
            * self.cache_config.block_size
        )
        if free_tokens < budget - running:
            return False
        waiting = 0
        for r in chain(self.kv_holding_waiting, self.waiting):
            waiting += max(0, r.num_prompt_tokens - self.ced_window - r.num_computed_tokens)
            if running + waiting >= budget:
                return True
        return False

    def _read_cadence_file(self) -> None:
        """Take K from VLLM_TPU_SRPT_CED_DECODER_CADENCE_FILE, if set.

        Lets one running server alternate the cadence between measurement
        windows (an A/B on one warm server): every 64 steps the scheduler
        reads one integer from the file; a missing or unreadable file keeps
        the current K. Example: ``echo 4 > /tmp/cadence`` switches to K=4
        within 64 steps, ``echo 0 > /tmp/cadence`` switches it off.
        """
        path = envs.VLLM_TPU_SRPT_CED_DECODER_CADENCE_FILE
        if not path or self.ced_window <= 0 or self.current_step % 64:
            return
        try:
            with open(path) as f:
                k = int(f.read().strip() or 0)
        except (OSError, ValueError):
            return
        if k != self.ced_decoder_cadence:
            if k > 1:
                _install_dp_step_probe()
            logger.info(
                "SrptPrefillScheduler CED decoder cadence %d -> %d",
                self.ced_decoder_cadence,
                k,
            )
            self.ced_decoder_cadence = k

    def _reserve_prefill_lookahead(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        num_new_tokens = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )
        if not self._cap_tails or num_computed_tokens >= request.num_prompt_tokens:
            return num_new_tokens
        limit = max(0, request.num_prompt_tokens - self.ced_window - num_computed_tokens)
        if limit == 0 and request.status != RequestStatus.RUNNING:
            # A prompt being admitted whose uncached part is all tail: capping
            # it to 0 would stop upstream's WAITING pass for every request
            # behind it, so it runs now (and the decoder with it).
            return num_new_tokens
        if num_new_tokens > limit:
            self._tail_capped.add(request.request_id)
            return limit
        return num_new_tokens

    def _log_cadence(self) -> None:
        if self.ced_decoder_cadence <= 1 or self.ced_window <= 0:
            return
        self._cadence_steps[0] += bool(self._tail_capped)
        self._cadence_steps[1] += 1
        if self._cadence_steps[1] % 2000 == 0:
            logger.info(
                "SrptPrefillScheduler CED decoder cadence: %d of the last %d "
                "steps capped prompt tails",
                self._cadence_steps[0],
                self._cadence_steps[1],
            )
            self._cadence_steps = [0, 0]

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
        # Scheduler.schedule() (vLLM v0.31.0, scheduler.py ~L611-626). Re-sync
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
    ) -> tuple[dict[str, int], int]:
        """Tokens the RUNNING pass of Scheduler.schedule() would give ``reqs``
        and the budget it leaves for WAITING.

        Mirrors the per-request ``num_new_tokens`` math inline in that pass
        (vLLM v0.31.0, scheduler.py ~L628-722); re-sync on vLLM upgrades.
        Encoder, Mamba-alignment and KV-allocation limits are not modelled, so
        a misestimate only makes a hold miss, which the backoff absorbs.
        """
        next_step = self.current_step + 1
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        token_budget = self.max_num_scheduled_tokens
        input_budget = self.scheduler_config.max_num_batched_tokens
        alloc: dict[str, int] = {}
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
            n = self._reserve_prefill_lookahead(r, r.num_computed_tokens, n)
            if n <= 0:
                continue
            alloc[r.request_id] = n
            token_budget -= n
            input_budget -= n + draft_slots
        return alloc, min(token_budget, input_budget - draft_slots)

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
            alloc, left = self._plan_running(kept, lptt)
            need = min(target_remaining, lptt) if lptt > 0 else target_remaining
            if left >= need:
                break
            # Non-stalled prefill chunks sit last in `kept`, ordered by
            # remaining tokens, so this is the longest one.
            candidate = next(
                (
                    r
                    for r in reversed(kept)
                    if r.request_id in alloc
                    and r.is_prefill_chunk
                    and self._remaining(r) > target_remaining
                    and not self._is_stalled(r)
                ),
                None,
            )
            if candidate is None:
                break
            kept.remove(candidate)
            held.append(candidate)
        if not held or left <= 0:
            return [], None
        if not self._kv_fits_hold(
            kept, alloc, target, hit_blocks, hit_tokens, min(need, left)
        ):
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
            self._inflight_prefill_reserved_blocks() + self._spec_decode_step_blocks()
        )
        free = self.kv_cache_manager.block_pool.get_num_free_blocks()
        return free - reserved >= needed

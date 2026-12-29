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
one KV block of tokens in a step (or all the budget the step's decodes leave,
when that is less), whether it was held or crowded out by shorter prefills, is
stalled: it moves ahead of the other prefill chunks and is not held until it
gets a block. Decodes still go first, so a stalled chunk can still wait while
decodes fill the budget; such a step does not count.

Under KV pressure upstream preempts ``running[-1]``, which is the longest
non-stalled prefill chunk, so a long prompt can be preempted repeatedly.

Step budget by load (core/dp_load_budget.py), under EP-DP lockstep, where
one rank's prefill chunk sets every rank's step time: from a smoothed count of
running plus waiting requests over the DP group, both the token budget and the
input budget of a step are capped at a smaller size, so prompts are chunked
finer while many requests decode. The cap never goes below what the running
decodes need; with the FCFS policy decodes run before prefill chunks, so it
delays prompt tokens, never decodes. ``VLLM_TPU_SRPT_LOAD_BUDGET=0`` turns it
off. From the smoothed load ``VLLM_TPU_PREFIX_SWA_TAIL_MAX_LOAD`` on, the same
load also pauses the kept SWA tails of prefix hits (core/prefix_swa_tail.py),
and from ``VLLM_TPU_EVICT_DECODE_FIRST_MIN_LOAD`` on, a finished request's
cached output blocks are evicted before any prompt block
(core/decode_first_eviction.py). From ``VLLM_TPU_PREFIX_REFRESH_MIN_LOAD``
on, the cached prefix of every waiting request is kept at the most recently
used end of the free queue (core/waiting_prefix_refresh.py).

Pacing of long prompts, under the same lockstep: a long prompt's back-to-back
chunks make every decode in the DP group run at the chunk step's pace for the
whole prompt, which is what sets the slowest requests' inter-token latency.
While no load level caps the step and the smoothed load is at least
``VLLM_TPU_SRPT_PACE_MIN_LOAD``, a running prefill chunk with more than
``VLLM_TPU_SRPT_PACE_TOKENS`` prompt tokens left runs only on the DP group's
prefill-cadence steps (vLLM's ``prefill_schedule_interval``, which the TPU
platform sets to ``PACE_INTERVAL`` for this scheduler, the same steps on every
rank): on the other steps it is held like a hold-back above, so a long
prompt adds one chunk step every PACE_INTERVAL steps instead of a run of them,
and the paced chunks of different ranks share their steps. A
prompt's last ``VLLM_TPU_SRPT_PACE_TOKENS`` tokens and every shorter prompt
run on any step, so time to first token moves only for longer prompts. While
pacing is on, the cadence holds nothing else back, whatever interval was
given. A paced chunk keeps its KV blocks, so under KV pressure an
off-cadence step preempts the longest chunk still running instead.
With ``VLLM_TPU_SRPT_PACE_JOIN``, an off-cadence step that carries another
prompt's chunk anyway, on this rank or (by the load board) on another one,
runs the paced chunks too: that step is a chunk step for every decode
already, and a paced chunk adds far less to it than a step of its own. The
board tells a rank so when another rank's prompt has more chunks to come, or
when another rank scheduled the same step with a chunk just before it (a
one-chunk prompt included).

Select with ``--scheduler-cls``
``vllm_torchtpu.core.experimental.srpt_prefill_scheduler.SrptPrefillScheduler``.
"""

import time
from collections import Counter
from itertools import chain

from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import envs
from vllm_torchtpu.core import (
    decode_first_eviction,
    dp_load_budget,
    prefix_swa_tail,
    waiting_prefix_refresh,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

SCHEDULER_CLS = (
    "vllm_torchtpu.core.experimental.srpt_prefill_scheduler.SrptPrefillScheduler"
)


def load_levels_apply(vllm_config) -> bool:
    """Whether the scheduler picks its step budget from the load: EP-DP
    lockstep with every rank on one host (the shared load board), not off."""
    pc = vllm_config.parallel_config
    return (
        envs.VLLM_TPU_SRPT_LOAD_BUDGET
        and pc.data_parallel_size > 1
        and pc.enable_expert_parallel
        and pc.data_parallel_size_local == pc.data_parallel_size
    )


# The DP prefill cadence pacing runs on: paced chunks run every PACE_INTERVAL-th
# lockstep step. A short interval only stretches a long prompt's run of chunk
# steps over more decoding requests; a long one leaves it in the background of
# the decodes, and gives its chunks more steps to join another prompt's chunk
# instead of taking a step of their own. On DeepSeek-V4.1 AgentX (DP8, one
# 2x2x1 host) a replay of client concurrency 64 put p90 E2E latency / p90
# interactivity, against 12 (8 seeds), at 16: -1.0 / +0.5 %, 20: -0.75 /
# +1.0 %, 24: -0.75 / +1.3 %; at 20 paced chunks wait 28 % more steps and
# join another prompt's chunk 27 % more often.
PACE_INTERVAL = 20


def pacing_applies(vllm_config) -> bool:
    """Whether the scheduler paces long prompts on the DP prefill cadence."""
    return load_levels_apply(vllm_config) and envs.VLLM_TPU_SRPT_PACE_TOKENS > 0


def decode_rows(vllm_config) -> int:
    """Token slots one running request takes in a decode step."""
    spec = vllm_config.speculative_config
    if spec is None:
        return 1
    return 1 + spec.num_speculative_tokens + spec.max_num_new_slots_for_drafting


_MAX_BACKOFF_SHIFT = 6
_BUDGET_LOG_INTERVAL_S = 60.0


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
        self._load_budget = self._make_load_budget()
        # As the platform configures it (_configure_srpt_load_levels).
        self._pace_tokens = (
            envs.VLLM_TPU_SRPT_PACE_TOKENS
            if self._load_budget is not None
            and self.scheduler_config.enable_chunked_prefill
            else 0
        )
        self._pace_min_load = envs.VLLM_TPU_SRPT_PACE_MIN_LOAD
        self._pace_join = envs.VLLM_TPU_SRPT_PACE_JOIN
        # Steps that held a paced chunk, and off-cadence steps that ran one
        # beside another prompt's chunk, since the last log line.
        self._paced_steps = 0
        self._joined_steps = 0
        self._swa_tail_max_load = (
            envs.VLLM_TPU_PREFIX_SWA_TAIL_MAX_LOAD
            if self._load_budget is not None
            else 0.0
        )
        self._decode_first_min_load = (
            envs.VLLM_TPU_EVICT_DECODE_FIRST_MIN_LOAD
            if self._load_budget is not None and self.cache_config.enable_prefix_caching
            else 0.0
        )
        self._decode_first = False
        self._prefix_refresh_min_load = (
            envs.VLLM_TPU_PREFIX_REFRESH_MIN_LOAD
            if self._load_budget is not None and self.cache_config.enable_prefix_caching
            else 0.0
        )
        # Waiting request id -> monotonic time its cached prefix was last
        # refreshed; empty while the refresh is off.
        self._prefix_refreshed_at: dict[str, float] | None = None
        # Steps per token budget since the last log line.
        self._budget_steps: Counter[int] = Counter()
        self._budget_log_at = 0.0

    def _make_load_budget(self) -> dp_load_budget.LoadBudget | None:
        pc = self.vllm_config.parallel_config
        if not load_levels_apply(self.vllm_config):
            if (
                envs.VLLM_TPU_SRPT_LOAD_BUDGET
                and pc.data_parallel_size > 1
                and pc.enable_expert_parallel
            ):
                logger.warning(
                    "SrptPrefillScheduler: step budget by load is off: its load "
                    "board needs every DP rank on one host (%d of %d here)",
                    pc.data_parallel_size_local,
                    pc.data_parallel_size,
                )
            return None
        rank = pc.data_parallel_rank_local
        logger.info(
            "SrptPrefillScheduler: step budget by server-wide load %s "
            "(smoothed over %.0f s; DP rank %d of %d)",
            dp_load_budget.LEVELS,
            dp_load_budget.TAU_S,
            rank,
            pc.data_parallel_size,
        )
        return dp_load_budget.LoadBudget(
            rank, pc.data_parallel_size, dp_load_budget.block_path(pc)
        )

    def _publish_load(self) -> None:
        if self._load_budget is not None:
            self._load_budget.publish(*self.get_request_counts())

    def _step_budget(self) -> int | None:
        """The load-chosen cap on this step's token and input budgets, raised
        to what the running decodes need, so with the FCFS policy (decodes run
        first) none of them waits a step."""
        if self._load_budget is None:
            return None
        self._publish_load()
        budget = self._load_budget.budget()
        if budget is None or budget >= self.scheduler_config.max_num_batched_tokens:
            return None
        decodes = sum(1 for r in self.running if not r.is_prefill_chunk)
        return max(budget, decodes * decode_rows(self.vllm_config))

    def _gate_swa_tails(self) -> None:
        """Pause the kept SWA tails from the smoothed load
        VLLM_TPU_PREFIX_SWA_TAIL_MAX_LOAD on, and resume them once it falls
        below HYSTERESIS times that. Read after this step's budget() call."""
        limit = self._swa_tail_max_load
        if not limit:
            return
        assert self._load_budget is not None, "the gate reads the load board"
        load = self._load_budget.smoothed_load
        if load >= limit:
            paused = True
        elif load < dp_load_budget.HYSTERESIS * limit:
            paused = False
        else:
            return
        if prefix_swa_tail.pause(self.kv_cache_manager, paused):
            logger.info(
                "SrptPrefillScheduler: SWA tails %s at server-wide load %.1f "
                "(smoothed)",
                "paused" if paused else "resumed",
                load,
            )

    def _gate_decode_first(self) -> None:
        """Evict finished requests' output blocks first from the smoothed load
        VLLM_TPU_EVICT_DECODE_FIRST_MIN_LOAD on, until it falls below
        HYSTERESIS times that. Read after this step's budget() call."""
        limit = self._decode_first_min_load
        if not limit:
            return
        assert self._load_budget is not None, "the gate reads the load board"
        load = self._load_budget.smoothed_load
        if load >= limit:
            on = True
        elif load < dp_load_budget.HYSTERESIS * limit:
            on = False
        else:
            return
        if on != self._decode_first:
            self._decode_first = on
            logger.info(
                "SrptPrefillScheduler: output blocks evicted first %s at "
                "server-wide load %.1f (smoothed)",
                "from now" if on else "no more",
                load,
            )

    def _gate_prefix_refresh(self) -> None:
        """Keep waiting requests' cached prefixes recent from the smoothed load
        VLLM_TPU_PREFIX_REFRESH_MIN_LOAD on, until it falls below HYSTERESIS
        times that. Read after this step's budget() call."""
        limit = self._prefix_refresh_min_load
        if not limit:
            return
        assert self._load_budget is not None, "the gate reads the load board"
        load = self._load_budget.smoothed_load
        if load >= limit:
            on = True
        elif load < dp_load_budget.HYSTERESIS * limit:
            on = False
        else:
            return
        if on != (self._prefix_refreshed_at is not None):
            self._prefix_refreshed_at = {} if on else None
            logger.info(
                "SrptPrefillScheduler: waiting requests' cached prefixes kept "
                "recent %s at server-wide load %.1f (smoothed)",
                "from now" if on else "no more",
                load,
            )

    def _refresh_waiting_prefixes(self) -> None:
        """Move the cached prefix of each waiting request not refreshed in the
        last REFRESH_INTERVAL_S to the tail of the free queue. Looked up
        without the side effects of get_computed_blocks (SWA-tail adoption
        counts, KV cache events); runs after the step's admissions."""
        if self._prefix_refreshed_at is None:
            return
        now = time.monotonic()
        last = self._prefix_refreshed_at
        refreshed: dict[str, float] = {}
        manager = self.kv_cache_manager
        for request in chain(self.kv_holding_waiting, self.waiting):
            at = last.get(request.request_id)
            if at is not None and now - at < waiting_prefix_refresh.REFRESH_INTERVAL_S:
                refreshed[request.request_id] = at
                continue
            if (
                request.num_computed_tokens == 0
                and request.block_hashes
                and manager.prefix_cache_lookup_enabled(request)
            ):
                blocks = manager.coordinator.find_longest_cache_hit(
                    request.block_hashes, request.num_tokens - 1
                )[0]
                waiting_prefix_refresh.refresh(manager.block_pool, blocks)
            refreshed[request.request_id] = now
        self._prefix_refreshed_at = refreshed

    def _log_budget(self, tokens: int) -> None:
        self._budget_steps[tokens] += 1
        now = time.monotonic()
        if now < self._budget_log_at:
            return
        if self._budget_log_at:
            logger.info(
                "SrptPrefillScheduler: step budgets %s over the last %.0f s, "
                "server-wide load %.1f (smoothed), %d steps holding paced chunks, "
                "%d running them beside another prompt's chunk",
                dict(sorted(self._budget_steps.items())),
                _BUDGET_LOG_INTERVAL_S,
                self._load_budget.smoothed_load,
                self._paced_steps,
                self._joined_steps,
            )
        self._budget_steps.clear()
        self._paced_steps = 0
        self._joined_steps = 0
        self._budget_log_at = now + _BUDGET_LOG_INTERVAL_S

    def update_from_output(self, scheduler_output, model_runner_output):
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        # A rank whose requests just finished schedules no further steps.
        self._publish_load()
        return outputs

    def _free_blocks(self, request: Request):
        if not self._decode_first:
            super()._free_blocks(request)
            return
        output = decode_first_eviction.output_blocks(self.kv_cache_manager, request)
        super()._free_blocks(request)
        decode_first_eviction.evict_first(
            self.kv_cache_manager.coordinator.block_pool, output
        )

    def finish_requests(self, request_ids, finished_status):
        finished = super().finish_requests(request_ids, finished_status)
        self._publish_load()
        return finished

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        tokens = self.max_num_scheduled_tokens
        inputs = self.scheduler_config.max_num_batched_tokens
        budget = self._step_budget()
        self._gate_swa_tails()
        self._gate_decode_first()
        self._gate_prefix_refresh()
        pace = False
        if self._pace_tokens:
            # The cadence is pacing's (pacing_applies): an off-cadence step
            # holds paced chunks and nothing else.
            pace = (
                throttle_prefills
                and budget is None
                and self._load_budget.smoothed_load >= self._pace_min_load
            )
            throttle_prefills = False
        if budget is not None:
            self.max_num_scheduled_tokens = min(tokens, budget)
            self.scheduler_config.max_num_batched_tokens = min(inputs, budget)
        try:
            output = self._schedule(throttle_prefills, pace)
        finally:
            self.max_num_scheduled_tokens = tokens
            self.scheduler_config.max_num_batched_tokens = inputs
            if self._load_budget is not None:
                self._log_budget(min(inputs, budget) if budget is not None else inputs)
        if self._pace_tokens and self._pace_join:
            self._publish_prefill(output)
        self._refresh_waiting_prefixes()
        return output

    def _schedule(self, throttle_prefills: bool, pace: bool = False) -> SchedulerOutput:
        held: list[Request] = []
        target = None
        prefilling: list[Request] = []
        paced: list[Request] = []
        if not throttle_prefills and self.policy == SchedulingPolicy.FCFS:
            self._prune_hold_state()
            self._order_running()
            prefilling = [r for r in self.running if r.is_prefill_chunk]
            if pace:
                paced = [
                    r
                    for r in prefilling
                    if self._remaining(r) > self._pace_tokens
                    and not self._is_stalled(r)
                ]
                if paced and self._step_carries_prefill(prefilling, paced):
                    self._joined_steps += 1
                    paced = []
                self.running[:] = [r for r in self.running if r not in paced]
                self._paced_steps += bool(paced)
            held, target = self._select_chunks_to_hold(len(paced))
            held = paced + held

        decoding = [r.request_id for r in self.running if not r.is_prefill_chunk]
        held_ids = {r.request_id for r in held}
        self.running[:] = [r for r in self.running if r.request_id not in held_ids]
        self.max_num_running_reqs -= len(held)
        self.max_num_active_reqs -= len(held)
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self.max_num_running_reqs += len(held)
            self.max_num_active_reqs += len(held)
            self.running.extend(held)

        # One KV cache block of the main attention group; not self.block_size,
        # which for hybrid models is the LCM of all group block sizes and can
        # exceed a whole chunk. A step whose budget left after decodes is under
        # a block (a load-chosen budget can be one block) asks only for that.
        scheduled = output.num_scheduled_tokens
        progress_tokens = min(
            self.cache_config.block_size, self._prefill_room(scheduled, decoding)
        )
        for r in prefilling:
            if r in paced:
                continue
            if progress_tokens <= 0 and r.is_prefill_chunk:
                # Decodes took the whole step: no prefill could have run.
                continue
            if (
                scheduled.get(r.request_id, 0) >= progress_tokens
                or not r.is_prefill_chunk
            ):
                self._stalled_steps.pop(r.request_id, None)
            else:
                self._stalled_steps[r.request_id] = (
                    self._stalled_steps.get(r.request_id, 0) + 1
                )
        if target is not None:
            self._record_hold_outcome(target)
        return output

    def _step_carries_prefill(
        self, prefilling: list[Request], paced: list[Request]
    ) -> bool:
        """Whether an off-cadence step carries another prompt's chunk anyway:
        one running on this rank, or (load board) on another rank. Checked
        before the hold-back below, which may still hold this rank's chunk
        for a shorter waiting prompt; that prompt's chunk then runs instead."""
        if not self._pace_join:
            return False
        return len(prefilling) > len(paced) or self._load_budget.others_prefilling()

    def _publish_prefill(self, output: SchedulerOutput) -> None:
        """Mark on the load board whether this step carries an unpaced prompt
        chunk, and whether its prompt has more to come (so the next step
        carries one too). Paced prompts' chunks do not count: two ranks' paced
        chunks would otherwise keep each other running on every step."""
        prefilling = chunk = False
        for rid, n in output.num_scheduled_tokens.items():
            r = self.requests.get(rid)
            if (
                r is None
                or r.num_computed_tokens - n >= r.num_prompt_tokens
                or self._remaining(r) + n > self._pace_tokens
            ):
                continue
            chunk = True
            if r.is_prefill_chunk:
                prefilling = True
                break
        self._load_budget.publish_prefill(prefilling, chunk)

    def _prefill_room(self, scheduled: dict[str, int], decoding: list[str]) -> int:
        """Tokens one prefill chunk could get in a step after the decodes it
        scheduled, counted against both budgets as Scheduler.schedule() does
        (each scheduled request also takes its drafting slots of the input
        budget). Read while this step's budgets are in place."""
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        ran = [rid for rid in decoding if rid in scheduled]
        tokens = sum(scheduled[rid] for rid in ran)
        token_room = self.max_num_scheduled_tokens - tokens
        input_room = (
            self.scheduler_config.max_num_batched_tokens
            - tokens
            - (len(ran) + 1) * draft_slots
        )
        return min(token_room, input_room)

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

    def _select_chunks_to_hold(
        self, num_paced: int = 0
    ) -> tuple[list[Request], Request | None]:
        """Return ``(chunks_to_hold, target_waiting_request)``. ``num_paced``
        requests are already out of RUNNING for the step and keep their slots."""
        if not any(r.is_prefill_chunk for r in self.running):
            return [], None
        if (
            len(self.running) + num_paced + self.num_waiting_for_streaming_input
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

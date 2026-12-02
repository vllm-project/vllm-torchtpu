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
"""Prefix-aware admission scheduler for prefix-caching workloads.

Standard vLLM admits ready requests in FCFS order, which is oblivious to
whether a request's prompt prefix is already cached in HBM. In multi-turn
agentic workloads, admitting a long uncached prompt at queue[0] blocks ready
follow-up requests whose prefixes are already cached, and under high HBM
utilization can evict those cached prefixes before they are reused.

PrefixAwareScheduler inspects the ready queue within a lookahead window and
prioritizes requests with the fewest uncached prompt tokens. It modifies only
the admission ordering; memory management, eviction, and preemption policies
remain untouched.

With a CPU offload tier behind the HBM prefix cache (an offloading KV
connector), a session the HBM cache evicted is still cached: its prompt loads
from the tier asynchronously and needs little prefill compute. Ranked on HBM
residency alone it looks fully cold, so under a deep queue it waits behind
every warm request (an AgentX GLM-5.2 P/D replay measured ~33 s mean, ~75 s at
>= 15 queued, versus 1.8-5.8 s for warm requests). TPU_PREFIX_AWARE_TIER_WARMTH=1
also counts the whole chunks the tier holds right past the HBM hit as warm, so
such a request is ranked by the compute it actually needs.

With TPU_PREFIX_AWARE_MAX_LONG_RUNNING > 0, admission of waiting requests whose
uncached prompt tokens (including offload-tier warmth when
TPU_PREFIX_AWARE_TIER_WARMTH=1) exceed the long-prefill cutoff is capped so at
most TPU_PREFIX_AWARE_MAX_LONG_RUNNING long prefills hold long slots
concurrently. The cutoff defaults to ``long_prefill_token_threshold`` (or
``max_num_batched_tokens`` when unset) and can be overridden with
TPU_PREFIX_AWARE_LONG_TOKENS. A running long prefill releases its long slot
early once its remaining prompt tokens are at most the cutoff. Warm or short
turns are never held by this cap and bypass queued long prefills. When
TPU_PREFIX_AWARE_STEP_FILL is also enabled and an active long prefill drops
within the cutoff in this step with step budget still unused after running
requests and non-long waiting prompts, a waiting long prefill is admitted in
that same step to fill the tail budget.

Enable with:
    --scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler
    TPU_PREFIX_AWARE_MAX_LONG_RUNNING=1 (optional)
    TPU_PREFIX_AWARE_LONG_TOKENS=8192 (optional override; 0 derives from config)
    TPU_PREFIX_AWARE_STEP_FILL=1 (optional, with MAX_LONG_RUNNING)
"""

import time
from itertools import chain, islice
from typing import cast

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import envs
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

logger = init_logger("vllm." + __name__)

_LOG_EVERY = 1000

# Priority tiers: lower values admit earlier.
_TIER_PREEMPTED = 1
_TIER_NORMAL = 2

_ADMITTABLE_STATUSES = frozenset({RequestStatus.WAITING, RequestStatus.PREEMPTED})
_WithheldEntry = tuple[FCFSRequestQueue, dict[str, int], list[Request]]


class PrefixAwareScheduler(AsyncScheduler):
    """Admit ready requests prioritizing fewest uncached prompt tokens."""

    #: Lookahead window of ready requests to evaluate for cached prefix length.
    WINDOW = 64
    #: Seconds a request's offload-tier probe stays valid while its HBM hit
    #: does not change.
    TIER_PROBE_TTL_S = 1.0
    #: Requests whose HBM-uncached part is shorter than this many tier chunks
    #: are not probed: they already rank as warm.
    TIER_PROBE_MIN_CHUNKS = 2
    #: Maximum tier chunks probed per request (~256K tokens at 4096 tokens/chunk),
    #: bounding per-step store lookups on very long prompts.
    TIER_PROBE_MAX_CHUNKS = 64

    max_long_running = 0
    long_prefill_tokens = 0
    step_fill = False
    _step_fill_defer_long = False
    _step_warmth_cache: dict[str, tuple[int, int]] | None = None
    num_waiting_for_streaming_input = 0
    finished_recving_kv_req_ids: frozenset[str] | set[str] = frozenset()
    failed_recving_kv_req_ids: frozenset[str] | set[str] = frozenset()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._paw_n = 0
        self._paw_cold_tokens = 0
        self._paw_prompt_tokens = 0
        self._paw_scoring_broken = False
        self._init_tier_warmth(envs.TPU_PREFIX_AWARE_TIER_WARMTH)
        self._init_long_prefill_cap(
            envs.TPU_PREFIX_AWARE_MAX_LONG_RUNNING,
            envs.TPU_PREFIX_AWARE_LONG_TOKENS,
            envs.TPU_PREFIX_AWARE_STEP_FILL,
        )

        if self.max_long_running > 0 and self.policy != SchedulingPolicy.FCFS:
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_MAX_LONG_RUNNING needs the FCFS scheduling "
                "policy; use --scheduling-policy fcfs, or set "
                "TPU_PREFIX_AWARE_MAX_LONG_RUNNING=0."
            )

        logger.info(
            "PrefixAwareScheduler ACTIVE (window=%d, tier_warmth=%s, "
            "max_long_running=%s, step_fill=%s)",
            self.WINDOW,
            self._tier_warmth,
            "off"
            if self.max_long_running <= 0
            else f"{self.max_long_running} (> {self.long_prefill_tokens} tokens)",
            "on" if self.max_long_running > 0 and self.step_fill else "off",
        )

    def _init_tier_warmth(self, enabled: bool) -> None:
        self._tier_warmth = bool(enabled)
        self._tier_resolved = False
        self._tier_scheduler: TPURaidenOffloadingScheduler | None = None
        self._tier_probe_broken = False
        # request_id -> (probe time, HBM-hit tokens probed from, tier tokens)
        self._tier_cache: dict[str, tuple[float, int, int]] = {}
        self._paw_tier_tokens = 0

    def _init_long_prefill_cap(
        self, max_long_running: int, long_prefill_tokens: int, step_fill: bool
    ) -> None:
        self.max_long_running = max(int(max_long_running), 0)
        cfg_tokens = max(int(long_prefill_tokens), 0)
        sc = self.scheduler_config
        self.long_prefill_tokens = (
            cfg_tokens
            or max(sc.long_prefill_token_threshold, 0)
            or sc.max_num_batched_tokens
        )
        self.step_fill = bool(step_fill)
        self._step_fill_defer_long = False
        self._long_admitted: dict[str, int] = {}
        self._step_warmth_cache = None
        if self.max_long_running <= 0 and (self.step_fill or cfg_tokens > 0):
            logger.warning(
                "TPU_PREFIX_AWARE_MAX_LONG_RUNNING=0 disables the long-prefill "
                "cap; ignoring TPU_PREFIX_AWARE_STEP_FILL=%s and "
                "TPU_PREFIX_AWARE_LONG_TOKENS=%d.",
                self.step_fill,
                cfg_tokens,
            )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self.max_long_running <= 0:
            return super().schedule(throttle_prefills)
        withheld_queues: list[_WithheldEntry] = []
        orig_chunk = self.scheduler_config.long_prefill_token_threshold
        self._step_warmth_cache = {}
        try:
            withheld_queues = self._hold_excess_long_prompts(throttle_prefills)
            output = super().schedule(throttle_prefills)
        finally:
            self._step_warmth_cache = None
            self.scheduler_config.long_prefill_token_threshold = orig_chunk
            self._step_fill_defer_long = False
            for queue, orig_pos, withheld in withheld_queues:
                self._restore_withheld_requests(queue, orig_pos, withheld)
        self._note_admitted_long_prefills(output)
        return output

    def _note_admitted_long_prefills(self, output: SchedulerOutput) -> None:
        for new in output.scheduled_new_reqs:
            request = self.requests.get(new.req_id)
            if request is not None:
                self._long_admitted[new.req_id] = max(
                    request.num_prompt_tokens - new.num_computed_tokens, 0
                )
        cached = output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            if req_id in cached.resumed_req_ids:
                request = self.requests.get(req_id)
                if request is not None:
                    self._long_admitted[req_id] = max(
                        request.num_prompt_tokens - cached.num_computed_tokens[i], 0
                    )
        self._prune_stale_long_admitted()

    def _prune_stale_long_admitted(self) -> None:
        for req_id in list(self._long_admitted):
            req = self.requests.get(req_id)
            if req is None or req.status != RequestStatus.RUNNING:
                del self._long_admitted[req_id]

    def _is_admittable_waiting_request(self, request: Request) -> bool:
        """Whether ``Scheduler.schedule`` can admit ``request`` this step."""
        if request.num_stale_output_tokens > 0 and not request.drop_stale_output:
            return False
        if request.status in _ADMITTABLE_STATUSES:
            return True
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            return request.request_id in self.finished_recving_kv_req_ids
        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            so_req = request.structured_output_request
            return (
                so_req is not None
                and so_req.grammar is not None
                and not isinstance(so_req.grammar, Exception)
            )
        return False

    def _effective_computed_tokens(self, request: Request) -> int:
        """``request.num_computed_tokens`` after clamping a full-prompt remote
        KV hit to ``num_tokens - 1``, matching ``Scheduler.schedule``."""
        computed = request.num_computed_tokens
        if (
            computed >= request.num_tokens > 0
            and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and request.request_id in self.finished_recving_kv_req_ids
            and request.request_id not in self.failed_recving_kv_req_ids
        ):
            return request.num_tokens - 1
        return computed

    def _uncached_prompt_waiting_tokens(self, request: Request) -> int | None:
        """Uncached prompt tokens ``request`` needs at admission, or None when
        the waiting loop cannot admit it this step."""
        if not self._is_admittable_waiting_request(request):
            return None
        if request.num_computed_tokens > 0:
            computed = self._effective_computed_tokens(request)
            return max(request.num_prompt_tokens - computed, 0)
        return max(request.num_prompt_tokens - self._prefix_warmth(request), 0)

    def _is_long_waiting_prompt(self, request: Request) -> bool:
        uncached = self._uncached_prompt_waiting_tokens(request)
        return uncached is not None and uncached > self.long_prefill_tokens

    def _is_admitted_long_prefill(self, request: Request) -> bool:
        """Whether ``request`` is in prompt prefill and was admitted with more
        than ``long_prefill_tokens`` uncached prompt tokens."""
        if (
            not request.is_prefill_chunk
            or request.num_computed_tokens >= request.num_prompt_tokens
        ):
            return False
        admitted = self._long_admitted.get(request.request_id)
        if admitted is None:
            admitted = request.num_prompt_tokens - request.num_computed_tokens
        return admitted > self.long_prefill_tokens

    def _is_long_running_prefill(self, request: Request) -> bool:
        """Whether ``request`` still holds a long-prefill slot (>
        ``long_prefill_tokens`` prompt tokens remaining)."""
        return (
            request.is_prefill_chunk
            and request.num_prompt_tokens - request.num_computed_tokens
            > self.long_prefill_tokens
        )

    def _free_sequence_slots(self) -> int:
        return max(
            self.max_num_running_reqs
            - len(self.running)
            - self.num_waiting_for_streaming_input,
            0,
        )

    def _has_non_long_prefill_work(self) -> bool:
        for req in self.running:
            if not self._is_admitted_long_prefill(req):
                return True
        if self._free_sequence_slots() <= 0:
            return False
        for req in chain(self.skipped_waiting, self.waiting):
            uncached = self._uncached_prompt_waiting_tokens(req)
            if uncached is not None and uncached <= self.long_prefill_tokens:
                return True
        return False

    def _step_fill_slots(
        self, running_long: list[Request], defer_prefills: bool
    ) -> tuple[int, int]:
        """Return ``(extra_long_slots, rem_budget_before_shorts)`` when
        running long prefills release their slot this step and leave unused
        step budget after running requests and non-long waiting prompts."""
        if defer_prefills:
            return 0, 0
        free_slots = self._free_sequence_slots()
        if free_slots <= 0:
            return 0, 0

        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        token_budget = self.max_num_scheduled_tokens
        input_budget = self.scheduler_config.max_num_batched_tokens
        chunk_threshold = self.scheduler_config.long_prefill_token_threshold
        running_long_ids = {r.request_id for r in running_long}
        releasing_long = 0
        next_step = self.current_step + 1

        # Mirrors running-request budget math in vLLM v0.29.0 Scheduler.schedule
        # (vllm/v1/core/sched/scheduler.py). A dry run is required because
        # upstream keeps token_budget/input_budget local with no pre-waiting
        # hook, and withholding must run before super().schedule().
        for req in self.running:
            if token_budget <= 0 or input_budget <= draft_slots:
                break
            if (
                req.num_output_placeholders > 0
                and req.num_computed_tokens + 2 - req.num_output_placeholders
                >= req.num_prompt_tokens + req.max_tokens
            ):
                continue
            if next_step < req.next_decode_eligible_step:
                continue
            n = (
                req.num_tokens_with_spec
                + req.num_output_placeholders
                - req.num_computed_tokens
            )
            if 0 < chunk_threshold < n:
                n = chunk_threshold
            n = min(
                n,
                token_budget,
                input_budget - draft_slots,
                self.max_model_len
                - req.num_computed_tokens
                - self.num_sampled_tokens_per_step,
            )
            if self.need_mamba_block_aligned_split:
                n = self._mamba_block_aligned_split(req, n)
            n = super()._reserve_prefill_lookahead(req, req.num_computed_tokens, n)
            if n <= 0:
                continue
            token_budget -= n
            input_budget -= n + draft_slots
            if (
                req.request_id in running_long_ids
                and req.num_prompt_tokens - (req.num_computed_tokens + n)
                <= self.long_prefill_tokens
            ):
                releasing_long += 1

        vacated = self.max_long_running - (len(running_long) - releasing_long)
        if vacated <= 0 or token_budget <= 0 or input_budget <= draft_slots:
            return 0, 0

        rem_before_shorts = min(token_budget, input_budget - draft_slots)
        waiting_list = list(self.waiting)
        in_win = waiting_list[: self.WINDOW]
        past_win = waiting_list[self.WINDOW :]
        win_shorts = [
            (self._rank_and_warmth(q)[0], uncached)
            for q in in_win
            if (uncached := self._uncached_prompt_waiting_tokens(q)) is not None
            and uncached <= self.long_prefill_tokens
        ]
        win_shorts.sort(key=lambda item: item[0])
        ordered_shorts: list[int] = [
            u
            for q in self.skipped_waiting
            if (u := self._uncached_prompt_waiting_tokens(q)) is not None
            and u <= self.long_prefill_tokens
        ]
        ordered_shorts.extend(u for _, u in win_shorts)
        ordered_shorts.extend(
            u
            for q in past_win
            if (u := self._uncached_prompt_waiting_tokens(q)) is not None
            and u <= self.long_prefill_tokens
        )

        for uncached in ordered_shorts:
            req_tokens = max(uncached, 1)
            if 0 < chunk_threshold < req_tokens:
                req_tokens = chunk_threshold
            req_tokens = min(req_tokens, token_budget, input_budget - draft_slots)
            token_budget -= req_tokens
            input_budget -= req_tokens + draft_slots
            free_slots -= 1
            if token_budget <= 0 or input_budget <= draft_slots or free_slots <= 0:
                return 0, rem_before_shorts

        return min(vacated, free_slots), rem_before_shorts

    def _hold_excess_long_prompts(
        self, throttle_prefills: bool
    ) -> list[_WithheldEntry]:
        """Temporarily withhold waiting long prompts beyond the active
        ``max_long_running`` allowance for this step."""
        self._prune_stale_long_admitted()
        if self._pause_state != PauseState.UNPAUSED:
            return []

        # Matches vLLM v0.29.0 Scheduler.schedule (vllm/v1/core/sched/scheduler.py).
        defer_prefills = (
            throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)

        orig_chunk = self.scheduler_config.long_prefill_token_threshold
        if (
            0 < orig_chunk < self.max_num_scheduled_tokens
            and self.vllm_config.model_config.runner_type != "pooling"
            and not self._has_non_long_prefill_work()
        ):
            self.scheduler_config.long_prefill_token_threshold = max(
                orig_chunk, self.max_num_scheduled_tokens // self.max_long_running
            )

        running_long = [r for r in self.running if self._is_long_running_prefill(r)]
        allowed = max(self.max_long_running - len(running_long), 0)

        step_fill_only = False
        rem_before_shorts = 0
        if allowed == 0 and self.step_fill:
            extra, rem_before_shorts = self._step_fill_slots(
                running_long, defer_prefills
            )
            if extra > 0:
                allowed = extra
                step_fill_only = True
                self._step_fill_defer_long = True

        withheld_queues: list[_WithheldEntry] = []

        if isinstance(self.skipped_waiting, FCFSRequestQueue) and self.skipped_waiting:
            eff_chunk = (
                self.scheduler_config.long_prefill_token_threshold
                or self.max_num_scheduled_tokens
            )
            short_need_in_waiting = (
                sum(
                    min(max(u, 1), eff_chunk)
                    for q in self.waiting
                    if (u := self._uncached_prompt_waiting_tokens(q)) is not None
                    and u <= self.long_prefill_tokens
                )
                if step_fill_only
                else 0
            )
            withheld_skipped: list[Request] = []
            rem_budget = rem_before_shorts
            for req in self.skipped_waiting:
                uncached = self._uncached_prompt_waiting_tokens(req)
                if uncached is None:
                    continue
                if uncached > self.long_prefill_tokens:
                    starves_waiting_short = (
                        step_fill_only
                        and short_need_in_waiting > 0
                        and rem_budget - eff_chunk < short_need_in_waiting
                    )
                    if allowed > 0 and not starves_waiting_short:
                        allowed -= 1
                        rem_budget -= eff_chunk
                    else:
                        withheld_skipped.append(req)
                elif step_fill_only:
                    rem_budget -= min(max(uncached, 1), eff_chunk)
            if withheld_skipped:
                withheld_queues.append(
                    self._withhold_from_queue(self.skipped_waiting, withheld_skipped)
                )

        if isinstance(self.waiting, FCFSRequestQueue) and self.waiting:
            long_waiting = [r for r in self.waiting if self._is_long_waiting_prompt(r)]
            if len(long_waiting) > allowed:
                keep_ids: set[str] = set()
                if allowed > 0:
                    scored_win = sorted(
                        (self._rank_and_warmth(r)[0], r.request_id)
                        for r in islice(self.waiting, self.WINDOW)
                        if self._is_long_waiting_prompt(r)
                    )
                    keep_ids.update(rid for _, rid in scored_win[:allowed])
                    for req in long_waiting:
                        if len(keep_ids) >= allowed:
                            break
                        keep_ids.add(req.request_id)
                withheld_waiting = [
                    r for r in long_waiting if r.request_id not in keep_ids
                ]
                if withheld_waiting:
                    withheld_queues.append(
                        self._withhold_from_queue(self.waiting, withheld_waiting)
                    )

        return withheld_queues

    @staticmethod
    def _withhold_from_queue(
        queue: FCFSRequestQueue, withheld: list[Request]
    ) -> _WithheldEntry:
        orig_pos = {r.request_id: idx for idx, r in enumerate(queue)}
        queue.remove_requests(withheld)
        return queue, orig_pos, withheld

    @staticmethod
    def _restore_withheld_requests(
        queue: FCFSRequestQueue,
        orig_pos: dict[str, int],
        withheld: list[Request],
    ) -> None:
        """Merge ``withheld`` back into ``queue`` preserving exact original
        positions relative to surviving requests while keeping newly-prepended
        requests (such as preemptions during the step) at the head."""
        if not withheld:
            return
        merged = [r for r in queue if r.request_id not in orig_pos]
        survivors = [r for r in queue if r.request_id in orig_pos]
        i = j = 0
        while i < len(survivors) and j < len(withheld):
            if orig_pos[withheld[j].request_id] < orig_pos[survivors[i].request_id]:
                merged.append(withheld[j])
                j += 1
            else:
                merged.append(survivors[i])
                i += 1
        merged.extend(survivors[i:])
        merged.extend(withheld[j:])
        queue.clear()
        queue.extend(merged)

    def _offload_scheduler(self) -> TPURaidenOffloadingScheduler | None:
        """The Raiden offloading connector's scheduler side, or None.

        Looks through a multi-connector's children for a
        ``TPURaidenOffloadingScheduler`` instance.
        """
        if self._tier_resolved:
            return self._tier_scheduler
        self._tier_resolved = True
        connector = self.connector
        if connector is None:
            return None
        children = getattr(connector, "_connectors", None) or (connector,)
        for child in children:
            sched = getattr(child, "connector_scheduler", None)
            if isinstance(sched, TPURaidenOffloadingScheduler):
                self._tier_scheduler = sched
                break
        if self._tier_scheduler is None:
            logger.info(
                "PrefixAwareScheduler: no offloading connector; tier warmth is off."
            )
        return self._tier_scheduler

    def _tier_tokens(self, request: Request, hbm_tokens: int) -> int:
        """Prompt tokens right past the HBM hit that the offload tier can load.

        Counts the run of whole chunks the tier holds (or is storing) from the
        chunk that starts at the HBM hit, in the host pool or, when one is
        configured, the storage tier behind it. A hit ending inside a chunk gets
        nothing: tier loads start only from a chunk-aligned local hit (see
        ``_patch_vllm_offload_fine_prefix_alignment``).
        """
        if not self._tier_warmth or self._tier_probe_broken:
            return 0
        sched = self._offload_scheduler()
        if sched is None:
            return 0
        group_configs = sched.config.kv_group_configs
        if len(group_configs) != 1:
            return 0
        group = group_configs[0]
        chunk_tokens = int(group.tokens_per_chunk)
        hashes_per_chunk = int(group.hashes_per_chunk)
        if chunk_tokens <= 0 or hbm_tokens % chunk_tokens:
            return 0
        # A hit covers at most num_tokens - 1 tokens.
        max_chunks = max(request.num_tokens - 1, 0) // chunk_tokens
        first_chunk = hbm_tokens // chunk_tokens
        if max_chunks - first_chunk < self.TIER_PROBE_MIN_CHUNKS:
            return 0

        now = time.monotonic()
        cached = self._tier_cache.get(request.request_id)
        if (
            cached is not None
            and cached[1] == hbm_tokens
            and now - cached[0] < self.TIER_PROBE_TTL_S
        ):
            return cached[2]

        stop_chunk = min(max_chunks, first_chunk + self.TIER_PROBE_MAX_CHUNKS)
        try:
            block_hashes = request.block_hashes
            keys = []
            for chunk in range(first_chunk, stop_chunk):
                hash_idx = (chunk + 1) * hashes_per_chunk - 1
                if hash_idx >= len(block_hashes):
                    break
                keys.append(make_offload_key(block_hashes[hash_idx], group.group_idx))
            # One store call for the whole run: RaidenOffloadingManager's
            # probe counts the chunks the host pool or the storage tier holds
            # (or is still storing), never asks the global registry, and
            # neither pins, reorders nor stashes anything.
            chunks = sched._raiden_manager.probe_warm_chunks(keys) if keys else 0
        except Exception:
            self._tier_probe_broken = True
            logger.exception(
                "PrefixAwareScheduler: offload-tier probe failed; "
                "ranking on HBM residency only."
            )
            return 0

        if group.is_eagle_group:
            # OffloadingConnectorScheduler pops the trailing chunk of a flagged
            # drafter group's tier hit as a volatile draft tail (and drops a
            # one-chunk hit).
            chunks = max(chunks - 1, 0)

        tier_tokens = chunks * chunk_tokens
        self._tier_cache[request.request_id] = (now, hbm_tokens, tier_tokens)
        if len(self._tier_cache) > 8 * self.WINDOW:
            horizon = now - 10 * self.TIER_PROBE_TTL_S
            self._tier_cache = {
                rid: entry
                for rid, entry in self._tier_cache.items()
                if entry[0] >= horizon
            }
            while len(self._tier_cache) > 4 * self.WINDOW:
                self._tier_cache.pop(next(iter(self._tier_cache)))
        return tier_tokens

    def _prefix_warmth_and_tier(self, request: Request) -> tuple[int, int]:
        """Return ``(warmth_tokens, tier_tokens)`` of ``request``."""
        kvm = self.kv_cache_manager
        if not kvm.enable_caching or request.skip_reading_prefix_cache:
            return 0, 0
        if request.num_computed_tokens > 0:
            return request.num_computed_tokens, 0
        cache = self._step_warmth_cache
        if cache is not None and request.request_id in cache:
            return cache[request.request_id]
        try:
            result = kvm.coordinator.find_longest_cache_hit(
                request.block_hashes, max(request.num_tokens - 1, 0)
            )
            hbm_tokens = int(result[1])
        except Exception:
            if not self._paw_scoring_broken:
                self._paw_scoring_broken = True
                logger.exception(
                    "PrefixAwareScheduler: warmth scoring failed; falling back to FCFS."
                )
            return 0, 0
        tier_tokens = self._tier_tokens(request, hbm_tokens)
        warmth = (hbm_tokens + tier_tokens, tier_tokens)
        if cache is not None:
            cache[request.request_id] = warmth
        return warmth

    def _prefix_warmth(self, request: Request) -> int:
        """Prompt tokens of ``request`` resident in the KV cache."""
        return self._prefix_warmth_and_tier(request)[0]

    def _rank_and_warmth(
        self, request: Request
    ) -> tuple[tuple[int, float, float], int, int]:
        """Return ``(sort_key, warmth, tier_tokens)``. Lower sort_key admits first."""
        warmth, tier_tokens = self._prefix_warmth_and_tier(request)
        cold_tokens = float(request.num_tokens - warmth)
        tier = _TIER_PREEMPTED if request.num_preemptions > 0 else _TIER_NORMAL
        return (tier, cold_tokens, request.arrival_time), warmth, tier_tokens

    def _select_waiting_queue_for_scheduling(self) -> RequestQueue | None:
        queue = super()._select_waiting_queue_for_scheduling()
        if queue is not None:
            self._promote_warmest(queue)
        return queue

    def _promote_warmest(self, queue: RequestQueue) -> None:
        """Promote the request with the fewest uncached tokens within WINDOW."""
        if self.policy != SchedulingPolicy.FCFS or len(queue) < 2:
            return

        window = list(islice(queue, self.WINDOW))
        head = window[0]
        scored = [(self._rank_and_warmth(r), r) for r in window]
        if self._step_fill_defer_long:

            def _eff_key(
                item: tuple[tuple[tuple[int, float, float], int, int], Request],
            ):
                rank = item[0][0]
                is_long = int(self._is_long_waiting_prompt(item[1]))
                return (is_long, rank)

            (best_rank, best_warmth, best_tier_tokens), best = min(scored, key=_eff_key)
            head_key = _eff_key(scored[0])
            best_key = _eff_key(((best_rank, best_warmth, best_tier_tokens), best))
            promote = best is not head and best_key < head_key
        else:
            (best_rank, best_warmth, best_tier_tokens), best = min(
                scored, key=lambda t: t[0][0]
            )
            promote = best is not head and best_rank < scored[0][0][0]

        if promote:
            # Only FCFS reaches here (see the early return above).
            cast(FCFSRequestQueue, queue).remove(best)
            queue.prepend_request(best)

        self._paw_n += 1
        self._paw_cold_tokens += max(best.num_tokens - best_warmth, 0)
        self._paw_prompt_tokens += best.num_tokens
        self._paw_tier_tokens += best_tier_tokens

        if self._paw_n % _LOG_EVERY == 0:
            logger.info(
                "warmest-first: n=%d mean_cold_tokens=%.0f "
                "cold_frac=%.3f tier_frac=%.3f queue_depth=%d",
                self._paw_n,
                self._paw_cold_tokens / self._paw_n,
                self._paw_cold_tokens / max(self._paw_prompt_tokens, 1),
                self._paw_tier_tokens / max(self._paw_prompt_tokens, 1),
                len(queue),
            )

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

vLLM looks up the prefix cache only when it admits a request. Two requests
with the same long prompt admitted a step apart therefore compute the same
chunks side by side: each step the first one caches its chunk, and the second,
which may not read a block hashed in the same step, computes the same
positions again. With VLLM_TPU_FOLLOW_SHARED_PREFIX set, a
running prefill whose whole next chunk is already in the prefix cache gets no
tokens that step and its budget goes to others. Once the cached prefix stops
growing during a step, the request is preempted and admitted again, so it
takes the cached tokens through the normal admission path, which skips blocks
hashed in the same step. A cached block holds the same KV the request would
compute, so every token stays the same.

A long prompt in mid-prefill counts as running, and vLLM schedules running
requests before waiting ones, so its chunks fill the step and a short waiting
prompt gets no tokens until that prefill ends. With
TPU_PREFIX_AWARE_SHORT_PROMPTS=first, each step first reserves budget for
short waiting prompts (in the same fewest-uncached-first order, while they
fit the step and a free sequence slot) and for running prefills of such
prompts, and caps the chunks of running longer prefills at the budget left.
The step budget, the chunk limit and every request's tokens stay the same;
only the order of prompt chunks changes.

A prompt is short when its uncached tokens fit in step // chunk full steps
(_short_prompt_limit says what this bounds and how it was set). The oldest
running long prefill keeps its full chunk, so a lone long prompt is never
slowed down and short prompts take tokens only from later long prefills;
capping every long prefill keeps long prompts in flight longer, and short
prompts then meet more of them. ShortPrefillFirstScheduler is the standalone
form of this (core/short_prompts_first.py says when to use which).

A waiting prompt whose first uncached block is a block a running prefill has
not cached yet would compute that shared prefix a second time. With
TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX set, such a prompt, short or long, waits
until the running prefill has cached the block, and with short prompts first
that prefill keeps its full chunk.

With TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK set, the oldest running long
prefill keeps its full chunk only while no short prompt waits or is in
prefill. Short prompts that run one after another behind each other then
share the step instead of each getting only the tokens the oldest long
prefill leaves: short prompts' chunks first, then every running long prefill
in admission order. A prefill a held prompt waits for still keeps its full
chunk. With no short prompt in the system, a lone long prompt is not slowed
down.

With TPU_PREFIX_AWARE_SHORT_PROMPTS=first-short-step, a step that starts a
short waiting prompt beside a running long prefill holds fewer tokens: short
prompts' chunks first, then running long prefills in admission order; in such
a step neither the oldest long prefill nor a prefill a held prompt waits for
keeps its full chunk, so a lone long prompt is slowed down too. A step's time
grows with its tokens, so the smaller step reaches the short prompt's first
token sooner. Its size is the smallest compiled step size
(compilation_config.compile_sizes) that holds one full chunk
(long_prefill_token_threshold) and is smaller than the full step, so a short
prompt's first chunk fits and the step pads to no larger size. The chunk limit
and every request's tokens stay the same; only the order and grouping of
prompt chunks change.

With TPU_PREFIX_AWARE_MAX_LONG_RUNNING > 0, admission of waiting requests whose
uncached prompt tokens (including offload-tier warmth when
TPU_PREFIX_AWARE_TIER_WARMTH=1) exceed TPU_PREFIX_AWARE_LONG_TOKENS is capped
so at most TPU_PREFIX_AWARE_MAX_LONG_RUNNING long prefills hold long slots
concurrently. A running long prefill releases its long slot early once its
remaining prompt tokens are at most TPU_PREFIX_AWARE_LONG_TOKENS. Warm or short
turns (at most TPU_PREFIX_AWARE_LONG_TOKENS uncached tokens) are never held by
this cap and bypass queued long prefills. When TPU_PREFIX_AWARE_STEP_FILL is
also enabled and an active long prefill drops within TPU_PREFIX_AWARE_LONG_TOKENS
remaining tokens in this step with step token budget still unused after running
requests and short waiting prompts, the next waiting long prefill is admitted in
that same step to fill the tail budget.

Enable with:
    --scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler
    VLLM_TPU_FOLLOW_SHARED_PREFIX=1 (optional)
    TPU_PREFIX_AWARE_SHORT_PROMPTS=first or first-short-step (optional)
    TPU_PREFIX_AWARE_SHORT_TOKENS=2048 (optional, with short prompts)
    TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX=1 (optional)
    TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK=1 (optional, with short prompts)
    TPU_PREFIX_AWARE_MAX_LONG_RUNNING=1 (optional)
    TPU_PREFIX_AWARE_LONG_TOKENS=8192 (optional, with MAX_LONG_RUNNING)
    TPU_PREFIX_AWARE_STEP_FILL=1 (optional, with MAX_LONG_RUNNING)
"""

import enum
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain, islice
from typing import cast

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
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
from vllm_torchtpu.block_pool_marks import BLOCKS_HASHED_THIS_STEP
from vllm_torchtpu.core.short_prompts_first import (
    ADMITTABLE_STATUSES,
    ShortPromptsFirstScheduler,
    fit_short_prompts,
)
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

logger = init_logger("vllm." + __name__)

_LOG_EVERY = 1000
# Shortest time between two logs of the follow-shared-prefix totals.
_FOLLOW_STATS_INTERVAL_S = 30.0

# Priority tiers: lower values admit earlier.
_TIER_PREEMPTED = 1
_TIER_NORMAL = 2


def _max_long_running_override() -> int | None:
    """XCLIMB_PREFIX_AWARE_MAX_LONG_RUNNING (None when unset or empty):
    host-only override of TPU_PREFIX_AWARE_MAX_LONG_RUNNING so high-concurrency
    prefill legs can tune concurrent long prefills while sharing compile caches."""
    raw = os.getenv("XCLIMB_PREFIX_AWARE_MAX_LONG_RUNNING", "").strip()
    return max(0, int(raw)) if raw else None


class ShortPrompts(enum.StrEnum):
    """TPU_PREFIX_AWARE_SHORT_PROMPTS: how PrefixAwareScheduler serves short
    prompts beside running long prefills."""

    OFF = "off"
    FIRST = "first"
    FIRST_SHORT_STEP = "first-short-step"


@dataclass
class _Follower:
    """A running prefill that waits while another request caches its chunks."""

    cached_at_step_start: int | None = None


@dataclass
class _Rejoin:
    """A follower preempted to take its cached prefix at admission."""

    computed_tokens: int
    ahead: frozenset[str]
    hit_tokens: int = 0
    followed_steps: int = 0


class PrefixAwareScheduler(ShortPromptsFirstScheduler):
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
    #: bounding per-step store lookups on very long prompts. Overridden by
    #: TPU_PREFIX_AWARE_TIER_PROBE_MAX_CHUNKS.
    TIER_PROBE_MAX_CHUNKS = 64
    #: Seconds a request may wait before it is admitted ahead of warmer
    #: requests, oldest first; 0 turns aging off. Overridden by
    #: TPU_PREFIX_AWARE_MAX_WAIT_S.
    MAX_WAIT_S = 0.0
    _paw_aged = 0
    max_long_running = 0
    long_prefill_tokens = 8192
    step_fill = False
    _step_fill_defer_long = False
    _step_warmth_cache: dict[str, tuple[int, int]] | None = None
    _offload_keys_cache: dict[str, tuple[int, int, int, int, list[bytes]]] | None = None
    finished_recving_kv_req_ids: frozenset[str] | set[str] = frozenset()
    failed_recving_kv_req_ids: frozenset[str] | set[str] = frozenset()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._paw_n = 0
        self._paw_cold_tokens = 0
        self._paw_prompt_tokens = 0
        self._paw_scoring_broken = False
        self._step_warmth_cache = None
        self._offload_keys_cache = {}
        self._init_tier_warmth(envs.TPU_PREFIX_AWARE_TIER_WARMTH)
        self.TIER_PROBE_MAX_CHUNKS = envs.TPU_PREFIX_AWARE_TIER_PROBE_MAX_CHUNKS
        self._init_aging(envs.TPU_PREFIX_AWARE_MAX_WAIT_S)

        self.follow_shared_prefix = envs.VLLM_TPU_FOLLOW_SHARED_PREFIX
        self._followers: dict[str, _Follower] = {}
        self._followed_steps: dict[str, int] = {}
        self._rejoins: dict[str, _Rejoin] = {}
        self._num_followed_steps = 0
        self._num_rejoins = 0
        self._num_followed_tokens = 0
        self._follow_stats_logged_at: float | None = None

        short_prompts = ShortPrompts(envs.TPU_PREFIX_AWARE_SHORT_PROMPTS)
        if short_prompts == ShortPrompts.OFF:
            self.short_prompt_tokens = None
        elif envs.TPU_PREFIX_AWARE_SHORT_TOKENS > 0:
            self.short_prompt_tokens = envs.TPU_PREFIX_AWARE_SHORT_TOKENS
        else:
            self.short_prompt_tokens = self._short_prompt_limit()
        self._uncached_admitted: dict[str, int] = {}
        self._long_admitted: dict[str, int] = {}
        self.hold_shared_prefix = envs.TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX
        self.short_step_tokens = (
            self._smallest_step_below_the_full_step()
            if short_prompts == ShortPrompts.FIRST_SHORT_STEP
            else None
        )
        self._short_step = False
        self._skip_short_prompts = False
        self._carriers: set[str] = set()
        self._held_last_step: set[str] = set()
        self.shorts_take_oldest_chunk = envs.TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK
        self._short_prompts_present = False
        max_long_override = _max_long_running_override()
        self.max_long_running = (
            envs.TPU_PREFIX_AWARE_MAX_LONG_RUNNING
            if max_long_override is None
            else max_long_override
        )
        self.long_prefill_tokens = envs.TPU_PREFIX_AWARE_LONG_TOKENS
        self.step_fill = envs.TPU_PREFIX_AWARE_STEP_FILL
        self._step_fill_defer_long = False

        if self.shorts_take_oldest_chunk and self.short_prompt_tokens is None:
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK needs short prompts "
                "first; set TPU_PREFIX_AWARE_SHORT_PROMPTS or unset it."
            )

        if self.policy != SchedulingPolicy.FCFS and (
            self.short_prompt_tokens is not None
            or self.hold_shared_prefix
            or self.max_long_running > 0
        ):
            raise NotImplementedError(
                "Short prompts first, the shared-prefix hold, and the running "
                "long-prefill cap need the FCFS scheduling policy; use "
                "--scheduling-policy fcfs, or turn off "
                "TPU_PREFIX_AWARE_SHORT_PROMPTS, "
                "TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX, and "
                "TPU_PREFIX_AWARE_MAX_LONG_RUNNING."
            )
        if self.hold_shared_prefix and not self.kv_cache_manager.enable_caching:
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX needs prefix caching; use "
                "--enable-prefix-caching or unset it."
            )

        logger.info(
            "PrefixAwareScheduler ACTIVE (window=%d, tier_warmth=%s, "
            "follow shared prefix: %s, short prompts first: %s; "
            "hold shared prefix: %s; short step: %s; "
            "short prompts take the oldest long chunk: %s; "
            "max long running: %s; step fill: %s)",
            self.WINDOW,
            self._tier_warmth,
            "on" if self.follow_shared_prefix else "off",
            "off"
            if self.short_prompt_tokens is None
            else f"at most {self.short_prompt_tokens} uncached tokens",
            "on" if self.hold_shared_prefix else "off",
            "off"
            if self.short_step_tokens is None
            else f"{self.short_step_tokens} tokens",
            "on" if self.shorts_take_oldest_chunk else "off",
            "off"
            if self.max_long_running <= 0
            else f"{self.max_long_running} (> {self.long_prefill_tokens} tokens)",
            "on" if self.step_fill else "off",
        )

    def _short_prompt_limit(self) -> int:
        """Uncached tokens up to which a waiting prompt is short: step // chunk
        full steps of tokens (8,192 at a 4,096-token step and 2,048-token
        chunks).

        A short prompt computes one chunk per step like any prompt, and in
        each of its steps it takes up to one chunk from the long prefills
        after the oldest. One short prompt holds them back by at most
        (step // chunk) ** 2 steps; short prompts that keep arriving can hold
        them back longer. The limit trades that delay against the short
        prompts' first-token time. It scales with the step and chunk sizes;
        the factor is tuned, on an agent workload of 1k to over 100k-token
        prompts at 32 concurrent requests, where 8,192 tokens gave a lower
        TTFT p90 than 4,096 or 16,384. Re-tune it when the prompt-length mix
        changes. The oldest long prefill keeps its chunk and short prompts
        take tokens from the others, so a step must hold 2 chunks or more.
        """
        step = self.max_num_scheduled_tokens
        chunk = self.scheduler_config.long_prefill_token_threshold
        if not 0 < chunk <= step // 2:
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_SHORT_PROMPTS needs a step of 2 chunks or "
                "more; set --long-prefill-token-threshold between 1 and half "
                f"of the {step}-token step."
            )
        return step // chunk * step

    def _smallest_step_below_the_full_step(self) -> int:
        """The smallest compiled step size that holds one full chunk and is
        smaller than the full step."""
        step = self.max_num_scheduled_tokens
        chunk = self.scheduler_config.long_prefill_token_threshold
        compile_sizes = self.vllm_config.compilation_config.compile_sizes
        assert compile_sizes is not None, "the TPU platform sets compile_sizes"
        sizes = [int(size) for size in compile_sizes if chunk <= int(size) < step]
        if not sizes:
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_SHORT_PROMPTS=first-short-step needs a "
                f"compiled step size of at least the {chunk}-token chunk and "
                f"below the {step}-token step; add one to compile_sizes or use "
                "TPU_PREFIX_AWARE_SHORT_PROMPTS=first."
            )
        return min(sizes)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self._forget_blocks_hashed_last_step()
        if self.follow_shared_prefix:
            self._update_followers()
        self._step_warmth_cache = {}
        held: list[Request] = []
        withheld_queues: list[
            tuple[FCFSRequestQueue, dict[str, int], list[Request]]
        ] = []
        orig_chunk = self.scheduler_config.long_prefill_token_threshold
        try:
            if self.hold_shared_prefix:
                held = self._hold_prompts_behind_running_prefixes()
            if self.max_long_running > 0:
                withheld_queues = self._hold_excess_long_prompts(throttle_prefills)
            if self.short_prompt_tokens is not None:
                output = self._schedule_short_prompts_first(throttle_prefills)
            else:
                self._step_warmth_cache = None
                # vLLM 0.34 calls no waiting-queue hook while it admits, so
                # the warmest-first promotion runs once here, per step.
                self._select_waiting_queue_for_scheduling()
                output = super().schedule(throttle_prefills)
        finally:
            self._step_warmth_cache = None
            self.scheduler_config.long_prefill_token_threshold = orig_chunk
            self._step_fill_defer_long = False
            if self._carriers:
                self._carriers.clear()
            for queue, orig_pos, withheld in withheld_queues:
                self._restore_withheld_requests(queue, orig_pos, withheld)
            for request in reversed(held):
                self.waiting.prepend_request(request)
        if self.short_prompt_tokens is not None or self.max_long_running > 0:
            self._note_admitted_prompts(output)
        elif self.hold_shared_prefix:
            self._forget_requests_that_left_waiting()
        if self.follow_shared_prefix:
            self._restore_rejoined_places()
        return output

    def _forget_blocks_hashed_last_step(self) -> None:
        """Let this step's lookups hit the blocks the last step hashed.

        The forward of the last step writes them before this step's forward
        runs. Scheduler.schedule forgets them the same way, but the hold and
        the short-prompt lookups run before it and would count them as
        misses.
        """
        pool_state = self.kv_cache_manager.block_pool.__dict__
        hashed_last_step = pool_state.get(BLOCKS_HASHED_THIS_STEP)
        if hashed_last_step:
            hashed_last_step.clear()

    def _compute_short_prompt_reservation(
        self, apply_short_step: bool
    ) -> tuple[bool, bool, int, int]:
        """Compute ``(short_step, short_prompts_present, reserved, free_tokens)``
        evaluating waiting short chunks at most once."""
        if self._pause_state != PauseState.UNPAUSED:
            return False, False, 0, 0
        prefills = [r for r in self.running if r.is_prefill_chunk]
        if not prefills or all(self._is_short_prompt(r) for r in prefills):
            return False, False, 0, 0
        decode_tokens = self._decode_tokens()
        free_slots = self._free_sequence_slots()
        short_prefill_tokens = self._short_prefill_chunks(prefills)
        short_chunks: list[int] | None = None

        def _waiting_chunks() -> list[int]:
            nonlocal short_chunks
            if short_chunks is None:
                short_chunks = self._short_waiting_chunks()
            return short_chunks

        short_step = False
        if self.short_step_tokens is not None and decode_tokens == 0 and free_slots > 0:
            _, started = fit_short_prompts(
                ((None, chunk) for chunk in _waiting_chunks()),
                short_prefill_tokens,
                self.short_step_tokens,
                free_slots,
            )
            short_step = bool(started)

        step_tokens = (
            self.short_step_tokens
            if (apply_short_step and short_step and self.short_step_tokens is not None)
            else self.max_num_scheduled_tokens
        )
        short_present = False
        if self.shorts_take_oldest_chunk:
            short_present = short_prefill_tokens > 0 or any(
                self._is_short_prompt(r) for r in prefills
            )
            if not short_present and free_slots > 0:
                short_present = bool(_waiting_chunks())

        prev_step = self._short_step
        prev_present = self._short_prompts_present
        try:
            if apply_short_step:
                self._short_step = short_step
            self._short_prompts_present = short_present
            full_chunk = self._full_chunk_tokens()
        finally:
            self._short_step = prev_step
            self._short_prompts_present = prev_present

        free_tokens = step_tokens - decode_tokens - full_chunk
        if free_tokens <= 0:
            return short_step, short_present, 0, free_tokens
        if free_slots > 0:
            reserved_raw, _ = fit_short_prompts(
                ((None, chunk) for chunk in _waiting_chunks()),
                short_prefill_tokens,
                free_tokens,
                free_slots,
            )
        else:
            reserved_raw = short_prefill_tokens
        return (
            short_step,
            short_present,
            min(reserved_raw, free_tokens),
            free_tokens,
        )

    def _schedule_short_prompts_first(self, throttle_prefills: bool) -> SchedulerOutput:
        full_step = self.max_num_scheduled_tokens
        reserved = 0
        free_tokens = 0
        if not self._skip_short_prompts:
            (
                self._short_step,
                self._short_prompts_present,
                reserved,
                free_tokens,
            ) = self._compute_short_prompt_reservation(apply_short_step=True)
            if self._short_step:
                assert self.short_step_tokens is not None
                self.max_num_scheduled_tokens = self.short_step_tokens
        if reserved:
            self._running_prefill_budget = max(free_tokens - reserved, 0)
        prev_remote_kv_ids = (
            {
                r.request_id
                for r in self.skipped_waiting
                if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            }
            if reserved and self.skipped_waiting
            else set()
        )
        self._step_warmth_cache = None
        # The warmest-first promotion, as on the path above (vLLM 0.34 calls
        # no waiting-queue hook while it admits).
        self._select_waiting_queue_for_scheduling()
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = full_step
            self._short_step = False
            self._short_prompts_present = False
            self._running_prefill_budget = None
        # A reservation that scheduled nothing (the short prompts got no KV
        # blocks) would cap the running long prefills again next step, and a
        # prefill capped at 0 never reaches allocate_slots, so nothing is
        # preempted or freed: every step would schedule nothing. The next step
        # reserves nothing and keeps the full step. Starting an async KV load
        # (WAITING_FOR_REMOTE_KVS) did allocate blocks and pop the request out
        # of waiting, so it must not disable short-prompt reservation next step.
        started_async_kv_load = bool(reserved) and any(
            r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and r.request_id not in prev_remote_kv_ids
            for r in self.skipped_waiting
        )
        self._skip_short_prompts = (
            bool(reserved)
            and output.total_num_scheduled_tokens == 0
            and not started_async_kv_load
        )
        return output

    def _any_short_waiting_prompt(self) -> bool:
        limit = self.short_prompt_tokens
        assert limit is not None
        for request in chain(self.skipped_waiting, islice(self.waiting, self.WINDOW)):
            uncached = self._uncached_waiting_tokens(request)
            if uncached is not None and 0 < uncached <= limit:
                return True
        return False

    def _has_short_prompts(self) -> bool:
        """Whether a short prompt is in prefill, or waits with a sequence slot
        free to start it."""
        if self._pause_state != PauseState.UNPAUSED:
            return False
        if any(r.is_prefill_chunk and self._is_short_prompt(r) for r in self.running):
            return True
        return self._free_sequence_slots() > 0 and self._any_short_waiting_prompt()

    def _starts_short_step(self) -> bool:
        """Whether this step holds at most the short step's tokens: a long
        prefill is running and a short waiting prompt's first chunk fits in
        the short step beside the chunks of running short prefills."""
        if (
            self.short_step_tokens is None
            or self._pause_state != PauseState.UNPAUSED
            or self._decode_tokens() > 0
        ):
            return False
        free_slots = self._free_sequence_slots()
        if free_slots <= 0:
            return False
        prefills = [r for r in self.running if r.is_prefill_chunk]
        if all(self._is_short_prompt(r) for r in prefills):
            return False
        _, started = fit_short_prompts(
            ((None, chunk) for chunk in self._short_waiting_chunks()),
            self._short_prefill_chunks(prefills),
            self.short_step_tokens,
            free_slots,
        )
        return bool(started)

    def _hold_prompts_behind_running_prefixes(self) -> list[Request]:
        """Take out of the waiting queue, for this step, every prompt whose
        first uncached block a running prefill has still to compute, and mark
        those prefills as carriers.

        A prompt the hold lets go loses the cache hit looked up while it was
        held, so the short-prompt count looks it up again with the blocks the
        prefill has cached since."""
        held = self._held_prompts()
        if not held and not self._held_last_step:
            return held
        held_ids = {request.request_id for request in held}
        step_cache = self._step_warmth_cache
        for request_id in self._held_last_step - held_ids:
            self._uncached_by_request.pop(request_id, None)
            if step_cache is not None:
                step_cache.pop(request_id, None)
        self._held_last_step = held_ids
        if held:
            waiting = self.waiting
            assert isinstance(waiting, FCFSRequestQueue)
            waiting.remove_requests(held)
        return held

    def _held_prompts(self) -> list[Request]:
        if self._pause_state != PauseState.UNPAUSED or not self.waiting:
            return []
        prefills = [r for r in self.running if r.is_prefill_chunk]
        if not prefills:
            return []
        if (
            type(self)._carrier_of is PrefixAwareScheduler._carrier_of
            and "_carrier_of" not in self.__dict__
            and type(self)._uncached_once is ShortPromptsFirstScheduler._uncached_once
            and "_uncached_once" not in self.__dict__
        ):
            block_size = self.hash_block_size
            prefill_meta = [
                (
                    p.request_id,
                    p.num_computed_tokens // block_size,
                    p.block_hashes,
                    len(p.block_hashes),
                )
                for p in prefills
            ]
            waiting_status = RequestStatus.WAITING
            uncached_by_req = self._uncached_by_request
            carriers = self._carriers
            held: list[Request] = []
            for request in islice(self.waiting, self.WINDOW):
                if (
                    request.status != waiting_status
                    or request.num_computed_tokens > 0
                    or request.skip_reading_prefix_cache
                ):
                    continue
                num_tokens = request.num_tokens
                req_id = request.request_id
                uncached = uncached_by_req.get(req_id)
                if uncached is None:
                    uncached = self._look_up_uncached(request)
                    uncached_by_req[req_id] = uncached
                cached = (num_tokens - uncached) // block_size
                readable = (num_tokens - 1) // block_size
                req_hashes = request.block_hashes
                for p_id, p_idx, p_hashes, p_len in prefill_meta:
                    index = cached if cached >= p_idx else p_idx
                    if (
                        index < readable
                        and index < p_len
                        and p_hashes[index] == req_hashes[index]
                    ):
                        held.append(request)
                        carriers.add(p_id)
                        break
            return held

        held = []
        for request in islice(self.waiting, self.WINDOW):
            carrier = self._carrier_of(request, prefills)
            if carrier is not None:
                held.append(request)
                self._carriers.add(carrier)
        return held

    def _carrier_of(self, request: Request, prefills: list[Request]) -> str | None:
        """The running prefill that has still to compute this waiting prompt's
        first uncached block, a block a cache hit of the prompt can cover, or
        None.

        The first uncached block is past both the prompt's cache hit and the
        blocks the prefill has computed, so a hit that comes up short of the
        cached blocks (the EAGLE/MTP drop of the last hit block) does not hold
        the prompt behind blocks the prefill has already cached.
        """
        if (
            request.status != RequestStatus.WAITING
            or request.num_computed_tokens > 0
            or request.skip_reading_prefix_cache
        ):
            return None
        cached = (request.num_tokens - self._uncached_once(request)) // (
            self.hash_block_size
        )
        readable = (request.num_tokens - 1) // self.hash_block_size
        for prefill in prefills:
            index = max(cached, prefill.num_computed_tokens // self.hash_block_size)
            if (
                index < min(readable, len(prefill.block_hashes))
                and prefill.block_hashes[index] == request.block_hashes[index]
            ):
                return prefill.request_id
        return None

    def _lookahead_within_cap(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        num_new_tokens = super()._lookahead_within_cap(
            request, num_computed_tokens, num_new_tokens
        )
        if (
            self.follow_shared_prefix
            and num_new_tokens > 0
            and self._chunk_is_cached(request, num_computed_tokens + num_new_tokens)
        ):
            return 0
        return num_new_tokens

    def _is_capped(self, request: Request) -> bool:
        """Whether short prompts cap this running long prefill's chunk."""
        return (
            super()._is_capped(request)
            and not self._is_short_prompt(request)
            and not self._keeps_full_chunk(request)
        )

    def _keeps_full_chunk(self, request: Request) -> bool:
        """Whether this running long prefill keeps its full chunk beside short
        prompts: every prefill a held prompt waits for does, and so does the
        oldest long prefill unless short prompts take its chunk too. In a short
        step every long prefill gives way."""
        if self._short_step:
            return False
        if request.request_id in self._carriers:
            return True
        if self._short_prompts_present:
            return False
        for r in self.running:
            if r.is_prefill_chunk and not self._is_short_prompt(r):
                return request is r
        return False

    def _full_chunk_tokens(self) -> int:
        total = 0
        for r in self.running:
            if (
                r.is_prefill_chunk
                and not self._is_short_prompt(r)
                and self._keeps_full_chunk(r)
            ):
                total += self._chunk(r.num_tokens - r.num_computed_tokens)
        return total

    def _reserve_for_short_prompts(self) -> int:
        """Tokens this step keeps for short prompts' chunks while a longer
        prefill is running, or 0 when no running prefill is longer. The oldest
        running long prefill keeps its full chunk, unless short prompts take
        it too (TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK), so short prompts
        take budget only from the long prefills that do not keep theirs."""
        if self._pause_state != PauseState.UNPAUSED:
            return 0
        prefills = [r for r in self.running if r.is_prefill_chunk]
        if all(self._is_short_prompt(r) for r in prefills):
            return 0
        free_tokens = (
            self.max_num_scheduled_tokens
            - self._decode_tokens()
            - self._full_chunk_tokens()
        )
        if free_tokens <= 0:
            return 0
        free_slots = self._free_sequence_slots()
        short_prefill_tokens = self._short_prefill_chunks(prefills)
        if free_slots <= 0:
            return min(short_prefill_tokens, free_tokens)
        reserved, _ = fit_short_prompts(
            ((None, chunk) for chunk in self._short_waiting_chunks()),
            short_prefill_tokens,
            free_tokens,
            free_slots,
        )
        return min(reserved, free_tokens)

    def _short_prefill_chunks(self, prefills: list[Request]) -> int:
        """Tokens of this step's chunks of the running short prefills."""
        total = 0
        for r in prefills:
            if self._is_short_prompt(r):
                total += self._chunk(r.num_tokens - r.num_computed_tokens)
        return total

    def _short_waiting_chunks(self) -> list[int]:
        """First-step chunks of the short waiting prompts, in admission order
        (ready ``skipped_waiting`` requests ahead of ``waiting``)."""
        limit = self.short_prompt_tokens
        assert limit is not None
        now = time.time()
        chunks: list[int] = []
        if self.skipped_waiting:
            skipped_list = list(self.skipped_waiting)
            ranked_skip = []
            for request in skipped_list[: self.WINDOW]:
                uncached = self._uncached_waiting_tokens(request)
                if uncached is not None and 0 < uncached <= limit:
                    ranked_skip.append(
                        (self._rank_key(request, uncached, now), uncached)
                    )
            ranked_skip.sort(key=lambda item: item[0])
            chunks.extend(self._chunk(uncached) for _, uncached in ranked_skip)
            for request in skipped_list[self.WINDOW :]:
                uncached = self._uncached_waiting_tokens(request)
                if uncached is not None and 0 < uncached <= limit:
                    chunks.append(self._chunk(uncached))
        ranked_wait = []
        for request in islice(self.waiting, self.WINDOW):
            uncached = self._uncached_waiting_tokens(request)
            if uncached is not None and 0 < uncached <= limit:
                ranked_wait.append((self._rank_key(request, uncached, now), uncached))
        ranked_wait.sort(key=lambda item: item[0])
        chunks.extend(self._chunk(uncached) for _, uncached in ranked_wait)
        return chunks

    def _is_admittable_waiting_request(self, request: Request) -> bool:
        """Whether ``Scheduler.schedule`` can admit ``request`` from a waiting
        queue in this step."""
        if getattr(request, "num_stale_output_tokens", 0) > 0 and not getattr(
            request, "drop_stale_output", False
        ):
            return False
        if request.status in ADMITTABLE_STATUSES:
            return True
        return (
            request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and request.request_id in self.finished_recving_kv_req_ids
        )

    def _effective_computed_tokens(self, request: Request) -> int:
        """``request.num_computed_tokens`` as ``Scheduler.schedule`` will see it
        after ``_update_waiting_for_remote_kv`` clamps a full-prompt remote hit
        to ``num_tokens - 1``."""
        computed = request.num_computed_tokens
        if (
            computed >= request.num_tokens > 0
            and getattr(request, "status", None) == RequestStatus.WAITING_FOR_REMOTE_KVS
            and request.request_id in self.finished_recving_kv_req_ids
            and request.request_id not in self.failed_recving_kv_req_ids
        ):
            return request.num_tokens - 1
        return computed

    def _look_up_uncached(self, request: Request) -> int:
        if self._tier_warmth:
            if not self.kv_cache_manager.prefix_cache_lookup_enabled(request):
                return request.num_tokens
            return max(request.num_tokens - self._prefix_warmth(request), 0)
        return super()._look_up_uncached(request)

    def _uncached_waiting_tokens(self, request: Request) -> int | None:
        """Prompt tokens a waiting request still has to prefill, or None when
        the waiting loop would not schedule it now. A first lookup is kept for
        the request's stay in the waiting queue."""
        if not self._is_admittable_waiting_request(request):
            return None
        if request.num_computed_tokens > 0:
            return request.num_tokens - self._effective_computed_tokens(request)
        return self._uncached_once(request)

    def _is_short_prompt(self, request: Request) -> bool:
        """Whether this running prefill had at most short_prompt_tokens
        uncached tokens when it was first admitted."""
        uncached = self._uncached_admitted.get(request.request_id)
        assert uncached is not None, f"{request.request_id} was never admitted"
        assert self.short_prompt_tokens is not None
        return uncached <= self.short_prompt_tokens

    def _chunk(self, tokens: int) -> int:
        return min(tokens, self.scheduler_config.long_prefill_token_threshold)

    def _note_admitted_prompts(self, output: SchedulerOutput) -> None:
        """Record each newly admitted prompt's uncached tokens. A preempted
        request keeps its _uncached_admitted entry, so it is resumed (with the
        V2 model runner, among the new requests) as short or long as it was
        admitted, while _long_admitted tracks the active admission's remaining
        uncached prompt tokens."""
        for new in output.scheduled_new_reqs:
            request = self.requests[new.req_id]
            admitted_uncached = max(
                request.num_prompt_tokens - new.num_computed_tokens, 0
            )
            self._uncached_admitted.setdefault(new.req_id, admitted_uncached)
            self._long_admitted[new.req_id] = admitted_uncached
        cached = output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            if req_id in cached.resumed_req_ids:
                request = self.requests[req_id]
                resumed_uncached = max(
                    request.num_prompt_tokens - cached.num_computed_tokens[i], 0
                )
                self._uncached_admitted.setdefault(req_id, resumed_uncached)
                self._long_admitted[req_id] = resumed_uncached
        self._forget_requests_that_left()

    def _forget_requests_that_left(self) -> None:
        requests = self.requests
        if self._uncached_admitted:
            for request_id in [
                rid for rid in self._uncached_admitted if rid not in requests
            ]:
                del self._uncached_admitted[request_id]
        if self._long_admitted:
            for request_id in [
                rid for rid in self._long_admitted if rid not in requests
            ]:
                del self._long_admitted[request_id]
        if self._offload_keys_cache:
            for request_id in [
                rid for rid in self._offload_keys_cache if rid not in requests
            ]:
                del self._offload_keys_cache[request_id]
        self._forget_requests_that_left_waiting()

    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        self._long_admitted.pop(request.request_id, None)
        super()._preempt_request(
            request, timestamp, drop_stale_output=drop_stale_output
        )

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        aborted = super().finish_requests(request_ids, finished_status)
        offload_keys_cache = self._offload_keys_cache
        for request in aborted:
            req_id = request.request_id
            self._long_admitted.pop(req_id, None)
            self._uncached_admitted.pop(req_id, None)
            self._uncached_by_request.pop(req_id, None)
            self._tier_cache.pop(req_id, None)
            if offload_keys_cache is not None:
                offload_keys_cache.pop(req_id, None)
            self._followers.pop(req_id, None)
            self._followed_steps.pop(req_id, None)
            self._rejoins.pop(req_id, None)
            self._held_last_step.discard(req_id)
        return aborted

    def _prune_stale_long_admitted(self) -> None:
        if not self._long_admitted:
            return
        requests = self.requests
        running_status = RequestStatus.RUNNING
        stale = [
            req_id
            for req_id in self._long_admitted
            if (req := requests.get(req_id)) is None or req.status != running_status
        ]
        for req_id in stale:
            del self._long_admitted[req_id]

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
        """Whether ``request`` is currently running in prompt prefill with more
        than ``long_prefill_tokens`` prompt tokens remaining."""
        if (
            not request.is_prefill_chunk
            or request.num_computed_tokens >= request.num_prompt_tokens
        ):
            return False
        return (
            request.num_prompt_tokens - request.num_computed_tokens
            > self.long_prefill_tokens
        )

    def _uncached_prompt_waiting_tokens(self, request: Request) -> int | None:
        """Uncached prompt tokens ``request`` needs at admission, or None when
        the waiting loop cannot schedule it as a prefill this step."""
        if (
            request.status == RequestStatus.WAITING
            and request.num_computed_tokens == 0
            and getattr(request, "num_stale_output_tokens", 0) == 0
            and request.num_output_tokens == 0
            and "_uncached_once" not in self.__dict__
            and type(self)._uncached_once is ShortPromptsFirstScheduler._uncached_once
        ):
            req_id = request.request_id
            cached = self._uncached_by_request.get(req_id)
            if cached is None:
                cached = self._look_up_uncached(request)
                self._uncached_by_request[req_id] = cached
            return cached
        if not self._is_admittable_waiting_request(request):
            return None
        if request.num_computed_tokens > 0:
            computed = self._effective_computed_tokens(request)
            return max(request.num_prompt_tokens - computed, 0)
        if request.num_output_tokens == 0:
            return self._uncached_once(request)
        warm = (
            self._prefix_warmth(request)
            if self._tier_warmth
            and self.kv_cache_manager.prefix_cache_lookup_enabled(request)
            else self._cached_prefix_tokens(request)
        )
        return max(request.num_prompt_tokens - warm, 0)

    def _is_long_waiting_prompt(self, request: Request) -> bool:
        uncached = self._uncached_prompt_waiting_tokens(request)
        return uncached is not None and uncached > self.long_prefill_tokens

    def _has_non_long_prefill_work(self, uncached_fn=None) -> bool:
        non_long_limit = max(self.long_prefill_tokens, self.short_prompt_tokens or 0)
        for req in self.running:
            if (
                req.is_prefill_chunk
                and req.num_computed_tokens < req.num_prompt_tokens
                and not self._is_admitted_long_prefill(req)
            ):
                return True
        if self._free_sequence_slots() <= 0:
            return False
        lookup = (
            self._uncached_prompt_waiting_tokens if uncached_fn is None else uncached_fn
        )
        for req in chain(self.skipped_waiting, self.waiting):
            uncached = lookup(req)
            if uncached is not None and uncached <= non_long_limit:
                return True
        return False

    def _step_fill_slots(
        self, running_long: list[Request], defer_prefills: bool, uncached_fn=None
    ) -> tuple[int, int]:
        """Return ``(extra_long_slots, rem_budget_before_shorts)`` when
        finishing long prefills leave unused step budget after running requests
        and admissible non-long waiting prompts."""
        if defer_prefills:
            return 0, 0
        free_slots = self._free_sequence_slots()
        if free_slots <= 0:
            return 0, 0

        needed_finishing = len(running_long) - self.max_long_running + 1
        if needed_finishing > len(running_long):
            return 0, 0
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        token_budget = self.max_num_scheduled_tokens
        input_budget = self.scheduler_config.max_num_batched_tokens
        if token_budget <= 0 or input_budget <= draft_slots:
            return 0, 0
        chunk_threshold = self.scheduler_config.long_prefill_token_threshold
        max_step_req_tokens = min(token_budget, input_budget - draft_slots)
        if 0 < chunk_threshold < max_step_req_tokens:
            max_step_req_tokens = chunk_threshold
        long_limit = self.long_prefill_tokens
        possible_finishing = 0
        for req in running_long:
            if (
                req.num_prompt_tokens - (req.num_computed_tokens + max_step_req_tokens)
                <= long_limit
            ):
                possible_finishing += 1
        if possible_finishing < needed_finishing:
            return 0, 0

        running_prefill_cap: int | None = None
        if self.short_prompt_tokens is not None and not self._skip_short_prompts:
            short_step, _, reserved, free_tokens = (
                self._compute_short_prompt_reservation(apply_short_step=False)
            )
            if self.short_step_tokens is not None and short_step:
                return 0, 0
            if reserved:
                running_prefill_cap = max(free_tokens - reserved, 0)

        running_long_ids = {r.request_id for r in running_long}
        finishing_long = 0
        next_step = self.current_step + 1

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
            is_capped = (
                running_prefill_cap is not None
                and req.status == RequestStatus.RUNNING
                and req.is_prefill_chunk
                and not self._is_short_prompt(req)
                and not self._keeps_full_chunk(req)
            )
            if is_capped:
                assert running_prefill_cap is not None
                n = min(n, running_prefill_cap)
            n = super(ShortPromptsFirstScheduler, self)._reserve_prefill_lookahead(
                req, req.num_computed_tokens, n
            )
            if (
                self.follow_shared_prefix
                and n > 0
                and self._is_prompt_chunk(req, req.num_computed_tokens + n)
                and self._cached_prompt_tokens(req) >= req.num_computed_tokens + n
            ):
                n = 0
            if is_capped:
                assert running_prefill_cap is not None
                running_prefill_cap -= n
            if n <= 0:
                continue
            token_budget -= n
            input_budget -= n + draft_slots
            if (
                req.request_id in running_long_ids
                and req.num_prompt_tokens - (req.num_computed_tokens + n) <= long_limit
            ):
                finishing_long += 1

        still_long = len(running_long) - finishing_long
        vacated = self.max_long_running - still_long
        if vacated <= 0 or token_budget <= 0 or input_budget <= draft_slots:
            return 0, 0

        rem_before_shorts = min(token_budget, input_budget - draft_slots)
        lookup = (
            self._uncached_prompt_waiting_tokens if uncached_fn is None else uncached_fn
        )
        now = time.time()
        waiting_list = list(self.waiting)
        in_win = waiting_list[: self.WINDOW]
        past_win = waiting_list[self.WINDOW :]
        win_shorts = [
            (self._rank_and_warmth(q, now)[0], q, uncached)
            for q in in_win
            if (uncached := lookup(q)) is not None and uncached <= long_limit
        ]
        win_shorts.sort(key=lambda item: item[0])
        ordered_shorts: list[int] = []
        for q in self.skipped_waiting:
            uncached = lookup(q)
            if uncached is not None and uncached <= long_limit:
                ordered_shorts.append(uncached)
        ordered_shorts.extend(u for _, _, u in win_shorts)
        for q in past_win:
            uncached = lookup(q)
            if uncached is not None and uncached <= long_limit:
                ordered_shorts.append(uncached)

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
    ) -> list[tuple[FCFSRequestQueue, dict[str, int], list[Request]]]:
        """Temporarily withhold waiting long prompts beyond the active
        ``max_long_running`` allowance for this step."""
        self._prune_stale_long_admitted()
        if self._pause_state != PauseState.UNPAUSED:
            return []

        _MISSING = object()
        uncached_map: dict[str, int | None] = {}
        can_inline_waiting = (
            "_uncached_prompt_waiting_tokens" not in self.__dict__
            and type(self)._uncached_prompt_waiting_tokens
            is PrefixAwareScheduler._uncached_prompt_waiting_tokens
            and "_uncached_once" not in self.__dict__
            and type(self)._uncached_once is ShortPromptsFirstScheduler._uncached_once
        )
        waiting_status = RequestStatus.WAITING
        uncached_by_req = self._uncached_by_request

        def _eval_uncached(req: Request) -> int | None:
            rid = req.request_id
            if (
                can_inline_waiting
                and req.status == waiting_status
                and req.num_computed_tokens == 0
                and getattr(req, "num_stale_output_tokens", 0) == 0
                and req.num_output_tokens == 0
            ):
                res = uncached_by_req.get(rid)
                if res is None:
                    res = self._look_up_uncached(req)
                    uncached_by_req[rid] = res
            else:
                res = self._uncached_prompt_waiting_tokens(req)
            uncached_map[rid] = res
            return res

        def _prompt_uncached(req: Request) -> int | None:
            val = uncached_map.get(req.request_id, _MISSING)
            if val is not _MISSING:
                return val  # type: ignore[return-value]
            return _eval_uncached(req)

        skip_fcfs = isinstance(self.skipped_waiting, FCFSRequestQueue) and bool(
            self.skipped_waiting
        )
        wait_fcfs = isinstance(self.waiting, FCFSRequestQueue) and bool(self.waiting)
        skip_pairs: list[tuple[Request, int | None]] | None = None
        wait_pairs: list[tuple[Request, int | None]] | None = None

        def _get_skip_pairs() -> list[tuple[Request, int | None]]:
            nonlocal skip_pairs
            if skip_pairs is None:
                skip_pairs = [(r, _prompt_uncached(r)) for r in self.skipped_waiting]
            return skip_pairs

        def _get_wait_pairs() -> list[tuple[Request, int | None]]:
            nonlocal wait_pairs
            if wait_pairs is None:
                pairs: list[tuple[Request, int | None]] = []
                if can_inline_waiting:
                    for r in self.waiting:
                        rid = r.request_id
                        val = uncached_map.get(rid, _MISSING)
                        if val is not _MISSING:
                            u = val  # type: ignore[assignment]
                        elif (
                            r.status == waiting_status
                            and r.num_computed_tokens == 0
                            and getattr(r, "num_stale_output_tokens", 0) == 0
                            and r.num_output_tokens == 0
                        ):
                            u = uncached_by_req.get(rid)
                            if u is None:
                                u = self._look_up_uncached(r)
                                uncached_by_req[rid] = u
                            uncached_map[rid] = u
                        else:
                            u = self._uncached_prompt_waiting_tokens(r)
                            uncached_map[rid] = u
                        pairs.append((r, u))
                else:
                    pairs = [(r, _prompt_uncached(r)) for r in self.waiting]
                wait_pairs = pairs
            return wait_pairs

        defer_prefills = (
            throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)

        orig_chunk = self.scheduler_config.long_prefill_token_threshold
        if (
            0 < orig_chunk < self.max_num_scheduled_tokens
            and getattr(self.vllm_config.model_config, "runner_type", None) != "pooling"
        ):
            if skip_fcfs or wait_fcfs:
                non_long_limit = max(
                    self.long_prefill_tokens, self.short_prompt_tokens or 0
                )
                has_non_long = any(
                    req.is_prefill_chunk
                    and req.num_computed_tokens < req.num_prompt_tokens
                    and not self._is_admitted_long_prefill(req)
                    for req in self.running
                )
                if not has_non_long and self._free_sequence_slots() > 0:
                    if skip_fcfs:
                        has_non_long = any(
                            u is not None and u <= non_long_limit
                            for _, u in _get_skip_pairs()
                        )
                    elif self.skipped_waiting:
                        has_non_long = any(
                            (u := _prompt_uncached(q)) is not None
                            and u <= non_long_limit
                            for q in self.skipped_waiting
                        )
                    if not has_non_long:
                        if wait_fcfs:
                            has_non_long = any(
                                u is not None and u <= non_long_limit
                                for _, u in _get_wait_pairs()
                            )
                        elif self.waiting:
                            has_non_long = any(
                                (u := _prompt_uncached(q)) is not None
                                and u <= non_long_limit
                                for q in self.waiting
                            )
            else:
                has_non_long = self._has_non_long_prefill_work(_prompt_uncached)
            if not has_non_long:
                self.scheduler_config.long_prefill_token_threshold = max(
                    orig_chunk, self.max_num_scheduled_tokens // self.max_long_running
                )

        running_long = [r for r in self.running if self._is_long_running_prefill(r)]
        allowed = max(self.max_long_running - len(running_long), 0)
        if not self.running:
            # Never deadlock when nothing is running.
            allowed = max(allowed, 1)

        step_fill_only = False
        rem_before_shorts = 0
        if allowed == 0 and self.step_fill:
            extra, rem_before_shorts = self._step_fill_slots(
                running_long, defer_prefills, _prompt_uncached
            )
            if extra > 0:
                allowed = extra
                step_fill_only = True
                self._step_fill_defer_long = True
        elif allowed > 0 and any(
            self._is_admitted_long_prefill(r) for r in self.running
        ):
            self._step_fill_defer_long = True

        withheld_queues: list[
            tuple[FCFSRequestQueue, dict[str, int], list[Request]]
        ] = []
        long_limit = self.long_prefill_tokens

        if skip_fcfs:
            s_pairs = _get_skip_pairs()
            short_need_in_waiting = 0
            if step_fill_only:
                chunk_cap = self.scheduler_config.long_prefill_token_threshold
                for _, u in s_pairs:
                    if u is not None and u <= long_limit:
                        t = max(u, 1)
                        short_need_in_waiting += (
                            min(t, chunk_cap) if chunk_cap > 0 else t
                        )
                if wait_fcfs:
                    for _, u in _get_wait_pairs():
                        if u is not None and u <= long_limit:
                            t = max(u, 1)
                            short_need_in_waiting += (
                                min(t, chunk_cap) if chunk_cap > 0 else t
                            )
                else:
                    for q in self.waiting:
                        u = _prompt_uncached(q)
                        if u is not None and u <= long_limit:
                            t = max(u, 1)
                            short_need_in_waiting += (
                                min(t, chunk_cap) if chunk_cap > 0 else t
                            )
            kept_skipped: list[Request] = []
            withheld_skipped: list[Request] = []
            eff_chunk = (
                self.scheduler_config.long_prefill_token_threshold
                or self.max_num_scheduled_tokens
            )
            for req, u in s_pairs:
                if u is not None and u > long_limit:
                    starves_waiting_short = (
                        step_fill_only
                        and short_need_in_waiting > 0
                        and rem_before_shorts - eff_chunk < short_need_in_waiting
                    )
                    if allowed > 0 and not starves_waiting_short:
                        allowed -= 1
                        kept_skipped.append(req)
                    else:
                        withheld_skipped.append(req)
                else:
                    kept_skipped.append(req)
            if withheld_skipped:
                if not kept_skipped:
                    self.skipped_waiting.clear()
                    withheld_queues.append((self.skipped_waiting, {}, withheld_skipped))
                else:
                    orig_pos_skip = {
                        r.request_id: idx for idx, (r, _) in enumerate(s_pairs)
                    }
                    self.skipped_waiting.clear()
                    self.skipped_waiting.extend(kept_skipped)
                    withheld_queues.append(
                        (self.skipped_waiting, orig_pos_skip, withheld_skipped)
                    )

        if wait_fcfs:
            w_pairs = _get_wait_pairs()
            if allowed == 0:
                kept_waiting: list[Request] = []
                withheld_waiting: list[Request] = []
                for r, u in w_pairs:
                    if u is not None and u > long_limit:
                        withheld_waiting.append(r)
                    else:
                        kept_waiting.append(r)
                if withheld_waiting:
                    if not kept_waiting:
                        self.waiting.clear()
                        withheld_queues.append((self.waiting, {}, withheld_waiting))
                    else:
                        orig_pos_wait = {
                            r.request_id: idx for idx, (r, _) in enumerate(w_pairs)
                        }
                        self.waiting.clear()
                        self.waiting.extend(kept_waiting)
                        withheld_queues.append(
                            (self.waiting, orig_pos_wait, withheld_waiting)
                        )
            else:
                long_waiting: list[Request] = [
                    r for r, u in w_pairs if u is not None and u > long_limit
                ]
                if len(long_waiting) > allowed:
                    now = time.time()
                    scored_win: list[tuple[tuple[int, float, float], str]] = [
                        (self._rank_and_warmth(r, now)[0], r.request_id)
                        for r, u in w_pairs[: self.WINDOW]
                        if u is not None and u > long_limit
                    ]
                    scored_win.sort(key=lambda item: item[0])
                    keep_ids: set[str] = {rid for _, rid in scored_win[:allowed]}
                    if len(keep_ids) < allowed:
                        for req in long_waiting:
                            if req.request_id not in keep_ids:
                                keep_ids.add(req.request_id)
                                if len(keep_ids) == allowed:
                                    break
                    kept_waiting = []
                    withheld_waiting = []
                    for r, u in w_pairs:
                        if (
                            u is not None
                            and u > long_limit
                            and r.request_id not in keep_ids
                        ):
                            withheld_waiting.append(r)
                        else:
                            kept_waiting.append(r)
                    if withheld_waiting:
                        if not kept_waiting:
                            self.waiting.clear()
                            withheld_queues.append((self.waiting, {}, withheld_waiting))
                        else:
                            orig_pos_wait = {
                                r.request_id: idx for idx, (r, _) in enumerate(w_pairs)
                            }
                            self.waiting.clear()
                            self.waiting.extend(kept_waiting)
                            withheld_queues.append(
                                (self.waiting, orig_pos_wait, withheld_waiting)
                            )

        return withheld_queues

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
        if not orig_pos or not queue:
            queue.extend(withheld)
            return
        newly_prepended = [r for r in queue if r.request_id not in orig_pos]
        survivors = [r for r in queue if r.request_id in orig_pos]
        if not survivors:
            queue.extend(withheld)
            return
        merged = list(newly_prepended)
        i = 0
        j = 0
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

    def _get_local_prefix_cache_hit(
        self, request: Request
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        blocks, num_local, boundary, diverged = super()._get_local_prefix_cache_hit(
            request
        )
        rejoin = self._rejoins.get(request.request_id)
        if rejoin is not None:
            rejoin.hit_tokens = num_local
        return blocks, num_local, boundary, diverged

    def _cached_prompt_tokens(self, request: Request) -> int:
        """Prompt tokens of ``request`` in the prefix cache, counting the
        blocks hashed in this step, whose KV a step in flight writes."""
        pool_state = self.kv_cache_manager.block_pool.__dict__
        hashed_this_step = pool_state.pop(BLOCKS_HASHED_THIS_STEP, None)
        try:
            _, num_tokens, _ = self.kv_cache_manager.coordinator.find_longest_cache_hit(
                request.block_hashes, max(request.num_tokens - 1, 0)
            )
        finally:
            if hashed_this_step is not None:
                pool_state[BLOCKS_HASHED_THIS_STEP] = hashed_this_step
        return int(num_tokens)

    def _chunk_is_cached(self, request: Request, chunk_end: int) -> bool:
        """Whether every token of this running prefill's next chunk is cached.

        Such a request waits this step as a follower.
        """
        request_id = request.request_id
        cached = (
            self._cached_prompt_tokens(request)
            if self._is_prompt_chunk(request, chunk_end)
            else 0
        )
        if cached < chunk_end:
            self._followers.pop(request_id, None)
            self._followed_steps.pop(request_id, None)
            return False
        self._followers.setdefault(request_id, _Follower())
        self._followed_steps[request_id] = self._followed_steps.get(request_id, 0) + 1
        self._num_followed_steps += 1
        return True

    def _is_prompt_chunk(self, request: Request, chunk_end: int) -> bool:
        return (
            request.status == RequestStatus.RUNNING
            and request.num_output_tokens == 0
            and request.num_output_placeholders == 0
            and chunk_end < request.num_tokens
            and self.kv_cache_manager.prefix_cache_lookup_enabled(request)
        )

    def _update_followers(self) -> None:
        """Preempt each follower whose cached prefix stopped growing in the
        last step, so its admission takes the cached tokens.

        The cached prefix is compared between step starts, so a follower that
        the last step did not reach, for example because the requests ahead of
        it used the token budget, still sees its sibling's growth."""
        for request_id, rejoin in list(self._rejoins.items()):
            request = self.requests.get(request_id)
            if request is None or request.status not in (
                RequestStatus.PREEMPTED,
                RequestStatus.WAITING_FOR_REMOTE_KVS,
            ):
                del self._rejoins[request_id]
                if request is not None:
                    self._log_rejoined(request, rejoin)

        if self._pause_state != PauseState.UNPAUSED:
            return
        now = time.monotonic()
        for request_id, follower in list(self._followers.items()):
            request = self.requests.get(request_id)
            if request is None or not self._is_prompt_chunk(
                request, request.num_computed_tokens
            ):
                del self._followers[request_id]
                self._followed_steps.pop(request_id, None)
                continue
            cached = self._cached_prompt_tokens(request)
            start = follower.cached_at_step_start
            if start is None or cached > start:
                follower.cached_at_step_start = cached
                continue
            del self._followers[request_id]
            followed_steps = self._followed_steps.pop(request_id, 0)
            computed_tokens = request.num_computed_tokens
            if cached <= computed_tokens:
                continue
            place = self.running.index(request)
            ahead = frozenset(r.request_id for r in self.running[:place])
            del self.running[place]
            self._preempt_request(
                request, now, drop_stale_output=self.requires_kv_delivery
            )
            self._rejoins[request_id] = _Rejoin(
                computed_tokens=computed_tokens,
                ahead=ahead,
                followed_steps=followed_steps,
            )

    def _restore_rejoined_places(self) -> None:
        """Put each follower admitted again back behind the running requests
        that were ahead of it, so rejoining does not cost it its turn."""
        for rejoin_id, rejoin in self._rejoins.items():
            request = self.requests.get(rejoin_id)
            if request is None or request.status != RequestStatus.RUNNING:
                continue
            self.running.remove(request)
            place = max(
                (
                    i + 1
                    for i, r in enumerate(self.running)
                    if r.request_id in rejoin.ahead
                ),
                default=0,
            )
            self.running.insert(place, request)

    def _log_rejoined(self, request: Request, rejoin: _Rejoin) -> None:
        if request.status != RequestStatus.RUNNING:
            return
        taken = max(rejoin.hit_tokens - rejoin.computed_tokens, 0)
        self._num_rejoins += 1
        self._num_followed_tokens += taken
        logger.debug(
            "follow shared prefix: %s took %d cached tokens past its own %d "
            "after %d followed steps",
            request.request_id,
            taken,
            rejoin.computed_tokens,
            rejoin.followed_steps,
        )
        now = time.monotonic()
        last = self._follow_stats_logged_at
        if last is not None and now - last < _FOLLOW_STATS_INTERVAL_S:
            return
        self._follow_stats_logged_at = now
        logger.info(
            "follow shared prefix totals: %d rejoins, %d followed steps, "
            "%d cached tokens taken",
            self._num_rejoins,
            self._num_followed_steps,
            self._num_followed_tokens,
        )

    def _init_aging(self, max_wait_s: float) -> None:
        self.MAX_WAIT_S = max(float(max_wait_s), 0.0)
        self._paw_aged = 0

    def _init_tier_warmth(self, enabled: bool) -> None:
        self._tier_warmth = bool(enabled)
        self._tier_resolved = False
        self._tier_scheduler: TPURaidenOffloadingScheduler | None = None
        self._tier_probe_broken = False
        # request_id -> (probe time, HBM-hit tokens probed from, tier tokens)
        self._tier_cache: dict[str, tuple[float, int, int]] = {}
        self._paw_tier_tokens = 0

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
            n_hashes = len(block_hashes)
            group_idx = group.group_idx
            valid_stop = (
                min(stop_chunk, n_hashes // hashes_per_chunk)
                if hashes_per_chunk > 0
                else first_chunk
            )
            if valid_stop <= first_chunk:
                keys = []
            else:
                offload_cache = self._offload_keys_cache
                if offload_cache is None:
                    offload_cache = {}
                    self._offload_keys_cache = offload_cache
                req_id = request.request_id
                key_entry = offload_cache.get(req_id)
                if (
                    key_entry is not None
                    and key_entry[0] == id(block_hashes)
                    and key_entry[1] == n_hashes
                    and key_entry[2] == group_idx
                    and key_entry[3] == hashes_per_chunk
                ):
                    chunk_keys = key_entry[4]
                else:
                    chunk_keys = {}
                    offload_cache[req_id] = (
                        id(block_hashes),
                        n_hashes,
                        group_idx,
                        hashes_per_chunk,
                        chunk_keys,
                    )
                    if len(offload_cache) > 8 * self.WINDOW:
                        while len(offload_cache) > 4 * self.WINDOW:
                            offload_cache.pop(next(iter(offload_cache)))
                keys = []
                for chunk in range(first_chunk, valid_stop):
                    k = chunk_keys.get(chunk)
                    if k is None:
                        k = make_offload_key(
                            block_hashes[(chunk + 1) * hashes_per_chunk - 1],
                            group_idx,
                        )
                        chunk_keys[chunk] = k
                    keys.append(k)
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
        # Bounded by the request's prefix cache hit limit (0 when it skips
        # prefix cache reads) and by the last token, which is always recomputed.
        max_hit = request.get_max_cache_hit_length()
        if not kvm.enable_caching or max_hit <= 0:
            return 0, 0
        if request.num_computed_tokens > 0:
            return self._effective_computed_tokens(request), 0
        step_cache = self._step_warmth_cache
        req_id = request.request_id
        if step_cache is not None:
            cached_wt = step_cache.get(req_id)
            if cached_wt is not None:
                return cached_wt
        try:
            result = kvm.coordinator.find_longest_cache_hit(
                request.block_hashes, max_hit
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
        wt = (hbm_tokens + tier_tokens, tier_tokens)
        if step_cache is not None:
            step_cache[req_id] = wt
        return wt

    def _prefix_warmth(self, request: Request) -> int:
        """Prompt tokens of ``request`` resident in the KV cache."""
        return self._prefix_warmth_and_tier(request)[0]

    def _rank_and_warmth(
        self, request: Request, now: float | None = None
    ) -> tuple[tuple[int, float, float], int, int]:
        """Return ``(sort_key, warmth, tier_tokens)``. Lower sort_key admits first.

        A request that has waited longer than ``MAX_WAIT_S`` sorts ahead of every
        warmer request in its priority tier, oldest first.
        """
        warmth, tier_tokens = self._prefix_warmth_and_tier(request)
        return (
            self._rank_key(request, request.num_tokens - warmth, now),
            warmth,
            tier_tokens,
        )

    def _rank_key(
        self, request: Request, uncached: float, now: float | None = None
    ) -> tuple[int, float, float]:
        """Admission order: preempted requests first, then aged requests
        (past MAX_WAIT_S), then fewest uncached tokens, then arrival."""
        tier = _TIER_PREEMPTED if request.num_preemptions > 0 else _TIER_NORMAL
        cold_tokens = float(uncached)
        if self.MAX_WAIT_S > 0:
            waited = (time.time() if now is None else now) - request.arrival_time
            if waited > self.MAX_WAIT_S:
                cold_tokens = -1.0
        return (tier, cold_tokens, request.arrival_time)

    def _select_waiting_queue_for_scheduling(self) -> RequestQueue | None:
        queue = getattr(self, "kv_holding_waiting", None) or getattr(
            self, "waiting", None
        )
        if queue is not None:
            self._promote_warmest(queue)
        return queue

    def _promote_warmest(self, queue: RequestQueue) -> None:
        """Promote the request with the fewest uncached tokens within WINDOW."""
        if self.policy != SchedulingPolicy.FCFS or len(queue) < 2:
            return

        window = list(islice(queue, self.WINDOW))
        head = window[0]
        now = time.time()
        scored = [(self._rank_and_warmth(r, now), r) for r in window]
        if self._step_fill_defer_long:
            head_eff: tuple[int, int, float, float] | None = None
            best_eff: tuple[int, int, float, float] | None = None
            best_item = scored[0]
            for item in scored:
                rank = item[0][0]
                eff = (
                    1 if self._is_long_waiting_prompt(item[1]) else 0,
                    rank[0],
                    rank[1],
                    rank[2],
                )
                if head_eff is None:
                    head_eff = eff
                    best_eff = eff
                elif eff < best_eff:  # type: ignore[operator]
                    best_eff = eff
                    best_item = item
            (best_rank, best_warmth, best_tier_tokens), best = best_item
            should_promote = (
                best is not head
                and best_eff is not None
                and head_eff is not None
                and best_eff < head_eff
            )
        else:
            (best_rank, best_warmth, best_tier_tokens), best = min(
                scored, key=lambda t: t[0][0]
            )
            should_promote = best is not head and best_rank < scored[0][0][0]

        if should_promote:
            # Only FCFS reaches here (see the early return above).
            cast(FCFSRequestQueue, queue).remove(best)
            queue.prepend_request(best)

        self._paw_n += 1
        self._paw_cold_tokens += max(best.num_tokens - best_warmth, 0)
        self._paw_prompt_tokens += best.num_tokens
        self._paw_tier_tokens += best_tier_tokens
        if best_rank[1] < 0:
            self._paw_aged += 1

        if self._paw_n % _LOG_EVERY == 0:
            logger.info(
                "warmest-first: n=%d mean_cold_tokens=%.0f "
                "cold_frac=%.3f tier_frac=%.3f aged_frac=%.3f queue_depth=%d",
                self._paw_n,
                self._paw_cold_tokens / self._paw_n,
                self._paw_cold_tokens / max(self._paw_prompt_tokens, 1),
                self._paw_tier_tokens / max(self._paw_prompt_tokens, 1),
                self._paw_aged / self._paw_n,
                len(queue),
            )

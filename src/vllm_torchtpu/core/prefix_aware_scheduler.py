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

vLLM looks up the prefix cache only when it admits a request, and a request
cannot read a block hashed in the same step. Two requests that share a long
prompt prefix and are admitted a few steps apart therefore compute the same
chunks side by side: the later one reads only the blocks the first had cached
when it was admitted. Agent workloads start sibling requests from one parent
context seconds apart, so on a busy prefill each sibling computes the whole
shared prefix again. With TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX set, a waiting
prompt whose first uncached block is a block a running prefill (or one admitted
earlier in the same step) has still to compute waits until that prefill has
cached it, and with short prompts first that prefill keeps its full chunk. The
held prompt then computes only the blocks past the shared prefix. A cached
block holds the same KV the prompt would compute, so every token stays the
same.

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
slowed down and short prompts take tokens only from later long prefills.

With TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK set, the oldest running long
prefill keeps its full chunk only while no short prompt waits or is in
prefill. Short prompts that run one after another then share the step instead
of each getting only the tokens the oldest long prefill leaves: short prompts'
chunks first, then every running long prefill in admission order. With no
short prompt in the system, a lone long prompt is not slowed down.

With TPU_PREFIX_AWARE_SHORT_PROMPTS=first-short-step, a step that starts a
short waiting prompt beside a running long prefill holds fewer tokens: short
prompts' chunks first, then running long prefills in admission order; in such
a step the oldest long prefill does not keep its full chunk either. A step's
time grows with its tokens, so the smaller step reaches the short prompt's
first token sooner. Its size is the smallest compiled step size
(compilation_config.compile_sizes) that holds one full chunk
(long_prefill_token_threshold) and is smaller than the full step.

vLLM gives a step's tokens to running requests in admission order, and a step
holds a few chunks, so long prefills admitted together take every step until
the first of them ends and a long turn admitted after them gets no tokens
meanwhile. With TPU_PREFIX_AWARE_MAX_LONG_RUNNING = N > 0, a prompt with more
than TPU_PREFIX_AWARE_LONG_TOKENS uncached tokens is admitted only while fewer
than N long prefills have more than that many prompt tokens left, and the one
admitted is the waiting long prompt with the fewest uncached tokens (preempted
first), so long prefills run shortest first, N at a time. Prompts with fewer
uncached tokens are never held by it. Uncached here means held neither by the
HBM prefix cache nor by the run of chunks right past it that the offload tier
can load, so a session the tier still holds is not held behind cold prompts.
While no shorter prompt runs or waits, the chunk limit rises to step // N so
the long prefills fill the step.

Enable with:
    --scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler
    TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX=1 (optional)
    TPU_PREFIX_AWARE_MAX_LONG_RUNNING=1 (optional)
    TPU_PREFIX_AWARE_LONG_TOKENS=8192 (optional, with MAX_LONG_RUNNING)
    TPU_PREFIX_AWARE_SHORT_PROMPTS=first or first-short-step (optional)
    TPU_PREFIX_AWARE_SHORT_TOKENS=2048 (optional, with short prompts)
    TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK=1 (optional, with short prompts)
"""

import enum
import time
from itertools import islice
from typing import cast

from vllm.logger import init_logger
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

# Priority tiers: lower values admit earlier.
_TIER_PREEMPTED = 1
_TIER_NORMAL = 2


class ShortPrompts(enum.StrEnum):
    """TPU_PREFIX_AWARE_SHORT_PROMPTS: how PrefixAwareScheduler serves short
    prompts beside running long prefills."""

    OFF = "off"
    FIRST = "first"
    FIRST_SHORT_STEP = "first-short-step"


class PrefixAwareScheduler(ShortPromptsFirstScheduler):
    """Admit ready requests prioritizing fewest uncached prompt tokens."""

    #: Lookahead window of ready requests to evaluate for cached prefix length.
    WINDOW = 64
    #: Chunks past the HBM hit the long-prefill cap asks the offload tier about.
    TIER_PROBE_MAX_CHUNKS = 512
    #: Seconds a tier probe answer stays valid for a waiting request.
    TIER_PROBE_TTL_S = 1.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._paw_n = 0
        self._paw_cold_tokens = 0
        self._paw_prompt_tokens = 0
        self._paw_scoring_broken = False

        short_prompts = ShortPrompts(envs.TPU_PREFIX_AWARE_SHORT_PROMPTS)
        if short_prompts == ShortPrompts.OFF:
            self.short_prompt_tokens: int | None = None
        elif envs.TPU_PREFIX_AWARE_SHORT_TOKENS > 0:
            self.short_prompt_tokens = envs.TPU_PREFIX_AWARE_SHORT_TOKENS
        else:
            self.short_prompt_tokens = self._short_prompt_limit()
        self.short_step_tokens = (
            self._smallest_step_below_the_full_step()
            if short_prompts == ShortPrompts.FIRST_SHORT_STEP
            else None
        )
        self.shorts_take_oldest_chunk = envs.TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK
        self._uncached_admitted: dict[str, int] = {}
        self._short_step = False
        self._short_prompts_present = False
        self._skip_short_prompts = False
        self.hold_shared_prefix = envs.TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX
        # Waiting prompts the hold keeps out of this step (and those it kept
        # out of the last one), and the prefills they wait for.
        self._held: set[str] = set()
        self._held_last_step: set[str] = set()
        self._carriers: set[str] = set()
        self.max_long_running = envs.TPU_PREFIX_AWARE_MAX_LONG_RUNNING
        self.long_prefill_tokens = envs.TPU_PREFIX_AWARE_LONG_TOKENS
        # Waiting long prompts this step may admit, and those it keeps out.
        self._long_admits: set[str] = set()
        self._long_withheld: set[str] = set()
        self._tier_resolved = False
        self._tier_scheduler: TPURaidenOffloadingScheduler | None = None
        self._tier_probe_broken = False
        # request_id -> (probe time, HBM-hit tokens probed from, tier tokens)
        self._tier_cache: dict[str, tuple[float, int, int]] = {}

        if self.hold_shared_prefix and not self.kv_cache_manager.enable_caching:
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX needs prefix caching; use "
                "--enable-prefix-caching or unset it."
            )
        if self.shorts_take_oldest_chunk and self.short_prompt_tokens is None:
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK needs short prompts "
                "first; set TPU_PREFIX_AWARE_SHORT_PROMPTS or unset it."
            )
        if (
            self.short_prompt_tokens is not None
            and self.policy != SchedulingPolicy.FCFS
        ):
            raise NotImplementedError(
                "Short prompts first needs the FCFS scheduling policy; use "
                "--scheduling-policy fcfs or turn off "
                "TPU_PREFIX_AWARE_SHORT_PROMPTS."
            )

        logger.info(
            "PrefixAwareScheduler ACTIVE (window=%d, hold shared prefix: %s, "
            "max long running: %s, short prompts first: %s; short step: %s; "
            "short prompts take the oldest long chunk: %s)",
            self.WINDOW,
            "on" if self.hold_shared_prefix else "off",
            "off"
            if self.max_long_running <= 0
            else f"{self.max_long_running} (> {self.long_prefill_tokens} tokens)",
            "off"
            if self.short_prompt_tokens is None
            else f"at most {self.short_prompt_tokens} uncached tokens",
            "off"
            if self.short_step_tokens is None
            else f"{self.short_step_tokens} tokens",
            "on" if self.shorts_take_oldest_chunk else "off",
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
        return self._rank_key(request, request.num_tokens - warmth), warmth

    @staticmethod
    def _rank_key(request: Request, uncached: float) -> tuple[int, float, float]:
        """Admission order: preempted requests first, then fewest uncached
        tokens, then arrival."""
        tier = _TIER_PREEMPTED if request.num_preemptions > 0 else _TIER_NORMAL
        return (tier, float(uncached), request.arrival_time)

    def _select_waiting_queue_for_scheduling(self) -> RequestQueue | None:
        queue = getattr(self, "kv_holding_waiting", None) or getattr(
            self, "waiting", None
        )
        if queue is not None:
            self._promote_warmest(queue)
        return queue

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self.hold_shared_prefix:
            self._forget_blocks_hashed_last_step()
            self._hold_prompts_behind_running_prefixes()
        chunk = self.scheduler_config.long_prefill_token_threshold
        try:
            if self.max_long_running > 0:
                self._forget_blocks_hashed_last_step()
                self._cap_long_prefills()
            if self.short_prompt_tokens is None:
                # vLLM 0.34 calls no waiting-queue hook while it admits, so the
                # warmest-first promotion runs once here, per step.
                self._select_waiting_queue_for_scheduling()
                output = super().schedule(throttle_prefills)
            else:
                self._forget_blocks_hashed_last_step()
                output = self._schedule_short_prompts_first(throttle_prefills)
        finally:
            self.scheduler_config.long_prefill_token_threshold = chunk
            self._carriers.clear()
        if self.short_prompt_tokens is not None or self.max_long_running > 0:
            self._note_admitted_prompts(output)
        elif self.hold_shared_prefix:
            self._forget_requests_that_left_waiting()
        if self.hold_shared_prefix:
            self._held_last_step = self._held
            self._held = set()
        return output

    def _cap_long_prefills(self) -> None:
        """Choose the waiting long prompts this step may admit, the fewest
        uncached tokens first up to the long prefills free to start, and keep
        the other waiting long prompts out. With no shorter prompt running or
        waiting, the long prefills fill the step."""
        # A long prompt kept out may have turned warm since its lookup.
        for request_id in self._long_withheld:
            self._uncached_by_request.pop(request_id, None)
        self._long_admits = set()
        self._long_withheld = set()
        if self._tier_cache:
            requests = self.requests
            for request_id in [r for r in self._tier_cache if r not in requests]:
                del self._tier_cache[request_id]
        if self._pause_state != PauseState.UNPAUSED:
            return
        limit = self.long_prefill_tokens
        running_long = sum(
            1
            for r in self.running
            if r.num_prompt_tokens - r.num_computed_tokens > limit
        )
        free = max(self.max_long_running - running_long, 0)
        if not self.running:
            free = max(free, 1)
        ranked: list[tuple[tuple[int, float, float], str]] = []
        short_waiting = False
        for queue in (self.kv_holding_waiting, self.waiting):
            for request in islice(queue, self.WINDOW):
                need = self._compute_need(request)
                if need is None:
                    continue
                if need > limit:
                    ranked.append((self._rank_key(request, need), request.request_id))
                else:
                    short_waiting = True
        ranked.sort()
        self._long_admits = {request_id for _, request_id in ranked[:free]}
        self._long_withheld = {request_id for _, request_id in ranked[free:]}

        shorter_prefill = any(
            self._computes_prompt(r)
            and self._uncached_admitted.get(
                r.request_id, r.num_prompt_tokens - r.num_computed_tokens
            )
            <= limit
            for r in self.running
        ) or (short_waiting and self._free_sequence_slots() > 0)
        chunk = self.scheduler_config.long_prefill_token_threshold
        step = self.max_num_scheduled_tokens
        if not shorter_prefill and 0 < chunk < step:
            self.scheduler_config.long_prefill_token_threshold = max(
                chunk, step // self.max_long_running
            )

    @staticmethod
    def _computes_prompt(request: Request) -> bool:
        """Whether the request has prompt blocks left that a step running now
        or later writes. A prefill admitted earlier in this step counts: its
        tokens join num_computed_tokens only after the step is scheduled."""
        return request.num_computed_tokens < request.num_prompt_tokens

    def _hold_prompts_behind_running_prefixes(self) -> None:
        """Hold, for this step, every waiting prompt in the window whose first
        uncached block a running prefill has still to compute, and mark those
        prefills as carriers.

        A prompt the hold lets go drops the cache hit looked up while it was
        held, so the short-prompt count looks it up again with the blocks the
        prefill has cached since."""
        held: set[str] = set()
        if self._pause_state == PauseState.UNPAUSED and self.waiting:
            prefills = [r for r in self.running if self._computes_prompt(r)]
            if prefills:
                for request in islice(self.waiting, self.WINDOW):
                    carrier = self._carrier_of(request, prefills)
                    if carrier is not None:
                        held.add(request.request_id)
                        self._carriers.add(carrier)
        for request_id in self._held_last_step - held:
            self._uncached_by_request.pop(request_id, None)
        self._held = held

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        """Also skip, for this step, a prompt the shared-prefix hold keeps
        waiting, one whose first uncached block a prefill admitted earlier in
        this step has to compute (vLLM admits it in the same pass, before
        either is running), and a long prompt the long-prefill cap keeps out."""
        if not super()._handle_blocked_waiting_request(request):
            return False
        request_id = request.request_id
        if self.hold_shared_prefix:
            if request_id in self._held:
                return False
            prefills = [r for r in self.running if self._computes_prompt(r)]
            carrier = self._carrier_of(request, prefills) if prefills else None
            if carrier is not None:
                self._held.add(request_id)
                self._carriers.add(carrier)
                return False
        if self.max_long_running > 0 and request_id not in self._long_admits:
            if request_id in self._long_withheld:
                return False
            need = self._compute_need(request)
            if need is not None and need > self.long_prefill_tokens:
                self._long_withheld.add(request_id)
                return False
        return True

    def _compute_need(self, request: Request) -> int | None:
        """Prompt tokens a waiting request still has to compute: those past
        its HBM hit and past the run of chunks the offload tier can load right
        after it, or None when the waiting loop would not schedule it now. The
        tier is asked only about a prompt longer than the long-prefill limit."""
        uncached = self._uncached_waiting_tokens(request)
        if (
            uncached is None
            or uncached <= self.long_prefill_tokens
            or request.num_computed_tokens > 0
        ):
            return uncached
        return uncached - self._tier_tokens(request, request.num_tokens - uncached)

    def _offload_scheduler(self) -> TPURaidenOffloadingScheduler | None:
        """The Raiden offloading connector's scheduler side, or None."""
        if not self._tier_resolved:
            self._tier_resolved = True
            connector = self.connector
            children = getattr(connector, "_connectors", None) or (
                (connector,) if connector is not None else ()
            )
            for child in children:
                scheduler = getattr(child, "connector_scheduler", None)
                if isinstance(scheduler, TPURaidenOffloadingScheduler):
                    self._tier_scheduler = scheduler
                    break
        return self._tier_scheduler

    def _tier_tokens(self, request: Request, hbm_tokens: int) -> int:
        """Prompt tokens past the HBM hit the offload tier can load: the run
        of whole chunks it holds or is storing from the chunk the hit ends in.
        The store's probe pins, reorders and stashes nothing."""
        scheduler = self._offload_scheduler()
        if scheduler is None or self._tier_probe_broken:
            return 0
        groups = scheduler.config.kv_group_configs
        if len(groups) != 1:
            return 0
        group = groups[0]
        chunk_tokens = int(group.tokens_per_chunk)
        hashes_per_chunk = int(group.hashes_per_chunk)
        if chunk_tokens <= 0 or hashes_per_chunk <= 0:
            return 0
        first = hbm_tokens // chunk_tokens
        # A hit covers at most num_tokens - 1 tokens.
        stop = min(
            (request.num_tokens - 1) // chunk_tokens,
            len(request.block_hashes) // hashes_per_chunk,
            first + self.TIER_PROBE_MAX_CHUNKS,
        )
        if stop <= first:
            return 0
        now = time.monotonic()
        cached = self._tier_cache.get(request.request_id)
        if (
            cached is not None
            and cached[1] == hbm_tokens
            and now - cached[0] < self.TIER_PROBE_TTL_S
        ):
            return cached[2]
        try:
            block_hashes = request.block_hashes
            keys = [
                make_offload_key(
                    block_hashes[(chunk + 1) * hashes_per_chunk - 1], group.group_idx
                )
                for chunk in range(first, stop)
            ]
            chunks = scheduler._raiden_manager.probe_warm_chunks(keys)
        except Exception:
            self._tier_probe_broken = True
            logger.exception(
                "PrefixAwareScheduler: offload-tier probe failed; the long-prefill "
                "cap counts HBM hits only."
            )
            return 0
        if group.is_eagle_group:
            # The offloading scheduler drops the trailing chunk of a drafter
            # group's tier hit.
            chunks = max(chunks - 1, 0)
        tokens = max((first + chunks) * chunk_tokens - hbm_tokens, 0)
        self._tier_cache[request.request_id] = (now, hbm_tokens, tokens)
        return tokens

    def _carrier_of(self, request: Request, prefills: list[Request]) -> str | None:
        """The prefill that has still to compute this waiting prompt's first
        uncached block, a block a cache hit of the prompt can cover, or None.

        The first uncached block is past both the prompt's cache hit and the
        blocks the prefill has computed, so a hit that comes up short of the
        cached blocks (the EAGLE/MTP drop of the last hit block) does not hold
        the prompt behind blocks the prefill has already cached.
        """
        if (
            request.status != RequestStatus.WAITING
            or request.num_computed_tokens > 0
            or not self.kv_cache_manager.prefix_cache_lookup_enabled(request)
        ):
            return None
        block_size = self.hash_block_size
        cached = (request.num_tokens - self._uncached_once(request)) // block_size
        readable = (request.num_tokens - 1) // block_size
        for prefill in prefills:
            index = max(cached, prefill.num_computed_tokens // block_size)
            if (
                index < min(readable, len(prefill.block_hashes))
                and prefill.block_hashes[index] == request.block_hashes[index]
            ):
                return prefill.request_id
        return None

    def _forget_blocks_hashed_last_step(self) -> None:
        """Let this step's lookups hit the blocks the last step hashed.

        The forward of the last step writes them before this step's forward
        runs. Scheduler.schedule forgets them the same way, but the
        short-prompt lookups run before it and would count them as misses.
        """
        pool_state = self.kv_cache_manager.block_pool.__dict__
        hashed_last_step = pool_state.get(BLOCKS_HASHED_THIS_STEP)
        if hashed_last_step:
            hashed_last_step.clear()

    def _compute_short_prompt_reservation(self) -> tuple[bool, bool, int, int]:
        """``(short_step, short_prompts_present, reserved, free_tokens)`` for
        this step, looking up the waiting short prompts at most once."""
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
            if short_step and self.short_step_tokens is not None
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
        return short_step, short_present, min(reserved_raw, free_tokens), free_tokens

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
            ) = self._compute_short_prompt_reservation()
            if self._short_step:
                assert self.short_step_tokens is not None
                self.max_num_scheduled_tokens = self.short_step_tokens
        if reserved:
            self._running_prefill_budget = max(free_tokens - reserved, 0)
        prev_remote_kv_ids = (
            {
                r.request_id
                for r in self.kv_holding_waiting
                if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            }
            if reserved and self.kv_holding_waiting
            else set()
        )
        # vLLM 0.34 calls no waiting-queue hook while it admits, so the
        # warmest-first promotion runs once here, per step.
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
            for r in self.kv_holding_waiting
        )
        self._skip_short_prompts = (
            bool(reserved)
            and output.total_num_scheduled_tokens == 0
            and not started_async_kv_load
        )
        return output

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
        oldest long prefill unless short prompts take its chunk too. In a
        short step every long prefill gives way."""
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

    def _short_prefill_chunks(self, prefills: list[Request]) -> int:
        """Tokens of this step's chunks of the running short prefills."""
        total = 0
        for r in prefills:
            if self._is_short_prompt(r):
                total += self._chunk(r.num_tokens - r.num_computed_tokens)
        return total

    def _short_waiting_chunks(self) -> list[int]:
        """First-step chunks of the short waiting prompts, in admission order
        (requests holding KV blocks ahead of ``waiting``, as vLLM drains them),
        each queue ranked fewest uncached first within WINDOW."""
        limit = self.short_prompt_tokens
        assert limit is not None
        chunks: list[int] = []
        for queue in (self.kv_holding_waiting, self.waiting):
            requests = list(islice(queue, None))
            ranked = []
            for request in requests[: self.WINDOW]:
                uncached = self._uncached_waiting_tokens(request)
                if uncached is not None and 0 < uncached <= limit:
                    ranked.append((self._rank_key(request, uncached), uncached))
            ranked.sort(key=lambda item: item[0])
            chunks.extend(self._chunk(uncached) for _, uncached in ranked)
            if queue is self.kv_holding_waiting:
                for request in requests[self.WINDOW :]:
                    uncached = self._uncached_waiting_tokens(request)
                    if uncached is not None and 0 < uncached <= limit:
                        chunks.append(self._chunk(uncached))
        return chunks

    def _is_admittable_waiting_request(self, request: Request) -> bool:
        """Whether ``Scheduler.schedule`` can admit ``request`` from a waiting
        queue in this step."""
        if (
            request.request_id in self._held
            or request.request_id in self._long_withheld
        ):
            return False
        if request.num_stale_output_tokens > 0 and not request.drop_stale_output:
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
            and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and request.request_id in self.finished_recving_kv_req_ids
            and request.request_id not in self.failed_recving_kv_req_ids
        ):
            return request.num_tokens - 1
        return computed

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
        request keeps its entry, so it resumes (among the new requests) as
        short or long as it was first admitted."""
        for new in output.scheduled_new_reqs:
            request = self.requests[new.req_id]
            self._uncached_admitted.setdefault(
                new.req_id, max(request.num_prompt_tokens - new.num_computed_tokens, 0)
            )
        if self._uncached_admitted:
            requests = self.requests
            for request_id in [
                rid for rid in self._uncached_admitted if rid not in requests
            ]:
                del self._uncached_admitted[request_id]
        self._forget_requests_that_left_waiting()

    def _promote_warmest(self, queue: RequestQueue) -> None:
        """Promote the request with the fewest uncached tokens within WINDOW,
        among those the shared-prefix hold and the long-prefill cap let in this
        step."""
        if self.policy != SchedulingPolicy.FCFS or len(queue) < 2:
            return

        window = list(islice(queue, self.WINDOW))
        head = window[0]
        kept_out = self._held | self._long_withheld
        scored = [
            (self._rank_and_warmth(r), r)
            for r in window
            if r.request_id not in kept_out
        ]
        if not scored:
            return
        (best_rank, best_warmth), best = min(scored, key=lambda t: t[0][0])

        if best is not head and (
            scored[0][1] is not head or best_rank < scored[0][0][0]
        ):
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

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
TPU_PREFIX_AWARE_TIER_WARMTH=1 or TPU_PREFIX_AWARE_RANK_WITH_TIER=1) exceed
TPU_PREFIX_AWARE_LONG_TOKENS is capped so at most
TPU_PREFIX_AWARE_MAX_LONG_RUNNING long prefills hold long slots concurrently. A
running long prefill releases its long slot early once its remaining prompt
tokens are at most TPU_PREFIX_AWARE_LONG_TOKENS. Warm or short turns (at most
TPU_PREFIX_AWARE_LONG_TOKENS uncached tokens) are never held by this cap and
bypass queued long prefills. When TPU_PREFIX_AWARE_STEP_FILL is also enabled
and an active long prefill drops within TPU_PREFIX_AWARE_LONG_TOKENS remaining
tokens in this step with step token budget still unused after running requests
and short waiting prompts, the next waiting long prefill is admitted in that
same step to fill the tail budget.

vLLM's admission counts as cached both the prompt's prefix in HBM and the
chunks of a KV connector's tier that follow it, which it loads instead of
computing. The waiting queue counts only the HBM prefix, so a prompt whose
earlier turns left HBM for the tier ranks as uncached and waits behind every
shorter prompt, though admission finds most of it cached. With
TPU_PREFIX_AWARE_RANK_WITH_TIER set, the queue's count (the order of
admission and which prompts are short) also takes the tier's chunks after the
HBM prefix, read once per stay in the queue without changing the tier. Only
the order of admission changes; every request computes the same tokens.

With XCLIMB_PREFIX_AWARE_LONG_SRPT set beside TPU_PREFIX_AWARE_MAX_LONG_RUNNING,
long prefills are served in order of prompt tokens left to compute over prompt
length to the power XCLIMB_PREFIX_AWARE_LONG_SRPT_WEIGHT (0: shortest remaining
first): the step's long-prefill budget (what the other prompts' chunks leave)
goes to running long prefills in that order, and a waiting long prompt that
orders ahead of a running long prefill is admitted beside it while fewer than
XCLIMB_PREFIX_AWARE_LONG_SRPT_SLOTS long prefills hold KV blocks. A long
prefill later in the order gets no tokens while earlier ones take the whole
budget, so a medium-long prompt no longer waits for a much longer one admitted
before it. Only the order of prompt chunks changes; every request computes the
same tokens.

With TPU_PREFIX_AWARE_SRPF set, each step's token budget goes to prompt
prefills in order of prompt tokens left to compute, shortest first: running
prefills and the waiting prompts the step can admit (in admission order, up to
the free sequence slots) alike. Each first takes up to
TPU_PREFIX_AWARE_SRPF_CHUNK tokens (0: half the step) in place of
--long-prefill-token-threshold, then what the step has left goes in the same
order to the prefills with at most TPU_PREFIX_AWARE_LONG_TOKENS tokens left.
A shorter prompt is then no longer held to one chunk per step beside a long
prefill, and a long prefill takes at most one share per step: a step that only
long prefills fill holds fewer tokens and ends sooner, so a prompt that arrives
during it starts sooner. A waiting prompt whose admission loads offload-tier
chunks first computes nothing that step, so it gets no share. A prefill a held
prompt waits for (TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX) first gets its
--long-prefill-token-threshold chunk. Running prefills do not age: under a
steady stream of shorter prompts the longest one gets only what they leave.
The long-prefill cap keeps its slots, and every request computes the same
tokens; only which requests a step's tokens go to, and how many a step holds
beside long prefills, change.

With TPU_PREFIX_AWARE_SRPF_LONG_SLOTS above TPU_PREFIX_AWARE_MAX_LONG_RUNNING,
SRPF also orders the long prefills (more than TPU_PREFIX_AWARE_LONG_TOKENS
left): only the TPU_PREFIX_AWARE_MAX_LONG_RUNNING of them with the fewest
tokens left take a share of the step, and once every long slot is taken the
waiting long prompt with the fewest uncached tokens is admitted beside the
running ones when it has fewer tokens left than each of them, while fewer
than TPU_PREFIX_AWARE_SRPF_LONG_SLOTS long prefills hold KV blocks. A
medium-long prompt then no longer waits for the whole prefill of a much longer
one admitted before it; the longer one keeps its KV blocks and resumes after
it. A paused long prefill does not age: under a steady stream of shorter long
prompts it waits, holding its blocks and sequence slot.

Enable with:
    --scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler
    VLLM_TPU_FOLLOW_SHARED_PREFIX=1 (optional)
    TPU_PREFIX_AWARE_SHORT_PROMPTS=first or first-short-step (optional)
    TPU_PREFIX_AWARE_SHORT_TOKENS=2048 (optional, with short prompts)
    TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX=1 (optional)
    TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK=1 (optional, with short prompts)
    TPU_PREFIX_AWARE_RANK_WITH_TIER=1 (optional, with an offloading connector)
    TPU_PREFIX_AWARE_MAX_LONG_RUNNING=1 (optional)
    TPU_PREFIX_AWARE_LONG_TOKENS=8192 (optional, with MAX_LONG_RUNNING)
    TPU_PREFIX_AWARE_STEP_FILL=1 (optional, with MAX_LONG_RUNNING)
    XCLIMB_PREFIX_AWARE_LONG_SRPT=1 (optional, with MAX_LONG_RUNNING)
    XCLIMB_PREFIX_AWARE_LONG_SRPT_SLOTS=3 (optional, with LONG_SRPT)
    XCLIMB_PREFIX_AWARE_LONG_SRPT_WEIGHT=0.75 (optional, with LONG_SRPT)
    TPU_PREFIX_AWARE_SRPF=1 (optional, without short prompts first)
    TPU_PREFIX_AWARE_SRPF_CHUNK=0 (optional, with SRPF)
    TPU_PREFIX_AWARE_SRPF_LONG_SLOTS=3 (optional, with SRPF and MAX_LONG_RUNNING)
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


def _fill_long_chunk_enabled() -> bool:
    """Host-only compile-cache-invariant knob enabling dynamic mixed-step long
    prefill chunk filling (XCLIMB_PREFIX_AWARE_FILL_LONG_CHUNK=1)."""
    return os.getenv("XCLIMB_PREFIX_AWARE_FILL_LONG_CHUNK", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _max_long_running_override() -> int | None:
    """Host-only override of TPU_PREFIX_AWARE_MAX_LONG_RUNNING that preserves
    compile-cache keys (XCLIMB_PREFIX_AWARE_MAX_LONG_RUNNING)."""
    raw = os.getenv("XCLIMB_PREFIX_AWARE_MAX_LONG_RUNNING", "").strip()
    return max(0, int(raw)) if raw else None


def _srpt_bypass_max_tokens() -> int:
    """Host-only compile-cache-invariant upper uncached-token bound for dynamic
    SRPT long-prefill bypass (XCLIMB_PREFIX_AWARE_SRPT_BYPASS_MAX_TOKENS)."""
    raw = os.getenv("XCLIMB_PREFIX_AWARE_SRPT_BYPASS_MAX_TOKENS", "").strip()
    return max(0, int(raw)) if raw else 0


def _srpt_bypass_ratio() -> float:
    """Minimum ratio (main_long_remaining / candidate_uncached) required before
    a medium-long prompt can bypass an active giant prefill."""
    raw = os.getenv("XCLIMB_PREFIX_AWARE_SRPT_BYPASS_RATIO", "").strip()
    return max(1.0, float(raw)) if raw else 3.0


def _srpt_bypass_prio_enabled() -> bool:
    """Whether an admitted SRPT bypass prefill receives full-step priority over
    the giant prefill when no non-long work is waiting."""
    raw = os.getenv("XCLIMB_PREFIX_AWARE_SRPT_BYPASS_PRIO", "").strip().lower()
    if not raw:
        return True
    return raw not in ("0", "false", "no", "off")


def _srpt_bypass_max_consec() -> int:
    """Maximum consecutive steps the giant prefill may receive < orig_chunk
    tokens before forcing a fair shared step."""
    raw = os.getenv("XCLIMB_PREFIX_AWARE_SRPT_BYPASS_MAX_CONSEC", "").strip()
    return max(1, int(raw)) if raw else 16


def _long_max_wait_s() -> float:
    """Host-only compile-cache-invariant aging threshold in seconds for waiting
    long prefills competing for MAX_LONG_RUNNING slots without jumping ahead of
    short or warm prompts (XCLIMB_PREFIX_AWARE_LONG_MAX_WAIT_S)."""
    raw = os.getenv("XCLIMB_PREFIX_AWARE_LONG_MAX_WAIT_S", "").strip()
    return max(0.0, float(raw)) if raw else 0.0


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
    fill_long_chunk = False
    _step_fill_defer_long = False
    srpt_bypass_max_tokens = 0
    srpt_bypass_ratio = 3.0
    srpt_bypass_prio = True
    srpt_bypass_max_consec = 16
    long_max_wait_s: float = 0.0
    long_srpt = False
    long_srpt_slots = 3
    long_srpt_weight = 0.75
    _long_srpt_blocked: frozenset[str] = frozenset()
    _srpt_consec_prio_steps = 0
    _srpt_skip_prio_once = False
    _srpt_blocked_main_id: str | None = None
    _srpt_pending_admit_id: str | None = None
    _srpt_active_main_id: str | None = None
    _srpt_bypass_ids: frozenset[str] | set[str] = frozenset()
    _srpt_prio_cap_by_req: dict[str, int] | None = None
    srpf = False
    _srpf_caps: dict[str, int] | None = None
    srpf_chunk = 0
    _srpf_planned_waiting: frozenset[str] = frozenset()
    _srpf_running_only = False
    # Scheduler.__init__ sets these to sets; the frozenset class defaults only
    # serve instances built without __init__ (tests).
    # pyrefly: ignore[bad-override-mutable-attribute]
    finished_recving_kv_req_ids: frozenset[str] | set[str] = frozenset()
    # pyrefly: ignore[bad-override-mutable-attribute]
    failed_recving_kv_req_ids: frozenset[str] | set[str] = frozenset()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._paw_n = 0
        self._paw_cold_tokens = 0
        self._paw_prompt_tokens = 0
        self._paw_scoring_broken = False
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
        self.fill_long_chunk = _fill_long_chunk_enabled()
        self._step_fill_defer_long = False
        self.srpt_bypass_max_tokens = _srpt_bypass_max_tokens()
        self.srpt_bypass_ratio = _srpt_bypass_ratio()
        self.srpt_bypass_prio = _srpt_bypass_prio_enabled()
        self.srpt_bypass_max_consec = _srpt_bypass_max_consec()
        self.long_max_wait_s = _long_max_wait_s()
        self.long_srpt = envs.XCLIMB_PREFIX_AWARE_LONG_SRPT
        self.long_srpt_slots = envs.XCLIMB_PREFIX_AWARE_LONG_SRPT_SLOTS
        self.long_srpt_weight = envs.XCLIMB_PREFIX_AWARE_LONG_SRPT_WEIGHT
        self._long_srpt_blocked = frozenset()
        self._srpt_consec_prio_steps = 0
        self._srpt_skip_prio_once = False
        self._srpt_blocked_main_id = None
        self._srpt_pending_admit_id = None
        self._srpt_active_main_id = None
        self._srpt_bypass_ids = set()
        self._srpt_prio_cap_by_req = None
        self.srpf = envs.TPU_PREFIX_AWARE_SRPF
        self.srpf_chunk = (
            envs.TPU_PREFIX_AWARE_SRPF_CHUNK or self.max_num_scheduled_tokens // 2
        )
        self.srpf_long_slots = envs.TPU_PREFIX_AWARE_SRPF_LONG_SLOTS
        self._srpf_caps = None

        if self.shorts_take_oldest_chunk and self.short_prompt_tokens is None:
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_SHORTS_TAKE_OLDEST_CHUNK needs short prompts "
                "first; set TPU_PREFIX_AWARE_SHORT_PROMPTS or unset it."
            )

        if self.long_srpt and not (
            0 < self.max_long_running < self.long_srpt_slots
            and self.long_srpt_weight >= 0
            and self.srpt_bypass_max_tokens <= 0
            and self.short_step_tokens is None
        ):
            raise NotImplementedError(
                "XCLIMB_PREFIX_AWARE_LONG_SRPT needs "
                "TPU_PREFIX_AWARE_MAX_LONG_RUNNING >= 1 below "
                "XCLIMB_PREFIX_AWARE_LONG_SRPT_SLOTS, "
                "XCLIMB_PREFIX_AWARE_LONG_SRPT_WEIGHT >= 0, and neither "
                "XCLIMB_PREFIX_AWARE_SRPT_BYPASS_MAX_TOKENS nor "
                "TPU_PREFIX_AWARE_SHORT_PROMPTS=first-short-step."
            )
        if self.srpf and (
            self.short_prompt_tokens is not None
            or self.long_srpt
            or self.srpt_bypass_max_tokens > 0
            or not self.scheduler_config.enable_chunked_prefill
            or getattr(self.vllm_config.model_config, "runner_type", None) == "pooling"
            or (self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align")
            or self.scheduler_config.disable_chunked_mm_input
        ):
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_SRPF chunks every prompt itself; it needs "
                "chunked prefill and a generative model without Mamba-aligned "
                "chunks or unchunked multimodal inputs, "
                "TPU_PREFIX_AWARE_SHORT_PROMPTS=off, and neither "
                "XCLIMB_PREFIX_AWARE_LONG_SRPT nor "
                "XCLIMB_PREFIX_AWARE_SRPT_BYPASS_MAX_TOKENS."
            )
        if self.srpf_long_slots and not (
            self.srpf and 0 < self.max_long_running < self.srpf_long_slots
        ):
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_SRPF_LONG_SLOTS needs TPU_PREFIX_AWARE_SRPF and "
                "TPU_PREFIX_AWARE_MAX_LONG_RUNNING >= 1 below it."
            )
        if self.policy != SchedulingPolicy.FCFS and (
            self.short_prompt_tokens is not None
            or self.hold_shared_prefix
            or self.max_long_running > 0
            or self.srpf
        ):
            raise NotImplementedError(
                "Short prompts first, the shared-prefix hold, the running "
                "long-prefill cap and SRPF need the FCFS scheduling policy; use "
                "--scheduling-policy fcfs, or turn off "
                "TPU_PREFIX_AWARE_SHORT_PROMPTS, "
                "TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX, "
                "TPU_PREFIX_AWARE_MAX_LONG_RUNNING, and TPU_PREFIX_AWARE_SRPF."
            )
        if self._tier is not None and self._tier_warmth:
            raise NotImplementedError(
                "TPU_PREFIX_AWARE_RANK_WITH_TIER already counts the tier in the "
                "window's rank; unset TPU_PREFIX_AWARE_TIER_WARMTH."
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
            "short prompts take the oldest long chunk: %s; rank with tier: %s; "
            "max long running: %s; step fill: %s; fill long chunk: %s; "
            "srpt bypass: %s; long srpt: %s; srpf: %s)",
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
            "on" if self._tier is not None else "off",
            "off"
            if self.max_long_running <= 0
            else f"{self.max_long_running} (> {self.long_prefill_tokens} tokens)",
            "on" if self.step_fill else "off",
            "on" if self.fill_long_chunk else "off",
            "off"
            if self.srpt_bypass_max_tokens <= 0
            else (
                f"<= {self.srpt_bypass_max_tokens} tokens "
                f"(ratio>={self.srpt_bypass_ratio:g}, prio={self.srpt_bypass_prio}, "
                f"max_consec={self.srpt_bypass_max_consec})"
            ),
            f"{self.long_srpt_slots} slots, weight {self.long_srpt_weight:g}"
            if self.long_srpt
            else "off",
            f"up to {self.srpf_chunk} tokens per request"
            + (f", {self.srpf_long_slots} long slots" if self.srpf_long_slots else "")
            if self.srpf
            else "off",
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
        held = (
            self._hold_prompts_behind_running_prefixes()
            if self.hold_shared_prefix
            else []
        )
        withheld_queues: list[
            tuple[FCFSRequestQueue, dict[str, int], list[Request]]
        ] = []
        orig_chunk = self.scheduler_config.long_prefill_token_threshold
        self._srpt_pending_admit_id = None
        self._srpt_active_main_id = None
        self._srpt_prio_cap_by_req = None
        pending_admit_id: str | None = None
        active_main_id: str | None = None
        had_prio_cap = False
        try:
            if self.long_srpt:
                self._order_long_prefills_by_remaining()
            if self.max_long_running > 0:
                withheld_queues = self._hold_excess_long_prompts(throttle_prefills)
                pending_admit_id = self._srpt_pending_admit_id
                active_main_id = self._srpt_active_main_id
                had_prio_cap = self._srpt_prio_cap_by_req is not None
            if self.srpf:
                self._plan_srpf(orig_chunk)
            if self.short_prompt_tokens is not None:
                output = self._schedule_short_prompts_first(throttle_prefills)
            else:
                output = super().schedule(throttle_prefills)
        finally:
            self.scheduler_config.long_prefill_token_threshold = orig_chunk
            self._step_fill_defer_long = False
            self._srpt_pending_admit_id = None
            self._srpt_active_main_id = None
            self._srpt_prio_cap_by_req = None
            self._srpf_caps = None
            self._carriers = set()
            for queue, orig_pos, withheld in withheld_queues:
                self._restore_withheld_requests(queue, orig_pos, withheld)
            for request in reversed(held):
                self.waiting.prepend_request(request)
        if self.short_prompt_tokens is not None or self.max_long_running > 0:
            self._note_admitted_prompts(output)
        elif self.hold_shared_prefix or self._tier is not None or self.srpf:
            self._forget_requests_that_left_waiting()
        if self.long_srpt and pending_admit_id is not None:
            self._note_long_srpt_admission(output, pending_admit_id)
        if self.srpt_bypass_max_tokens > 0 and self.max_long_running > 0:
            self._update_srpt_post_schedule(
                output, orig_chunk, pending_admit_id, active_main_id, had_prio_cap
            )
        if self.follow_shared_prefix:
            self._restore_rejoined_places()
        if self.srpf:
            # A waiting prompt given a share it could not take (no free KV
            # blocks) left that share unused while running prefills got less:
            # plan the next step over the running prefills alone.
            admitted = {new.req_id for new in output.scheduled_new_reqs}
            admitted |= output.scheduled_cached_reqs.resumed_req_ids
            deferred = (throttle_prefills and not self.prefill_capacity_bound) and any(
                not r.is_prefill_chunk for r in self.running
            )
            if not deferred:
                self._srpf_running_only = bool(self._srpf_planned_waiting - admitted)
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

    def _schedule_short_prompts_first(self, throttle_prefills: bool) -> SchedulerOutput:
        full_step = self.max_num_scheduled_tokens
        reserved = 0
        if not self._skip_short_prompts:
            self._short_step = self._starts_short_step()
            if self._short_step:
                assert self.short_step_tokens is not None
                self.max_num_scheduled_tokens = self.short_step_tokens
            self._short_prompts_present = (
                self.shorts_take_oldest_chunk and self._has_short_prompts()
            )
            reserved = self._reserve_for_short_prompts()
        if reserved:
            self._running_prefill_budget = max(
                self.max_num_scheduled_tokens
                - self._decode_tokens()
                - reserved
                - self._full_chunk_tokens(),
                0,
            )
        prev_remote_kv_ids = (
            {
                r.request_id
                for r in self.skipped_waiting
                if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            }
            if reserved and self.skipped_waiting
            else set()
        )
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

    def _has_short_prompts(self) -> bool:
        """Whether a short prompt is in prefill, or waits with a sequence slot
        free to start it."""
        if self._pause_state != PauseState.UNPAUSED:
            return False
        if any(r.is_prefill_chunk and self._is_short_prompt(r) for r in self.running):
            return True
        return self._free_sequence_slots() > 0 and bool(self._short_waiting_chunks())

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
        prefills = [r for r in self.running if r.is_prefill_chunk]
        if all(self._is_short_prompt(r) for r in prefills):
            return False
        _, started = fit_short_prompts(
            ((None, chunk) for chunk in self._short_waiting_chunks()),
            self._short_prefill_chunks(prefills),
            self.short_step_tokens,
            self._free_sequence_slots(),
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
        held_ids = {request.request_id for request in held}
        for request_id in self._held_last_step - held_ids:
            self._evict_cached_lookup(request_id)
        self._held_last_step = held_ids
        if held:
            waiting = self.waiting
            assert isinstance(waiting, FCFSRequestQueue)
            waiting.remove_requests(held)
        return held

    def _held_prompts(self) -> list[Request]:
        if self._pause_state != PauseState.UNPAUSED:
            return []
        prefills = [r for r in self.running if r.is_prefill_chunk]
        if not prefills:
            return []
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
        if self._srpt_prio_cap_by_req is not None:
            prio_cap = self._srpt_prio_cap_by_req.get(request.request_id)
            if prio_cap is not None and num_new_tokens > prio_cap:
                num_new_tokens = prio_cap
        if self._srpf_caps is not None:
            srpf_cap = self._srpf_caps.get(request.request_id)
            if srpf_cap is not None and num_new_tokens > srpf_cap:
                num_new_tokens = srpf_cap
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
        longs = (
            r
            for r in self.running
            if r.is_prefill_chunk and not self._is_short_prompt(r)
        )
        return request is next(longs, None)

    def _full_chunk_tokens(self) -> int:
        return sum(
            self._chunk(r.num_tokens - r.num_computed_tokens)
            for r in self.running
            if r.is_prefill_chunk
            and not self._is_short_prompt(r)
            and self._keeps_full_chunk(r)
        )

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
        reserved, _ = fit_short_prompts(
            ((None, chunk) for chunk in self._short_waiting_chunks()),
            self._short_prefill_chunks(prefills),
            free_tokens,
            self._free_sequence_slots(),
        )
        return min(reserved, free_tokens)

    def _short_prefill_chunks(self, prefills: list[Request]) -> int:
        """Tokens of this step's chunks of the running short prefills."""
        return sum(
            self._chunk(r.num_tokens - r.num_computed_tokens)
            for r in prefills
            if self._is_short_prompt(r)
        )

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

    def _discard_srpt_bypass(self, req_id: str) -> None:
        if isinstance(self._srpt_bypass_ids, set):
            self._srpt_bypass_ids.discard(req_id)
        if self._srpt_blocked_main_id == req_id:
            self._srpt_blocked_main_id = None

    def _forget_requests_that_left(self) -> None:
        for request_id in self._uncached_admitted.keys() - self.requests.keys():
            del self._uncached_admitted[request_id]
        for request_id in self._long_admitted.keys() - self.requests.keys():
            del self._long_admitted[request_id]
        if isinstance(self._srpt_bypass_ids, set) and self._srpt_bypass_ids:
            for request_id in list(self._srpt_bypass_ids):
                if request_id not in self.requests:
                    self._srpt_bypass_ids.discard(request_id)
        if (
            self._srpt_blocked_main_id is not None
            and self._srpt_blocked_main_id not in self.requests
        ):
            self._srpt_blocked_main_id = None
        self._forget_requests_that_left_waiting()

    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        req_id = request.request_id
        self._long_admitted.pop(req_id, None)
        if req_id in self._srpt_bypass_ids:
            self._discard_srpt_bypass(req_id)
            main_long = next(
                (
                    r
                    for r in self.running
                    if r.request_id != req_id and self._is_long_running_prefill(r)
                ),
                None,
            )
            if main_long is not None:
                self._srpt_blocked_main_id = main_long.request_id
        elif self._srpt_blocked_main_id == req_id:
            self._srpt_blocked_main_id = None
        super()._preempt_request(
            request, timestamp, drop_stale_output=drop_stale_output
        )

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        aborted = super().finish_requests(request_ids, finished_status)
        for request in aborted:
            req_id = request.request_id
            self._long_admitted.pop(req_id, None)
            self._uncached_admitted.pop(req_id, None)
            self._evict_cached_lookup(req_id)
            self._tier_cache.pop(req_id, None)
            self._followers.pop(req_id, None)
            self._followed_steps.pop(req_id, None)
            self._rejoins.pop(req_id, None)
            self._held_last_step.discard(req_id)
            self._discard_srpt_bypass(req_id)
        return aborted

    def _prune_stale_long_admitted(self) -> None:
        for req_id in list(self._long_admitted):
            req = self.requests.get(req_id)
            if req is None or req.status != RequestStatus.RUNNING:
                del self._long_admitted[req_id]
        if isinstance(self._srpt_bypass_ids, set) and self._srpt_bypass_ids:
            for req_id in list(self._srpt_bypass_ids):
                req = self.requests.get(req_id)
                if (
                    req is None
                    or (
                        req.status != RequestStatus.RUNNING
                        and req.status != RequestStatus.WAITING_FOR_REMOTE_KVS
                    )
                    or req.num_computed_tokens >= req.num_prompt_tokens
                ):
                    self._srpt_bypass_ids.discard(req_id)
        if self._srpt_blocked_main_id is not None:
            main_req = self.requests.get(self._srpt_blocked_main_id)
            if (
                main_req is None
                or main_req.status != RequestStatus.RUNNING
                or main_req.num_computed_tokens >= main_req.num_prompt_tokens
            ):
                self._srpt_blocked_main_id = None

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
            else self._admission_cached_tokens(request)
        )
        return max(request.num_prompt_tokens - warm, 0)

    def _is_long_waiting_prompt(self, request: Request) -> bool:
        uncached = self._uncached_prompt_waiting_tokens(request)
        return uncached is not None and uncached > self.long_prefill_tokens

    def _has_non_long_prefill_work(self) -> bool:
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
        for req in chain(self.skipped_waiting, self.waiting):
            uncached = self._uncached_prompt_waiting_tokens(req)
            if uncached is not None and uncached <= non_long_limit:
                return True
        return False

    def _step_fill_slots(
        self, running_long: list[Request], defer_prefills: bool
    ) -> tuple[int, int]:
        """Return ``(extra_long_slots, rem_budget_before_shorts)`` when
        finishing long prefills leave unused step budget after running requests
        and admissible non-long waiting prompts."""
        if defer_prefills:
            return 0, 0
        if (
            self.short_step_tokens is not None
            and not self._skip_short_prompts
            and self._starts_short_step()
        ):
            return 0, 0
        free_slots = self._free_sequence_slots()
        if free_slots <= 0:
            return 0, 0

        running_prefill_cap: int | None = None
        if self.short_prompt_tokens is not None and not self._skip_short_prompts:
            prev_present = self._short_prompts_present
            try:
                self._short_prompts_present = (
                    self.shorts_take_oldest_chunk and self._has_short_prompts()
                )
                reserved = self._reserve_for_short_prompts()
                if reserved:
                    running_prefill_cap = max(
                        self.max_num_scheduled_tokens
                        - self._decode_tokens()
                        - reserved
                        - self._full_chunk_tokens(),
                        0,
                    )
            finally:
                self._short_prompts_present = prev_present

        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        token_budget = self.max_num_scheduled_tokens
        input_budget = self.scheduler_config.max_num_batched_tokens
        chunk_threshold = self.scheduler_config.long_prefill_token_threshold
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
            n = super()._reserve_prefill_lookahead(req, req.num_computed_tokens, n)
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
                and req.num_prompt_tokens - (req.num_computed_tokens + n)
                <= self.long_prefill_tokens
            ):
                finishing_long += 1

        still_long = len(running_long) - finishing_long
        vacated = self.max_long_running - still_long
        if vacated <= 0 or token_budget <= 0 or input_budget <= draft_slots:
            return 0, 0

        rem_before_shorts = min(token_budget, input_budget - draft_slots)
        now = time.time()
        waiting_list = list(self.waiting)
        in_win = waiting_list[: self.WINDOW]
        past_win = waiting_list[self.WINDOW :]
        win_shorts = [
            (self._rank_and_warmth(q, now)[0], q, uncached)
            for q in in_win
            if (uncached := self._uncached_prompt_waiting_tokens(q)) is not None
            and uncached <= self.long_prefill_tokens
        ]
        win_shorts.sort(key=lambda item: item[0])
        ordered_shorts: list[int] = []
        for q in self.skipped_waiting:
            uncached = self._uncached_prompt_waiting_tokens(q)
            if uncached is not None and uncached <= self.long_prefill_tokens:
                ordered_shorts.append(uncached)
        ordered_shorts.extend(u for _, _, u in win_shorts)
        for q in past_win:
            uncached = self._uncached_prompt_waiting_tokens(q)
            if uncached is not None and uncached <= self.long_prefill_tokens:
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

    def _fill_long_chunk_threshold(self, orig_chunk: int, defer_prefills: bool) -> int:
        """Compute an expanded per-step chunk threshold for an active long
        prefill when non-long work in this step uses less than
        ``max_num_scheduled_tokens - orig_chunk * max_long_running`` tokens.

        Every non-long request still receives its full ``orig_chunk``-capped
        allocation in the same step (and the same compiled step bucket), while
        the active long prefill consumes the remaining budget that would
        otherwise be padded with zeros.
        """
        if (
            not self.fill_long_chunk
            or self.short_step_tokens is not None
            or defer_prefills
        ):
            return orig_chunk

        running_admitted_long = [
            r
            for r in self.running
            if r.is_prefill_chunk
            and r.num_computed_tokens < r.num_prompt_tokens
            and self._is_admitted_long_prefill(r)
        ]
        lanes = self._long_lanes()
        if not self.long_srpt and (
            len(running_admitted_long) > self.max_long_running
            or len(self._carriers) > self.max_long_running
        ):
            return orig_chunk
        if not running_admitted_long and (
            self._free_sequence_slots() <= 0
            or not any(
                self._is_long_waiting_prompt(r)
                for r in chain(self.skipped_waiting, self.waiting)
            )
        ):
            return orig_chunk

        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        step_budget = self.max_num_scheduled_tokens
        input_budget = self.scheduler_config.max_num_batched_tokens
        min_rem_needed = orig_chunk * lanes

        non_long_tokens = 0
        non_long_reqs = 0
        for req in self.running:
            if not req.is_prefill_chunk:
                n = max(
                    req.num_tokens_with_spec
                    + req.num_output_placeholders
                    - req.num_computed_tokens,
                    1,
                )
                non_long_tokens += min(n, step_budget)
                non_long_reqs += 1
            elif (
                req.num_computed_tokens < req.num_prompt_tokens
                and not self._is_admitted_long_prefill(req)
            ):
                rem = max(req.num_prompt_tokens - req.num_computed_tokens, 1)
                non_long_tokens += min(rem, orig_chunk)
                non_long_reqs += 1

        rem_for_long = min(
            step_budget - non_long_tokens,
            input_budget - non_long_tokens - draft_slots * (non_long_reqs + lanes),
        )
        if rem_for_long <= min_rem_needed:
            return orig_chunk

        free_slots = self._free_sequence_slots()
        if free_slots > 0:
            non_long_limit = max(
                self.long_prefill_tokens, self.short_prompt_tokens or 0
            )
            for req in chain(self.skipped_waiting, self.waiting):
                if free_slots <= 0:
                    break
                uncached = self._uncached_prompt_waiting_tokens(req)
                if uncached is None or uncached > non_long_limit:
                    continue
                non_long_tokens += min(max(uncached, 1), orig_chunk)
                non_long_reqs += 1
                free_slots -= 1
                rem_for_long = min(
                    step_budget - non_long_tokens,
                    input_budget
                    - non_long_tokens
                    - draft_slots * (non_long_reqs + lanes),
                )
                if rem_for_long <= min_rem_needed:
                    return orig_chunk

        return max(orig_chunk, rem_for_long // lanes)

    def _plan_srpf(self, orig_chunk: int) -> None:
        """Cap every prompt prefill's tokens this step (``_srpf_caps``): in
        order of tokens left, shortest first, each takes up to ``srpf_chunk``,
        then what the step has left goes in the same order to the prefills
        with at most ``long_prefill_tokens`` left. A running prefill the
        budget does not reach gets 0; a waiting prompt outside the plan takes
        what the step has left."""
        self._srpf_planned_waiting = frozenset()
        if self._pause_state != PauseState.UNPAUSED:
            return
        step = self.max_num_scheduled_tokens
        self.scheduler_config.long_prefill_token_threshold = step
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        budget = (
            min(step, self.scheduler_config.max_num_batched_tokens)
            - self._decode_tokens()
        )
        running = [r for r in self.running if r.is_prefill_chunk]
        order = [(r.num_tokens - r.num_computed_tokens, 0, r) for r in running]
        if not self._srpf_running_only:
            order += self._srpf_waiting_candidates()
        order.sort(key=lambda item: (item[0], item[1], item[2].arrival_time))
        if self.srpf_long_slots:
            # The long lanes go to the long prefills with the fewest tokens left.
            longs = [item for item in order if item[0] > self.long_prefill_tokens]
            paused = {id(item[2]) for item in longs[self.max_long_running :]}
            order = [item for item in order if id(item[2]) not in paused]
        caps = {r.request_id: 0 for r in running}
        carriers = [r for r in running if r.request_id in self._carriers]
        for left, request in chain(
            (
                (min(r.num_tokens - r.num_computed_tokens, orig_chunk), r)
                for r in carriers
            ),
            ((min(left, self.srpf_chunk), r) for left, _, r in order),
            ((left, r) for left, _, r in order if left <= self.long_prefill_tokens),
        ):
            given = caps.get(request.request_id, 0)
            slot = 0 if given else draft_slots
            take = min(left - given, budget - slot)
            if take <= 0:
                continue
            caps[request.request_id] = given + take
            budget -= take + slot
        self._srpf_caps = caps
        self._srpf_planned_waiting = frozenset(
            caps.keys() - {r.request_id for r in running}
        )

    def _srpf_long_preemptor(self, running_long: list[Request]) -> Request | None:
        """The waiting long prompt admitted beside the running long prefills:
        the one with the fewest uncached tokens, when fewer than
        ``srpf_long_slots`` long prefills run, every long slot is taken, and it
        has fewer tokens left than each of them."""
        if not self.max_long_running <= len(running_long) < self.srpf_long_slots:
            return None
        if self._free_sequence_slots() <= 0:
            return None
        best: tuple[int, Request] | None = None
        waiting = chain(self.skipped_waiting, islice(self.waiting, self.WINDOW))
        for request in waiting:
            uncached = self._uncached_prompt_waiting_tokens(request)
            if uncached is None or uncached <= self.long_prefill_tokens:
                continue
            if best is None or uncached < best[0]:
                best = (uncached, request)
        if best is None:
            return None
        least_left = min(r.num_tokens - r.num_computed_tokens for r in running_long)
        return best[1] if best[0] < least_left else None

    def _srpf_waiting_candidates(self) -> list[tuple[int, int, Request]]:
        """``(tokens left, 1, request)`` of the waiting prompts this step can
        admit, in the order the waiting loop admits them (``skipped_waiting``
        first, each queue by ``_promote_warmest``'s rank), up to the free
        sequence slots. A prompt whose admission starts a tier load is left
        out: it computes nothing this step."""
        now = time.time()
        candidates = []
        for queue in (self.skipped_waiting, self.waiting):
            ranked = []
            for request in islice(queue, self.WINDOW):
                left = self._uncached_prompt_waiting_tokens(request)
                if not left:
                    continue
                defer = self._step_fill_defer_long and self._is_long_waiting_prompt(
                    request
                )
                rank = self._rank_and_warmth(request, now)[0]
                ranked.append(((defer, *rank), left, request))
            ranked.sort(key=lambda item: item[0])
            candidates += [(left, 1, request) for _, left, request in ranked]
        admitted = (c for c in candidates if not self._starts_tier_load(c[2]))
        return list(islice(admitted, max(self._free_sequence_slots(), 0)))

    def _starts_tier_load(self, request: Request) -> bool:
        """Whether admitting this waiting prompt loads offload-tier chunks
        first, so it computes nothing this step."""
        if self._tier is None or request.num_computed_tokens > 0:
            return False
        tier_end = self._tier_prefix_by_request.get(request.request_id)
        return tier_end is not None and tier_end > self._cached_prefix_tokens(request)

    def _long_lanes(self) -> int:
        """How many running long prefills the step's long-prefill budget is
        split between. Under long SRPT one takes all it can, in the long SRPT
        order, and the next takes what it leaves."""
        return 1 if self.long_srpt else self.max_long_running

    def _order_long_prefills_by_remaining(self) -> None:
        """Order the running long prefills by ``_long_srpt_priority``.

        The first keeps the place the first of them held in the running queue,
        so it gets its budget first (and with short prompts first keeps its
        full chunk); the others move behind every other running request, so
        they take only the budget left after the shorter prompts' chunks.
        """
        places = [
            i for i, r in enumerate(self.running) if self._is_admitted_long_prefill(r)
        ]
        if len(places) < 2:
            return
        first, *rest = sorted(
            (self.running[i] for i in places),
            key=lambda r: self._long_srpt_priority(
                r, r.num_prompt_tokens - r.num_computed_tokens
            ),
        )
        moved = set(places[1:])
        others = [r for i, r in enumerate(self.running) if i not in moved]
        others[places[0]] = first
        self.running[:] = others + rest

    def _plan_long_srpt(
        self, running_long: list[Request]
    ) -> tuple[Request, int] | None:
        """The waiting long prompt admitted this step beside running long
        prefills that hold every long slot, with its uncached tokens, or None:
        the first in the long SRPT order of those that order ahead of a
        running long prefill."""
        if not self.max_long_running <= len(running_long) < self.long_srpt_slots:
            return None
        if self._free_sequence_slots() <= 0:
            return None
        if frozenset(r.request_id for r in running_long) == self._long_srpt_blocked:
            return None
        last = max(
            self._long_srpt_priority(r, r.num_prompt_tokens - r.num_computed_tokens)
            for r in running_long
        )
        now = time.time()
        best_key: tuple[int, int, float, float, float] | None = None
        best: tuple[Request, int] | None = None
        for src_prio, queue in ((0, self.skipped_waiting), (1, self.waiting)):
            for request in islice(queue, self.WINDOW):
                uncached = self._uncached_prompt_waiting_tokens(request)
                if uncached is None or uncached <= self.long_prefill_tokens:
                    continue
                priority = self._long_srpt_priority(request, uncached)
                if priority >= last:
                    continue
                # _rank_key's preemption tier and MAX_WAIT_S aging, then the order.
                tier, aged, arrival = self._rank_key(request, 0, now)
                key = (src_prio, tier, aged, priority, arrival)
                if best_key is None or key < best_key:
                    best_key, best = key, (request, uncached)
        return best

    def _long_srpt_tokens_returned(self, request: Request) -> int:
        """Tokens a prefill hands back when it ends: its whole prompt."""
        return request.num_prompt_tokens

    def _long_srpt_priority(self, request: Request, left: int) -> float:
        """Long SRPT order, lowest first: prompt tokens left to compute over
        the prompt's length to the power XCLIMB_PREFIX_AWARE_LONG_SRPT_WEIGHT.
        At 0 this is shortest remaining first; at 1 it is Smith's rule with
        the prompt length as weight, which serves the prompts that return the
        most tokens per token computed (a deep cached context) first."""
        weight = max(self._long_srpt_tokens_returned(request), 1)
        return left / weight**self.long_srpt_weight

    def _share_long_budget(self, admitted: tuple[Request, int] | None) -> None:
        """Cap each running long prefill's tokens this step so the long-prefill
        budget (the chunk threshold, which leaves the other prompts' chunks
        out) goes in the long SRPT order, a long prompt admitted this step
        (``admitted``: the request and its uncached tokens) included. Running
        requests are scheduled before waiting ones, so without the caps a long
        prefill behind the first would take the budget left for waiting
        prompts."""
        lefts: list[tuple[float, int, Request | None]] = [
            (self._long_srpt_priority(r, left), left, r)
            for r in self.running
            if self._is_admitted_long_prefill(r)
            for left in (r.num_prompt_tokens - r.num_computed_tokens,)
        ]
        if admitted is not None:
            lefts.append((self._long_srpt_priority(*admitted), admitted[1], None))
        if len(lefts) < 2:
            self._srpt_prio_cap_by_req = None
            return
        budget = (
            self.scheduler_config.long_prefill_token_threshold
            or self.max_num_scheduled_tokens
        )
        caps: dict[str, int] = {}
        for _, left, request in sorted(lefts, key=lambda item: item[0]):
            take = min(left, budget)
            if request is not None:
                caps[request.request_id] = take
            budget -= take
        self._srpt_prio_cap_by_req = caps

    def _note_long_srpt_admission(self, output: SchedulerOutput, admit_id: str) -> None:
        """After a step that tried a long-SRPT admission: when the prompt was
        neither scheduled nor started loading its KV though the step had tokens
        left (no free KV blocks), try none again until the set of running long
        prefills changes."""
        request = self.requests.get(admit_id)
        keep_trying = (
            output.total_num_scheduled_tokens >= self.max_num_scheduled_tokens
            or any(new.req_id == admit_id for new in output.scheduled_new_reqs)
            or admit_id in output.scheduled_cached_reqs.resumed_req_ids
            or (
                request is not None
                and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and request not in self.waiting
            )
        )
        self._long_srpt_blocked = (
            frozenset()
            if keep_trying
            else frozenset(
                r.request_id for r in self.running if self._is_long_running_prefill(r)
            )
        )

    def _plan_srpt_step(
        self,
        orig_chunk: int,
        running_long: list[Request],
        defer_prefills: bool,
    ) -> tuple[int | None, str | None, bool]:
        """Plan dynamic SRPT long-prefill bypass for this step.

        Returns ``(chunk_override, srpt_admit_id, suppress_extra_long_admit)``:
        - ``chunk_override``: explicit ``long_prefill_token_threshold`` for this
          step, or ``None`` to use normal chunk sizing.
        - ``srpt_admit_id``: exact waiting/skipped long request ID permitted to
          bypass ``max_long_running`` this step, or ``None``.
        - ``suppress_extra_long_admit``: when ``True``, withhold all other
          waiting long prompts (no extra ``step_fill`` admissions).
        """
        if (
            self.srpt_bypass_max_tokens <= 0
            or self.max_long_running <= 0
            or self.short_step_tokens is not None
            or getattr(self.vllm_config.model_config, "runner_type", None) == "pooling"
        ):
            return None, None, False

        bypass_ids = self._srpt_bypass_ids
        running_bypass = [
            r
            for r in self.running
            if r.request_id in bypass_ids
            and r.is_prefill_chunk
            and r.num_computed_tokens < r.num_prompt_tokens
        ]
        skipped_bypass = [r for r in self.skipped_waiting if r.request_id in bypass_ids]
        main_longs = [r for r in running_long if r.request_id not in bypass_ids]

        # 1. An SRPT bypass request is actively prefilling in self.running.
        if running_bypass:
            if not main_longs:
                for b_req in running_bypass:
                    self._discard_srpt_bypass(b_req.request_id)
                return None, None, False

            main_req = main_longs[0]
            b_req = running_bypass[0]
            self._srpt_active_main_id = main_req.request_id
            has_non_long = self._has_non_long_prefill_work()
            can_prio = (
                self.srpt_bypass_prio
                and not defer_prefills
                and not self._srpt_skip_prio_once
                and not has_non_long
                and self._decode_tokens() == 0
                and main_req.request_id not in self._carriers
                and self._srpt_consec_prio_steps < self.srpt_bypass_max_consec
                and 0 < orig_chunk < self.max_num_scheduled_tokens
            )
            if can_prio:
                rem_b = max(b_req.num_prompt_tokens - b_req.num_computed_tokens, 1)
                spec = self.vllm_config.speculative_config
                draft_slots = (
                    spec.max_num_new_slots_for_drafting if spec is not None else 0
                )
                step_budget = self.max_num_scheduled_tokens
                input_budget = self.scheduler_config.max_num_batched_tokens
                max_single_b = min(step_budget, input_budget - draft_slots)
                if rem_b >= max_single_b:
                    cap_main = 0
                else:
                    max_two_req = min(step_budget, input_budget - 2 * draft_slots)
                    cap_main = max(max_two_req - rem_b, 0)
                self._srpt_prio_cap_by_req = {
                    r.request_id: (cap_main if r is main_req else 0) for r in main_longs
                }
                return max(orig_chunk, step_budget), None, True

            # Shared step (fairness cap, carrier, PRIO=0, or yielding to short work):
            # keep orig_chunk (2048) so main_req gets 2048 and b_req gets 2048 (or
            # yields to short prompts via _is_capped).
            shared_chunk = (
                orig_chunk
                if not has_non_long
                else self._fill_long_chunk_threshold(orig_chunk, defer_prefills)
            )
            return shared_chunk, None, True

        # 2. An SRPT bypass request started async Raiden KV load in skipped_waiting.
        if skipped_bypass:
            b_req = skipped_bypass[0]
            if main_longs:
                self._srpt_active_main_id = main_longs[0].request_id
            if self._is_admittable_waiting_request(b_req):
                # Ready to resume into self.running: keep orig_chunk (2048+2048)
                # so main_req cannot consume the entire 4096 step ahead of b_req.
                return orig_chunk, b_req.request_id, True
            # Still WAITING_FOR_REMOTE_KVS: let main_req use full 4096 step while
            # DMA completes, and withhold additional bypasses.
            return None, None, True

        # 3. No active bypass: consider admitting at most 1 SRPT bypass beside
        # main_longs.
        if (
            len(main_longs) == self.max_long_running
            and not defer_prefills
            and not self._has_non_long_prefill_work()
            and self._decode_tokens() == 0
            and self._free_sequence_slots() > 0
            and not self._carriers
            and self._srpt_consec_prio_steps < self.srpt_bypass_max_consec
            and 0 < orig_chunk < self.max_num_scheduled_tokens
        ):
            main_req = min(
                main_longs,
                key=lambda r: r.num_prompt_tokens - r.num_computed_tokens,
            )
            main_rem = main_req.num_prompt_tokens - main_req.num_computed_tokens
            if (
                self._srpt_blocked_main_id != main_req.request_id
                and main_rem > self.long_prefill_tokens
                and self.srpt_bypass_ratio > 0
            ):
                max_b_uncached = min(
                    float(self.srpt_bypass_max_tokens),
                    main_rem / self.srpt_bypass_ratio,
                )
                if max_b_uncached > self.long_prefill_tokens:
                    now = time.time()
                    best_key: tuple[int, tuple[int, float, float]] | None = None
                    best_req: Request | None = None
                    for src_prio, q in (
                        (0, self.skipped_waiting),
                        (1, self.waiting),
                    ):
                        if not q:
                            continue
                        for cand in islice(q, self.WINDOW):
                            uncached = self._uncached_prompt_waiting_tokens(cand)
                            if (
                                uncached is None
                                or uncached <= self.long_prefill_tokens
                                or uncached > max_b_uncached
                            ):
                                continue
                            cand_key = (
                                src_prio,
                                self._rank_key(cand, uncached, now),
                            )
                            if best_key is None or cand_key < best_key:
                                best_key = cand_key
                                best_req = cand
                    if best_req is not None:
                        self._srpt_pending_admit_id = best_req.request_id
                        self._srpt_active_main_id = main_req.request_id
                        # Keep orig_chunk (2048) on the admission step so main_req
                        # takes 2048 and best_req admits with 2048 (full 4096 step).
                        return orig_chunk, best_req.request_id, True

        return None, None, False

    def _update_srpt_post_schedule(
        self,
        output: SchedulerOutput,
        orig_chunk: int,
        pending_admit_id: str | None,
        active_main_id: str | None,
        had_prio_cap: bool,
    ) -> None:
        if pending_admit_id is not None:
            admitted_new = any(
                new.req_id == pending_admit_id for new in output.scheduled_new_reqs
            )
            resumed_cached = (
                pending_admit_id in output.scheduled_cached_reqs.resumed_req_ids
            )
            req_obj = self.requests.get(pending_admit_id)
            started_remote_kv = (
                req_obj is not None
                and req_obj.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and req_obj not in self.waiting
            )
            if admitted_new or resumed_cached or started_remote_kv:
                if isinstance(self._srpt_bypass_ids, frozenset):
                    self._srpt_bypass_ids = set()
                self._srpt_bypass_ids.add(pending_admit_id)
            elif active_main_id is not None:
                # allocate_slots lacked KV blocks; block further SRPT attempts on
                # this main giant prefill so subsequent steps run at full 4096.
                self._srpt_blocked_main_id = active_main_id

        if had_prio_cap and output.total_num_scheduled_tokens == 0:
            self._srpt_skip_prio_once = True
        else:
            self._srpt_skip_prio_once = False

        self._prune_stale_long_admitted()

        if active_main_id is not None and (self._srpt_bypass_ids or had_prio_cap):
            sched_main = output.num_scheduled_tokens.get(active_main_id, 0)
            if had_prio_cap and (0 <= sched_main < orig_chunk):
                self._srpt_consec_prio_steps += 1
            elif sched_main >= orig_chunk:
                self._srpt_consec_prio_steps = 0
        else:
            self._srpt_consec_prio_steps = 0

    def _hold_excess_long_prompts(
        self, throttle_prefills: bool
    ) -> list[tuple[FCFSRequestQueue, dict[str, int], list[Request]]]:
        """Temporarily withhold waiting long prompts beyond the active
        ``max_long_running`` allowance for this step."""
        self._prune_stale_long_admitted()
        if self._pause_state != PauseState.UNPAUSED:
            return []

        defer_prefills = (
            throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)

        running_long = [r for r in self.running if self._is_long_running_prefill(r)]
        orig_chunk = self.scheduler_config.long_prefill_token_threshold
        srpt_chunk, srpt_admit_id, suppress_extra_long = self._plan_srpt_step(
            orig_chunk, running_long, defer_prefills
        )

        if srpt_chunk is not None:
            self.scheduler_config.long_prefill_token_threshold = srpt_chunk
        elif (
            0 < orig_chunk < self.max_num_scheduled_tokens
            and getattr(self.vllm_config.model_config, "runner_type", None) != "pooling"
        ):
            if not self._has_non_long_prefill_work():
                self.scheduler_config.long_prefill_token_threshold = max(
                    orig_chunk, self.max_num_scheduled_tokens // self._long_lanes()
                )
            elif self.fill_long_chunk:
                self.scheduler_config.long_prefill_token_threshold = (
                    self._fill_long_chunk_threshold(orig_chunk, defer_prefills)
                )
        if self.long_srpt and not defer_prefills:
            admit = self._plan_long_srpt(running_long)
            self._share_long_budget(admit)
            if admit is not None:
                srpt_admit_id = self._srpt_pending_admit_id = admit[0].request_id
                suppress_extra_long = True

        if self.srpf_long_slots and not defer_prefills and srpt_admit_id is None:
            admit = self._srpf_long_preemptor(running_long)
            if admit is not None:
                srpt_admit_id = admit.request_id
                suppress_extra_long = True

        allowed = max(self.max_long_running - len(running_long), 0)
        if not self.running:
            # Never deadlock when nothing is running.
            allowed = max(allowed, 1)

        step_fill_only = False
        rem_before_shorts = 0
        if suppress_extra_long:
            allowed = 0
        elif allowed == 0 and self.step_fill:
            extra, rem_before_shorts = self._step_fill_slots(
                running_long, defer_prefills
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

        if isinstance(self.skipped_waiting, FCFSRequestQueue) and self.skipped_waiting:
            short_need_in_waiting = 0
            if step_fill_only:
                chunk_cap = self.scheduler_config.long_prefill_token_threshold
                for q in chain(self.skipped_waiting, self.waiting):
                    u = self._uncached_prompt_waiting_tokens(q)
                    if u is not None and u <= self.long_prefill_tokens:
                        t = max(u, 1)
                        short_need_in_waiting += (
                            min(t, chunk_cap) if chunk_cap > 0 else t
                        )
            withheld_skipped: list[Request] = []
            eff_chunk = (
                self.scheduler_config.long_prefill_token_threshold
                or self.max_num_scheduled_tokens
            )
            for req in self.skipped_waiting:
                if self._is_long_waiting_prompt(req):
                    if srpt_admit_id is not None and req.request_id == srpt_admit_id:
                        srpt_admit_id = None
                        continue
                    starves_waiting_short = (
                        step_fill_only
                        and short_need_in_waiting > 0
                        and rem_before_shorts - eff_chunk < short_need_in_waiting
                    )
                    if allowed > 0 and not starves_waiting_short:
                        allowed -= 1
                    else:
                        withheld_skipped.append(req)
            if withheld_skipped:
                orig_pos_skip = {
                    r.request_id: idx for idx, r in enumerate(self.skipped_waiting)
                }
                self.skipped_waiting.remove_requests(withheld_skipped)
                withheld_queues.append(
                    (self.skipped_waiting, orig_pos_skip, withheld_skipped)
                )

        if isinstance(self.waiting, FCFSRequestQueue) and self.waiting:
            long_waiting = [r for r in self.waiting if self._is_long_waiting_prompt(r)]
            keep_ids: set[str] = set()
            if srpt_admit_id is not None:
                keep_ids.add(srpt_admit_id)
            if len(long_waiting) > allowed + len(keep_ids):
                if allowed > 0:
                    now = time.time()
                    target_keep = allowed + len(keep_ids)
                    win_ids: set[str] = set()
                    scored_win: list[tuple[tuple[int, float, float], str]] = []
                    for r in islice(self.waiting, self.WINDOW):
                        if (
                            self._is_long_waiting_prompt(r)
                            and r.request_id not in keep_ids
                        ):
                            win_ids.add(r.request_id)
                            if (
                                self.long_max_wait_s > 0.0
                                and (now - r.arrival_time) > self.long_max_wait_s
                            ):
                                tier = (
                                    _TIER_PREEMPTED
                                    if r.num_preemptions > 0
                                    else _TIER_NORMAL
                                )
                                key = (tier, -1.0, r.arrival_time)
                            else:
                                key = self._rank_and_warmth(r, now)[0]
                            scored_win.append((key, r.request_id))
                    if self.long_max_wait_s > 0.0:
                        for r in long_waiting:
                            if (
                                r.request_id not in keep_ids
                                and r.request_id not in win_ids
                                and (now - r.arrival_time) > self.long_max_wait_s
                            ):
                                tier = (
                                    _TIER_PREEMPTED
                                    if r.num_preemptions > 0
                                    else _TIER_NORMAL
                                )
                                scored_win.append(
                                    ((tier, -1.0, r.arrival_time), r.request_id)
                                )
                    scored_win.sort(key=lambda item: item[0])
                    keep_ids.update(rid for _, rid in scored_win[:allowed])
                    if len(keep_ids) < target_keep:
                        for req in long_waiting:
                            if req.request_id not in keep_ids:
                                keep_ids.add(req.request_id)
                                if len(keep_ids) == target_keep:
                                    break
                withheld_waiting = [
                    r for r in long_waiting if r.request_id not in keep_ids
                ]
                if withheld_waiting:
                    orig_pos_wait = {
                        r.request_id: idx for idx, r in enumerate(self.waiting)
                    }
                    self.waiting.remove_requests(withheld_waiting)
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
        newly_prepended = [r for r in queue if r.request_id not in orig_pos]
        survivors = [r for r in queue if r.request_id in orig_pos]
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
            return self._effective_computed_tokens(request), 0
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
        tier_tokens = (
            self._tier_tokens(request, hbm_tokens)
            if self._tier is None
            else self._tier_prefix_once(request, hbm_tokens) - hbm_tokens
        )
        return hbm_tokens + tier_tokens, tier_tokens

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
        now = time.time()
        scored = [(self._rank_and_warmth(r, now), r) for r in window]
        if self._step_fill_defer_long:

            def _eff_key(
                item: tuple[tuple[tuple[int, float, float], int, int], Request],
            ):
                rank = item[0][0]
                req = item[1]
                defer = 1 if self._is_long_waiting_prompt(req) else 0
                return (defer, rank[0], rank[1], rank[2])

            (best_rank, best_warmth, best_tier_tokens), best = min(scored, key=_eff_key)
            should_promote = best is not head and _eff_key(
                ((best_rank, best_warmth, best_tier_tokens), best)
            ) < _eff_key(scored[0])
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

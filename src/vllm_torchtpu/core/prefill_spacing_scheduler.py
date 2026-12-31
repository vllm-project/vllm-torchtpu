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
"""Shortest-prefill-first admission with decode-only spacing of long prompts.

Every running request decodes inside every step, so a long prompt admitted as
back-to-back full chunks makes all decoding requests wait through a train of
the slowest steps, and vLLM's RUNNING-before-WAITING order lets that train take
the budget ahead of short waiting prompts. On top of PrefixAwareScheduler's
warmest-first admission, each step this scheduler:

* sorts the waiting window by uncached prompt tokens (not only its head) and
  orders RUNNING as decodes, then prefill chunks by remaining prompt tokens;
* leaves, from a running prefill chunk's share of the budget, the uncached
  tokens of the waiting requests that are shorter than it and that the free
  running slots can admit, so shorter prompts are prefilled first and the
  longer chunk takes what is left (shortest remaining prefill first over both
  queues). A chunk that gets less than one KV block for
  ``VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS`` steps in a row is no longer cut;
* after a step that runs a chunk of a prompt with at least
  ``VLLM_TPU_PREFILL_SPACING_MIN_TOKENS`` tokens left, owes
  ``VLLM_TPU_PREFILL_SPACING_FRAC`` times that kind of step's measured time in
  decode-only steps, and defers all prefill while the debt is positive and
  requests decode (KV loads still start). Step times are moving averages of
  the time between consecutive ``update_from_output`` calls per kind of step,
  timed only while the next step is already queued (async scheduling), so no
  chunk is spaced until a long-chunk step has been timed;
* with ``VLLM_TPU_PREFILL_TPOT_TARGET_MS`` set, also defers prefill while a
  long-chunk step would push a decoding request that can still meet that TPOT
  past it. A request's TPOT is projected from the time since it first decoded
  and its tokens left to ``max_tokens`` at the measured tokens per step and
  decode-step time, so the rule only acts when clients set ``max_tokens`` and
  ``ignore_eos`` (as AgentX does). Any pending prefill, short prompts too, is
  priced as a long-chunk step: the next step may admit a long one. Unlike the
  fixed debt, prefill then runs as soon as every such request's slack covers
  ``VLLM_TPU_PREFILL_TPOT_HOLD_HORIZON`` times that step's extra time (the
  horizon gates only whether to hold, not the priced bins below). At most
  ``VLLM_TPU_PREFILL_TPOT_MAX_HOLD_S`` of steps in a row are deferred this way,
  and none while a pending prefill arrived more than
  ``VLLM_TPU_PREFILL_TPOT_MAX_WAIT_S`` ago (when set).
  With ``VLLM_TPU_PREFILL_TPOT_PRICED`` such a step is not decode-only when a
  shorter step fits: it runs, in the scheduler's order
  (running chunks, then the waiting window, each shortest first), the whole
  remaining prefills that fit the largest prefill-token bin whose measured
  step time stays within every decoding request's slack (no chunk is cut).
* with ``VLLM_TPU_PREFILL_SRPT`` set, ranks the waiting window, the running
  prefill chunks and the reserve above by one aged shortest-remaining key:
  weighted uncached prompt tokens left minus
  ``VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S`` per second since the request
  arrived. With ``paw_srpt_aging_floor`` in additional config (default 0 =
  unbounded), prompts whose key input exceeds the floor age down no further
  than just above the floor so aged cold prompts drain oldest-first among
  themselves without preempting hot turns at or below the floor (pair with
  ``paw_max_wait_s`` to bound cold-prompt starvation). Without SRPT the key is
  the weighted uncached tokens alone (unchanged at default weight 1.0), and a
  long prompt waits as long as shorter ones keep arriving. It changes which
  prefill a step runs, never whether a step runs prefill (spacing and TPOT
  holds are unchanged).
  With ``paw_rescue_wait_s`` = W > 0 (additional config, default 0 = off) a
  cold prompt (uncached tokens above the aging floor) that has waited W
  seconds is rescued: the oldest one is moved to the queue head and ranks
  first until its prefill ends. One rescue runs at a time, and a new one
  starts only while rescued prefill tokens stay within
  ``paw_rescue_permille`` (default 100 = 10%) of all prefill tokens, so the
  hot-first order keeps the rest of the prefill budget and no prompt waits
  forever behind hot turns. Requests are only reordered, never rejected.
* with ``VLLM_TPU_PREFILL_DECODE_CADENCE`` = N, runs prefill and decode in
  separate steps the way a fixed prefill-decode interval does: after a step
  that runs prefill, N decode-only steps per full step of prefill tokens
  (``max_num_batched_tokens``; a partial step owes its share, rounded up) go
  before the next prefill step, while requests decode.
* with ``VLLM_TPU_PREFILL_COALESCE_TOKENS`` set, while requests decode, holds
  prefill until the pending prefill tokens (uncached tokens of the waiting
  prompts the free running slots can admit, plus the running chunks' tokens
  left) reach that many, or the oldest pending prompt arrived
  ``VLLM_TPU_PREFILL_COALESCE_MAX_WAIT_S`` ago, so short prompts run together
  as one full chunk instead of riding in many decode steps.
  Neither of the two defers prefill while a waiting prompt not yet started
  arrived more than ``VLLM_TPU_PREFILL_CADENCE_MAX_WAIT_S`` ago (TTFT bound;
  running chunks keep the cadence); the spacing debt above still applies
  then. Both change only whether a step runs prefill; SRPT still picks which.
* with ``VLLM_TPU_SIBLING_HOLD`` (PrefixAwareScheduler), a waiting request held
  for a running request's shared prefix is left out of the reserve: running
  chunks, the prefix's owner included, are not cut for it.

Select with ``--scheduler-cls``
``vllm_torchtpu.core.prefill_spacing_scheduler.PrefillSpacingScheduler``.
"""

import json
import math
import time
from itertools import chain, islice
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import envs
from vllm_torchtpu.core.external_prefix_probe import AsyncExternalPrefixProbe
from vllm_torchtpu.core.prefix_aware_scheduler import (
    _TIER_AGED,
    _TIER_NORMAL,
    _TIER_PREEMPTED,
    PrefixAwareScheduler,
    SyncPrefixAwareScheduler,
    _InflightLoadBudget,
    _int_from_config,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.utils import (
    PAW_RESCUE_PERMILLE_KEY,
    PAW_RESCUE_WAIT_S_KEY,
    PAW_SRPT_AGING_FLOOR_KEY,
)

logger = init_logger(__name__)

# Weight of the newest step in the per-kind step-time moving average.
_STEP_TIME_EMA = 0.2
# A gap above this many times the average is idle time, not a step.
_MAX_STEP_RATIO = 4.0
# Steps scheduled but not yet reported; bounds the kind map if outputs drop.
_MAX_PENDING_STEPS = 64
_LOG_EVERY = 10000
# Weight of the newest step in the tokens-per-decode-step moving average.
_TOKENS_PER_STEP_EMA = 0.05

_LONG, _PREFILL, _DECODE = "long", "prefill", "decode"
# VLLM_TPU_STEP_MIX_LOG: requests listed per line, the request map's bound,
# and the summary period in logged steps.
_MIX_LIST = 16
_MAX_MIX_SEEN = 4096
_MIX_SUMMARY_EVERY = 200


class StepMix:
    """One step's prefill mix (`step_mix`)."""

    def __init__(self, num_decode: int) -> None:
        self.num_decode = num_decode
        self.reqs = self.tokens = self.ctx = self.repeat = self.cached = 0
        self.tails = self.tail_ctx = 0
        self.items: list[str] = []
        self.rows: list[tuple[int, int, int]] = []  # (ctx, new, repeat)

    def __str__(self) -> str:
        more = len(self.items) - _MIX_LIST
        items = ",".join(self.items[:_MIX_LIST]) + (f",+{more}" if more > 0 else "")
        return (
            f"pf_reqs={self.reqs} pf_tok={self.tokens} ctx={self.ctx} "
            f"repeat={self.repeat} cached_first={self.cached} tails={self.tails} "
            f"tail_ctx={self.tail_ctx} dec={self.num_decode} "
            f"reqs=[{items}] (ctx:new:repeat)"
        )


class StepMixSink:
    """VLLM_TPU_STEP_MIX_FILE: `StepMix` lines appended to a file as JSON, in
    batches (one open / append / close per batch, so a GCS-mounted output dir
    rewrites the object per batch, not per step)."""

    BATCH = 64
    PERIOD_S = 30.0

    def __init__(self, path: str) -> None:
        self.path = path
        self.lines: list[str] = []
        self.last = time.monotonic()
        self.failed = False

    def add(self, tokens: int, mix: StepMix) -> None:
        rec = dict(
            t=round(time.time(), 3),
            tok=tokens,
            pf_reqs=mix.reqs,
            pf_tok=mix.tokens,
            ctx=mix.ctx,
            repeat=mix.repeat,
            cached_first=mix.cached,
            tails=mix.tails,
            tail_ctx=mix.tail_ctx,
            dec=mix.num_decode,
            reqs=mix.rows,
        )
        self.lines.append(json.dumps(rec, separators=(",", ":")))
        now = time.monotonic()
        if len(self.lines) >= self.BATCH or now - self.last >= self.PERIOD_S:
            self.flush()

    def flush(self) -> None:
        self.last = time.monotonic()
        if not self.lines or self.failed:
            self.lines.clear()
            return
        try:
            with open(self.path, "a") as f:
                f.write("\n".join(self.lines) + "\n")
        except OSError as e:  # logging must never stop the engine
            self.failed = True
            logger.warning(
                "VLLM_TPU_STEP_MIX_FILE %s: %s (file sink off)", self.path, e
            )
        self.lines.clear()


class StepMixTotals:
    """Running sums of the logged `StepMix` lines."""

    def __init__(self) -> None:
        self.steps = self.reqs = self.ctx = self.repeat = 0
        self.cached = self.tails = self.tail_ctx = 0

    def add(self, mix: StepMix) -> int:
        self.steps += 1
        self.reqs += mix.reqs
        self.ctx += mix.ctx
        self.repeat += mix.repeat
        self.cached += mix.cached
        self.tails += mix.tails
        self.tail_ctx += mix.tail_ctx
        return self.steps

    def __str__(self) -> str:
        n, c = max(self.steps, 1), max(self.ctx, 1)
        return (
            f"steps={self.steps} reqs/step={self.reqs / n:.2f} "
            f"ctx/step={self.ctx / n:.0f} repeat_share={self.repeat / c:.3f} "
            f"cached_first_share={self.cached / c:.3f} tails/step={self.tails / n:.2f} "
            f"tail_ctx_share={self.tail_ctx / c:.3f}"
        )


def step_mix(
    chunks: list[tuple[str, int, int]],
    seen: dict[str, int],
    *,
    num_decode: int,
    tail_tokens: int,
) -> StepMix:
    """The prefill mix of a step's ``(request, computed, new)`` chunks
    (``computed`` = context before the step). A request's context after the
    step is ``computed + new``; the part an earlier step of the request
    already reached (``seen``, updated here) is its repeat; a first chunk's
    ``computed`` is its prefix-cache hit."""
    mix = StepMix(num_decode)
    for req_id, computed, new in chunks:
        ctx = computed + new
        prev = seen.get(req_id)
        repeat = 0 if prev is None else min(prev, ctx)
        if prev is None:
            mix.cached += computed
        seen[req_id] = ctx
        mix.reqs += 1
        mix.tokens += new
        mix.ctx += ctx
        mix.repeat += repeat
        if new < tail_tokens:
            mix.tails += 1
            mix.tail_ctx += ctx
        mix.items.append(f"{ctx}:{new}:{repeat}")
        mix.rows.append((ctx, new, repeat))
    return mix


# Prefill tokens per step a deferred step may still carry (priced TPOT hold),
# each timed by its own moving average.
_FIT_BINS = (512, 1024, 2048, 4096)

# Minimum aged SRPT key for prompts whose uncached (or weighted uncached)
# tokens exceed this floor (additional_config PAW_SRPT_AGING_FLOOR_KEY;
# 0 = unbounded aging).
DEFAULT_PAW_SRPT_AGING_FLOOR = 0
DEFAULT_PAW_RESCUE_WAIT_S = 0
DEFAULT_PAW_RESCUE_PERMILLE = 100


if TYPE_CHECKING:
    _PrefillSpacingBase = SyncPrefixAwareScheduler
else:
    _PrefillSpacingBase = object


class _PrefillSpacingMixin(_PrefillSpacingBase):
    """Shared SRPT and prefill-spacing policy for sync and async schedulers."""

    _srpt_aging_floor: int = DEFAULT_PAW_SRPT_AGING_FLOOR
    _unfinished_running_key: float = math.inf
    _step_reserve_key: dict[str, float] | None = None
    _blocked_behind_running: int = 0
    _start_blocked: list[Request] | None = None
    _unprobed_passes: int = 0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spacing_frac = envs.VLLM_TPU_PREFILL_SPACING_FRAC
        self.long_prompt_tokens = envs.VLLM_TPU_PREFILL_SPACING_MIN_TOKENS
        self.max_starved_steps = envs.VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS
        self.tpot_target_s = envs.VLLM_TPU_PREFILL_TPOT_TARGET_MS / 1e3
        self.max_hold_s = envs.VLLM_TPU_PREFILL_TPOT_MAX_HOLD_S
        self.priced = envs.VLLM_TPU_PREFILL_TPOT_PRICED
        self.hold_horizon = envs.VLLM_TPU_PREFILL_TPOT_HOLD_HORIZON
        self.max_wait_s = envs.VLLM_TPU_PREFILL_TPOT_MAX_WAIT_S
        self.srpt = envs.VLLM_TPU_PREFILL_SRPT
        self.srpt_aging = envs.VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S
        self._srpt_aging_floor = _srpt_aging_floor_from_config(self.vllm_config)
        # Cold-prompt rescue (paw_rescue_wait_s): the rescued request, and
        # prefill tokens scheduled for it vs for every request.
        self._rescue_wait_s, self._rescue_frac = _rescue_from_config(self.vllm_config)
        self._rescue_id: str | None = None
        self._rescue_tok = 0
        self._prefill_tok = 0
        self._rescues = 0
        self.cadence = envs.VLLM_TPU_PREFILL_DECODE_CADENCE
        self.cadence_max_wait_s = envs.VLLM_TPU_PREFILL_CADENCE_MAX_WAIT_S
        self.coalesce_tokens = envs.VLLM_TPU_PREFILL_COALESCE_TOKENS
        self.coalesce_max_wait_s = envs.VLLM_TPU_PREFILL_COALESCE_MAX_WAIT_S
        self.step_mix_min_tokens = envs.VLLM_TPU_STEP_MIX_LOG
        self.step_mix_tail_tokens = envs.VLLM_TPU_STEP_MIX_TAIL_TOKENS
        # Request -> its context after its last logged prefill step.
        self._mix_seen: dict[str, int] = {}
        self._mix_totals = StepMixTotals()
        self._mix_sink = (
            StepMixSink(envs.VLLM_TPU_STEP_MIX_FILE)
            if self.step_mix_min_tokens and envs.VLLM_TPU_STEP_MIX_FILE
            else None
        )
        # Decode-only steps owed before the next prefill step (cadence), and
        # steps deferred by the cadence / coalescing / let through by the
        # TTFT bound.
        self._cadence_left = 0
        self._cadence_steps = 0
        self._coalesce_steps = 0
        self._bound_steps = 0
        # SRPT: wall clock of the current step (arrival_time is wall time) and
        # the aged keys of the admissible window, parallel to _window_cold.
        self._srpt_now = time.time()
        self._window_key: list[float] = []
        # Decoding request id -> when it was first scheduled to decode, and
        # its output tokens at the previous step (TPOT projection).
        self._decode_t0: dict[str, float] = {}
        self._seen_out: dict[str, int] = {}
        self._tokens_per_step = 1.0
        # Start of the current run of steps deferred by the TPOT target.
        self._held_since: float | None = None
        # Smallest positive TPOT slack of a decoding request at the last check.
        self._slack_s = float("inf")
        # Priced hold: step time by prefill-token bin, the prefill tokens this
        # step may carry (None: no limit) and how many it has taken.
        self._bin_s: dict[int, float] = {}
        self._pending_bins: dict[int, int] = {}
        self._fit_cap: int | None = None
        self._fit_used = 0
        self._fit_steps = 0
        # Decode-only seconds owed to the decoding requests.
        self._debt_s = 0.0
        self._step_s: dict[str, float] = {}
        self._pending_kinds: dict[int, str] = {}
        self._last_output_t: float | None = None
        # Running prefill request id -> budget tokens left to shorter waiting
        # requests this step, and the RUNNING-pass tokens scheduled so far.
        self._reserve: dict[str, int] = {}
        self._running_tokens = 0
        self._in_schedule = False
        # Minimum rank key of any running prefill chunk cut this step and still
        # unfinished; prevents reserve triggers from admitting longer cold
        # waiting prompts into RUNNING for leftover tokens.
        self._unfinished_running_key = math.inf
        self._step_reserve_key = {}
        self._blocked_behind_running = 0
        # Running prefill request id -> consecutive steps without a KV block of
        # progress, counted on steps that did not defer prefill.
        self._starved: dict[str, int] = {}
        self._sorted_at_step = -1
        self._window_cold: list[int] = []
        self._window_is_async: list[bool] = []
        self._steps = 0
        self._spacing_steps = 0
        self._long_steps = 0
        logger.info(
            "PrefillSpacingScheduler active (spacing_frac=%.2f, "
            "long_prompt_tokens=%d, max_starved_steps=%d, tpot_target_ms=%.1f, "
            "srpt=%s, srpt_aging_tokens_per_s=%.0f, srpt_aging_floor=%d)",
            self.spacing_frac,
            self.long_prompt_tokens,
            self.max_starved_steps,
            self.tpot_target_s * 1e3,
            self.srpt,
            self.srpt_aging,
            self._srpt_aging_floor,
        )
        if self.cadence or self.coalesce_tokens:
            logger.info(
                "PrefillSpacingScheduler decode cadence=%d coalesce_tokens=%d "
                "coalesce_max_wait_s=%.2f cadence_max_wait_s=%.1f",
                self.cadence,
                self.coalesce_tokens,
                self.coalesce_max_wait_s,
                self.cadence_max_wait_s,
            )

    def _age_tokens(self, request: Request) -> float:
        """SRPT credit of ``request``: aging rate times seconds since arrival."""
        return self.srpt_aging * max(self._srpt_now - request.arrival_time, 0.0)

    def _aged_key(self, raw_cold: float, request: Request) -> float:
        """Aged SRPT key, optionally floored so cold prompts stay behind hot turns.

        Prompts with ``raw_cold > floor`` clamp at ``nextafter(floor, inf)`` so
        a fresh hot turn with exactly ``floor`` tokens still strictly beats
        aged cold prompts while floored cold prompts tie-break oldest-first.
        """
        aged = raw_cold - self._age_tokens(request)
        floor = self._srpt_aging_floor
        if floor > 0 and raw_cold > floor:
            return max(aged, math.nextafter(float(floor), math.inf))
        return aged

    def _reserve_key(self, rank: tuple[int, float, float], request: Request) -> float:
        """Reserve comparison key matching ``_rank_and_warmth`` without changing
        default preemption reserve behavior."""
        if rank[0] == _TIER_AGED:
            return float("-inf")
        if rank[0] == _TIER_PREEMPTED:
            raw = max(rank[1], 1.0)
            return self._aged_key(raw, request) if self.srpt else raw
        if self.srpt:
            return rank[1]
        return max(rank[1], 1.0)

    def _srpt_key(self, request: Request) -> float:
        """Aged shortest-remaining key of a running prefill chunk."""
        if request.request_id == self._rescue_id:
            return -math.inf
        return self._aged_key(float(self._remaining(request)), request)

    def _rank_and_warmth(
        self, request: Request
    ) -> tuple[tuple[int, float, float], int]:
        rank, warmth = super()._rank_and_warmth(request)
        if self.srpt and rank[0] == _TIER_NORMAL:
            if request.request_id == self._rescue_id:
                rank = (rank[0], -math.inf, rank[2])
            else:
                rank = (rank[0], self._aged_key(rank[1], request), rank[2])
        return rank, warmth

    def _update_rescue(self, queues: tuple[RequestQueue, ...]) -> None:
        """End the finished rescue; start the next one when the budget allows."""
        if self._rescue_id is not None:
            r = self.requests.get(self._rescue_id)
            if (
                r is None
                or r.is_finished()
                or r.num_computed_tokens >= r.num_prompt_tokens
            ):
                self._rescue_id = None
        if (
            self._rescue_id is not None
            or self._rescue_tok > self._rescue_frac * self._prefill_tok
        ):
            return
        oldest: Request | None = None
        oldest_q: RequestQueue | None = None
        cutoff = self._srpt_now - self._rescue_wait_s
        floor = self._srpt_aging_floor
        for q in queues:
            for r in q:
                if r.arrival_time > cutoff or (
                    oldest is not None and r.arrival_time >= oldest.arrival_time
                ):
                    continue
                if self._is_waiting_blocked(r):
                    continue
                local, local_ext, remote_ext = self._prefix_warmth_tiers(r)
                cold = self._weighted_cold_tokens(r, local, local_ext, remote_ext)
                if cold > floor:
                    oldest, oldest_q = r, q
        if oldest is None or oldest_q is None:
            return
        self._rescue_id = oldest.request_id
        self._rescues += 1
        if isinstance(oldest_q, FCFSRequestQueue):
            oldest_q.remove(oldest)
            oldest_q.prepend_request(oldest)

    def _score_and_sort_queue_window(
        self,
        queue: RequestQueue,
        live_ids: set[str],
    ) -> list[tuple[tuple[tuple[int, float, float], int], Request]]:
        """Score and sort ``queue``'s lookahead window in-place."""
        window = list(islice(queue, self.WINDOW))
        live_ids.update(r.request_id for r in window)
        scored = sorted(
            ((self._rank_and_warmth(r), r) for r in window), key=lambda t: t[0][0]
        )
        if self._step_reserve_key is None:
            self._step_reserve_key = {}
        for (rank, _), r in scored:
            self._step_reserve_key[r.request_id] = self._reserve_key(rank, r)
        ordered = [r for _, r in scored]
        if ordered != window:
            queue.remove_requests(window)
            # prepend_requests() reverses its argument.
            queue.prepend_requests(reversed(ordered))
        return scored

    def _filter_admissible_window(
        self,
        scored: list[tuple[tuple[tuple[int, float, float], int], Request]],
        load_budget: _InflightLoadBudget | None,
    ) -> list[tuple[tuple[int, float, float], int, Request, bool]]:
        """Filter sorted window entries against held/in-flight-load gates."""
        # Requests held this step (unfinished async load, sibling hold, or
        # in-flight load cap) reserve no budget: cutting a running chunk for
        # them cannot admit them on this step. Requests starting an async
        # external load transition to WAITING_FOR_REMOTE_KVS (0 compute tokens
        # this step) and need only 1 token of token_budget so upstream's
        # `while token_budget > 0` waiting loop runs and launches their loads.
        async_loads = (
            isinstance(self._paw_probe, AsyncExternalPrefixProbe)
            and self._paw_probe.external_loads_are_async
        )
        check_ext_load = load_budget is not None or async_loads
        admissible: list[tuple[tuple[int, float, float], int, Request, bool]] = []
        for (rank, warmth), r in scored:
            if self._is_waiting_blocked(r) or (
                self._sib_hold and self._sib_max_s > 0 and self._sibling_held(r)
            ):
                continue
            is_async_ext = False
            if check_ext_load:
                if self._would_start_external_load(r):
                    if load_budget is not None:
                        cost_blocks = (
                            self._estimated_inflight_load_blocks(r)
                            if self._paw_max_inflight_load_blocks > 0
                            else 0
                        )
                        confirmed_ext = (
                            self._paw_step_has_ext is None
                            or r.request_id in self._paw_step_has_ext
                        )
                        if not load_budget.try_admit(
                            r.request_id,
                            cost_blocks,
                            allow_head_latch=confirmed_ext,
                        ):
                            continue
                    if async_loads:
                        is_async_ext = True
                elif load_budget is not None:
                    load_budget.clear_if_head(r.request_id)
            admissible.append((rank, warmth, r, is_async_ext))
        return admissible

    def _sort_queue_window(
        self,
        queue: RequestQueue,
        live_ids: set[str],
        load_budget: _InflightLoadBudget | None,
    ) -> list[tuple[tuple[int, float, float], int, Request, bool]]:
        """Sort ``queue``'s lookahead window in-place and return its admissible
        ``(rank, warmth, request, is_async_ext_load)`` entries in admission
        order."""
        scored = self._score_and_sort_queue_window(queue, live_ids)
        return self._filter_admissible_window(scored, load_budget)

    def _promote_all_waiting(self) -> None:
        """Sort the lookahead window of every non-empty waiting queue once per
        step and record admissible uncached tokens in upstream drain order
        (``kv_holding_waiting`` first, then ``waiting`` when unpaused)."""
        if self._sorted_at_step == self.current_step:
            return
        self._sorted_at_step = self.current_step
        self._refresh_inflight_loads()
        self._window_cold = []
        self._window_key = []
        self._window_is_async = []
        self._step_reserve_key = {}
        queues = self._waiting_queues()
        if self.policy != SchedulingPolicy.FCFS or not queues:
            if (
                self._paw_max_inflight_load_blocks > 0
                and self._paw_saturated_inflight_load_blocks > 0
            ):
                self._update_step_max_load_blocks(queues)
            return
        if not self._paw_last_step_empty:
            self._paw_step += 1
        if self.srpt and self._rescue_wait_s > 0:
            self._update_rescue(queues)
        live: set[str] = set()
        admissible: list[tuple[tuple[int, float, float], int, Request, bool]] = []
        if (
            self._paw_max_inflight_load_blocks > 0
            and self._paw_saturated_inflight_load_blocks > 0
        ):
            scored_queues = [self._score_and_sort_queue_window(q, live) for q in queues]
            self._update_step_max_load_blocks(queues)
            load_budget = self._current_inflight_budget()
            for scored in scored_queues:
                admissible.extend(self._filter_admissible_window(scored, load_budget))
        else:
            load_budget = (
                self._current_inflight_budget()
                if self._has_inflight_load_cap()
                else None
            )
            for q in queues:
                admissible.extend(self._sort_queue_window(q, live, load_budget))
        self._prune_external_cache(live)
        self._refresh_queued_prefix_mru(queues)
        # Async external loads consume 0 compute tokens on the load-launching
        # step; `_plan_reserve` adds a single shared 1-token entry trigger for
        # any running chunk whose key exceeds at least one async entry.
        window_cold: list[int] = []
        window_key: list[Any] = []
        window_is_async: list[bool] = []
        step_keys = self._step_reserve_key
        for rank, warmth, r, is_async_ext in admissible:
            window_cold.append(0 if is_async_ext else max(r.num_tokens - warmth, 1))
            window_key.append(
                step_keys[r.request_id]
                if step_keys is not None and r.request_id in step_keys
                else self._reserve_key(rank, r)
            )
            window_is_async.append(is_async_ext)
        self._window_cold = window_cold
        self._window_key = window_key
        self._window_is_async = window_is_async

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self.srpt:
            self._srpt_now = time.time()
        stage3_paused = self._update_stage3_send_backpressure()
        if stage3_paused:
            self._sorted_at_step = self.current_step
            self._prepare_stage3_bp_step()
            self._window_cold = []
            self._window_key = []
            self._window_is_async = []
            self._step_reserve_key = {}
            # Under PAUSED_NEW only kv_holding_waiting is runnable; hide
            # paused self.waiting from coalesce/TPOT holds.
            queues: tuple[RequestQueue, ...] = (
                (self.kv_holding_waiting,) if self.kv_holding_waiting else ()
            )
        else:
            self._promote_all_waiting()
            queues = self._waiting_queues()
        queue = queues[0] if queues else None
        # Exclude async requests that already reached max_tokens via output
        # placeholders so prefill-only legs never treat finishing prompts as
        # active decoders and emit spurious 0-token spacing steps.
        decoders = [
            r
            for r in self.running
            if not r.is_prefill_chunk
            and not (
                r.num_output_placeholders > 0
                and r.num_computed_tokens + 2 - r.num_output_placeholders
                >= r.num_prompt_tokens + r.max_tokens
            )
        ]
        decoding = bool(decoders)
        if not decoding:
            self._debt_s = 0.0
        spacing = self.spacing_frac > 0 and decoding and self._debt_s > 0
        if (
            (self.cadence or self.coalesce_tokens)
            and decoding
            and not spacing
            and not throttle_prefills
            and not stage3_paused
            and self._decode_priority_hold(queue)
        ):
            spacing = True
        self._fit_cap = None
        defer_debt = spacing or throttle_prefills
        if self.tpot_target_s > 0 and self._hold_for_tpot(decoders, queue):
            fit = self._fit_tokens() if self.priced and not defer_debt else 0
            if fit:
                self._fit_cap, self._fit_used = fit, 0
                self._fit_steps += 1
            spacing = not fit
        defer = throttle_prefills or spacing
        prefilling = [r for r in self.running if r.is_prefill_chunk]
        self._reserve = (
            {} if (defer or stage3_paused) else self._plan_reserve(prefilling)
        )
        capacity_bound = self.prefill_capacity_bound
        if spacing:
            # Scheduler.schedule() defers prefill only while not capacity-bound.
            self.prefill_capacity_bound = False
        self._running_tokens = 0
        self._unfinished_running_key = math.inf
        self._start_blocked = []
        self._unprobed_passes = 0
        self._in_schedule = True
        self._stage3_bp_prepared = True
        try:
            output = super().schedule(defer)
        finally:
            self._stage3_bp_prepared = False
            self._in_schedule = False
            self._unfinished_running_key = math.inf
            if spacing:
                self.prefill_capacity_bound = capacity_bound
        if self._start_blocked:
            # Guard-blocked rows were held for budget, not deferred: restore
            # vLLM's capacity-bound and waiting-queue signals.
            self.deferred_waiting.difference_update(self._start_blocked)
            if not spacing:
                _, num_waiting = self.get_request_counts()
                self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)
        if not defer and not stage3_paused:
            self._update_starved(prefilling, output)
        self._account(output, decoding, spacing)
        return output

    def _hold_for_tpot(
        self, decoders: list[Request], queue: RequestQueue | None
    ) -> bool:
        """Whether a long-chunk step now would push a decoding request that
        can still meet the TPOT target past it, while prefill is pending."""
        now = time.monotonic()
        self._track_decoders(decoders, now)
        pending = bool(queue) or any(r.is_prefill_chunk for r in self.running)
        hold = pending and self._short_of_slack(decoders, now)
        if hold and self.max_wait_s > 0 and self._waited_too_long(queue):
            hold = False
        if not hold:
            self._held_since = None
        elif self._held_since is None:
            self._held_since = now
        elif now - self._held_since > self.max_hold_s:
            # Bounds one run of holds; the next step may start another.
            self._held_since = None
            hold = False
        return hold

    def _waited_too_long(self, queue: RequestQueue | None) -> bool:
        """Whether a request still waiting for its first token, with a prefill
        that can run (waiting and not blocked, or a running chunk), arrived
        more than ``max_wait_s`` ago: holds then stop adding to its TTFT. A few
        long prompts held step after step otherwise set the mean TTFT."""
        oldest = self._oldest_pending_arrival(queue)
        return oldest is not None and time.time() - oldest > self.max_wait_s

    def _decode_priority_hold(self, queue: RequestQueue | None) -> bool:
        """Whether the decode cadence or prefill coalescing makes this step
        decode-only (called only while requests decode)."""
        oldest = self._oldest_pending_arrival(queue)
        if oldest is None:
            return False
        now = time.time()
        waited = now - oldest
        # The TTFT bound looks at prompts not yet started only: a long prompt
        # already chunking keeps the cadence between its chunks (otherwise
        # every multi-chunk prompt past the bound runs as a train of full
        # steps, which is what sets the p90 ITL).
        unstarted = self._oldest_pending_arrival(queue, include_chunks=False)
        if (
            self.cadence_max_wait_s > 0
            and unstarted is not None
            and now - unstarted > self.cadence_max_wait_s
        ):
            if self._cadence_left > 0 or self.coalesce_tokens:
                self._bound_steps += 1
            return False
        if self._cadence_left > 0:
            self._cadence_steps += 1
            return True
        if (
            self.coalesce_tokens
            and waited < self.coalesce_max_wait_s
            and self._pending_prefill_tokens() < self.coalesce_tokens
        ):
            self._coalesce_steps += 1
            return True
        return False

    def _pending_prefill_tokens(self) -> int:
        """Uncached tokens of the waiting prompts the free running slots can
        admit plus the tokens left of the running prefill chunks."""
        room = min(self.max_num_running_reqs, self.max_num_active_reqs) - len(
            self.running
        )
        tokens = sum(self._window_cold[: max(room, 0)])
        return tokens + sum(
            self._remaining(r) for r in self.running if r.is_prefill_chunk
        )

    def _oldest_pending_arrival(
        self, queue: RequestQueue | None, include_chunks: bool = True
    ) -> float | None:
        """Arrival time of the oldest request still waiting for its first
        token whose prefill can run (waiting and not blocked, or, with
        ``include_chunks``, a running chunk); None if there is none."""
        queues: tuple[RequestQueue, ...]
        if queue is None:
            queues = ()
        elif queue is self.kv_holding_waiting and not self._stage3_bp_paused:
            queues = self._waiting_queues()
        else:
            queues = (queue,)
        waiting = (r for q in queues for r in q if not self._is_waiting_blocked(r))
        chunks = (r for r in self.running if include_chunks and r.is_prefill_chunk)
        return min(
            (
                r.arrival_time
                for r in chain(waiting, chunks)
                if r.num_output_tokens == 0
            ),
            default=None,
        )

    def _track_decoders(self, decoders: list[Request], now: float) -> None:
        tokens = rows = 0
        for r in decoders:
            seen = self._seen_out.get(r.request_id)
            if seen is None:
                self._decode_t0[r.request_id] = now
            else:
                tokens += r.num_output_tokens - seen
                rows += 1
            self._seen_out[r.request_id] = r.num_output_tokens
        if rows:
            self._tokens_per_step += _TOKENS_PER_STEP_EMA * (
                tokens / rows - self._tokens_per_step
            )
        if len(self._seen_out) > 2 * len(self.running) + _MAX_PENDING_STEPS:
            live = {r.request_id for r in self.running}
            for req_id in [k for k in self._seen_out if k not in live]:
                del self._seen_out[req_id]
                self._decode_t0.pop(req_id, None)

    def _short_of_slack(self, decoders: list[Request], now: float) -> bool:
        decode_s = self._step_s.get(_DECODE)
        long_s = self._step_s.get(_LONG)
        self._slack_s = float("inf")
        if decode_s is None or long_s is None:
            return False
        for r in decoders:
            t0 = self._decode_t0.get(r.request_id)
            if t0 is None or r.max_tokens <= 1:
                continue
            steps_left = max(r.max_tokens - r.num_output_tokens, 0) / max(
                self._tokens_per_step, 1.0
            )
            projected_s = now - t0 + steps_left * decode_s
            slack_s = self.tpot_target_s * (r.max_tokens - 1) - projected_s
            # A request already past the target is not protected: holding
            # prefill for it cannot bring it back under.
            if slack_s > 0:
                self._slack_s = min(self._slack_s, slack_s)
        return self._slack_s < self.hold_horizon * (long_s - decode_s)

    def _fit_tokens(self) -> int:
        """Largest prefill-token bin whose measured step fits the slack."""
        decode_s = self._step_s[_DECODE]
        fit = 0
        for tokens in _FIT_BINS:
            step_s = self._bin_s.get(tokens)
            if step_s is not None and step_s - decode_s < self._slack_s:
                fit = tokens
        return fit

    def _plan_reserve(self, prefilling: list[Request]) -> dict[str, int]:
        """Order RUNNING and size each prefill chunk's reserve for the
        shorter waiting requests the free running slots can admit."""
        # Off: running chunks rank by tokens left; SRPT: by the aged key.
        # Waiting requests always use `_window_key`, which carries priority
        # tiers, external-warmth weighting, and (when SRPT is on) aged keys.
        rank = self._srpt_key if self.srpt else self._remaining
        window_rank = self._window_key
        self.running[:] = [r for r in self.running if not r.is_prefill_chunk] + sorted(
            prefilling, key=rank
        )
        room = min(self.max_num_running_reqs, self.max_num_active_reqs) - len(
            self.running
        )
        room = max(room, 0)
        admissible = list(
            zip(
                window_rank[:room],
                self._window_cold[:room],
                self._window_is_async[:room],
            )
        )
        cap = self.scheduler_config.long_prefill_token_threshold
        if cap > 0:
            admissible = [(k, min(c, cap), a) for k, c, a in admissible]
        reserve = {}
        for r in prefilling:
            if self._starved.get(r.request_id, 0) >= self.max_starved_steps:
                continue
            key = rank(r)
            tokens = sum(c for k, c, is_async in admissible if not is_async and k < key)
            if any(is_async and k < key for k, _, is_async in admissible):
                tokens += 1
            if tokens:
                reserve[r.request_id] = tokens
        return reserve

    def _is_start_guard_exempt(self, request: Request) -> bool:
        head = self._paw_head_deferred
        return (
            request.request_id == self._rescue_id
            or (head is not None and head[0] == request.request_id)
            # Only window rows have a reserve sized for them.
            or (
                request.request_id in (self._step_reserve_key or {})
                and self._is_aged(request)
            )
        )

    def _may_start_async_external_load(self, request: Request) -> bool:
        probe = self._paw_probe
        return (
            isinstance(probe, AsyncExternalPrefixProbe)
            and probe.external_loads_are_async
            and self._would_start_external_load(request)
        )

    def _blocked_by_unfinished_running(self, request: Request) -> bool:
        """Whether ``request`` must not consume leftover reserve budget behind
        an unfinished reserve-cut running prefill chunk.

        O(1) for both in-window and out-of-window requests (never probes the
        queue tail outside ``self.WINDOW``). Consistent with ``_plan_reserve``
        and ``PrefixAwareScheduler``'s in-flight load cap, only window entries
        recognized as async external loads bypass this fast-path gate (capped
        when ``paw_max_probes_per_step > 0`` to avoid tail live-lookup storms).
        """
        if not self._in_schedule or self._unfinished_running_key >= math.inf:
            return False
        if self._is_start_guard_exempt(request):
            return False
        keys = self._step_reserve_key
        if keys is None or request.request_id not in keys:
            return True
        req_key = keys[request.request_id]
        if req_key == -math.inf or req_key < self._unfinished_running_key:
            return False
        if not self._may_start_async_external_load(request):
            return True
        if self._paw_max_probes_per_step <= 0 or request.request_id in (
            self._paw_step_has_ext or {}
        ):
            return False
        self._unprobed_passes += 1
        return self._unprobed_passes > self._paw_max_probes_per_step

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        if self._blocked_by_unfinished_running(request):
            if self._paw_in_schedule:
                self._settle_pending_charge()
            if not self._is_waiting_blocked(request):
                self._blocked_behind_running += 1
                if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    # Finalize landed KV loads so cached blocks become visible
                    # to siblings and failed-load blocks are freed promptly.
                    Scheduler._handle_blocked_waiting_request(self, request)
                if self._start_blocked is not None:
                    self._start_blocked.append(request)
            return False
        return super()._handle_blocked_waiting_request(request)

    def _reserve_prefill_lookahead(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        # Scheduler.schedule() calls this on every request it is about to
        # schedule, after its budget limits, so the RUNNING pass's tokens are
        # counted here and a chunk with a reserve is cut to what it leaves.
        # The cut goes first so the base rule keeping a chunk end out of the
        # prefill lookahead still holds for the cut chunk.
        running = self._in_schedule and request.status == RequestStatus.RUNNING
        requested = num_new_tokens
        reserve = self._reserve.get(request.request_id, 0) if running else 0
        if reserve:
            left = self.max_num_scheduled_tokens - self._running_tokens - reserve
            num_new_tokens = max(min(num_new_tokens, left), 0)
        # Only track actual reserve cuts, not pure lookahead or threshold caps.
        reserve_cut = bool(reserve) and num_new_tokens < requested
        num_new_tokens = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )
        if (
            self._in_schedule
            and not running
            and self._unfinished_running_key < math.inf
            and num_computed_tokens < request.num_tokens
            and not self._is_start_guard_exempt(request)
        ):
            # Backstop when probe-cap or stale external warmth let an in-window
            # request past _handle_blocked_waiting_request, but live lookup
            # found no async external load and it now needs compute.
            keys = self._step_reserve_key
            req_key = keys.get(request.request_id) if keys is not None else None
            if req_key is None:
                self._blocked_behind_running += 1
                if self._start_blocked is not None:
                    self._start_blocked.append(request)
                return 0
            if req_key > -math.inf:
                actual_cold = float(max(request.num_tokens - num_computed_tokens, 1))
                actual_key = (
                    self._aged_key(actual_cold, request) if self.srpt else actual_cold
                )
                if max(req_key, actual_key) >= self._unfinished_running_key:
                    self._blocked_behind_running += 1
                    if self._start_blocked is not None:
                        self._start_blocked.append(request)
                    return 0
        if (
            self._in_schedule
            and self._fit_cap is not None
            and num_computed_tokens < request.num_prompt_tokens
        ):
            # Priced hold: whole remaining prefills only, up to the cap.
            left = request.num_tokens - num_computed_tokens
            if num_new_tokens < left or self._fit_used + left > self._fit_cap:
                num_new_tokens = 0
            self._fit_used += num_new_tokens
        if running:
            self._running_tokens += num_new_tokens
            if (
                reserve_cut
                and self._fit_cap is None
                and request.is_prefill_chunk
                and num_computed_tokens + num_new_tokens < request.num_tokens
            ):
                run_key = (
                    self._srpt_key(request)
                    if self.srpt
                    else float(self._remaining(request))
                )
                self._unfinished_running_key = min(
                    self._unfinished_running_key, run_key
                )
        return num_new_tokens

    def _update_starved(
        self, prefilling: list[Request], output: SchedulerOutput
    ) -> None:
        progress = self.cache_config.block_size
        stranded = bool(self._start_blocked) and (
            self.max_num_scheduled_tokens - output.total_num_scheduled_tokens
            >= progress
        )
        starved = {}
        for r in prefilling:
            n = output.num_scheduled_tokens.get(r.request_id, 0)
            if r.is_prefill_chunk and n < progress:
                starved[r.request_id] = (
                    self.max_starved_steps
                    if stranded and self._reserve.get(r.request_id)
                    else self._starved.get(r.request_id, 0) + 1
                )
        self._starved = starved

    def _account(self, output: SchedulerOutput, decoding: bool, spacing: bool) -> None:
        """Charge the step to the decode-only debt and remember its kind."""
        if self.step_mix_min_tokens:
            self._log_step_mix(output)
        kind = None
        prefill_tokens = 0
        for req_id, n in output.num_scheduled_tokens.items():
            r = self.requests[req_id]
            # num_computed_tokens already includes this step's tokens.
            computed = r.num_computed_tokens - n
            if computed < r.num_prompt_tokens:
                prefill_tokens += n
                if req_id == self._rescue_id:
                    self._rescue_tok += n
                if r.num_prompt_tokens - computed >= self.long_prompt_tokens:
                    kind = _LONG
                elif kind != _LONG:
                    kind = _PREFILL
            elif kind is None:
                kind = _DECODE
        self._prefill_tok += prefill_tokens
        if kind is None:
            return
        if self.priced and kind == _PREFILL and prefill_tokens <= _FIT_BINS[-1]:
            if len(self._pending_bins) >= _MAX_PENDING_STEPS:
                self._pending_bins.clear()
            self._pending_bins[id(output)] = next(
                b for b in _FIT_BINS if prefill_tokens <= b
            )
        if self.cadence:
            if prefill_tokens:
                # Owed even when nothing decoded before this step: its
                # finished prompts decode from the next step on.
                self._cadence_left = -(
                    -self.cadence * prefill_tokens // self.max_num_scheduled_tokens
                )
            elif self._cadence_left > 0:
                self._cadence_left -= 1
        if not decoding:
            self._debt_s = 0.0
        elif kind == _LONG:
            self._debt_s += self.spacing_frac * self._step_s.get(_LONG, 0.0)
        elif kind == _DECODE and self._debt_s > 0:
            self._debt_s = max(self._debt_s - self._step_s.get(_DECODE, 0.0), 0.0)
        if len(self._pending_kinds) >= _MAX_PENDING_STEPS:
            self._pending_kinds.clear()
        self._pending_kinds[id(output)] = kind
        self._steps += 1
        self._spacing_steps += spacing
        self._long_steps += kind == _LONG
        if self._steps % _LOG_EVERY == 0:
            logger.info(
                "PrefillSpacingScheduler: steps=%d long=%d spacing=%d fit=%d "
                "blocked_behind_running=%d step_s=%s bin_s=%s",
                self._steps,
                self._long_steps,
                self._spacing_steps,
                self._fit_steps,
                self._blocked_behind_running,
                {k: round(v, 4) for k, v in self._step_s.items()},
                {k: round(v, 4) for k, v in self._bin_s.items()},
            )
            if self._rescue_wait_s > 0:
                logger.info(
                    "PrefillSpacingScheduler: rescues=%d rescue_tok=%d prefill_tok=%d",
                    self._rescues,
                    self._rescue_tok,
                    self._prefill_tok,
                )
            if self.cadence or self.coalesce_tokens:
                logger.info(
                    "PrefillSpacingScheduler: cadence=%d coalesce=%d bound=%d",
                    self._cadence_steps,
                    self._coalesce_steps,
                    self._bound_steps,
                )

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        # Outputs arrive in step order as the device finishes each step, so the
        # time since the previous output is this step's time while busy.
        # Timed only from an output that already had the next step queued.
        now = time.monotonic()
        kind = self._pending_kinds.pop(id(scheduler_output), None)
        fit_bin = self._pending_bins.pop(id(scheduler_output), None)
        if kind is not None and self._last_output_t is not None:
            dt = now - self._last_output_t
            self._time_step(self._step_s, kind, dt)
            if fit_bin is not None:
                self._time_step(self._bin_s, fit_bin, dt)
        self._last_output_t = now if self._pending_kinds else None
        return super().update_from_output(scheduler_output, model_runner_output)

    def shutdown(self) -> None:
        if self._mix_sink is not None:
            self._mix_sink.flush()
        super().shutdown()

    @staticmethod
    def _time_step(averages: dict, key, dt: float) -> None:
        avg = averages.get(key)
        if avg is None:
            averages[key] = dt
        elif dt < _MAX_STEP_RATIO * avg:
            averages[key] = avg + _STEP_TIME_EMA * (dt - avg)

    def _log_step_mix(self, output: SchedulerOutput) -> None:
        """VLLM_TPU_STEP_MIX_LOG: one STEP_MIX line per step with a prefill
        chunk and at least that many scheduled tokens (host only)."""
        if output.total_num_scheduled_tokens < self.step_mix_min_tokens:
            return
        chunks = []
        for req_id, n in output.num_scheduled_tokens.items():
            r = self.requests[req_id]
            computed = r.num_computed_tokens - n
            if computed < r.num_prompt_tokens:
                chunks.append((req_id, computed, n))
        if not chunks:
            return
        mix = step_mix(
            chunks,
            self._mix_seen,
            num_decode=len(output.num_scheduled_tokens) - len(chunks),
            tail_tokens=self.step_mix_tail_tokens,
        )
        for req_id, computed, n in chunks:
            if computed + n >= self.requests[req_id].num_prompt_tokens:
                self._mix_seen.pop(req_id, None)  # its prefill is done
        if len(self._mix_seen) > _MAX_MIX_SEEN:  # aborted mid-prefill
            self._mix_seen.clear()
        logger.info("STEP_MIX tok=%d %s", output.total_num_scheduled_tokens, mix)
        if self._mix_sink is not None:
            self._mix_sink.add(output.total_num_scheduled_tokens, mix)
        if self._mix_totals.add(mix) % _MIX_SUMMARY_EVERY == 0:
            logger.info("STEP_MIX_SUMMARY %s", self._mix_totals)

    @staticmethod
    def _remaining(request: Request) -> int:
        return request.num_tokens - request.num_computed_tokens


class PrefillSpacingScheduler(_PrefillSpacingMixin, PrefixAwareScheduler):
    """Shortest remaining prefill first; decode-only steps after long chunks."""


class SyncPrefillSpacingScheduler(_PrefillSpacingMixin, SyncPrefixAwareScheduler):
    """Synchronous counterpart of PrefillSpacingScheduler for ``--no-async-scheduling``.

    Select with ``--scheduler-cls
    vllm_torchtpu.core.prefill_spacing_scheduler.SyncPrefillSpacingScheduler``.
    Because synchronous steps execute sequentially (``schedule() -> execute ->
    update_from_output()``), step durations are measured from ``schedule()``
    return to ``update_from_output()`` so spacing, TPOT-target, and priced-hold
    policies remain active without async step overlap.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._sync_step_start_t: dict[int, float] = {}

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        output = super().schedule(throttle_prefills)
        if id(output) in self._pending_kinds:
            if len(self._sync_step_start_t) >= _MAX_PENDING_STEPS:
                self._sync_step_start_t.clear()
            self._sync_step_start_t[id(output)] = time.monotonic()
        return output

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        now = time.monotonic()
        out_id = id(scheduler_output)
        kind = self._pending_kinds.pop(out_id, None)
        fit_bin = self._pending_bins.pop(out_id, None)
        start_t = self._sync_step_start_t.pop(out_id, None)
        if kind is not None and start_t is not None:
            dt = now - start_t
            self._time_step(self._step_s, kind, dt)
            if fit_bin is not None:
                self._time_step(self._bin_s, fit_bin, dt)
        return SyncPrefixAwareScheduler.update_from_output(
            self, scheduler_output, model_runner_output
        )


def _srpt_aging_floor_from_config(
    vllm_config: Any, default: int = DEFAULT_PAW_SRPT_AGING_FLOOR
) -> int:
    """`paw_srpt_aging_floor` from `--additional-config` (default 0 = off)."""
    return _int_from_config(
        vllm_config, PAW_SRPT_AGING_FLOOR_KEY, default=default, min_value=0
    )


def _rescue_from_config(vllm_config: Any) -> tuple[float, float]:
    """`(paw_rescue_wait_s, paw_rescue_permille / 1000)` from `--additional-config`."""
    wait_s = _int_from_config(
        vllm_config,
        PAW_RESCUE_WAIT_S_KEY,
        default=DEFAULT_PAW_RESCUE_WAIT_S,
        min_value=0,
    )
    permille = _int_from_config(
        vllm_config,
        PAW_RESCUE_PERMILLE_KEY,
        default=DEFAULT_PAW_RESCUE_PERMILLE,
        min_value=0,
    )
    return float(wait_s), min(permille, 1000) / 1000.0

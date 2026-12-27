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
  ``VLLM_TPU_PREFILL_TPOT_MAX_WAIT_S`` ago (when set), nor while at most
  ``VLLM_TPU_PREFILL_TPOT_HOLD_MIN_DECODERS`` requests decode (a prefill step
  then stalls few of them, so held prompts run there), except that while more
  than ``VLLM_TPU_PREFILL_TPOT_LONG_HOLD_MIN_DECODERS`` (when set lower) decode,
  the hold still keeps waiting the prompts with more than
  ``VLLM_TPU_PREFILL_TPOT_LONG_HOLD_TOKENS`` prompt tokens left to compute,
  and only those: a held long prompt otherwise runs there as a train of full
  chunks beside the few requests still decoding. A request already
  past its target is no longer protected, unless it is less than
  ``VLLM_TPU_PREFILL_TPOT_LATE_S`` past it: then it holds prefill, so a
  request decoding near the target rate is not abandoned to a train of long
  chunks after its first stall. When priced, such a hold step runs only whole
  remaining prefills of up to ``VLLM_TPU_PREFILL_TPOT_LATE_FIT_TOKENS``
  tokens in total (0: none). Without ``VLLM_TPU_PREFILL_TPOT_MAX_WAIT_S``,
  ``VLLM_TPU_PREFILL_TPOT_MAX_HOLD_S`` is then the only bound on such holds.
  With ``VLLM_TPU_PREFILL_TPOT_PRICED`` such a step is not decode-only when a
  shorter step fits: it runs, in the scheduler's order
  (running chunks, then the waiting window, each shortest first), the whole
  remaining prefills that fit the largest prefill-token bin whose measured
  step time stays within every decoding request's slack (no chunk is cut).
  The bins are the powers of two from 512 to
  ``VLLM_TPU_PREFILL_TPOT_FIT_MAX_TOKENS``; a bin is used once a step of its
  size has been timed, and only steps without a long prompt's chunk are. A bin
  fits when ``VLLM_TPU_PREFILL_TPOT_FIT_HORIZON`` times its extra time over a
  decode step is within the slack, so above 1 one step spends only that
  fraction of the smallest slack.
* with ``VLLM_TPU_PREFILL_SHORT_MAX_WAIT_S`` = W > 0, a waiting prompt not
  started yet whose uncached tokens fit the largest bin above and that
  arrived more than W seconds ago is overdue. When the waiting window's first
  admissible prompt (in the order above) is overdue, a step that the cadence,
  coalescing, the spacing debt or the TPOT hold would make decode-only, or
  that the hold prices below the largest bin, prefills instead the overdue
  prompts at the head of the window, whole, up to the largest bin's tokens,
  and nothing else (this takes precedence over the long-output and tail
  exemptions below). An overdue prompt behind a fresh one waits for its turn,
  so the hold yields only to the prompt the scheduler would admit next and
  does not let short prompts jump the shortest-first order; long prompts'
  chunks stay held.
* with ``VLLM_TPU_PREFILL_SRPT`` set, ranks the waiting window, the running
  prefill chunks and the reserve above by one aged shortest-remaining key:
  uncached prompt tokens left minus ``VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S``
  per second since the request arrived. Without it the key is the uncached
  tokens alone, and a long prompt waits as long as shorter ones keep arriving;
  with it a prompt with ``R`` tokens left goes ahead of every request that
  arrived ``R / rate`` seconds or more after it. It changes which prefill a
  step runs, never whether a step runs prefill (spacing and TPOT holds are
  unchanged).
* with ``VLLM_TPU_PREFILL_LOF_TOKENS_PER_OUTPUT`` = W > 0 (longest output
  first), the same aged key also subtracts W times the request's
  ``max_tokens``, so requests asking for more output prefill first (waiting
  window, running chunks, the reserve and the priced hold's order). The aging
  term still bounds how long a short-output request is passed over (W x the
  max_tokens gap / the aging rate seconds). It turns the aged key on without
  ``VLLM_TPU_PREFILL_SRPT`` and, like SRPT, changes only which prefill runs.
* with ``VLLM_TPU_PREFILL_LOF_EXEMPT_MIN_OUTPUT`` = M > 0, a step that the
  decode cadence, prefill coalescing, the spacing debt or the TPOT hold would
  make decode-only still runs the running prefill chunks of requests with
  ``max_tokens`` >= M (and no other prefill), so a long-output request's
  prompt finishes back to back; the step is charged to the cadence and debt
  as usual, so the other prefills wait for it.
* with ``VLLM_TPU_PREFILL_DECODE_CADENCE`` = N, runs prefill and decode in
  separate steps the way a fixed prefill-decode interval does: after a step
  that runs prefill, N decode-only steps per full step of prefill tokens
  (``max_num_batched_tokens``; a partial step owes its share, rounded up) go
  before the next prefill step, while requests decode. With
  ``VLLM_TPU_PREFILL_CADENCE_REF_DECODERS`` = R the steps owed are scaled by
  (requests decoding now / R) ^ ``VLLM_TPU_PREFILL_CADENCE_REF_POWER``,
  re-evaluated every step: a prefill step stalls every decoding request, so
  prefill waits longer while many decode and less while few do. With
  ``VLLM_TPU_PREFILL_CADENCE_OUTPUT_TOKENS`` = M a decoding request counts as
  M / its ``max_tokens`` requests there (clamped to
  ``VLLM_TPU_PREFILL_CADENCE_OUTPUT_MIN_WEIGHT`` ..
  ``VLLM_TPU_PREFILL_CADENCE_OUTPUT_MAX_WEIGHT``), and so in the long-prompt
  lane's scale: the same stall is a larger share of a short output's decode
  time, so prefill waits longer while short outputs decode. Like the TPOT
  hold, this reads ``max_tokens`` as the output length, so it is meant for
  clients that set it (a request without it gets the minimum weight).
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
* with ``VLLM_TPU_PREFILL_LONG_LANE_TOKENS`` = L > 0, prompts with at least L
  uncached prompt tokens left form a lane of their own: after a step that
  runs such prompts' chunks, the lane waits ``VLLM_TPU_PREFILL_LONG_LANE_CADENCE``
  steps per full step of their tokens, scaled by the decoders like the decode
  cadence, while requests decode. Shorter prompts keep prefilling under the
  rules above meanwhile, and the lane's prompts count neither as pending
  tokens nor as the oldest pending prompt for coalescing, the cadence and the
  TPOT hold's max wait, nor as starved chunks. A
  long prompt's prefill then runs where few requests decode, and its TTFT,
  already the longest, carries the wait instead of the short prompts'.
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

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import envs
from vllm_torchtpu.core.prefix_aware_scheduler import (
    _TIER_NORMAL,
    PrefixAwareScheduler,
)
from vllm_torchtpu.logger import init_logger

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
            logger.warning("VLLM_TPU_STEP_MIX_FILE %s: %s (file sink off)", self.path, e)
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
# Smallest prefill-token bin a deferred step may still carry (priced TPOT
# hold); the bins double up to VLLM_TPU_PREFILL_TPOT_FIT_MAX_TOKENS, each timed
# by its own moving average.
_FIT_MIN_TOKENS = 512
# Tail-aware prefill: admission tier of critical waiting prompts (after the
# preempted / aged tiers, ahead of the normal one), and the prefill-time
# estimate of a waiting prompt's own projection (fixed + per 1k uncached
# tokens, seconds) and of the guard's (fixed), as the scheduling model uses.
_TIER_TAIL_CRIT = _TIER_NORMAL - 0.5
_TAIL_PREFILL_FIXED_S = 0.05
_TAIL_PREFILL_PER_1K_S = 0.02
_TAIL_GUARD_PREFILL_S = 0.1


def fit_bins(max_tokens: int) -> tuple[int, ...]:
    """Priced-hold prefill-token bins: powers of two from _FIT_MIN_TOKENS up
    to ``max_tokens``."""
    if max_tokens < _FIT_MIN_TOKENS:
        raise ValueError(
            f"VLLM_TPU_PREFILL_TPOT_FIT_MAX_TOKENS={max_tokens}: "
            f"need >= {_FIT_MIN_TOKENS}"
        )
    bins = [_FIT_MIN_TOKENS]
    while bins[-1] * 2 <= max_tokens:
        bins.append(bins[-1] * 2)
    return tuple(bins)


def parse_tpot_band(spec: str) -> tuple[int, int, float] | None:
    """``"<lo>-<hi>:<ms>"`` -> (lo, hi, seconds); empty -> None."""
    spec = spec.strip()
    if not spec:
        return None
    try:
        rng, ms = spec.split(":")
        lo, hi = (int(x) for x in rng.split("-"))
        target_s = float(ms) / 1e3
    except ValueError as e:
        raise ValueError(
            f"VLLM_TPU_PREFILL_TPOT_BAND={spec!r}: expected '<lo>-<hi>:<ms>'"
        ) from e
    if lo < 1 or hi < lo or target_s <= 0:
        raise ValueError(
            f"VLLM_TPU_PREFILL_TPOT_BAND={spec!r}: need 1 <= lo <= hi and ms > 0"
        )
    return lo, hi, target_s


class PrefillSpacingScheduler(PrefixAwareScheduler):
    """Shortest remaining prefill first; decode-only steps after long chunks."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spacing_frac = envs.VLLM_TPU_PREFILL_SPACING_FRAC
        self.long_prompt_tokens = envs.VLLM_TPU_PREFILL_SPACING_MIN_TOKENS
        self.max_starved_steps = envs.VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS
        self.tpot_target_s = envs.VLLM_TPU_PREFILL_TPOT_TARGET_MS / 1e3
        self.tpot_band = parse_tpot_band(envs.VLLM_TPU_PREFILL_TPOT_BAND)
        self.tpot_late_s = envs.VLLM_TPU_PREFILL_TPOT_LATE_S
        self.tpot_late_fit_tokens = envs.VLLM_TPU_PREFILL_TPOT_LATE_FIT_TOKENS
        self.max_hold_s = envs.VLLM_TPU_PREFILL_TPOT_MAX_HOLD_S
        self.priced = envs.VLLM_TPU_PREFILL_TPOT_PRICED
        self.fit_bins = fit_bins(envs.VLLM_TPU_PREFILL_TPOT_FIT_MAX_TOKENS)
        self.fit_horizon = envs.VLLM_TPU_PREFILL_TPOT_FIT_HORIZON
        self.hold_horizon = envs.VLLM_TPU_PREFILL_TPOT_HOLD_HORIZON
        self.max_wait_s = envs.VLLM_TPU_PREFILL_TPOT_MAX_WAIT_S
        self.hold_min_decoders = envs.VLLM_TPU_PREFILL_TPOT_HOLD_MIN_DECODERS
        # None: long prompts are held from the same decoder count as others.
        self.long_hold_min_decoders = envs.VLLM_TPU_PREFILL_TPOT_LONG_HOLD_MIN_DECODERS
        self.long_hold_tokens = envs.VLLM_TPU_PREFILL_TPOT_LONG_HOLD_TOKENS
        # Whether the last hold decision holds only long prompts (few
        # decoders), whether this step does, and how many steps did.
        self._long_only_hold = False
        self._long_only_step = False
        self._long_only_steps = 0
        self.short_max_wait_s = envs.VLLM_TPU_PREFILL_SHORT_MAX_WAIT_S
        # Overdue short prompts this step prefills through a hold (None: not
        # such a step), and how many steps did.
        self._overdue: set[str] | None = None
        self._overdue_steps = 0
        self.srpt_aging = envs.VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S
        self.lof = envs.VLLM_TPU_PREFILL_LOF_TOKENS_PER_OUTPUT
        self.lof_exempt = envs.VLLM_TPU_PREFILL_LOF_EXEMPT_MIN_OUTPUT
        # Exempt step: only running chunks of long-output requests prefill.
        self._exempt_only = False
        self._exempt_steps = 0
        # Longest-output-first rides the aged key, so it turns that key on.
        self.srpt = envs.VLLM_TPU_PREFILL_SRPT or self.lof > 0
        self.cadence = envs.VLLM_TPU_PREFILL_DECODE_CADENCE
        self.cadence_ref = envs.VLLM_TPU_PREFILL_CADENCE_REF_DECODERS
        self.cadence_power = envs.VLLM_TPU_PREFILL_CADENCE_REF_POWER
        self.cadence_output_tokens = envs.VLLM_TPU_PREFILL_CADENCE_OUTPUT_TOKENS
        self.cadence_output_weights = (
            envs.VLLM_TPU_PREFILL_CADENCE_OUTPUT_MIN_WEIGHT,
            envs.VLLM_TPU_PREFILL_CADENCE_OUTPUT_MAX_WEIGHT,
        )
        if self.cadence_output_tokens and not self.cadence_ref:
            raise ValueError(
                "VLLM_TPU_PREFILL_CADENCE_OUTPUT_TOKENS weights the scale of "
                "VLLM_TPU_PREFILL_CADENCE_REF_DECODERS, which is not set"
            )
        if self.cadence_output_tokens and not (
            0 < self.cadence_output_weights[0] <= self.cadence_output_weights[1]
        ):
            raise ValueError(
                "VLLM_TPU_PREFILL_CADENCE_OUTPUT_MIN_WEIGHT / _MAX_WEIGHT="
                f"{self.cadence_output_weights}: need 0 < min <= max"
            )
        self.cadence_max_wait_s = envs.VLLM_TPU_PREFILL_CADENCE_MAX_WAIT_S
        self.coalesce_tokens = envs.VLLM_TPU_PREFILL_COALESCE_TOKENS
        self.coalesce_max_wait_s = envs.VLLM_TPU_PREFILL_COALESCE_MAX_WAIT_S
        self.long_lane_tokens = envs.VLLM_TPU_PREFILL_LONG_LANE_TOKENS
        self.long_lane_cadence = envs.VLLM_TPU_PREFILL_LONG_LANE_CADENCE
        # Long-prompt lane: steps owed at the reference decoder count after its
        # last step, steps run since, whether this step holds it, and how many
        # steps did.
        self._long_base = 0.0
        self._long_done = 0
        self._long_hold = False
        self._long_hold_steps = 0
        self.tail_p = envs.VLLM_TPU_PREFILL_TAIL_TARGET_S
        self.tail_lo = envs.VLLM_TPU_PREFILL_TAIL_LO
        self.tail_hi = envs.VLLM_TPU_PREFILL_TAIL_HI
        self.tail_wait_s = envs.VLLM_TPU_PREFILL_TAIL_WAIT_S
        self.tail_wait_per_tok_s = envs.VLLM_TPU_PREFILL_TAIL_WAIT_PER_TOKEN_S
        self.tail_slack = envs.VLLM_TPU_PREFILL_TAIL_SLACK
        self.tail_crit_lo = envs.VLLM_TPU_PREFILL_TAIL_CRIT_LO
        self.tail_crit_hi = envs.VLLM_TPU_PREFILL_TAIL_CRIT_HI
        self.tail_bypass_tokens = envs.VLLM_TPU_PREFILL_TAIL_BYPASS_MAX_TOKENS
        self.own_chunk_tokens = envs.VLLM_TPU_PREFILL_OWN_CHUNK_MIN_TOKENS
        self.tail_noncrit_frac = envs.VLLM_TPU_PREFILL_TAIL_NONCRIT_CADENCE_FRAC
        # Tail state of the current step: wall clock, the decode-step seconds
        # per request token (None: not measured yet, tail logic idle), whether
        # a decoding request is critical, the uncached tokens of the window's
        # requests, and the request ids a hold step still prefills (None: not
        # an exempt step).
        self._tail_now = 0.0
        self._tail_tok_s: float | None = None
        self._tail_crit = False
        self._tail_cold: dict[str, int] = {}
        # Request id -> its uncached prompt tokens when last ranked waiting
        # (the own-chunk exemption's prompt size).
        self._tail_u0: dict[str, int] = {}
        self._tail_exempt: set[str] | None = None
        self._cadence_full = 0
        self._tail_skips = 0
        self._tail_exempt_steps = 0
        self._tail_crit_steps = 0
        self._tail_cadence_cut = 0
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
        # Decoder-scaled cadence: decode-only steps owed at the reference
        # decoder count, and decode-only steps run since the last prefill step.
        self._cadence_base = 0.0
        self._cadence_done = 0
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
        # Smallest positive TPOT slack of a decoding request at the last check,
        # and whether a request inside VLLM_TPU_PREFILL_TPOT_LATE_S held.
        self._slack_s = float("inf")
        self._late_hold = False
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
        # Running prefill request id -> consecutive steps without a KV block of
        # progress, counted on steps that did not defer prefill.
        self._starved: dict[str, int] = {}
        self._sorted_at_step = -1
        self._window_cold: list[int] = []
        self._steps = 0
        self._spacing_steps = 0
        self._long_steps = 0
        logger.info(
            "PrefillSpacingScheduler active (spacing_frac=%.2f, "
            "long_prompt_tokens=%d, max_starved_steps=%d, tpot_target_ms=%.1f, "
            "srpt=%s, srpt_aging_tokens_per_s=%.0f, lof_tokens_per_output=%.2f)",
            self.spacing_frac,
            self.long_prompt_tokens,
            self.max_starved_steps,
            self.tpot_target_s * 1e3,
            self.srpt,
            self.srpt_aging,
            self.lof,
        )
        if self.tail_p > 0:
            logger.info(
                "PrefillSpacingScheduler tail target_s=%.2f window=[%.2f, %.2f] "
                "wait_s=%.2f slack=%.2f crit=[%.2f, %.2f] bypass_max_tokens=%d "
                "own_chunk_min_tokens=%d noncrit_cadence_frac=%.2f",
                self.tail_p, self.tail_lo, self.tail_hi, self.tail_wait_s,
                self.tail_slack, self.tail_crit_lo, self.tail_crit_hi,
                self.tail_bypass_tokens, self.own_chunk_tokens,
                self.tail_noncrit_frac,
            )
        if self.long_lane_tokens or self.long_lane_cadence:
            logger.info(
                "PrefillSpacingScheduler long_lane_tokens=%d long_lane_cadence=%.1f",
                self.long_lane_tokens,
                self.long_lane_cadence,
            )
            if not (self.long_lane_tokens and self.long_lane_cadence):
                logger.warning(
                    "PrefillSpacingScheduler: the long-prompt lane needs both "
                    "VLLM_TPU_PREFILL_LONG_LANE_TOKENS and _LONG_LANE_CADENCE; "
                    "it is off"
                )
        if self.cadence or self.coalesce_tokens:
            logger.info(
                "PrefillSpacingScheduler decode cadence=%d ref_decoders=%d "
                "ref_power=%.2f output_tokens=%d output_weights=%s "
                "coalesce_tokens=%d coalesce_max_wait_s=%.2f "
                "cadence_max_wait_s=%.1f",
                self.cadence,
                self.cadence_ref,
                self.cadence_power,
                self.cadence_output_tokens,
                self.cadence_output_weights,
                self.coalesce_tokens,
                self.coalesce_max_wait_s,
                self.cadence_max_wait_s,
            )

    def _age_tokens(self, request: Request) -> float:
        """SRPT credit of ``request``: aging rate times seconds since arrival,
        plus, with longest-output-first, its weighted ``max_tokens``."""
        credit = self.srpt_aging * max(self._srpt_now - request.arrival_time, 0.0)
        if self.lof:
            credit += self.lof * max(request.max_tokens, 0)
        return credit

    def _is_exempt(self, request: Request) -> bool:
        """A started prefill of a request asking for at least
        ``lof_exempt`` output tokens (its chunks skip the holds)."""
        return (
            self.lof_exempt > 0
            and request.is_prefill_chunk
            and request.max_tokens >= self.lof_exempt
        )

    def _srpt_key(self, request: Request) -> float:
        """Aged shortest-remaining key of a running prefill chunk."""
        return self._remaining(request) - self._age_tokens(request)

    def _rank_and_warmth(
        self, request: Request
    ) -> tuple[tuple[int, float, float], int]:
        rank, warmth = super()._rank_and_warmth(request)
        if self.srpt and rank[0] == _TIER_NORMAL:
            rank = (rank[0], rank[1] - self._age_tokens(request), rank[2])
        if self.tail_p > 0:
            cold = max(request.num_tokens - warmth, 1)
            self._tail_cold[request.request_id] = cold
            if request.num_computed_tokens == 0:
                self._tail_u0[request.request_id] = cold
            if rank[0] == _TIER_NORMAL and self._tail_is_crit(request, cold):
                rank = (_TIER_TAIL_CRIT, rank[1], rank[2])
        return rank, warmth

    # --- tail-aware prefill (VLLM_TPU_PREFILL_TAIL_TARGET_S) -----------------
    def _tail_begin_step(self, decoders: list[Request]) -> None:
        """Per-step tail state: clock, decode seconds per request token and
        whether a decoding request's projected e2el is near the target."""
        self._tail_now = time.time()
        self._tail_exempt = None
        if self.tpot_target_s <= 0:
            # Otherwise _hold_for_tpot tracks them (once per step).
            self._track_decoders(decoders, time.monotonic())
        decode_s = self._step_s.get(_DECODE)
        self._tail_tok_s = (
            None if decode_s is None else decode_s / max(self._tokens_per_step, 1.0)
        )
        self._tail_crit = False
        if self._tail_tok_s is None:
            return
        lo, hi = self.tail_lo * self.tail_p, self.tail_hi * self.tail_p
        for r in decoders:
            if r.max_tokens <= 1:
                continue
            proj = (
                self._tail_now
                - r.arrival_time
                + max(r.max_tokens - r.num_output_tokens, 0) * self._tail_tok_s
            )
            if lo <= proj <= hi:
                self._tail_crit = True
                self._tail_crit_steps += 1
                return

    def _tail_uncached(self, request: Request) -> int:
        cold = self._tail_cold.get(request.request_id)
        return cold if cold is not None else max(self._remaining(request), 1)

    def _tail_is_crit(self, request: Request, cold: int | None = None) -> bool:
        """Whether a prompt's own projected e2el (since arrival, its prefill
        and all of its max_tokens) lies in the critical admission window."""
        if self._tail_tok_s is None or request.num_output_tokens:
            return False
        cold = self._tail_uncached(request) if cold is None else cold
        own = (
            self._tail_now
            - request.arrival_time
            + request.max_tokens * self._tail_tok_s
            + _TAIL_PREFILL_FIXED_S
            + _TAIL_PREFILL_PER_1K_S * cold / 1e3
        )
        return self.tail_crit_lo * self.tail_p <= own <= self.tail_crit_hi * self.tail_p

    def _tail_deferred(self, request: Request) -> bool:
        """Tail guard: whether a waiting prompt not started yet sits out this
        step for a critical decoding request (it waited < WAIT_S and, after
        waiting WAIT_S, its own projected e2el stays under SLACK x P)."""
        if (
            not self._tail_crit
            or request.num_computed_tokens
            or request.num_output_tokens
            or request.num_preemptions
        ):
            return False
        waited = self._tail_now - request.arrival_time
        wait_s = self.tail_wait_s
        if self.tail_wait_per_tok_s > 0:
            wait_s = min(wait_s, self.tail_wait_per_tok_s * request.max_tokens)
        if waited >= wait_s:
            return False
        own = (
            waited
            + wait_s
            + request.max_tokens * self._tail_tok_s
            + _TAIL_GUARD_PREFILL_S
        )
        return own < self.tail_slack * self.tail_p

    def _tail_exempt_ok(self, request: Request) -> bool:
        """Whether a hold step still prefills ``request``: a running chunk of
        a prompt with >= OWN_CHUNK_MIN_TOKENS uncached tokens, or a critical
        prompt with <= BYPASS_MAX_TOKENS uncached tokens left."""
        if (
            self.own_chunk_tokens
            and request.status == RequestStatus.RUNNING
            and request.is_prefill_chunk
            and self._tail_u0.get(request.request_id, request.num_prompt_tokens)
            >= self.own_chunk_tokens
        ):
            return True
        return (
            self.tail_bypass_tokens > 0
            and request.status != RequestStatus.RUNNING
            and not self._tail_deferred(request)
            and self._tail_uncached(request) <= self.tail_bypass_tokens
            and self._tail_is_crit(request)
        )

    def _tail_exempt_ids(self, queue: RequestQueue | None) -> set[str]:
        ids = {
            r.request_id
            for r in self.running
            if r.is_prefill_chunk and not self._lane_held(r) and self._tail_exempt_ok(r)
        }
        for r in queue or ():
            if (
                not self._is_blocked_waiting_status(r.status)
                and not self._lane_held(r)
                and self._tail_exempt_ok(r)
            ):
                ids.add(r.request_id)
        return ids

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        ready = super()._handle_blocked_waiting_request(request)
        if not ready or not self._in_schedule:
            return ready
        if self._lane_held(request):
            return False
        if self._overdue is not None:
            # Overdue step: other waiting prompts are skipped, not a stop.
            return request.request_id in self._overdue
        if self.tail_p <= 0:
            return ready
        if self._tail_exempt is not None:
            # Hold step: only the exempt prompts prefill.
            return request.request_id in self._tail_exempt
        if self._tail_deferred(request):
            self._tail_skips += 1
            return False
        return True

    def _promote_warmest(self, queue: RequestQueue) -> None:
        """Sort the whole window warmest first (once per step) and keep the
        uncached tokens of its admissible requests, in admission order."""
        if self._sorted_at_step == self.current_step:
            return
        self._sorted_at_step = self.current_step
        self._window_cold = []
        self._window_key = []
        if self.policy != SchedulingPolicy.FCFS or not queue:
            return
        # Upkeep PrefixAwareScheduler._promote_warmest does: probe refresh
        # clock and the external-warmth cache pruned to the live window.
        self._paw_step += 1
        window = list(islice(queue, self.WINDOW))
        scored = sorted(
            ((self._rank_and_warmth(r), r) for r in window), key=lambda t: t[0][0]
        )
        cache = self._paw_external_cache
        if cache and len(cache) > 4 * self.WINDOW:
            live = {r.request_id for r in window}
            for req_id in [k for k in cache if k not in live]:
                del cache[req_id]
        lcache = self._paw_local_cache
        if lcache and len(lcache) > 4 * self.WINDOW:
            live = {r.request_id for r in window}
            for req_id in [k for k in lcache if k not in live]:
                del lcache[req_id]
        ordered = [r for _, r in scored]
        if ordered != window:
            queue.remove_requests(window)
            # prepend_requests() reverses its argument.
            queue.prepend_requests(reversed(ordered))
        # Requests the sibling hold keeps waiting this step reserve no budget:
        # a running chunk cut for them would delay the prefix they wait for.
        admissible = [
            (warmth, r)
            for (_, warmth), r in scored
            if not self._is_blocked_waiting_status(r.status)
            and not (self._sib_hold and self._sib_max_s > 0 and self._sibling_held(r))
            and not (self.tail_p > 0 and self._tail_deferred(r))
            and not self._lane_held(r)
        ]
        self._window_cold = [max(r.num_tokens - warmth, 1) for warmth, r in admissible]
        if self.srpt:
            self._window_key = [
                max(r.num_tokens - warmth, 1) - self._age_tokens(r)
                for warmth, r in admissible
            ]

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self.srpt:
            self._srpt_now = time.time()
        queue = getattr(self, "kv_holding_waiting", None) or getattr(
            self, "waiting", None
        )
        decoders = [r for r in self.running if not r.is_prefill_chunk]
        if self.tail_p > 0:
            if self._sorted_at_step != self.current_step:
                self._tail_cold = {}
            if len(self._tail_u0) > 2 * self.WINDOW + len(self.running):
                live = {r.request_id for r in self.running}
                live.update(r.request_id for r in queue or ())
                self._tail_u0 = {k: v for k, v in self._tail_u0.items() if k in live}
            self._tail_begin_step(decoders)
        num_decoders = self._scaled_decoders(decoders)
        self._long_hold = self._long_lane_held(num_decoders)
        self._long_hold_steps += self._long_hold
        if queue is not None:
            self._promote_warmest(queue)
        if self.cadence_ref and self._cadence_base:
            self._scale_cadence(num_decoders)
        decoding = bool(decoders)
        if not decoding:
            self._debt_s = 0.0
        spacing = self.spacing_frac > 0 and decoding and self._debt_s > 0
        if (
            (self.cadence or self.coalesce_tokens)
            and decoding
            and not spacing
            and not throttle_prefills
            and self._decode_priority_hold(queue)
        ):
            spacing = True
        self._fit_cap = None
        self._overdue = None
        defer_debt = spacing or throttle_prefills
        # Prefill tokens a priced TPOT hold lets through (0: none or no hold).
        fit = 0
        held = self.tpot_target_s > 0 and self._hold_for_tpot(decoders, queue)
        # Whether only prefills of up to long_hold_tokens left run this step.
        self._long_only_step = False
        if held:
            if defer_debt:
                fit = 0
            elif self._long_only_hold:
                self._long_only_step = True
                self._long_only_steps += 1
            else:
                fit = self._fit_tokens() if self.priced else 0
            spacing = not (fit or self._long_only_step)
        if (
            self.short_max_wait_s > 0
            and (
                spacing
                or (held and not self._long_only_step and fit < self.fit_bins[-1])
            )
            and not throttle_prefills
        ):
            overdue = self._overdue_head(queue)
            if overdue:
                self._overdue = overdue
                fit = self.fit_bins[-1]
                self._overdue_steps += 1
                spacing = False
        if fit:
            self._fit_cap, self._fit_used = fit, 0
            if self._overdue is None:
                self._fit_steps += 1
        prefilling = [r for r in self.running if r.is_prefill_chunk]
        self._exempt_only = (
            spacing
            and not throttle_prefills
            and self.lof_exempt > 0
            and any(self._is_exempt(r) for r in prefilling)
        )
        if self._exempt_only:
            # Long-output chunks run back to back through cadence, spacing
            # and TPOT holds; nothing else prefills this step.
            spacing = False
            self._exempt_steps += 1
        if (
            spacing
            and not throttle_prefills
            and self.tail_p > 0
            and (self.tail_bypass_tokens or self.own_chunk_tokens)
        ):
            exempt = self._tail_exempt_ids(queue)
            if exempt:
                # The hold still lets these prefill (and only these).
                self._tail_exempt = exempt
                self._tail_exempt_steps += 1
                self._fit_cap = None
                spacing = False
        defer = throttle_prefills or spacing
        self._reserve = (
            {}
            if defer or self._exempt_only or self._tail_exempt is not None
            else self._plan_reserve(prefilling)
        )
        capacity_bound = self.prefill_capacity_bound
        if spacing:
            # Scheduler.schedule() defers prefill only while not capacity-bound.
            self.prefill_capacity_bound = False
        self._running_tokens = 0
        self._in_schedule = True
        try:
            output = super().schedule(defer)
        finally:
            self._in_schedule = False
            if spacing:
                self.prefill_capacity_bound = capacity_bound
        if not defer:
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
        floor = self.hold_min_decoders
        long_floor = self.long_hold_min_decoders
        if long_floor is not None:
            floor = min(floor, max(long_floor, 0))
        hold = pending and len(decoders) > floor and self._short_of_slack(decoders, now)
        self._long_only_hold = hold and len(decoders) <= self.hold_min_decoders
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

    def _overdue_head(self, queue: RequestQueue | None) -> set[str]:
        """Ids of the run of overdue prompts at the head of the window's
        admissible prompts: not started yet, uncached tokens within the
        largest priced bin, arrived more than ``short_max_wait_s`` ago."""
        now = time.time()
        overdue = set()
        for r in islice(queue or (), self.WINDOW):
            if (
                self._is_blocked_waiting_status(r.status)
                or (self._sib_hold and self._sib_max_s > 0 and self._sibling_held(r))
                or (self.tail_p > 0 and self._tail_deferred(r))
                or self._lane_held(r)
            ):
                continue
            if (
                r.num_computed_tokens
                or r.num_output_tokens
                or now - r.arrival_time <= self.short_max_wait_s
                or r.num_tokens - self._prefix_warmth(r) > self.fit_bins[-1]
            ):
                break
            overdue.add(r.request_id)
        return overdue

    def _waited_too_long(self, queue: RequestQueue | None) -> bool:
        """Whether a request still waiting for its first token, with a prefill
        that can run (waiting and not blocked, or a running chunk), arrived
        more than ``max_wait_s`` ago: holds then stop adding to its TTFT. A few
        long prompts held step after step otherwise set the mean TTFT."""
        oldest = self._oldest_pending_arrival(queue, skip_lane=self._long_hold)
        return oldest is not None and time.time() - oldest > self.max_wait_s

    def _decode_priority_hold(self, queue: RequestQueue | None) -> bool:
        """Whether the decode cadence or prefill coalescing makes this step
        decode-only (called only while requests decode)."""
        lane = self._long_hold
        oldest = self._oldest_pending_arrival(queue, skip_lane=lane)
        if oldest is None:
            return False
        now = time.time()
        waited = now - oldest
        # The TTFT bound looks at prompts not yet started only: a long prompt
        # already chunking keeps the cadence between its chunks (otherwise
        # every multi-chunk prompt past the bound runs as a train of full
        # steps, which is what sets the p90 ITL).
        unstarted = self._oldest_pending_arrival(
            queue, include_chunks=False, skip_lane=lane
        )
        if (
            self.cadence_max_wait_s > 0
            and unstarted is not None
            and now - unstarted > self.cadence_max_wait_s
        ):
            if self._cadence_left > 0 or self.coalesce_tokens:
                self._bound_steps += 1
            return False
        if self._cadence_left > 0:
            if (
                self.tail_p > 0
                and self.tail_noncrit_frac < 1.0
                and not self._tail_crit
                and self._cadence_left <= (1.0 - self.tail_noncrit_frac) * self._cadence_full
            ):
                # No critical decoder: only that fraction of the cadence is owed.
                self._tail_cadence_cut += 1
                return False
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

    def _scaled_decoders(self, decoders: list[Request]) -> float:
        """Decoding requests the cadence and the lane scale with: one each,
        or with ``cadence_output_tokens``, each weighted by that over its
        ``max_tokens`` within ``cadence_output_weights``."""
        if not self.cadence_output_tokens:
            return len(decoders)
        lo, hi = self.cadence_output_weights
        return sum(
            min(hi, max(lo, self.cadence_output_tokens / max(r.max_tokens, 1)))
            for r in decoders
        )

    def _long_lane_held(self, num_decoders: float) -> bool:
        """Whether the long-prompt lane waits this step."""
        if not self.long_lane_tokens or not num_decoders or not self._long_base:
            return False
        scale = (
            (num_decoders / self.cadence_ref) ** self.cadence_power
            if self.cadence_ref
            else 1.0
        )
        return self._long_done < math.ceil(self._long_base * scale)

    def _in_long_lane(self, request: Request) -> bool:
        """Whether ``request``'s prompt has at least ``long_lane_tokens``
        uncached tokens left."""
        done = request.num_computed_tokens or self._prefix_warmth(request)
        return request.num_prompt_tokens - done >= self.long_lane_tokens

    def _lane_held(self, request: Request) -> bool:
        """Whether the long-prompt lane holds ``request`` this step."""
        return self._long_hold and self._in_long_lane(request)

    def _scale_cadence(self, num_decoders: float) -> None:
        """Decode-only steps still owed at the current decoder count."""
        scale = (num_decoders / self.cadence_ref) ** self.cadence_power
        owed = math.ceil(self._cadence_base * scale)
        self._cadence_full = int(owed)
        self._cadence_left = max(int(owed) - self._cadence_done, 0)

    def _pending_prefill_tokens(self) -> int:
        """Uncached tokens of the waiting prompts the free running slots can
        admit plus the tokens left of the running prefill chunks."""
        room = min(self.max_num_running_reqs, self.max_num_active_reqs) - len(
            self.running
        )
        # The window leaves out waiting lane prompts while the lane waits.
        tokens = sum(self._window_cold[: max(room, 0)])
        return tokens + sum(
            self._remaining(r)
            for r in self.running
            if r.is_prefill_chunk and not self._lane_held(r)
        )

    def _oldest_pending_arrival(
        self,
        queue: RequestQueue | None,
        include_chunks: bool = True,
        skip_lane: bool = False,
    ) -> float | None:
        """Arrival time of the oldest request still waiting for its first
        token whose prefill can run (waiting and not blocked, or, with
        ``include_chunks``, a running chunk; with ``skip_lane``, not in the
        long-prompt lane); None if there is none."""
        waiting = (
            r for r in queue or () if not self._is_blocked_waiting_status(r.status)
        )
        chunks = (
            r for r in self.running if include_chunks and r.is_prefill_chunk
        )
        return min(
            (
                r.arrival_time
                for r in chain(waiting, chunks)
                if r.num_output_tokens == 0
                and not (skip_lane and self._in_long_lane(r))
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

    def _tpot_target_for(self, num_decoders: int) -> float:
        """TPOT target in seconds while ``num_decoders`` requests decode."""
        band = getattr(self, "tpot_band", None)
        if band is not None and band[0] <= num_decoders <= band[1]:
            return band[2]
        return self.tpot_target_s

    def _short_of_slack(self, decoders: list[Request], now: float) -> bool:
        decode_s = self._step_s.get(_DECODE)
        long_s = self._step_s.get(_LONG)
        self._slack_s = float("inf")
        self._late_hold = False
        if decode_s is None or long_s is None:
            return False
        target_s = self._tpot_target_for(len(decoders))
        late_s = getattr(self, "tpot_late_s", 0.0)
        for r in decoders:
            t0 = self._decode_t0.get(r.request_id)
            if t0 is None or r.max_tokens <= 1:
                continue
            steps_left = max(r.max_tokens - r.num_output_tokens, 0) / max(
                self._tokens_per_step, 1.0
            )
            projected_s = now - t0 + steps_left * decode_s
            slack_s = target_s * (r.max_tokens - 1) - projected_s
            # A request already past the target is not protected (holding
            # prefill for it cannot bring it back under) unless it is less
            # than late_s past it: then it holds (see _fit_tokens).
            if slack_s > 0:
                self._slack_s = min(self._slack_s, slack_s)
            elif slack_s > -late_s:
                self._late_hold = True
        return self._late_hold or (
            self._slack_s < self.hold_horizon * (long_s - decode_s)
        )

    def _fit_tokens(self) -> int:
        """Largest prefill-token bin whose measured step fits the slack; a late
        request's hold caps it at VLLM_TPU_PREFILL_TPOT_LATE_FIT_TOKENS."""
        decode_s = self._step_s[_DECODE]
        late_fit = getattr(self, "tpot_late_fit_tokens", 0)
        late = getattr(self, "_late_hold", False)
        if late and self._slack_s == float("inf"):
            return late_fit
        fit = 0
        for tokens in self.fit_bins:
            step_s = self._bin_s.get(tokens)
            if (
                step_s is not None
                and self.fit_horizon * (step_s - decode_s) < self._slack_s
            ):
                fit = tokens
        return min(fit, late_fit) if late else fit

    def _plan_reserve(self, prefilling: list[Request]) -> dict[str, int]:
        """Order RUNNING and size each prefill chunk's reserve for the
        shorter waiting requests the free running slots can admit."""
        # Off: both sides rank by tokens left; SRPT: by the aged key.
        rank = self._srpt_key if self.srpt else self._remaining
        window_rank = self._window_key if self.srpt else self._window_cold
        self.running[:] = [r for r in self.running if not r.is_prefill_chunk] + sorted(
            prefilling, key=rank
        )
        room = min(self.max_num_running_reqs, self.max_num_active_reqs) - len(
            self.running
        )
        room = max(room, 0)
        admissible = list(zip(window_rank[:room], self._window_cold[:room]))
        reserve = {}
        for r in prefilling:
            if self._starved.get(r.request_id, 0) >= self.max_starved_steps:
                continue
            key = rank(r)
            tokens = sum(c for k, c in admissible if k < key)
            if tokens:
                reserve[r.request_id] = tokens
        return reserve

    def _reserve_prefill_lookahead(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        # Scheduler.schedule() calls this on every request it is about to
        # schedule, after its budget limits, so the RUNNING pass's tokens are
        # counted here and a chunk with a reserve is cut to what it leaves.
        # The cut goes first so the base rule keeping a chunk end out of the
        # prefill lookahead still holds for the cut chunk.
        running = self._in_schedule and request.status == RequestStatus.RUNNING
        reserve = self._reserve.get(request.request_id, 0) if running else 0
        if reserve:
            left = self.max_num_scheduled_tokens - self._running_tokens - reserve
            num_new_tokens = max(min(num_new_tokens, left), 0)
        num_new_tokens = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )
        if running and request.is_prefill_chunk and self._lane_held(request):
            num_new_tokens = 0
        if running and self._overdue is not None and request.is_prefill_chunk:
            # Overdue step: running chunks wait (waiting prompts other than
            # the overdue ones are skipped in _handle_blocked_waiting_request).
            num_new_tokens = 0
        if (
            self._in_schedule
            and self._exempt_only
            and num_computed_tokens < request.num_prompt_tokens
            and not (running and self._is_exempt(request))
        ):
            num_new_tokens = 0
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
        if (
            self._in_schedule
            and self._long_only_step
            and num_computed_tokens < request.num_prompt_tokens
            and request.num_tokens - num_computed_tokens > self.long_hold_tokens
            and not (running and self._is_exempt(request))
        ):
            # Long-only hold: a long prompt's chunks wait (long-output exempt
            # chunks aside, as through every hold), shorter ones run.
            num_new_tokens = 0
        if (
            self._in_schedule
            and self._tail_exempt is not None
            and num_computed_tokens < request.num_prompt_tokens
            and request.request_id not in self._tail_exempt
        ):
            num_new_tokens = 0
        if running:
            self._running_tokens += num_new_tokens
        return num_new_tokens

    def _update_starved(
        self, prefilling: list[Request], output: SchedulerOutput
    ) -> None:
        progress = self.cache_config.block_size
        starved = {}
        for r in prefilling:
            n = output.num_scheduled_tokens.get(r.request_id, 0)
            if not r.is_prefill_chunk or n >= progress:
                continue
            count = self._starved.get(r.request_id, 0)
            if self._lane_held(r):
                # Held by the lane, not starved by shorter prompts.
                if count:
                    starved[r.request_id] = count
            else:
                starved[r.request_id] = count + 1
        self._starved = starved

    def _account(self, output: SchedulerOutput, decoding: bool, spacing: bool) -> None:
        """Charge the step to the decode-only debt and remember its kind."""
        if self.step_mix_min_tokens:
            self._log_step_mix(output)
        kind = None
        prefill_tokens = long_lane_tokens = 0
        for req_id, n in output.num_scheduled_tokens.items():
            r = self.requests[req_id]
            # num_computed_tokens already includes this step's tokens.
            computed = r.num_computed_tokens - n
            if computed < r.num_prompt_tokens:
                prefill_tokens += n
                if (
                    self.long_lane_tokens
                    and r.num_prompt_tokens - computed >= self.long_lane_tokens
                ):
                    long_lane_tokens += n
                if r.num_prompt_tokens - computed >= self.long_prompt_tokens:
                    kind = _LONG
                elif kind != _LONG:
                    kind = _PREFILL
            elif kind is None:
                kind = _DECODE
        if self.long_lane_tokens:
            if long_lane_tokens:
                self._long_base = (
                    self.long_lane_cadence
                    * long_lane_tokens
                    / self.max_num_scheduled_tokens
                )
                self._long_done = 0
            elif kind is not None:
                self._long_done += 1
        if kind is None:
            return
        if self.priced and kind == _PREFILL and prefill_tokens <= self.fit_bins[-1]:
            if len(self._pending_bins) >= _MAX_PENDING_STEPS:
                self._pending_bins.clear()
            self._pending_bins[id(output)] = next(
                b for b in self.fit_bins if prefill_tokens <= b
            )
        if self.cadence:
            if prefill_tokens:
                # Owed even when nothing decoded before this step: its
                # finished prompts decode from the next step on.
                self._cadence_left = -(
                    -self.cadence * prefill_tokens // self.max_num_scheduled_tokens
                )
                self._cadence_full = self._cadence_left
                self._cadence_base = (
                    self.cadence * prefill_tokens / self.max_num_scheduled_tokens
                )
                self._cadence_done = 0
            else:
                self._cadence_done += 1
                if self._cadence_left > 0:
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
                "step_s=%s bin_s=%s",
                self._steps,
                self._long_steps,
                self._spacing_steps,
                self._fit_steps,
                {k: round(v, 4) for k, v in self._step_s.items()},
                {k: round(v, 4) for k, v in self._bin_s.items()},
            )
            if self.short_max_wait_s > 0:
                logger.info(
                    "PrefillSpacingScheduler: short_overdue=%d", self._overdue_steps
                )
            if self._long_only_steps:
                logger.info(
                    "PrefillSpacingScheduler: long_only_holds=%d",
                    self._long_only_steps,
                )
            if self.tail_p > 0:
                logger.info(
                    "PrefillSpacingScheduler tail: crit_steps=%d guard_skips=%d "
                    "exempt_steps=%d cadence_cut=%d",
                    self._tail_crit_steps,
                    self._tail_skips,
                    self._tail_exempt_steps,
                    self._tail_cadence_cut,
                )
            if self.cadence or self.coalesce_tokens:
                logger.info(
                    "PrefillSpacingScheduler: cadence=%d coalesce=%d bound=%d "
                    "lof_exempt=%d",
                    self._cadence_steps,
                    self._coalesce_steps,
                    self._bound_steps,
                    self._exempt_steps,
                )
            if self.long_lane_tokens:
                logger.info(
                    "PrefillSpacingScheduler: long_lane_hold=%d", self._long_hold_steps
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

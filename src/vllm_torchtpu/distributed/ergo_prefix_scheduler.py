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
"""Ergo-focused Prefix-Aware + SRPF + Cold-Chunk-Cap Scheduler (S2).

Ported from the official TPU v7x AgentX ``PrefixAwareScheduler`` superset
(without GDN/Mamba retention code) for multi-turn long-context MoE serving:

  1. **Decoders first + SRPF running sort** (``TPU_SCHED_SRPF_RUNNING=1``):
     Stably moves decoding requests ahead of prefilling requests in
     ``self.running`` and orders prefilling requests by aged remaining prompt
     tokens so short warm turns finish ahead of multi-step 60K+ cold prefills.
  2. **Sorted prefix-warm waiting queue** (``TPU_SCHED_PAW_WINDOW=128``,
     ``TPU_SCHED_PAW_SORT_WAITING=1``): Reorders the leading waiting lookahead
     window by fewest uncached prompt tokens (with aging / max-wait anti-
     starvation), preventing 40s+ small-prefill TTFT behind cold starts.
  3. **Cold-prefill chunk cap & multi-prefill step cap**
     (``TPU_SCHED_COLD_CHUNK_CAP``, ``TPU_SCHED_STEP_TOTAL_CAP``,
     ``TPU_SCHED_COLD_MIN_DECODERS``): Caps cold prefill chunks while decoders
     are active so ``decode_tokens + prefill_chunk`` stays inside a smaller XLA
     bucket instead of stalling decoding DP ranks in 250-600ms mixed steps.
  4. **Near-finish decode protection** (``TPU_SCHED_FINISH_DECODE_STEPS``):
     Briefly defers large cold prefills when a decoder is within a few steps of
     ``max_tokens`` so it drains and releases its 100K-256K KV blocks promptly.
  5. **Waiting-queue KV prefetch past a full running set**
     (``TPU_SCHED_KV_PREFETCH_WAITING=N``, ``TPU_SCHED_KV_PREFETCH_RESERVE_BLOCKS``):
     Opt-in (default ``0`` = off). When ``TPURaidenOffloadingConnector`` or a
     KV consumer connector is active and ``len(running) >= max_num_active_reqs``,
     temporarily lifts ``max_num_active_reqs`` so the stock waiting loop can
     kick off up to ``N`` async host->HBM KV refills for waiting requests while
     keeping ``RESERVE_BLOCKS`` free for active decoders and strictly enforcing
     the original running-set cap.

Enable with:
    --scheduler-cls vllm_torchtpu.distributed.ergo_prefix_scheduler.ErgoPrefixScheduler
"""

from __future__ import annotations

import math
import os
import time
from itertools import islice
from typing import cast

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.request import Request, RequestStatus

logger = init_logger("vllm." + __name__)

_TIER_PREEMPTED = 1
_TIER_EXEMPT = 2
_TIER_NORMAL = 3
_LOG_EVERY = 1000


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _is_decoding(request: Request) -> bool:
    num_prompt = getattr(request, "num_prompt_tokens", 0) or 0
    num_computed = getattr(request, "num_computed_tokens", 0) or 0
    return num_prompt > 0 and num_computed >= num_prompt


def _remaining_prefill_tokens(request: Request) -> int:
    num_prompt = getattr(request, "num_prompt_tokens", 0) or 0
    num_computed = getattr(request, "num_computed_tokens", 0) or 0
    return max(num_prompt - num_computed, 0)


def _remaining_output_tokens(request: Request) -> int | None:
    max_tokens = getattr(request, "max_tokens", None)
    if max_tokens is None or max_tokens <= 0:
        return None
    num_out = getattr(request, "num_output_tokens", 0) or 0
    return max(int(max_tokens) - int(num_out), 0)


class ErgoPrefixScheduler(AsyncScheduler):
    """Prefix-aware SRPF scheduler with cold-chunk capping and decode protection."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        budget = int(getattr(self, "max_num_scheduled_tokens", 2048) or 2048)
        max_seqs = int(getattr(self, "max_num_running_reqs", 32) or 32)

        self._paw_window = max(2, _env_int("TPU_SCHED_PAW_WINDOW", 128))
        self._paw_sort_waiting = _env_bool("TPU_SCHED_PAW_SORT_WAITING", True)
        self._srpf_running = _env_bool("TPU_SCHED_SRPF_RUNNING", True)
        self._cold_threshold = max(
            0, _env_int("TPU_SCHED_COLD_THRESHOLD", budget)
        )
        self._step_total_cap = max(
            0, _env_int("TPU_SCHED_STEP_TOTAL_CAP", budget)
        )
        self._cold_chunk_cap = max(
            0, _env_int("TPU_SCHED_COLD_CHUNK_CAP", max(512, budget // 2))
        )
        self._cold_min_decoders = max(
            1, _env_int("TPU_SCHED_COLD_MIN_DECODERS", max(1, max_seqs // 4))
        )
        self._finish_decode_steps = max(
            0, _env_int("TPU_SCHED_FINISH_DECODE_STEPS", 8)
        )
        self._finish_decode_max_defer = max(
            0, _env_int("TPU_SCHED_FINISH_DECODE_MAX_DEFERRAL_STEPS", 4)
        )
        self._finish_decode_min_tokens = max(
            1, _env_int("TPU_SCHED_FINISH_DECODE_PREFILL_MIN_TOKENS", 1024)
        )
        self._paw_aging_tok_per_s = max(
            0.0, _env_float("TPU_SCHED_PAW_AGING_TOK_PER_S", 4000.0)
        )
        self._paw_max_wait_s = max(
            0.0, _env_float("TPU_SCHED_PAW_MAX_WAIT_S", 4.0)
        )
        # SLA-budgeted decode-first gate (#601/#602): while active decoders
        # exist and a prefill request's wait time is below PREFILL_DEFER_MAX_S,
        # emit pure-decode steps (0 prefill tokens) so sibling fan-out bursts
        # don't crush intvty.p90; once wait >= PREFILL_DEFER_MAX_S, admit
        # immediately to stay strictly below p90 TTFT < 10s SLA.
        self._prefill_defer_max_s = max(
            0.0, _env_float("TPU_SCHED_PREFILL_DEFER_MAX_S", 0.0)
        )
        self._prefill_defer_min_decoders = max(
            1, _env_int("TPU_SCHED_PREFILL_DEFER_MIN_DECODERS", 1)
        )
        self._prefill_defer_min_tokens = max(
            1, _env_int("TPU_SCHED_PREFILL_DEFER_MIN_TOKENS", 256)
        )
        # Opt-in piggyback prefill coalescing (default 0 = off): when >= 2 and
        # PREFILL_DEFER_MAX_S > 0, defers solo large prefills until either
        # COALESCE_MIN_REQS eligible prefills are queued or the oldest hits
        # PREFILL_DEFER_MAX_S, then flushes them together into one 2x8K/3x8K step.
        self._prefill_coalesce_min_reqs = max(
            0, _env_int("TPU_SCHED_PREFILL_COALESCE_MIN_REQS", 0)
        )
        # Opt-in guard (default off): when a step already scheduled >=1 prefill
        # and the remaining step token budget cannot fit the next prefill whole
        # (even though it fits whole in a fresh step), defer it instead of
        # chopping a tiny partial chunk that forces an extra full weight stream.
        self._prefill_no_partial_after_prior = _env_bool(
            "TPU_SCHED_PREFILL_NO_PARTIAL_AFTER_PRIOR", False
        )
        self._prefill_defer_count: int = 0
        self._prefill_coalesce_flushes: int = 0
        self._step_coalesce_ready: bool = False
        # Opt-in step-based Prefill-Decode Interval (W16-C1, default OFF):
        # mirrors SGLang --prefill-decode-interval + --prefill-decode-interval-min-bs.
        # While >= pdi_min_bs decoders are active, emit `pdi_steps` consecutive
        # pure-decode steps (0 prefill tokens) between prefill steps, unless a
        # prefill waits >= pdi_max_wait_s (optional TTFT SLA backstop).
        self._pdi_steps = max(0, _env_int("TPU_SCHED_PDI_STEPS", 0))
        self._pdi_min_bs = max(1, _env_int("TPU_SCHED_PDI_MIN_BS", 8))
        self._pdi_max_wait_s = max(0.0, _env_float("TPU_SCHED_PDI_MAX_WAIT_S", 0.0))
        self._pdi_decode_streak: int = 0
        self._pdi_defer_count: int = 0

        # Opt-in running-prefill hold-back for dedicated P engines (default OFF):
        # prevents a single long cold prompt (e.g. 300K-722K) in `self.running`
        # from head-of-line blocking short/warm PAW-sorted turns in `waiting`
        # and creating convoy bursts onto decode replicas. Held chunks retain
        # their KV blocks (0 recompute) and get anti-starvation priority every
        # `_hold_max_consecutive` steps.
        self._hold_long_prefill = _env_bool("TPU_SCHED_HOLD_LONG_PREFILL", False)
        self._hold_max_consecutive = max(
            1, _env_int("TPU_SCHED_HOLD_MAX_CONSECUTIVE", 4)
        )
        self._hold_min_remaining = max(
            1, _env_int("TPU_SCHED_HOLD_MIN_REMAINING", budget)
        )
        self._hold_target_max_tokens = max(
            1, _env_int("TPU_SCHED_HOLD_TARGET_MAX_TOKENS", max(budget * 2, 8192))
        )
        self._hold_min_free_blocks = max(
            0, _env_int("TPU_SCHED_HOLD_MIN_FREE_BLOCKS", 256)
        )
        self._hold_stalled_steps: dict[str, int] = {}
        self._hold_total_holds: int = 0
        # Opt-in (default OFF): never let a local prefix-cache hit leave a
        # single token to compute. A 1-token first step under spec decode +
        # async scheduling corrupts the first output token at T>0 (#1906:
        # rem=1 5/5 corrupt, rem>=2 45/45 clean). Capping the hit at
        # num_tokens - 2 makes a block-aligned hit leave >= 2 tokens; it only
        # ever shortens hits, so outputs stay exact. Local hits only: KV
        # connector (P->D) requests keep their external hits.
        self._min_first_step_tokens2 = _env_bool(
            "TPU_SCHED_MIN_FIRST_STEP_TOKENS2", False
        )
        # Opt-in (default OFF) root-cause fix for #1900/#2018: vLLM pads a new
        # request whose first step has 1 token (rem=1: full local prefix hit,
        # or the P->D handoff) to 1 + K with K dummy [-1] drafts ("preserve
        # full cudagraph"). On TPU those dummy drafts reach the probabilistic
        # rejection sampler without stored draft probs and get accepted at T>0,
        # corrupting token 0. vLLM skips that padding when a dynamic spec
        # lookup is configured; a lookup that always returns K is otherwise
        # identical to the static schedule, so it disables only the padding.
        self._no_pad_spec_decode = _env_bool("TPU_SCHED_NO_PAD_SPEC_DECODE", False)
        self._apply_no_pad_spec_decode()

        self._step_wall_time: float = 0.0
        self._step_num_decoding: int = 0
        self._step_decode_tokens: int = 0
        self._step_prefill_tokens_by_req: dict[int, int] = {}
        self._step_has_near_finish_decoder: bool = False
        self._step_finish_decode_deferred: bool = False
        self._finish_decode_defer_streak: int = 0
        self._paw_scoring_broken: bool = False
        self._paw_steps: int = 0

        self._init_kv_prefetch()

        logger.info(
            "ErgoPrefixScheduler ACTIVE (window=%d, sort_waiting=%s, "
            "srpf_running=%s, cold_chunk_cap=%d, cold_threshold=%d, "
            "cold_min_decoders=%d, step_total_cap=%d, finish_steps=%d@%d, "
            "aging=%g tok/s, max_wait=%gs, prefill_defer=%gs(min_dec=%d,min_tok=%d,coalesce=%d,no_partial=%s), "
            "pdi=%d(min_bs=%d,max_wait=%gs), "
            "hold_long_prefill=%s(max_consec=%d,min_rem=%d,tgt_max=%d,min_free=%d), "
            "kv_prefetch=%d@reserve=%d)",
            self._paw_window,
            self._paw_sort_waiting,
            self._srpf_running,
            self._cold_chunk_cap,
            self._cold_threshold,
            self._cold_min_decoders,
            self._step_total_cap,
            self._finish_decode_steps,
            self._finish_decode_max_defer,
            self._paw_aging_tok_per_s,
            self._paw_max_wait_s,
            self._prefill_defer_max_s,
            self._prefill_defer_min_decoders,
            self._prefill_defer_min_tokens,
            self._prefill_coalesce_min_reqs,
            self._prefill_no_partial_after_prior,
            self._pdi_steps,
            self._pdi_min_bs,
            self._pdi_max_wait_s,
            self._hold_long_prefill,
            self._hold_max_consecutive,
            self._hold_min_remaining,
            self._hold_target_max_tokens,
            self._hold_min_free_blocks,
            self._kv_prefetch_n,
            self._kv_prefetch_reserve,
        )
        if self._min_first_step_tokens2:
            logger.info(
                "ErgoPrefixScheduler: TPU_SCHED_MIN_FIRST_STEP_TOKENS2=1 "
                "(local prefix hits capped at num_tokens - 2)"
            )
        if self._no_pad_spec_decode:
            logger.info(
                "ErgoPrefixScheduler: TPU_SCHED_NO_PAD_SPEC_DECODE=1 "
                "(no dummy-draft padding of 1-token first steps; lookup=%s)",
                "set" if getattr(self, "dynamic_sd_lookup", None) else "unchanged",
            )

    def _apply_no_pad_spec_decode(self) -> None:
        k = int(getattr(self, "num_spec_tokens", 0) or 0)
        if (
            getattr(self, "_no_pad_spec_decode", False)
            and k > 0
            and getattr(self, "dynamic_sd_lookup", None) is None
        ):
            max_seqs = int(self.scheduler_config.max_num_seqs)
            self.dynamic_sd_lookup = [k] * (max_seqs + 1)

    def add_request(self, request: Request) -> None:
        if (
            getattr(self, "_min_first_step_tokens2", False)
            and getattr(self, "connector", None) is None
            and int(getattr(self, "num_spec_tokens", 0) or 0) > 0
            and getattr(request, "prefix_cache_hit_limit", 0) is None
            and int(request.num_tokens) >= 2
        ):
            request.prefix_cache_hit_limit = int(request.num_tokens) - 2
        super().add_request(request)

    _KV_PREFETCH_LOG_INTERVAL_S = 60.0

    def _init_kv_prefetch(self) -> None:
        n = _env_int("TPU_SCHED_KV_PREFETCH_WAITING", 0)
        reserve = _env_int("TPU_SCHED_KV_PREFETCH_RESERVE_BLOCKS", 512)
        max_loads = _env_int("TPU_OFFLOAD_MAX_ASYNC_LOAD_REQS", 0)
        kv_transfer_cfg = getattr(
            getattr(self, "vllm_config", None), "kv_transfer_config", None
        )
        kv_role = getattr(kv_transfer_cfg, "kv_role", None)
        has_connector = (
            kv_transfer_cfg is not None
            or getattr(self, "connector", None) is not None
        )
        is_kv_consumer = has_connector and kv_role != "kv_producer"
        if n > 0 and not is_kv_consumer:
            logger.info(
                "TPU_SCHED_KV_PREFETCH_WAITING=%d ignored: no KV consumer/offload connector.",
                n,
            )
        self._kv_prefetch_n = max(n, 0) if is_kv_consumer else 0
        self._kv_prefetch_reserve = max(reserve, 0)
        self._max_async_load_reqs = max(max_loads, 0) if is_kv_consumer else 0
        self._kv_prefetch_cap: int | None = None
        self._kv_prefetch_in_waiting: bool = False
        self._kv_prefetch_cands: set[int] = set()
        self._kv_prefetch_before: set[int] = set()
        self._kv_prefetch_started: int = 0
        self._kv_prefetch_steps: int = 0
        self._kv_prefetch_held_skips: int = 0
        self._kv_prefetch_full_refusals: int = 0
        self._kv_load_cap_refusals: int = 0
        self._kv_prefetch_log_t: float = time.monotonic()
        if self._kv_prefetch_n or self._max_async_load_reqs:
            logger.info(
                "ErgoPrefixScheduler: KV offload admission controls ACTIVE "
                "(prefetch_max_held=%d, reserve_blocks=%d, max_async_loads=%d)",
                self._kv_prefetch_n,
                self._kv_prefetch_reserve,
                self._max_async_load_reqs,
            )

    def _kv_prefetch_at_cap(self) -> bool:
        cap = getattr(self, "_kv_prefetch_cap", None)
        if cap is None:
            return False
        num_running = len(self.running) + int(
            getattr(self, "num_waiting_for_streaming_input", 0) or 0
        )
        return num_running >= cap

    def _kv_prefetch_num_held(self) -> int:
        return sum(
            1
            for r in getattr(self, "_inflight_prefills", ())
            if r.status != RequestStatus.RUNNING
        )

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        if getattr(self, "_kv_prefetch_cap", None) is not None:
            self._kv_prefetch_in_waiting = True
            if self._kv_prefetch_at_cap():
                if self._holds_kv_blocks(request):
                    self._kv_prefetch_held_skips += 1
                    return False
                self._kv_prefetch_cands.add(id(request))
        return super()._handle_blocked_waiting_request(request)

    def _inflight_prefill_reserved_blocks(self) -> int:
        base_fn = getattr(super(), "_inflight_prefill_reserved_blocks", None)
        reserved = int(base_fn() or 0) if callable(base_fn) else 0
        max_loads = getattr(self, "_max_async_load_reqs", 0)
        if max_loads > 0:
            active_loads = sum(
                1
                for r in getattr(self, "_inflight_prefills", ())
                if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            )
            if active_loads >= max_loads:
                self._kv_load_cap_refusals = (
                    getattr(self, "_kv_load_cap_refusals", 0) + 1
                )
                return 1 << 30
        if (
            getattr(self, "_kv_prefetch_in_waiting", False)
            and self._kv_prefetch_at_cap()
        ):
            if self._kv_prefetch_num_held() >= self._kv_prefetch_n:
                self._kv_prefetch_full_refusals += 1
                return 1 << 30
            return reserved + self._kv_prefetch_reserve
        return reserved

    def _kv_prefetch_begin_step(self) -> bool:
        if not getattr(self, "_kv_prefetch_n", 0):
            return False
        if not hasattr(self, "max_num_active_reqs") or not hasattr(
            self, "_inflight_prefills"
        ):
            logger.warning(
                "ErgoPrefixScheduler: base Scheduler lacks max_num_active_reqs/"
                "_inflight_prefills; disabling TPU_SCHED_KV_PREFETCH_WAITING."
            )
            self._kv_prefetch_n = 0
            return False
        cap = int(self.max_num_active_reqs)
        num_running = len(self.running) + int(
            getattr(self, "num_waiting_for_streaming_input", 0) or 0
        )
        if num_running >= cap and (
            not self.waiting or self._kv_prefetch_num_held() >= self._kv_prefetch_n
        ):
            return False
        self._kv_prefetch_cap = cap
        self._kv_prefetch_in_waiting = False
        self._kv_prefetch_cands = set()
        self._kv_prefetch_before = {id(r) for r in self._inflight_prefills}
        self.max_num_active_reqs = cap + self._kv_prefetch_n
        return True

    def _kv_prefetch_end_step(self) -> None:
        cap = getattr(self, "_kv_prefetch_cap", None)
        if cap is None:
            return
        self.max_num_active_reqs = cap
        self._kv_prefetch_cap = None
        self._kv_prefetch_in_waiting = False
        self._kv_prefetch_steps += 1
        before = getattr(self, "_kv_prefetch_before", set())
        cands = self._kv_prefetch_cands
        self._kv_prefetch_started += sum(
            1
            for r in getattr(self, "_inflight_prefills", ())
            if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and id(r) not in before
            and id(r) in cands
        )
        self._kv_prefetch_cands = set()
        self._kv_prefetch_before = set()
        if len(self.running) > cap:
            logger.error(
                "ErgoPrefixScheduler KV prefetch: running=%d exceeds "
                "max_num_active_reqs=%d; disabling TPU_SCHED_KV_PREFETCH_WAITING.",
                len(self.running),
                cap,
            )
            self._kv_prefetch_n = 0

    def _kv_prefetch_maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._kv_prefetch_log_t < self._KV_PREFETCH_LOG_INTERVAL_S:
            return
        self._kv_prefetch_log_t = now
        logger.info(
            "ergo-kv-prefetch telemetry: started_at_cap=%d lifted_steps=%d "
            "held_skips=%d full_refusals=%d held=%d running=%d waiting=%d",
            self._kv_prefetch_started,
            self._kv_prefetch_steps,
            self._kv_prefetch_held_skips,
            self._kv_prefetch_full_refusals,
            self._kv_prefetch_num_held(),
            len(self.running),
            len(getattr(self, "waiting", ()))
            + len(getattr(self, "kv_holding_waiting", ())),
        )

    def _get_block_size(self) -> int:
        cc = getattr(self, "cache_config", None)
        return max(1, int(getattr(cc, "block_size", 128) or 128))

    def _get_num_free_blocks(self) -> int | None:
        kvm = getattr(self, "kv_cache_manager", None)
        pool = getattr(kvm, "block_pool", None)
        fn = getattr(pool, "get_num_free_blocks", None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                return None
        return None

    def _prefix_warmth(self, request: Request) -> int:
        kvm = getattr(self, "kv_cache_manager", None)
        if kvm is None or not getattr(kvm, "enable_caching", False):
            return 0
        max_hit = request.get_max_cache_hit_length()
        if max_hit <= 0:
            return 0
        if request.num_computed_tokens > 0:
            return int(request.num_computed_tokens)
        try:
            result = kvm.coordinator.find_longest_cache_hit(
                request.block_hashes, max_hit
            )
            return int(result[1])
        except Exception:
            if not self._paw_scoring_broken:
                self._paw_scoring_broken = True
                logger.exception(
                    "ErgoPrefixScheduler: warmth lookup failed; falling back to 0."
                )
            return 0

    def _wait_seconds(self, request: Request, now: float) -> float:
        arr = getattr(request, "arrival_time", None)
        if arr is None or arr <= 0:
            return 0.0
        return max(0.0, now - float(arr))

    def _aged_tokens(self, raw_tokens: int, request: Request, now: float) -> float:
        if self._paw_aging_tok_per_s <= 0.0:
            return float(raw_tokens)
        wait_s = self._wait_seconds(request, now)
        return max(0.0, float(raw_tokens) - self._paw_aging_tok_per_s * wait_s)

    def _waiting_sort_key(
        self, request: Request, now: float, free_blocks: int | None = None
    ) -> tuple[int, int, float, float]:
        warmth = self._prefix_warmth(request)
        cold_tokens = max(int(request.num_tokens) - warmth, 0)
        wait_s = self._wait_seconds(request, now)
        if getattr(request, "num_preemptions", 0) > 0:
            tier = _TIER_PREEMPTED
        elif self._paw_max_wait_s > 0.0 and wait_s >= self._paw_max_wait_s:
            tier = _TIER_EXEMPT
        else:
            tier = _TIER_NORMAL
        fits_rank = 0
        if tier == _TIER_NORMAL and free_blocks is not None:
            needed_blocks = math.ceil(cold_tokens / self._get_block_size())
            if needed_blocks > free_blocks:
                fits_rank = 1
        aged = self._aged_tokens(cold_tokens, request, now)
        arr = float(getattr(request, "arrival_time", 0.0) or 0.0)
        return (fits_rank, tier, aged, arr)

    def _sort_or_promote_waiting(self, queue: RequestQueue, now: float) -> None:
        if self.policy != SchedulingPolicy.FCFS or len(queue) < 2:
            return
        fcfs = cast(FCFSRequestQueue, queue)
        free_blocks = self._get_num_free_blocks()
        if self._paw_sort_waiting:
            # Sort leading lookahead window in place (preserving tail order).
            n = min(len(fcfs), self._paw_window)
            head_items = [fcfs.pop_request() for _ in range(n)]
            head_items.sort(key=lambda r: self._waiting_sort_key(r, now, free_blocks))
            for r in reversed(head_items):
                fcfs.prepend_request(r)
        else:
            window = list(islice(fcfs, self._paw_window))
            scored = [(self._waiting_sort_key(r, now, free_blocks), r) for r in window]
            best_key, best = min(scored, key=lambda t: t[0])
            if best is not window[0] and best_key < scored[0][0]:
                fcfs.remove(best)
                fcfs.prepend_request(best)

    def _is_hold_stalled(self, request: Request) -> bool:
        stalled = getattr(self, "_hold_stalled_steps", None)
        if not stalled:
            return False
        return stalled.get(request.request_id, 0) >= getattr(
            self, "_hold_max_consecutive", 4
        )

    def _waiting_uncached_tokens(self, request: Request) -> int:
        computed = int(getattr(request, "num_computed_tokens", 0) or 0)
        if computed > 0:
            return max(int(request.num_tokens) - computed, 1)
        warmth = self._prefix_warmth(request)
        return max(int(request.num_tokens) - warmth, 1)

    def _is_waiting_blocked(self, request: Request) -> bool:
        status = getattr(request, "status", None)
        if status is None:
            return False
        is_blocked = getattr(self, "_is_blocked_waiting_status", None)
        if is_blocked is not None and is_blocked(status):
            return True
        return status == RequestStatus.WAITING_FOR_REMOTE_KVS

    def _select_long_prefills_to_hold(
        self,
    ) -> tuple[list[Request], list[Request]]:
        """Select non-stalled long running prefills to hold back for one step
        so PAW-sorted warm/short turns in waiting are not HoL-blocked.

        Returns ``(held_running, short_waiting_to_promote)``. If ``waiting[0]``
        is already a short/warm turn (``uncached <= _hold_target_max_tokens``),
        no queue promotion is needed. If an aged cold prompt (e.g. ``_TIER_EXEMPT``
        after ``max_wait_s``) sits at ``waiting[0]`` while a long prefill is
        already running, any short/warm turns behind it within ``_paw_window``
        are promoted ahead of it on this hold step so they drain immediately
        without starting a second cold prompt concurrently; once the running
        long prefill finishes, the aged cold prompt stays at ``waiting[0]`` and
        is admitted without starvation.
        """
        if not getattr(self, "_hold_long_prefill", False):
            return [], []
        if self.policy != SchedulingPolicy.FCFS:
            return [], []
        active_cap = int(
            getattr(self, "max_num_active_reqs", self.max_num_running_reqs)
            or self.max_num_running_reqs
        )
        num_streaming = int(getattr(self, "num_waiting_for_streaming_input", 0) or 0)
        if len(self.running) + num_streaming >= active_cap:
            return [], []

        target_max = int(getattr(self, "_hold_target_max_tokens", 8192))
        kv_holding = getattr(self, "kv_holding_waiting", None) or ()
        waiting = getattr(self, "waiting", None) or ()

        # Check kv_holding_waiting head first (it is scheduled ahead of waiting).
        target_uncached: int | None = None
        if kv_holding and kv_holding is not waiting:
            for r in kv_holding:
                if self._is_waiting_blocked(r):
                    continue
                u = self._waiting_uncached_tokens(r)
                if u <= target_max:
                    target_uncached = u
                break

        short_to_promote: list[Request] = []
        if target_uncached is None and waiting:
            window = max(1, int(getattr(self, "_paw_window", 128)))
            first_seen = False
            first_was_long = False
            for r in islice(waiting, window):
                if self._is_waiting_blocked(r):
                    continue
                u = self._waiting_uncached_tokens(r)
                if not first_seen:
                    first_seen = True
                    if u <= target_max:
                        target_uncached = u
                        break
                    first_was_long = True
                    continue
                if first_was_long and u <= target_max:
                    if target_uncached is None or u < target_uncached:
                        target_uncached = u
                    short_to_promote.append(r)

        if target_uncached is None:
            return [], []

        free_blocks = self._get_num_free_blocks()
        if free_blocks is not None:
            watermark = int(
                getattr(
                    getattr(self, "kv_cache_manager", None), "watermark_blocks", 0
                )
                or 0
            )
            min_free = max(
                int(getattr(self, "_hold_min_free_blocks", 256)),
                math.ceil(target_uncached / self._get_block_size()),
            )
            if free_blocks < watermark + min_free:
                return [], []

        min_rem = max(target_uncached, int(getattr(self, "_hold_min_remaining", 4096)))
        held = [
            r
            for r in self.running
            if not _is_decoding(r)
            and _remaining_prefill_tokens(r) > min_rem
            and not self._is_hold_stalled(r)
        ]
        if not held:
            return [], []
        return held, short_to_promote

    def _count_coalesce_prefill_cands(self, now: float) -> tuple[int, bool]:
        """Count unblocked large prefill candidates eligible to coalesce.

        Returns ``(num_cands, any_urgent)`` where ``any_urgent`` is True if any
        candidate was preempted or has waited at least ``_prefill_defer_max_s``.
        """
        min_tok = max(1, int(getattr(self, "_prefill_defer_min_tokens", 256)))
        defer_max_s = float(getattr(self, "_prefill_defer_max_s", 0.0) or 0.0)
        window = max(2, int(getattr(self, "_paw_window", 128)))
        seen: set[int] = set()
        n_cands = 0
        any_urgent = False

        for r in self.running:
            if _is_decoding(r):
                continue
            rid = id(r)
            if rid in seen:
                continue
            seen.add(rid)
            rem = _remaining_prefill_tokens(r)
            if rem < min_tok:
                continue
            n_cands += 1
            if getattr(r, "num_preemptions", 0) > 0 or (
                defer_max_s > 0.0 and self._wait_seconds(r, now) >= defer_max_s
            ):
                any_urgent = True

        for q in (
            getattr(self, "kv_holding_waiting", None),
            getattr(self, "waiting", None),
        ):
            if not q:
                continue
            for r in islice(q, window):
                rid = id(r)
                if rid in seen or self._is_waiting_blocked(r):
                    continue
                seen.add(rid)
                rem = self._waiting_uncached_tokens(r)
                if rem < min_tok:
                    continue
                n_cands += 1
                if getattr(r, "num_preemptions", 0) > 0 or (
                    defer_max_s > 0.0 and self._wait_seconds(r, now) >= defer_max_s
                ):
                    any_urgent = True

        return n_cands, any_urgent

    def schedule(self, throttle_prefills: bool = False):
        now = time.time()
        self._step_wall_time = now
        self._step_prefill_tokens_by_req = {}
        self._step_finish_decode_deferred = False

        hold_enabled = bool(getattr(self, "_hold_long_prefill", False))
        if hold_enabled:
            stalled_map = getattr(self, "_hold_stalled_steps", None)
            if stalled_map:
                live_prefill_ids = {
                    r.request_id for r in self.running if not _is_decoding(r)
                }
                for rid in [k for k in stalled_map if k not in live_prefill_ids]:
                    del stalled_map[rid]

        # 1. Decoders first + aged SRPF among running prefills (stalled chunks
        # move ahead when hold-back is active so they never starve).
        decoding = [r for r in self.running if _is_decoding(r)]
        prefilling = [r for r in self.running if not _is_decoding(r)]
        if self._srpf_running and len(prefilling) > 1:
            prefilling.sort(
                key=lambda r: (
                    (not self._is_hold_stalled(r)) if hold_enabled else False,
                    self._aged_tokens(_remaining_prefill_tokens(r), r, now),
                    float(getattr(r, "arrival_time", 0.0) or 0.0),
                )
            )
        elif hold_enabled and len(prefilling) > 1:
            prefilling.sort(key=lambda r: not self._is_hold_stalled(r))
        if prefilling and (decoding or (self._srpf_running and len(prefilling) > 1)):
            self.running[:] = decoding + prefilling

        self._step_num_decoding = len(decoding)
        tokens_per_dec = 1 + max(int(getattr(self, "num_spec_tokens", 0) or 0), 0)
        self._step_decode_tokens = sum(
            max(
                getattr(r, "num_tokens_with_spec", 0)
                + getattr(r, "num_output_placeholders", 0)
                - getattr(r, "num_computed_tokens", 0),
                1,
            )
            for r in decoding
        )

        # 2. Near-finish decode detection.
        if self._finish_decode_steps > 0 and decoding:
            finish_thresh = self._finish_decode_steps * tokens_per_dec
            self._step_has_near_finish_decoder = any(
                (rem := _remaining_output_tokens(r)) is not None
                and 1 <= rem <= finish_thresh
                for r in decoding
            )
        else:
            self._step_has_near_finish_decoder = False
        if not self._step_has_near_finish_decoder:
            self._finish_decode_defer_streak = 0

        # 3. Prefix-warmest ordering on both kv_holding_waiting and waiting.
        if not throttle_prefills:
            kv_holding = getattr(self, "kv_holding_waiting", None)
            if kv_holding:
                self._sort_or_promote_waiting(kv_holding, now)
            waiting = getattr(self, "waiting", None)
            if waiting and waiting is not kv_holding:
                self._sort_or_promote_waiting(waiting, now)

        # 3a. Opt-in piggyback prefill coalescing trigger.
        coalesce_min = int(getattr(self, "_prefill_coalesce_min_reqs", 0) or 0)
        if (
            not throttle_prefills
            and coalesce_min >= 2
            and float(getattr(self, "_prefill_defer_max_s", 0.0) or 0.0) > 0.0
            and self._step_num_decoding
            >= int(getattr(self, "_prefill_defer_min_decoders", 1))
        ):
            n_cands, any_urgent = self._count_coalesce_prefill_cands(now)
            self._step_coalesce_ready = (n_cands >= coalesce_min) or any_urgent
            if n_cands >= coalesce_min:
                self._prefill_coalesce_flushes = (
                    getattr(self, "_prefill_coalesce_flushes", 0) + 1
                )
        else:
            self._step_coalesce_ready = False

        # 3b. Opt-in hold-back of long running prefill chunks behind PAW-sorted
        # short/warm waiting turns (zero KV loss; anti-starvation tracked below).
        held: list[Request] = []
        short_to_promote: list[Request] = []
        if hold_enabled and not throttle_prefills and prefilling:
            held, short_to_promote = self._select_long_prefills_to_hold()
        has_active_cap = hasattr(self, "max_num_active_reqs")
        if held:
            if short_to_promote and self.waiting:
                fcfs_waiting = cast(FCFSRequestQueue, self.waiting)
                for r in reversed(short_to_promote):
                    fcfs_waiting.remove(r)
                    fcfs_waiting.prepend_request(r)
            held_ids = {r.request_id for r in held}
            self.running[:] = [r for r in self.running if r.request_id not in held_ids]
            self.max_num_running_reqs -= len(held)
            if has_active_cap:
                self.max_num_active_reqs -= len(held)
            self._hold_total_holds = getattr(self, "_hold_total_holds", 0) + len(held)

        # 4. Optional waiting-queue KV prefetch past a full running set.
        if getattr(self, "_kv_prefetch_n", 0):
            try:
                self._kv_prefetch_begin_step()
            except Exception:
                logger.exception(
                    "ErgoPrefixScheduler: KV prefetch setup failed; disabling "
                    "TPU_SCHED_KV_PREFETCH_WAITING."
                )
                self._kv_prefetch_n = 0
                self._kv_prefetch_end_step()

        try:
            out = super().schedule(throttle_prefills)
        finally:
            if getattr(self, "_kv_prefetch_cap", None) is not None:
                self._kv_prefetch_end_step()
            if held:
                self.max_num_running_reqs += len(held)
                if has_active_cap:
                    self.max_num_active_reqs += len(held)
                self.running.extend(held)
            if getattr(self, "_kv_prefetch_n", 0):
                self._kv_prefetch_maybe_log()

        if hold_enabled and prefilling:
            block_size = self._get_block_size()
            scheduled_tokens = getattr(out, "num_scheduled_tokens", None) or {}
            stalled_map = self._hold_stalled_steps
            empty_hold_step = bool(held) and not scheduled_tokens
            for r in prefilling:
                if _is_decoding(r):
                    stalled_map.pop(r.request_id, None)
                    continue
                if scheduled_tokens.get(r.request_id, 0) >= block_size:
                    stalled_map.pop(r.request_id, None)
                elif empty_hold_step:
                    # Nothing could be scheduled while holding; un-hold on the
                    # very next step so we never spin on empty steps.
                    stalled_map[r.request_id] = max(
                        stalled_map.get(r.request_id, 0) + 1,
                        self._hold_max_consecutive,
                    )
                else:
                    stalled_map[r.request_id] = stalled_map.get(r.request_id, 0) + 1

        if self._step_finish_decode_deferred:
            self._finish_decode_defer_streak += 1
        else:
            self._finish_decode_defer_streak = 0
        if getattr(self, "_pdi_steps", 0) > 0:
            if self._step_prefill_tokens_by_req:
                self._pdi_decode_streak = 0
            elif self._step_num_decoding >= getattr(self, "_pdi_min_bs", 8):
                self._pdi_decode_streak = getattr(self, "_pdi_decode_streak", 0) + 1
            else:
                self._pdi_decode_streak = 0
        self._paw_steps += 1
        return out

    def _reserve_prefill_lookahead(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        if (
            getattr(self, "_kv_prefetch_in_waiting", False)
            and self._kv_prefetch_at_cap()
        ):
            # KV prefetch: this waiting request would join ``running`` without
            # an async load past the running-set cap; returning 0 stops the loop.
            return 0
        capped = self._cap_prefill_tokens(
            request, num_computed_tokens, num_new_tokens
        )
        if capped <= 0:
            return 0
        reserved = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, capped
        )
        if reserved > 0 and not _is_decoding(request):
            self._step_prefill_tokens_by_req[id(request)] = reserved
        return reserved

    def _cap_prefill_tokens(
        self,
        request: Request,
        start_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        if num_new_tokens <= 0 or _is_decoding(request):
            return num_new_tokens
        prefill_end = max(
            int(getattr(request, "num_prompt_tokens", 0) or 0),
            int(getattr(request, "num_tokens", 0) or 0) - 1,
        )
        rem = prefill_end - start_computed_tokens
        if rem <= 0:
            return num_new_tokens

        prior_prefill = sum(
            v for k, v in self._step_prefill_tokens_by_req.items() if k != id(request)
        )
        has_prior_prefill = prior_prefill > 0
        already_scheduled = self._step_decode_tokens + prior_prefill
        block_size = self._get_block_size()

        # Step-based Prefill-Decode Interval (W16-C1): run `pdi_steps` clean
        # pure-decode steps between prefill chunks when >= pdi_min_bs decoders
        # are active, unless a prefill exceeds optional `pdi_max_wait_s`.
        wait_s = self._wait_seconds(request, self._step_wall_time)
        pdi_steps = getattr(self, "_pdi_steps", 0)
        if (
            pdi_steps > 0
            and self._step_num_decoding >= getattr(self, "_pdi_min_bs", 8)
            and getattr(self, "_pdi_decode_streak", 0) < pdi_steps
            and getattr(request, "num_preemptions", 0) == 0
            and not has_prior_prefill
            and (
                getattr(self, "_pdi_max_wait_s", 0.0) <= 0.0
                or wait_s < self._pdi_max_wait_s
            )
        ):
            self._pdi_defer_count = getattr(self, "_pdi_defer_count", 0) + 1
            return 0

        # SLA-budgeted decode-first + piggyback-coalescing gate (#601/#602):
        # emit pure-decode steps while active decoders exist and this prefill
        # is still inside its TTFT budget, UNLESS another prefill already opened
        # a prefill step (piggyback) or >= COALESCE_MIN_REQS prefills are ready.
        if (
            getattr(self, "_prefill_defer_max_s", 0.0) > 0.0
            and not has_prior_prefill
            and not getattr(self, "_step_coalesce_ready", False)
            and self._step_num_decoding >= getattr(self, "_prefill_defer_min_decoders", 1)
            and getattr(request, "num_preemptions", 0) == 0
            and wait_s < self._prefill_defer_max_s
            and max(num_new_tokens, rem) >= getattr(self, "_prefill_defer_min_tokens", 256)
        ):
            self._prefill_defer_count = getattr(self, "_prefill_defer_count", 0) + 1
            return 0

        # Near-finish decode protection: briefly defer large prefills so
        # decoders within a few steps of max_tokens can free KV immediately.
        if (
            self._finish_decode_steps > 0
            and self._step_has_near_finish_decoder
            and self._finish_decode_defer_streak < self._finish_decode_max_defer
            and max(prior_prefill + num_new_tokens, rem)
            >= self._finish_decode_min_tokens
        ):
            self._step_finish_decode_deferred = True
            return 0

        # Opt-in anti-fragmentation guard: after >= 1 prefill is scheduled on
        # this step, do not slice a subsequent whole-fittable prompt into a
        # leftover partial chunk that forces an extra full weight-streaming step.
        if getattr(self, "_prefill_no_partial_after_prior", False) and has_prior_prefill:
            budget = int(getattr(self, "max_num_scheduled_tokens", 0) or 0)
            active_step_cap = (
                self._step_total_cap
                if (
                    self._step_total_cap > 0
                    and self._step_num_decoding >= self._cold_min_decoders
                )
                else 0
            )
            if active_step_cap > 0 and budget > 0:
                eff_cap = min(active_step_cap, budget)
            else:
                eff_cap = active_step_cap or budget
            if eff_cap > 0:
                rem_step = eff_cap - already_scheduled
                fresh_step_avail = eff_cap - self._step_decode_tokens
                if min(rem_step, num_new_tokens) < rem and rem <= fresh_step_avail:
                    return 0

        # Multi-prefill step total cap at high decoder concurrency.
        if (
            self._step_total_cap > 0
            and has_prior_prefill
            and self._step_num_decoding >= self._cold_min_decoders
        ):
            rem_step = self._step_total_cap - already_scheduled
            if rem_step <= 0 or (
                rem_step < block_size
                and (start_computed_tokens + rem_step) < prefill_end
            ):
                return 0
            num_new_tokens = min(num_new_tokens, rem_step)

        # Single cold-prefill chunk cap when enough decoders are active.
        exempt = self._paw_max_wait_s > 0.0 and wait_s >= self._paw_max_wait_s
        if (
            not exempt
            and self._cold_chunk_cap > 0
            and self._step_num_decoding >= self._cold_min_decoders
            and (rem >= self._cold_threshold or num_new_tokens > self._cold_chunk_cap)
        ):
            allowed = self._cold_chunk_cap - already_scheduled
            # With block_size=512 (HND / Raiden), never starve the first prefill
            # in a step down to 0 tokens when 1 block fits within step_total_cap.
            if not has_prior_prefill and allowed < block_size:
                step_cap = (
                    self._step_total_cap
                    if self._step_total_cap > 0
                    else already_scheduled + num_new_tokens
                )
                if already_scheduled + block_size <= step_cap:
                    allowed = block_size
            if allowed <= 0:
                return 0
            # Align partial chunks down to block_size when not finishing prompt.
            if start_computed_tokens + allowed < prefill_end:
                allowed = (allowed // block_size) * block_size
                if allowed <= 0:
                    return 0
            num_new_tokens = min(num_new_tokens, allowed)

        return num_new_tokens

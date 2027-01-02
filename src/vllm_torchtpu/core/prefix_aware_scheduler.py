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
"""Prefix-aware admission scheduler.

Promotes the waiting request with the fewest uncached prompt tokens within a
lookahead window. On a decode leg (``kv_role`` ``kv_consumer``) it also runs
decoders ahead of partial prefills, promotes in each waiting queue, memoises
prefix-cache lookups across steps and logs telemetry; see
docs/user_guide/disaggregated_serving.md. Enable with ``--scheduler-cls
vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler``; not on a
pipeline-parallel (PP > 1) leg, where it turns pipeline chunk sizing off. The
promotion takes the place of vLLM's cache-aware reorder and reads that
reorder's options the same way: ``--cache-aware-admission-window`` is how many
waiting requests it scores and ``--cache-aware-admission-threshold`` the KV
cache usage below which it does not run. With the window unset it scores
``WINDOW`` requests on every step.

``tpu_scheduler.promote_warmest: false`` turns the promotion off on every
engine, for admission in FCFS order, and with it the memo. With the
``tpu_scheduler`` options (core/scheduler_options.py) a KV consumer also
prefetches remote KV for waiting requests past a full running set
(``kv_prefetch``, which lifts ``max_num_active_reqs`` for vLLM's waiting loop
and enforces the cap itself) and, with decode context parallelism, throttles
how many remote loads it admits (``decode_inflight_throttle``, through the
async-load block reservation).

Cached means resident in HBM or, with ``--additional-config
'{"paw_connector_warmth": true}'`` and a KV connector that implements
`ExternalPrefixProbe` (host offload), also loadable from the connector's tier:
a host-resident prefix costs a DMA, not a prefill, so it must not rank as cold.
Off by default: host tokens still need new HBM blocks, so with the key unset
requests rank by HBM warmth only, as before. The key becomes the default (and
goes away) once an on/off A/B at high KV usage on a host-offload config shows
a p90 E2EL and TPS gain.
Only the top-level connector (`self.connector`) is checked for the probe: a
probing connector wrapped in `MultiConnector` / `TPUMultiConnector` (the P/D
stack with offload in docs/user_guide/disaggregated_serving.md) is not found,
and requests then rank by HBM warmth only.
TODO(https://github.com/vllm-project/vllm/issues/72040): with the probe as a
`KVConnectorBase_V1` method, a multi-connector can answer for its children, so
this limit goes away together with `ExternalPrefixProbe`.
"""

import time
from collections.abc import Iterator
from itertools import chain, islice
from typing import Any, cast

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu.additional_config_flags import (
    PAW_CONNECTOR_WARMTH_KEY,
    additional_config_bool,
)
from vllm_torchtpu.core import prefix_change_log, scheduler_options
from vllm_torchtpu.core.external_prefix_probe import ExternalPrefixProbe

logger = init_logger("vllm." + __name__)


_LOG_EVERY = 1000
# Telemetry counts a step of at most this many Mamba blocks of tokens, taken
# while requests wait, as a small step.
_SMALL_STEP_BLOCKS = 2

# Priority tiers: lower values admit earlier.
_TIER_PREEMPTED = 1
_TIER_NORMAL = 2

# Connector probes are cached per request and refreshed after this many
# scheduler steps (`Scheduler.current_step`): the host tier changes slowly, and
# the window is re-scored every step.
_EXTERNAL_PROBE_REFRESH_STEPS = 8


def _hit_signature(result) -> tuple:
    """Comparable form of a find_longest_cache_hit result (block ids)."""
    blocks = result[0]
    try:
        ids = tuple(tuple(getattr(b, "block_id", b) for b in group) for group in blocks)
    except TypeError:
        ids = None
    return (result[1], result[2] if len(result) > 2 else None, ids)


_WAITING_STATUSES = (RequestStatus.WAITING, RequestStatus.PREEMPTED)


def is_waiting_status(request: Request) -> bool:
    """Returns whether ``request`` sits in the waiting queue (WAITING or PREEMPTED)."""
    return request.status in _WAITING_STATUSES


def format_counts(counts: dict[str, int]) -> str:
    """Formats a reason -> count map as ``a:1,b:2`` for a telemetry field."""
    return ",".join(f"{k}:{v}" for k, v in counts.items()) or "-"


class PrefixAwareScheduler(AsyncScheduler):
    """Admit ready requests prioritizing fewest uncached prompt tokens."""

    #: Lookahead window of waiting requests to evaluate for cached prefix
    #: length when --cache-aware-admission-window is unset; __init__ sets the
    #: instance's window.
    WINDOW = 64

    # Class-level defaults so partially constructed instances (tests) work.
    _paw_probe: ExternalPrefixProbe | None = None
    _paw_external_cache: dict[str, tuple[int, int, int, int]] | None = None
    _paw_threshold = 0.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._paw_n = 0
        self._paw_cold_tokens = 0
        self._paw_prompt_tokens = 0
        self._paw_scoring_broken = False
        kv_transfer_config = self.vllm_config.kv_transfer_config
        # The decode-leg levers run only on a KV consumer; kv_both is also a
        # producer and keeps the admission alone.
        self._is_kv_consumer = (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_consumer
            and not kv_transfer_config.is_kv_producer
        )
        options = scheduler_options.get(self.vllm_config)
        self._promote_warmest_switch = options.promote_warmest
        if options.kv_prefetch and not (
            self._is_kv_consumer and self.connector is not None
        ):
            raise ValueError(
                f"additional_config.{scheduler_options.SECTION}.kv_prefetch "
                "starts remote KV loads; it needs a KV consumer with a KV connector"
            )
        if (
            options.kv_prefetch
            and self.scheduler_config.max_num_inflight_kv_loads is not None
        ):
            raise ValueError(
                f"additional_config.{scheduler_options.SECTION}.kv_prefetch and "
                "--max-num-inflight-kv-loads both start remote KV loads past a "
                "full running set and order them differently; set only one"
            )
        if options.decode_inflight_throttle and not (
            self._is_kv_consumer and self.dcp_world_size > 1
        ):
            raise ValueError(
                f"additional_config.{scheduler_options.SECTION}."
                "decode_inflight_throttle needs a KV consumer with "
                "decode_context_parallel_size > 1"
            )
        self._kv_prefetch_switch = options.kv_prefetch
        self._decode_throttle_switch = options.decode_inflight_throttle
        self._memo_xstep = False
        # Only the promotion fills the memo (_prefix_warmth); without it the
        # epoch and change log would be kept for no reader.
        if self._is_kv_consumer and self._promote_warmest_switch:
            self._enable_memo_xstep()
        self._init_kv_prefetch()
        connector_warmth = additional_config_bool(
            self.vllm_config, PAW_CONNECTOR_WARMTH_KEY
        )
        connector = self.connector
        self._paw_probe = (
            connector
            if connector_warmth and isinstance(connector, ExternalPrefixProbe)
            else None
        )
        self._paw_external_cache = {}
        # vLLM set cache_aware_window from --cache-aware-admission-window (0
        # unless it is set with the FCFS policy and prefix caching) and
        # cache_aware_threshold from --cache-aware-admission-threshold. As in
        # vLLM's reorder, the window sizes the promotion and the threshold
        # gates it; unset, the promotion scores WINDOW requests every step.
        if self.cache_aware_window:
            self.WINDOW = self.cache_aware_window
            self._paw_threshold = self.cache_aware_threshold
        # vLLM calls _reorder_waiting_by_cached_prefix, which runs the
        # promotion here, only while cache_aware_window is set.
        self.cache_aware_window = self.WINDOW

        logger.info(
            "PrefixAwareScheduler ACTIVE (window=%d, decode-leg levers=%s, "
            "connector warmth=%s, memo_xstep=%s)",
            self.WINDOW,
            self._is_kv_consumer,
            self._paw_probe is not None,
            self._memo_xstep,
        )

    # ------------------------------------------------------------------
    # Decode KV prefetch past a full running set (option
    # tpu_scheduler.kv_prefetch, on a KV consumer with a connector;
    # N = _KV_PREFETCH_MAX_HELD).
    #
    # vLLM 0.34's waiting loop stops at ``len(running) >=
    # max_num_active_reqs`` before it asks the connector about the next
    # waiting request (vLLM's --max-num-inflight-kv-loads changes that; see
    # below, the two are refused together). On a PD consumer that
    # also defers the remote KV pull, although an async load never joins
    # ``running``: it waits in WAITING_FOR_REMOTE_KVS holding only KV
    # blocks. So pulls start only while a slot is free, and a slot that
    # frees while no KV-ready request is held idles for the whole pull.
    #
    # With N > 0 on a KV consumer, schedule() lifts max_num_active_reqs for
    # the stock loop and enforces the real cap itself, so that at the cap the
    # loop can only start async loads for the head of ``waiting``:
    #   * a request that already holds KV (loading or loaded) is skipped
    #     instead of admitted (_handle_blocked_waiting_request);
    #   * a request that would run without an async load (local hit,
    #     preemption resume) stops the scan, so nothing is pulled ahead of it
    #     and nothing joins ``running`` past the cap
    #     (_reserve_prefill_lookahead returns 0, the loop breaks);
    #   * a new load is refused once N requests are held (parked loads in
    #     ``_parked_reservations``, or in ``_inflight_prefills`` and not
    #     RUNNING; _parked_loads_and_prefills), and must otherwise fit in
    #     the free blocks minus the stock async-load reservation minus
    #     _KV_PREFETCH_RESERVE_BLOCKS kept for the running set
    #     (_inflight_prefill_reserved_blocks).
    # Below the cap the loop is unchanged. When a slot frees, the stock loop
    # drains ``kv_holding_waiting`` first, so the oldest KV-ready prefetched
    # request takes it on the same step. Aborts of prefetched requests free
    # their blocks through the stock WAITING_FOR_REMOTE_KVS path.
    #
    # vLLM's --max-num-inflight-kv-loads also starts async loads while the
    # running set is full, but schedules differently, so this does not
    # build on it:
    #   * its limit holds at every occupancy (_admits_inflight_kv_load):
    #     a limit of N also caps the loads started while slots are free,
    #     where this leaves the stock loop unchanged;
    #   * it moves each request the connector may load asynchronously
    #     (may_load_async) into ``async_kv_waiting``
    #     (_enqueue_waiting_request), and _next_waiting_queue picks between
    #     that queue's head and the head of ``waiting`` by arrival time, so
    #     the warmest-first promotion orders each queue but not the two
    #     against each other;
    #   * at the cap (``loads_only``) it starts loads from
    #     ``async_kv_waiting`` ahead of an older ``waiting`` request that
    #     would run without a load, where this stops at that request.
    # One override of _admits_inflight_kv_load (no limit below the cap; at
    # the cap, refuse while an older request waits in ``waiting``) would
    # match the first and third. The second is structural:
    # _next_waiting_queue would have to pick between the two queue heads by
    # warmth instead of arrival time, which changes the admission this was
    # measured with.
    # __init__ refuses the two together. With both, once may_load_async
    # accepts a remote request, putting the cap back in
    # _reserve_prefill_lookahead turns the next pass of the loop into
    # ``loads_only``, which pulls from ``async_kv_waiting`` ahead of the
    # request the scan stopped at; with the stock may_load_async, the
    # option's limit caps the loads this starts below the cap.
    # ------------------------------------------------------------------
    _KV_PREFETCH_LOG_INTERVAL_S = 60.0
    # Requests held for a free slot at most, and blocks kept for the running
    # set (every decode leg of the validation entries runs 8 and the 512 default).
    _KV_PREFETCH_MAX_HELD = 8
    _KV_PREFETCH_RESERVE_BLOCKS = 512

    def _init_kv_prefetch(self) -> None:
        # __init__ refuses the option on any other leg than a KV consumer
        # with a connector.
        self._kv_prefetch_n = (
            self._KV_PREFETCH_MAX_HELD if self._kv_prefetch_switch else 0
        )
        self._kv_prefetch_reserve = self._KV_PREFETCH_RESERVE_BLOCKS
        # Real admission cap while schedule() runs with prefetch on, else None.
        self._kv_prefetch_cap: int | None = None
        self._kv_prefetch_in_waiting = False
        self._kv_prefetch_cands: set[int] = set()
        self._kv_prefetch_before: set[int] = set()
        self._kv_prefetch_started = 0
        self._kv_prefetch_steps = 0
        self._kv_prefetch_held_skips = 0
        self._kv_prefetch_full_refusals = 0
        self._kv_prefetch_log_t = time.monotonic()
        if self._kv_prefetch_n:
            logger.info(
                "PrefixAwareScheduler: decode KV prefetch past a full running "
                "set ACTIVE (max_held=%d, reserve_blocks=%d)",
                self._kv_prefetch_n,
                self._kv_prefetch_reserve,
            )

    def _kv_prefetch_at_cap(self) -> bool:
        """Whether prefetch is enforcing the cap and the running set is full."""
        cap = self._kv_prefetch_cap
        if cap is None:
            return False
        return len(self.running) + self.num_waiting_for_streaming_input >= cap

    def _parked_loads_and_prefills(self) -> Iterator[Request]:
        """Async KV loads parked until they run (loading, or loaded and not
        scheduled yet) and prefills still in flight. vLLM 0.34 keeps the
        parked loads' reservations in ``_parked_reservations`` and the rest in
        ``_inflight_prefills`` (HiSparse parks its loads there too); its
        ``_inflight_prefill_reserved_blocks`` sums the two."""
        return chain(self._parked_reservations, self._inflight_prefills)

    def _kv_prefetch_num_held(self) -> int:
        """Requests holding KV for an async load (loading or loaded) that have
        not run yet."""
        return sum(
            1
            for r in self._parked_loads_and_prefills()
            if r.status != RequestStatus.RUNNING
        )

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        if self._kv_prefetch_cap is not None:
            self._kv_prefetch_in_waiting = True
            if self._kv_prefetch_at_cap():
                if self._holds_kv_blocks(request):
                    # Held for a free slot; never admitted past the cap.
                    self._kv_prefetch_held_skips += 1
                    return False
                self._kv_prefetch_cands.add(id(request))
        return super()._handle_blocked_waiting_request(request)

    def _kv_prefetch_begin_step(self) -> bool:
        """Lift the stock loop's cap for this step if prefetch could start a
        load. Returns whether it did."""
        if not self._kv_prefetch_n:
            return False
        cap = self.max_num_active_reqs
        num_running = len(self.running) + self.num_waiting_for_streaming_input
        if num_running >= cap and (
            not self.waiting or self._kv_prefetch_num_held() >= self._kv_prefetch_n
        ):
            # Nothing to prefetch: keep the stock early stop at the cap.
            return False
        self._kv_prefetch_cap = cap
        self._kv_prefetch_in_waiting = False
        self._kv_prefetch_cands = set()
        self._kv_prefetch_before = {id(r) for r in self._parked_loads_and_prefills()}
        # Any value above the cap works: running never passes the cap here.
        self.max_num_active_reqs = cap + self._kv_prefetch_n
        return True

    def _kv_prefetch_end_step(self) -> None:
        cap = self._kv_prefetch_cap
        if cap is None:
            return
        self.max_num_active_reqs = cap
        self._kv_prefetch_cap = None
        self._kv_prefetch_in_waiting = False
        self._kv_prefetch_steps += 1
        before = self._kv_prefetch_before
        cands = self._kv_prefetch_cands
        self._kv_prefetch_started += sum(
            1
            for r in self._parked_loads_and_prefills()
            if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and id(r) not in before
            and id(r) in cands
        )
        self._kv_prefetch_cands = set()
        self._kv_prefetch_before = set()
        if len(self.running) > cap:
            logger.error(
                "KV prefetch: running=%d exceeds max_num_active_reqs=%d; "
                "turning KV prefetch off.",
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
            "kv-prefetch telemetry: started_at_cap=%d lifted_steps=%d "
            "held_skips=%d full_refusals=%d held=%d running=%d waiting=%d",
            self._kv_prefetch_started,
            self._kv_prefetch_steps,
            self._kv_prefetch_held_skips,
            self._kv_prefetch_full_refusals,
            self._kv_prefetch_num_held(),
            len(self.running),
            len(self.waiting) + len(self.kv_holding_waiting),
        )

    # Cross-step memo of find_longest_cache_hit: a result is reused only while
    # none of the hashes it probed was logged after its epoch, so it equals a
    # fresh lookup; the first _MEMO_VERIFY_REUSES reuses are re-checked.
    _MEMO_LOG_CAP = 65536
    _MEMO_VERIFY_REUSES = 64

    def _enable_memo_xstep(self) -> None:
        """Opts this scheduler's block pool into the prefix-cache epoch and
        change log, unless a KV cache manager reads another pool.
        """
        self._memo_xstep = False
        self._memo_hits = 0
        self._memo_computes = 0
        self._memo_verified = 0
        self._memo_verify_left = self._MEMO_VERIFY_REUSES
        kvm = self.kv_cache_manager
        pool = kvm.block_pool
        # find_longest_cache_hit asks each group's manager's own pool; a
        # private pool (vLLM's HiSparse host pool) is neither counted nor
        # logged, so the memo stays off.
        if any(m.block_pool is not pool for m in kvm.coordinator.single_type_managers):
            return
        self._memo_xstep = prefix_change_log.enable_epoch(
            pool
        ) and prefix_change_log.enable(pool)

    def _memo_trim_log(self) -> None:
        prefix_change_log.trim(self.kv_cache_manager.block_pool, self._MEMO_LOG_CAP)

    def _memo_still_exact(self, cached, epoch: int) -> bool:
        """True iff no hash probed by ``cached`` changed since its epoch."""
        if len(cached) < 6 or cached[4] is None or cached[0] > epoch:
            return False
        return prefix_change_log.unchanged_since(
            self.kv_cache_manager.block_pool, cached[4], cached[0]
        )

    def _memo_get(self, request: Request, epoch: int | None, max_len: int):
        """Return a still-exact memo tuple for ``request`` or None."""
        if epoch is None:
            return None
        cached = getattr(request, "_paw_hit_cache", None)
        if cached is None or cached[1] != max_len:
            return None
        if cached[0] == epoch:
            return cached
        if not getattr(self, "_memo_xstep", False):
            return None
        if len(cached) < 6 or cached[5] != len(request.block_hashes):
            return None
        if not self._memo_still_exact(cached, epoch):
            return None
        if self._memo_verify_left > 0:
            self._memo_verify_left -= 1
            fresh = self._memo_compute(request, epoch, max_len)
            if _hit_signature(fresh[2]) != _hit_signature(cached[2]):
                logger.error(
                    "PrefixAwareScheduler: cross-step memo mismatch for %s "
                    "(memo=%s fresh=%s); disabling the cross-step memo.",
                    getattr(request, "request_id", "?"),
                    _hit_signature(cached[2])[:2],
                    _hit_signature(fresh[2])[:2],
                )
                self._memo_xstep = False
                # Nothing trims the change log once the memo is off.
                prefix_change_log.disable(self.kv_cache_manager.block_pool)
                return fresh
            self._memo_verified += 1
            return fresh
        cached = (epoch,) + cached[1:]
        cast(Any, request)._paw_hit_cache = cached
        self._memo_hits += 1
        return cached

    def _memo_compute(self, request: Request, epoch: int | None, max_len: int):
        kvm = self.kv_cache_manager
        record = epoch is not None and getattr(self, "_memo_xstep", False)
        probes = None
        if record:
            result, probes = prefix_change_log.record_probes(
                kvm.block_pool,
                kvm.coordinator.find_longest_cache_hit,
                request.block_hashes,
                max_len,
            )
            if isinstance(result, tuple) and isinstance(result[0], tuple):
                result = (tuple(tuple(b) for b in result[0]),) + result[1:]
        else:
            result = kvm.coordinator.find_longest_cache_hit(
                request.block_hashes, max_len
            )
        warmth = int(result[1])
        self._memo_computes = getattr(self, "_memo_computes", 0) + 1
        cached = (epoch, max_len, result, warmth, probes, len(request.block_hashes))
        if epoch is not None:
            cast(Any, request)._paw_hit_cache = cached
        return cached

    def _promote_warmest_on(self) -> bool:
        """``tpu_scheduler.promote_warmest`` (default on)."""
        return self._promote_warmest_switch

    def _inflight_prefill_reserved_blocks(self) -> int:
        reserved = self._decode_inflight_reserved_blocks()
        if self._kv_prefetch_in_waiting and self._kv_prefetch_at_cap():
            # The stock loop calls this only for an async load, right before
            # allocating it. At the cap that load is a prefetch.
            if self._kv_prefetch_num_held() >= self._kv_prefetch_n:
                self._kv_prefetch_full_refusals += 1
                return 1 << 30
            return reserved + self._kv_prefetch_reserve
        return reserved

    # Decode admission throttle (option tpu_scheduler.decode_inflight_throttle,
    # on a KV consumer with DCP > 1): refuse a new remote load while this many
    # loads are in flight; otherwise reserve the largest of vLLM's own
    # async-load reservation, the reserved-block minimum and the per-sequence
    # blocks x (running + in flight). Every decode leg of the validation
    # entries with DCP 4 runs these values.
    _DECODE_MAX_INFLIGHT_LOADS = 16
    _DECODE_RESERVED_BLOCKS = 128
    _DECODE_RESERVED_BLOCKS_PER_SEQ = 8

    def _decode_inflight_reserved_blocks(self) -> int:
        """The stock async-load reservation, or, with the
        decode_inflight_throttle option, the decode admission throttle
        (constants above)."""
        base = int(super()._inflight_prefill_reserved_blocks() or 0)
        if not self._decode_throttle_switch:
            return base
        # _parked_loads_and_prefills, counted without walking the parked loads.
        num_inflight = len(self._parked_reservations) + len(self._inflight_prefills)
        num_running = len(self.running)
        if num_inflight >= self._DECODE_MAX_INFLIGHT_LOADS:
            return 1 << 30
        min_reserved = self._DECODE_RESERVED_BLOCKS
        per_seq_reserved = self._DECODE_RESERVED_BLOCKS_PER_SEQ
        return max(
            base, max(min_reserved, per_seq_reserved * (num_running + num_inflight))
        )

    def _note_waiting_stop(self, request: Request, reason: str) -> None:
        """Records why the waiting loop stopped at ``request`` (first stop of
        the step wins; running requests are ignored)."""
        if (
            self._is_kv_consumer
            and getattr(self, "_step_wait_event", None) is None
            and is_waiting_status(request)
        ):
            self._step_wait_event = reason

    def schedule(self, throttle_prefills: bool = False):
        if not self._is_kv_consumer:
            # The promotion runs inside vLLM's schedule(), from
            # _reorder_waiting_by_cached_prefix.
            return super().schedule(throttle_prefills)
        # Decoders first (stable): a prefill ahead of a decoder can take the
        # step's token budget, and FCFS preemption then takes a prefill first.
        # A decoder is what vLLM counts as one: not in a prefill chunk.
        decoding = [r for r in self.running if not r.is_prefill_chunk]
        prefilling = [r for r in self.running if r.is_prefill_chunk]
        if prefilling and decoding:
            self.running[:] = decoding + prefilling
        self._step_wait_event = None
        # Every waiting queue, async_kv_waiting included.
        waiting_at_start = self.get_request_counts()[1]
        if getattr(self, "_memo_xstep", False):
            self._memo_trim_log()
        if self._kv_prefetch_n:
            try:
                self._kv_prefetch_begin_step()
            except Exception:
                logger.exception(
                    "PrefixAwareScheduler: KV prefetch setup failed; turning "
                    "KV prefetch off."
                )
                self._kv_prefetch_n = 0
                self._kv_prefetch_end_step()
        try:
            # The promotion runs inside vLLM's schedule(), from
            # _reorder_waiting_by_cached_prefix.
            out = super().schedule(throttle_prefills)
            stop = self._waiting_loop_stop_reason(out, waiting_at_start)
            self._record_step_telemetry(out, waiting_at_start, stop)
            now = time.monotonic()
            if now - getattr(self, "_last_sched_log_t", 0.0) >= 60.0:
                self._last_sched_log_t = now
                # Counted after the step.
                num_decoding = sum(1 for r in self.running if not r.is_prefill_chunk)
                logger.info(
                    "prefix-scheduler telemetry: decoding=%d prefilling=%d "
                    "sched_tokens=%d %s",
                    num_decoding,
                    len(self.running) - num_decoding,
                    out.total_num_scheduled_tokens,
                    self._admission_telemetry(stop),
                )
                if getattr(self, "_memo_xstep", False) or getattr(
                    self, "_memo_computes", 0
                ):
                    logger.info(
                        "paw-memo telemetry: xstep=%s xstep_hits=%d computes=%d "
                        "verified=%d",
                        getattr(self, "_memo_xstep", False),
                        getattr(self, "_memo_hits", 0),
                        getattr(self, "_memo_computes", 0),
                        getattr(self, "_memo_verified", 0),
                    )
            return out
        finally:
            if self._kv_prefetch_cap is not None:
                self._kv_prefetch_end_step()
            if self._kv_prefetch_n:
                self._kv_prefetch_maybe_log()
            self._step_wait_event = None

    def _reorder_waiting_by_cached_prefix(self) -> None:
        """Runs the warmest-first promotion in place of vLLM's cache-aware
        reorder. vLLM's schedule() calls this once per step, after
        ``kv_cache_manager.new_step_starts()`` and the running requests and
        before its waiting scan, so the promotion reads the prefix cache as
        the scan's own lookups do: blocks hashed in the previous step count
        as cached. vLLM does not call it on a step that preempted a request
        or while all requests are paused (no waiting request is admitted on
        either), nor on a step that defers prefills (DP prefill balancing or
        ``prefill_schedule_interval`` > 1).
        """
        # tpu_scheduler.promote_warmest=false asks for FCFS admission.
        if not self._promote_warmest_on():
            return
        if not self._is_kv_consumer:
            # Off a decode leg: the warmest-first admission alone.
            self._promote_warmest(self.kv_holding_waiting or self.waiting)
            return
        self._select_waiting_queue_for_scheduling()

    def _waiting_loop_stop_reason(self, out, waiting_at_start: int) -> str:
        """Names what ended vLLM's waiting loop on this step: ``align0`` (a
        zero Mamba-aligned chunk), ``idle``, ``preempted``, ``max_running``,
        ``budget``, ``drained`` or ``other``.
        """
        event = getattr(self, "_step_wait_event", None)
        if event is not None:
            return event
        if waiting_at_start == 0 and not self.kv_holding_waiting:
            return "idle"
        if out.preempted_req_ids:
            return "preempted"
        # The admission check the scan stops at. On a KV prefetch step,
        # max_num_active_reqs is lifted until the step ends; the cap is the
        # value prefetch saved.
        num_active = len(self.running) + self.num_waiting_for_streaming_input
        cap = self._kv_prefetch_cap
        if num_active >= (self.max_num_active_reqs if cap is None else cap):
            return "max_running"
        if out.total_num_scheduled_tokens >= self.max_num_scheduled_tokens:
            return "budget"
        if not self._has_undeferred_waiting():
            return "drained"
        return "other"

    def _has_undeferred_waiting(self) -> bool:
        """Whether a waiting queue holds a request vLLM has not deferred."""
        return any(
            r not in self.deferred_waiting
            for queue in (self.waiting, self.kv_holding_waiting, self.async_kv_waiting)
            for r in queue
        )

    def _record_step_telemetry(self, out, waiting_at_start: int, stop: str) -> None:
        """Accumulates the per-minute step counters; a small step counts only
        when a request still waits after it.
        """
        tm: dict[str, Any] | None = getattr(self, "_tm", None)
        if tm is None:
            tm = self._tm = cast(
                dict[str, Any],
                {
                    "steps": 0,
                    "small_steps_waiting": 0,
                    "stops": {},
                },
            )
        tm["steps"] += 1
        if waiting_at_start > 0:
            tokens = out.total_num_scheduled_tokens
            if (
                tokens <= _SMALL_STEP_BLOCKS * self._get_block_size()
                and self._has_undeferred_waiting()
            ):
                tm["small_steps_waiting"] += 1
            stops = tm["stops"]
            stops[stop] = stops.get(stop, 0) + 1

    def _admission_telemetry(self, stop: str) -> str:
        """Formats the sampled step's admission state plus the per-minute step
        counters, and resets the counters."""
        tm = getattr(self, "_tm", None) or {}
        stops = dict(sorted((tm.get("stops") or {}).items(), key=lambda kv: -kv[1]))
        # The decode throttle's reservation (vLLM's own without it); not the
        # prefetch-aware hook, which counts refusals while prefetch is armed.
        reserved = self._decode_inflight_reserved_blocks()
        text = (
            f"stop={stop} "
            f"inflight_reserved={reserved} "
            f"min_steps={tm.get('steps', 0)} "
            f"min_small_steps_waiting={tm.get('small_steps_waiting', 0)} "
            f"min_stops={format_counts(stops)}"
        )
        tm["steps"] = 0
        tm["small_steps_waiting"] = 0
        tm["stops"] = {}
        return text

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        aligned = super()._mamba_block_aligned_split(
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
        if aligned <= 0:
            self._note_waiting_stop(request, "align0")
        return aligned

    def _reserve_prefill_lookahead(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        if self._kv_prefetch_in_waiting and self._kv_prefetch_at_cap():
            # KV prefetch: this waiting request would join ``running`` without
            # an async load, past the cap. vLLM 0.34 requeues a request whose
            # chunk comes out 0 and keeps scanning; putting the real cap back
            # ends the scan, so nothing is pulled ahead of this request.
            cap = self._kv_prefetch_cap
            if cap is not None:
                self.max_num_active_reqs = cap
            return 0
        return super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )

    def _get_block_size(self) -> int:
        """The scheduler's KV cache block size in tokens."""
        return self.block_size

    def _get_prefix_cache_epoch(self) -> int | None:
        """Return the prefix-cache mutation epoch of the block pool, or None
        when the pool does not count mutations (see
        ``prefix_change_log.enable_epoch``)."""
        block_pool = getattr(self.kv_cache_manager, "block_pool", None)
        if block_pool is None:
            return None
        d = getattr(block_pool, "__dict__", None)
        if not isinstance(d, dict):
            return None
        # Without the epoch counters the epoch never moves, and a same-epoch
        # memo would be reused after the cache changed.
        if not prefix_change_log.installed():
            return None
        return d.get(prefix_change_log.EPOCH)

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
        epoch = self._get_prefix_cache_epoch()
        try:
            # A memo reuse can recompute the lookup to verify it. The memo
            # holds the local hit only: the change log sees the block pool,
            # not the connector's tier, so the connector's estimate is added
            # below on every call, memo reuse included.
            cached = self._memo_get(request, epoch, max_hit)
            if cached is None:
                cached = self._memo_compute(request, epoch, max_hit)
            local = cached[3]
        except Exception:
            if not self._paw_scoring_broken:
                self._paw_scoring_broken = True
                logger.exception(
                    "PrefixAwareScheduler: warmth scoring failed; falling back to FCFS."
                )
            return 0
        return local + self._external_warmth(request, local)

    def _external_warmth(self, request: Request, local: int) -> int:
        """Prompt tokens past `local` the KV connector could load (0 if none).

        Bounded like the local hit by the request's cache hit limit; a request
        with a limit reads no external KV at all (vLLM's
        `skip_reading_external_kv`)."""
        probe = self._paw_probe
        if probe is None or request.skip_reading_external_kv:
            return 0
        cache = self._paw_external_cache
        if cache is None:
            cache = self._paw_external_cache = {}
        num_hashes = len(request.block_hashes)
        cached = cache.get(request.request_id)
        if (
            cached is not None
            and cached[0] == local
            and cached[1] == num_hashes
            and self.current_step - cached[3] < _EXTERNAL_PROBE_REFRESH_STEPS
        ):
            return cached[2]
        try:
            external = int(probe.peek_external_prefix_tokens(request, local))
        except Exception:
            logger.exception(
                "PrefixAwareScheduler: connector warmth probe failed; "
                "ranking by local warmth only."
            )
            self._paw_probe = None
            return 0
        external = max(0, min(external, request.get_max_cache_hit_length() - local))
        cache[request.request_id] = (local, num_hashes, external, self.current_step)
        return external

    def _rank_and_warmth(
        self, request: Request
    ) -> tuple[tuple[int, float, float], int]:
        """Return (sort_key, warmth). Lower sort_key is admitted first."""
        warmth = self._prefix_warmth(request)
        cold_tokens = float(request.num_tokens - warmth)
        tier = _TIER_PREEMPTED if request.num_preemptions > 0 else _TIER_NORMAL
        return (tier, cold_tokens, request.arrival_time), warmth

    def _select_waiting_queue_for_scheduling(self) -> RequestQueue | None:
        """Promotes the warmest request of ``kv_holding_waiting``, of
        ``waiting`` and of ``async_kv_waiting`` (vLLM's
        ``--max-num-inflight-kv-loads``, which vLLM also reads while no
        running slot is free); returns ``kv_holding_waiting`` if it holds a
        request, else ``waiting``.
        """
        for queue in (self.kv_holding_waiting, self.waiting, self.async_kv_waiting):
            if queue:
                self._promote_warmest(queue)
        return self.kv_holding_waiting or self.waiting

    def _promote_warmest(self, queue: RequestQueue) -> None:
        """Promote the request with the fewest uncached tokens within WINDOW,
        unless KV cache usage is below --cache-aware-admission-threshold
        (applied only with --cache-aware-admission-window set)."""
        if len(queue) < 2 or self.policy != SchedulingPolicy.FCFS:
            return
        if self._paw_threshold and self.kv_cache_manager.usage < self._paw_threshold:
            return

        window = list(islice(queue, self.WINDOW))
        head = window[0]
        scored = [(self._rank_and_warmth(r), r) for r in window]
        (best_rank, best_warmth), best = min(scored, key=lambda t: t[0][0])
        cache = self._paw_external_cache
        if cache and len(cache) > 4 * self.WINDOW:
            live = {r.request_id for r in window}
            for req_id in [k for k in cache if k not in live]:
                del cache[req_id]

        if best is not head and best_rank < scored[0][0][0]:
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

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
from itertools import islice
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
from vllm_torchtpu.core import prefix_change_log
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
        self._memo_xstep = False
        if self._is_kv_consumer:
            self._enable_memo_xstep()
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
        # The admission check the scan stops at.
        num_active = len(self.running) + self.num_waiting_for_streaming_input
        if num_active >= self.max_num_active_reqs:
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
        text = (
            f"stop={stop} "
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

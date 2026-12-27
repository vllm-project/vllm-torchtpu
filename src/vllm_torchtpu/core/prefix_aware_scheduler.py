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

PrefixAwareScheduler inspects the ready queue within a lookahead window
(`paw_window` in additional config, default 64) and prioritizes requests with
the fewest uncached prompt tokens. It modifies only the admission ordering;
memory management, eviction, and preemption policies remain untouched.

Cached means resident in HBM or, when the KV connector implements
`ExternalPrefixProbe` (host offload), loadable from the connector's tier: a
host-resident prefix costs a DMA, not a prefill, so it must not rank as cold.
With `paw_external_weight` in additional config (default 1.0, range `[0, 1]`),
host-resident tokens are weighted relative to HBM-local tokens for ranking
while true warmth is kept for budget accounting and telemetry.

With `paw_max_inflight_loads` in additional config (default 0 = unlimited), at
most that many async external loads admitted through this scheduler's gate may
be in flight (`WAITING_FOR_REMOTE_KVS`) concurrently before further external
load starts are deferred until a gated load completes, preventing offload load
bursts from pinning HBM and starving write-back staging rows.

Warmest-first alone starves long cold prompts: while warmer requests keep
arriving they never reach the front, their session stalls, and its cached
prefix ages out. A request that has waited `paw_max_wait_s` seconds (additional
config, default 0 = off) is promoted ahead of every normal request,
oldest first.

With `paw_remote_fifo` in additional config (default off; P/D decode), fresh
remote-prefill requests (their prompt KV comes from a prefill instance) are
admitted strictly in arrival order, the prefill's finish order: one is ready
only once every older one has left WAITING, so none is passed over while an
older one waits (e.g. for room on its KV partition). The prefill hands its
chunked KV out in finish order through a bounded set of staging slots; a
decode that seats younger requests ahead of an older one it cannot seat yet
fills its seats with requests whose chunks queue behind the older one's, and
neither side moves.

With ``VLLM_TPU_SIBLING_HOLD`` (default off), requests that share a prefix
with a request still prefilling it (subagent forks sent together) are held:
a fresh waiting request whose next uncached KV block is a prompt block that a
running request has not yet scheduled is skipped for the step, so it does not
prefill the shared prefix a second time in parallel. vLLM caches a block when
it is scheduled (hittable from the next step on TPU), so the held request
resumes with that prefix as a hit one step after the running request's chunk
covers it. A request is held at most
``VLLM_TPU_SIBLING_HOLD_MAX_S`` seconds in total, never when the connector can
load the block, and never when it is resumed, preempted or holds KV blocks.

Enable with:
    --scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler
"""

import math
import os
import time
from itertools import chain, islice
from typing import TYPE_CHECKING, Any, cast

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import CachedRequestData
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import envs
from vllm_torchtpu.core import partitioned_block_pool, reuse_aware_eviction
from vllm_torchtpu.core.eviction_aware_connector import EvictionAwareConnector
from vllm_torchtpu.core.external_prefix_probe import ExternalPrefixProbe
from vllm_torchtpu.runner.utils import (
    PAW_EXTERNAL_WEIGHT_KEY,
    PAW_MAX_INFLIGHT_LOADS_KEY,
    PAW_MAX_WAIT_S_KEY,
    PAW_REMOTE_FIFO_KEY,
    PAW_WINDOW_KEY,
)

logger = init_logger("vllm." + __name__)

_LOG_EVERY = 1000

# Priority tiers: lower values admit earlier.
_TIER_PREEMPTED = 1
_TIER_AGED = 2
_TIER_NORMAL = 3

# Seconds a request may wait before it is promoted ahead of warmer requests
# (additional_config PAW_MAX_WAIT_S_KEY; 0 disables aging).
DEFAULT_PAW_MAX_WAIT_S = 0.0

# Lookahead window of waiting requests evaluated per step
# (additional_config PAW_WINDOW_KEY).
DEFAULT_PAW_WINDOW = 64

# Ranking weight applied to host/external prefix tokens relative to HBM-local
# tokens (additional_config PAW_EXTERNAL_WEIGHT_KEY; 1.0 treats HBM and host
# hits equally, < 1.0 prioritizes HBM-resident prefixes over host DMA loads).
DEFAULT_PAW_EXTERNAL_WEIGHT = 1.0

# Maximum concurrent in-flight async external KV loads allowed before deferring
# new external-load starts (additional_config PAW_MAX_INFLIGHT_LOADS_KEY;
# 0 = unlimited).
DEFAULT_PAW_MAX_INFLIGHT_LOADS = 0


def is_waiting_request_blocked(scheduler: Any, request: Request) -> bool:
    """Whether ``request`` cannot be admitted this step even with budget.

    A request in ``WAITING_FOR_REMOTE_KVS`` whose async load already landed
    (present in ``finished_recving_kv_req_ids``) stays in that status until
    ``_handle_blocked_waiting_request`` promotes it inside the waiting loop,
    so it is ready to be admitted on this step.
    """
    if not scheduler._is_blocked_waiting_status(request.status):
        return False
    return not (
        request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        and request.request_id in scheduler.finished_recving_kv_req_ids
    )


def active_waiting_queues(scheduler: Any) -> tuple[RequestQueue, ...]:
    """Non-empty waiting queues in upstream Scheduler.schedule() drain order."""
    if scheduler.pause_state == PauseState.PAUSED_ALL:
        return ()
    queues: list[RequestQueue] = []
    if scheduler.kv_holding_waiting:
        queues.append(scheduler.kv_holding_waiting)
    if scheduler.pause_state == PauseState.UNPAUSED and scheduler.waiting:
        queues.append(scheduler.waiting)
    return tuple(queues)


# Connector probes are cached per request and refreshed every this many
# scheduler steps: the host tier changes slowly, and the window is re-scored
# every step.
_EXTERNAL_PROBE_REFRESH_STEPS = 8

# Sibling hold: first-held time of a request whose hold ran out.
_HOLD_EXPIRED = float("-inf")


def _stage3_max_pending_sends_from_env() -> int:
    raw = os.environ.get("VLLM_TPU_STAGE3_MAX_PENDING_SENDS", "").strip()
    if not raw:
        return 0
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"VLLM_TPU_STAGE3_MAX_PENDING_SENDS must be a non-negative int, got {raw!r}"
        ) from exc
    if val < 0:
        raise ValueError(
            f"VLLM_TPU_STAGE3_MAX_PENDING_SENDS must be >= 0, got {val}"
        )
    return val


def _stage3_max_pinned_frac_from_env() -> float:
    raw = os.environ.get("VLLM_TPU_STAGE3_MAX_PINNED_FRAC", "").strip()
    if not raw:
        return 0.0
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"VLLM_TPU_STAGE3_MAX_PINNED_FRAC must be a float in [0.0, 1.0), got {raw!r}"
        ) from exc
    if not (0.0 <= val < 1.0):
        raise ValueError(
            f"VLLM_TPU_STAGE3_MAX_PINNED_FRAC must be in [0.0, 1.0), got {val}"
        )
    return val


if TYPE_CHECKING:
    _PrefixAwareBase = Scheduler
else:
    _PrefixAwareBase = object


class _PrefixAwareMixin(_PrefixAwareBase):
    """Shared prefix-aware admission policy for sync and async vLLM schedulers."""

    #: Lookahead window of ready requests to evaluate for cached prefix length.
    WINDOW = DEFAULT_PAW_WINDOW

    # Class-level defaults so partially constructed instances (tests) work.
    _paw_max_wait_s: float = DEFAULT_PAW_MAX_WAIT_S
    _paw_external_weight: float = DEFAULT_PAW_EXTERNAL_WEIGHT
    _paw_max_inflight_loads: int = DEFAULT_PAW_MAX_INFLIGHT_LOADS
    _paw_inflight_loads: int = 0
    _paw_gated_load_ids: set[str] | None = None
    _paw_step_has_ext: dict[str, bool] | None = None
    _paw_probe: ExternalPrefixProbe | None = None
    _paw_step: int = 0
    _paw_external_cache: dict[str, tuple[int, int, int, int]] | None = None
    _paw_aged: int = 0
    # Sibling hold (VLLM_TPU_SIBLING_HOLD).
    _sib_hold: bool = False
    _sib_max_s: float = 0.0
    _sib_first: dict[str, float] | None = None
    _sib_local: dict[str, int] | None = None
    _sib_holds: int = 0
    _sib_expired: int = 0
    # Long-prompt admission cap (plan knobs pp_max_long_running /
    # pp_long_prompt_tokens through pp_validation.prefill_long_prompt_cap).
    _long_cap: int = 0
    _long_tokens: int = 0
    _long_ids: set[str] | None = None
    _long_step_ids: set[str] | None = None
    _long_holds: int = 0
    # paw_remote_fifo: this step's fresh remote-prefill requests, oldest
    # first, and the index of the oldest one still waiting.
    _fifo_on: bool = False
    _fifo_order: list[Request] | None = None
    _fifo_head: int = 0
    _fifo_step_skipped: set[str] | None = None
    # Request-owned KV: what to do with a request no partition can ever hold
    # (`partitioned_block_pool.oversize_policy_from_config`) and the ids
    # already logged.
    _kv_oversize_policy: str = partitioned_block_pool.OVERSIZE_WAIT
    _kv_oversize_seen: set[str] | None = None
    # Distinct requests the policy fired on (a gate run requires 0).
    _kv_oversize_count: int = 0
    # In-EngineCore PAW-aware Stage-3 producer pin backpressure (dw1024v38):
    # keeps all waiting requests inside EngineCore so PAW ranks the full queue,
    # while bounding active unfreed Stage-3 sends and pinned HBM block fraction
    # so Prefill never outruns Decode's pull capacity or pins >35% of HBM.
    _stage3_max_pending_sends: int = 0
    _stage3_max_pinned_frac: float = 0.0
    _stage3_bp_pending_sends: int = 0
    _stage3_bp_pinned_blocks: int = 0
    _stage3_bp_admitted_step: int = 0
    _stage3_bp_holds: int = 0
    _stage3_bp_last_log_t: float = 0.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if _int_from_config(
            getattr(self, "vllm_config", None),
            "debug_high_blocks_first",
            default=0,
            min_value=0,
        ):
            _high_blocks_first(self)
        self._paw_n = 0
        self._paw_cold_tokens = 0
        self._paw_prompt_tokens = 0
        self._paw_scoring_broken = False
        self._paw_max_wait_s = _max_wait_from_config(getattr(self, "vllm_config", None))
        self.WINDOW = _window_from_config(self.vllm_config, default=type(self).WINDOW)
        self._paw_external_weight = _external_weight_from_config(self.vllm_config)
        self._paw_max_inflight_loads = _max_inflight_loads_from_config(self.vllm_config)
        self._fifo_on = _remote_fifo_from_config(self.vllm_config)
        self._fifo_order = []
        self._fifo_head = 0
        self._fifo_step_skipped = set()
        self._paw_inflight_loads = 0
        self._paw_gated_load_ids = set()
        self._paw_step_has_ext = {}
        # Before the connector sees the block pool: contiguous_alloc keeps a
        # reference to the free queue this replaces.
        kvm = getattr(self, "kv_cache_manager", None)
        parts = partitioned_block_pool.partitions_from_config(self.vllm_config)
        if kvm is not None and parts > 1:
            # Request-owned KV (MiniMax-M3 decode_dp_attention).
            partitioned_block_pool.install(
                kvm,
                parts,
                partitioned_block_pool.max_requests_per_partition(
                    self.scheduler_config.max_num_seqs, parts
                ),
                partitioned_block_pool.affinity_slack_from_config(self.vllm_config),
                partitioned_block_pool.affinity_min_tokens_from_config(
                    self.vllm_config
                ),
                round_robin_tiebreak=partitioned_block_pool.round_robin_tiebreak_from_config(
                    self.vllm_config
                ),
                balance_kv_slack=partitioned_block_pool.balance_kv_slack_from_config(
                    self.vllm_config
                ),
                no_bucket_bump=partitioned_block_pool.no_bucket_bump_from_config(
                    self.vllm_config
                ),
                no_bucket_bump_override_tokens=partitioned_block_pool.no_bucket_bump_override_tokens_from_config(
                    self.vllm_config
                ),
            )
            pool = partitioned_block_pool.pool_of(kvm)
            pool.partition_reserved_blocks = self._partition_inflight_reserved_blocks
            pool.partition_inflight_kv_fetches = (
                self._partition_inflight_kv_fetch_count
            )
            pool.set_step_token_cap(
                self.scheduler_config.max_num_batched_tokens,
                1 + int(getattr(self, "num_spec_tokens", 0) or 0),
            )
            # The runner pads a step to P x max(rows per owner); keep that
            # within the largest compiled token bucket.
            sizes = getattr(
                getattr(self.vllm_config, "compilation_config", None),
                "compile_sizes",
                None,
            )
            buckets = [int(x) for x in sizes or () if str(x).isdigit()]
            if buckets:
                pool.set_bucket_token_cap(max(buckets))
            self._kv_oversize_policy = (
                partitioned_block_pool.oversize_policy_from_config(self.vllm_config)
            )
            self._kv_oversize_seen = set()
            limit = pool.max_tokens_per_request()
            max_len = getattr(
                getattr(self.vllm_config, "model_config", None), "max_model_len", None
            )
            if limit is not None and max_len and limit < int(max_len):
                logger.warning(
                    "kv_rank_partitions=%d: one partition holds at most %d tokens "
                    "(%d blocks), below max_model_len %d; longer requests can never "
                    "be admitted here (%s=%s).",
                    parts,
                    limit,
                    pool.max_partition_blocks,
                    int(max_len),
                    partitioned_block_pool.OVERSIZE_KEY,
                    self._kv_oversize_policy,
                )
        if kvm is not None and reuse_aware_eviction.enabled(self.vllm_config):
            reuse_aware_eviction.install(kvm, self.vllm_config)
        connector = getattr(self, "connector", None)
        self._paw_probe = (
            connector if isinstance(connector, ExternalPrefixProbe) else None
        )
        if isinstance(connector, EvictionAwareConnector):
            connector.attach_block_pool(self.kv_cache_manager.block_pool)
        self._paw_external_cache = {}
        self._sib_hold = envs.VLLM_TPU_SIBLING_HOLD
        self._sib_max_s = envs.VLLM_TPU_SIBLING_HOLD_MAX_S
        # Request id -> wall time it was first held; request id -> local
        # prefix hit (tokens) at its last warmth scoring.
        self._sib_first = {}
        self._sib_local = {}
        if self._sib_hold:
            logger.info(
                "PrefixAwareScheduler: sibling hold on (max %.1fs)", self._sib_max_s
            )
        from vllm_torchtpu.platforms.pp_validation import prefill_long_prompt_cap

        self._long_cap, self._long_tokens = prefill_long_prompt_cap(self.vllm_config)
        self._long_ids = set()
        self._long_step_ids = set()
        if self._long_cap > 0:
            logger.info(
                "PrefixAwareScheduler: at most %d long prompts (> %d uncached "
                "tokens) prefilling at once",
                self._long_cap,
                self._long_tokens,
            )
        self._stage3_max_pending_sends = _stage3_max_pending_sends_from_env()
        self._stage3_max_pinned_frac = _stage3_max_pinned_frac_from_env()
        self._stage3_bp_pending_sends = 0
        self._stage3_bp_pinned_blocks = 0
        self._stage3_bp_admitted_step = 0
        self._stage3_bp_holds = 0
        self._stage3_bp_last_log_t = 0.0
        if self._stage3_max_pending_sends > 0 or self._stage3_max_pinned_frac > 0.0:
            logger.info(
                "PrefixAwareScheduler: Stage-3 producer pin backpressure ON "
                "(max_pending_sends=%d, max_pinned_frac=%.2f)",
                self._stage3_max_pending_sends,
                self._stage3_max_pinned_frac,
            )

        logger.info(
            "PrefixAwareScheduler ACTIVE (window=%d, max_wait=%.0fs, "
            "external_weight=%.2f, max_inflight_loads=%d, connector warmth=%s)",
            self.WINDOW,
            self._paw_max_wait_s,
            self._paw_external_weight,
            self._paw_max_inflight_loads,
            self._paw_probe is not None,
        )

    def _prefix_warmth_parts(self, request: Request) -> tuple[int, int]:
        """Return ``(local_hbm_tokens, external_tokens)`` cached for ``request``."""
        kvm = self.kv_cache_manager
        if not kvm.enable_caching or request.skip_reading_prefix_cache:
            return 0, 0
        if request.num_computed_tokens > 0:
            return request.num_computed_tokens, 0
        try:
            local = self._local_hit(request)
            if self._sib_hold and self._sib_local is not None:
                self._sib_local[request.request_id] = local
        except Exception:
            if not self._paw_scoring_broken:
                self._paw_scoring_broken = True
                logger.exception(
                    "PrefixAwareScheduler: warmth scoring failed; falling back to FCFS."
                )
            return 0, 0
        external = self._external_warmth(request, local)
        if self._paw_max_inflight_loads > 0 and self._paw_step_has_ext is not None:
            self._paw_step_has_ext[request.request_id] = external > 0
        return local, external

    def _external_warmth(self, request: Request, local: int) -> int:
        """Prompt tokens past `local` the KV connector could load (0 if none)."""
        probe = self._paw_probe
        if probe is None:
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
            and self._paw_step - cached[3] < _EXTERNAL_PROBE_REFRESH_STEPS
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
        external = max(0, min(external, request.num_tokens - local))
        cache[request.request_id] = (local, num_hashes, external, self._paw_step)
        return external

    def _is_waiting_blocked(self, request: Request) -> bool:
        return is_waiting_request_blocked(self, request)

    def _waiting_queues(self) -> tuple[RequestQueue, ...]:
        return active_waiting_queues(self)

    def _count_inflight_loads(self) -> int:
        """Count unfinished async loads admitted through this scheduler's gate.

        Tracks only request IDs that passed this gate so unrelated remote KV
        transfers (such as P/D consumer pulls) are never counted against the
        host-offload cap. Any ID that did not enter ``WAITING_FOR_REMOTE_KVS``
        or has since completed is pruned on the next step.
        """
        gated = self._paw_gated_load_ids
        if not gated:
            return 0
        still_loading: set[str] = set()
        for r in self.kv_holding_waiting:
            if (
                r.request_id in gated
                and r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and r.request_id not in self.finished_recving_kv_req_ids
            ):
                still_loading.add(r.request_id)
        gated.intersection_update(still_loading)
        return len(still_loading)

    def _refresh_inflight_loads(self) -> None:
        if self._paw_step_has_ext is not None:
            self._paw_step_has_ext.clear()
        if self._paw_max_inflight_loads > 0:
            self._paw_inflight_loads = self._count_inflight_loads()
        else:
            self._paw_inflight_loads = 0

    def _would_start_external_load(self, request: Request) -> bool:
        """Whether admitting ``request`` (WAITING or PREEMPTED with 0 computed
        tokens) would query the connector for an external prefix load."""
        if (
            self._paw_probe is None
            or request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            or request.num_computed_tokens > 0
            or request.skip_reading_prefix_cache
            or self._paw_scoring_broken
            or not self.kv_cache_manager.enable_caching
        ):
            return False
        step_cache = self._paw_step_has_ext
        if step_cache is not None and request.request_id in step_cache:
            return step_cache[request.request_id]
        _, external = self._prefix_warmth_parts(request)
        return external > 0

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        # Evaluate PrefixAwareScheduler's own rejection gates BEFORE calling
        # super()._handle_blocked_waiting_request(request) when the request is
        # already WAITING or PREEMPTED. Base Scheduler._handle_blocked_waiting_request
        # may be wrapped by kv_load_pacing (VLLM_TPU_KV_LOAD_STARTS_PER_STEP),
        # which consumes one per-step remote-load token whenever super() returns
        # True. Calling super() first caused skipped requests (e.g. younger
        # requests rejected by paw_remote_fifo or full-partition skips) to burn
        # all load-start tokens before the oldest waiting request was reached,
        # permanently livelocking decode at 0 tok/s.
        unblocked = request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
        pool = partitioned_block_pool.pool_of(getattr(self, "kv_cache_manager", None))
        added_long = False
        would_ext = False
        counted_stage3_bp = False

        if unblocked:
            if self._stage3_send_bp_enabled() and self._is_fresh_stage3_bp_candidate(
                request
            ):
                if self._stage3_send_bp_held(request):
                    return False
                counted_stage3_bp = True
            if self._kv_oversized(request, pool):
                # Request-owned KV: no partition can ever hold it. vLLM's scan
                # would stop at it every step and stall the engine; skip it
                # (or fail it, policy "reject") so the queue behind it runs.
                self._on_kv_oversized(request, pool)
                return False
            if (
                self._fifo_on
                and _is_fresh_remote(request)
                and not self._fifo_turn(request)
            ):
                # paw_remote_fifo: an older remote-prefill request still waits.
                return False
            if (
                self._fifo_on
                and _is_fresh_remote(request)
                and self._fifo_step_skipped
                and pool is not None
            ):
                # Guard 2 (dw1024v23): when an older remote request is draining
                # a partition this step, reserve inflight-load headroom out of
                # VLLM_TPU_KV_MAX_INFLIGHT_LOADS so younger bypassed requests
                # can never fill 32/32 inflight slots and lock out an older
                # Prefill lockstep-group holder (e.g. j-c29503a9 afd2e864).
                pstate = self.__dict__.get("_tpu_kv_load_pacing")
                if pstate is not None and len(pstate) >= 4 and pstate[2] > 0:
                    max_inf = int(pstate[2])
                    cur_inf = int(pstate[3]) + int(pstate[1])
                    reserve = min(
                        max_inf - 1,
                        max(4, 2 * len(pool._drain_targets) + 2),
                    )
                    if cur_inf >= max_inf - reserve:
                        return False
            if pool is not None and not pool.can_schedule(request):
                # Request-owned KV: its owner already scheduled the step's cap of
                # requests, so `take_step_tokens` would give it 0 rows and the
                # upstream waiting loop would end there, before requests of other
                # owners. Skipped for this step only: it keeps its queue place.
                return False
            if (
                pool is not None
                and request.num_computed_tokens == 0
                and not pool.can_admit_or_reserve_drain(
                    request,
                    reserve_blocks=self._spec_decode_step_blocks_count(),
                )
            ):
                # Request-owned KV: no eligible partition currently has enough
                # free blocks for this request. One drain partition has been
                # reserved exclusively for it so it cannot starve, while
                # requests behind it keep admitting into the other partitions
                # instead of tripping upstream's `allocate_slots -> None -> break`.
                if self._fifo_on:
                    if self._fifo_step_skipped is None:
                        self._fifo_step_skipped = set()
                    self._fifo_step_skipped.add(request.request_id)
                return False
            if (
                self._sib_hold
                and self._sib_max_s > 0
                and self._sibling_held(request, start=True)
            ):
                # Skipped for this step only: it stays at its place in the queue.
                return False
            if self._long_cap > 0:
                was_long = (
                    self._long_ids is not None
                    and request.request_id in self._long_ids
                )
                if self._long_prompt_held(request):
                    # Skipped for this step only: it stays at its place in the queue.
                    return False
                added_long = (
                    not was_long
                    and self._long_ids is not None
                    and request.request_id in self._long_ids
                )
            if self._paw_max_inflight_loads > 0 and self._would_start_external_load(
                request
            ):
                if self._paw_inflight_loads >= self._paw_max_inflight_loads:
                    if added_long and self._long_ids is not None:
                        self._long_ids.discard(request.request_id)
                        if self._long_step_ids is not None:
                            self._long_step_ids.discard(request.request_id)
                    return False
                would_ext = True

        if counted_stage3_bp:
            self._stage3_bp_admitted_step += 1

        pacing_state = self.__dict__.get("_tpu_kv_load_pacing")
        pacing_before = pacing_state[1] if pacing_state is not None else None
        ready = super()._handle_blocked_waiting_request(request)
        if not ready:
            if counted_stage3_bp and self._stage3_bp_admitted_step > 0:
                self._stage3_bp_admitted_step -= 1
            if added_long and self._long_ids is not None:
                self._long_ids.discard(request.request_id)
                if self._long_step_ids is not None:
                    self._long_step_ids.discard(request.request_id)
            return False

        if not unblocked:
            # Request just transitioned out of a blocked state inside super()
            # (e.g. WAITING_FOR_REMOTE_KVS or WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR).
            # Apply the same gates; if any rejects, refund any kv_load_pacing
            # slot super() charged for this request.
            rejected = False
            if (
                self._fifo_on
                and _is_fresh_remote(request)
                and not self._fifo_turn(request)
            ):
                rejected = True
            elif pool is not None and not pool.can_schedule(request):
                rejected = True
            elif (
                self._sib_hold
                and self._sib_max_s > 0
                and self._sibling_held(request, start=True)
            ):
                rejected = True
            elif self._long_cap > 0:
                was_long = (
                    self._long_ids is not None
                    and request.request_id in self._long_ids
                )
                if self._long_prompt_held(request):
                    rejected = True
                else:
                    added_long = (
                        not was_long
                        and self._long_ids is not None
                        and request.request_id in self._long_ids
                    )
            if (
                not rejected
                and self._paw_max_inflight_loads > 0
                and self._would_start_external_load(request)
            ):
                if self._paw_inflight_loads >= self._paw_max_inflight_loads:
                    rejected = True
                else:
                    would_ext = True
            if rejected:
                if added_long and self._long_ids is not None:
                    self._long_ids.discard(request.request_id)
                    if self._long_step_ids is not None:
                        self._long_step_ids.discard(request.request_id)
                if (
                    pacing_state is not None
                    and pacing_before is not None
                    and pacing_state[1] > pacing_before
                ):
                    pacing_state[1] = pacing_before
                return False

        if would_ext:
            # Count conservatively for the remainder of this step; if upstream
            # skips the request later (e.g. LoRA/alloc fail/sync load), the
            # next step's `_count_inflight_loads` prunes it automatically.
            self._paw_inflight_loads += 1
            if self._paw_gated_load_ids is None:
                self._paw_gated_load_ids = set()
            self._paw_gated_load_ids.add(request.request_id)
        return True

    def _spec_decode_step_blocks_count(self) -> int:
        fn = getattr(self, "_spec_decode_step_blocks", None)
        if callable(fn):
            return max(0, int(fn() or 0))
        return max(0, int(fn or 0))

    def _partition_inflight_reserved_blocks(self, partition: int) -> int:
        """Blocks reserved by in-flight prefills/async-loads owned by ``partition``."""
        pool = partitioned_block_pool.pool_of(getattr(self, "kv_cache_manager", None))
        if pool is None:
            return 0
        inflight = getattr(self, "_inflight_prefills", None)
        rem_fn = getattr(self, "_request_remaining_blocks", None)
        if not inflight or not callable(rem_fn):
            return 0
        return sum(
            int(rem_fn(req))
            for req in inflight
            if pool.owner_of(req.request_id) == partition
        )

    def _partition_inflight_kv_fetch_count(self, partition: int) -> int:
        """Count WAITING_FOR_REMOTE_KVS (not yet landed) requests owned by
        ``partition``. Used by ``PartitionedBlockPool.can_admit_or_reserve_drain``
        to prefer draining partitions whose blocks belong to actively Running
        requests instead of pending remote KV fetches."""
        pool = partitioned_block_pool.pool_of(getattr(self, "kv_cache_manager", None))
        if pool is None:
            return 0
        finished = getattr(self, "finished_recving_kv_req_ids", ())
        seen: set[str] = set()
        for q_name in ("kv_holding_waiting", "skipped_waiting", "waiting"):
            q = getattr(self, q_name, None)
            if not q:
                continue
            for req in q:
                rid = req.request_id
                if (
                    rid not in seen
                    and rid not in finished
                    and req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                    and pool.owner_of(rid) == partition
                ):
                    seen.add(rid)
        return len(seen)

    def _inflight_prefill_reserved_blocks(self) -> int:
        """Scope upstream's async-load reservation to the admitting request's
        partition instead of subtracting the 8-partition global sum from one
        partition's free blocks."""
        pool = partitioned_block_pool.pool_of(getattr(self, "kv_cache_manager", None))
        if pool is not None:
            target_p = (
                pool.current
                if pool.current is not None
                else pool._last_scoped_partition
            )
            if target_p is not None:
                return self._partition_inflight_reserved_blocks(target_p)
        parent = getattr(super(), "_inflight_prefill_reserved_blocks", None)
        return int(parent()) if callable(parent) else 0

    def _kv_oversized(self, request: Request, pool=None) -> bool:
        """Whether ``request`` needs more KV than one partition holds (and
        the policy is not "wait")."""
        if self._kv_oversize_policy == partitioned_block_pool.OVERSIZE_WAIT:
            return False
        if pool is None:
            kvm = getattr(self, "kv_cache_manager", None)
            pool = partitioned_block_pool.pool_of(kvm)
        if pool is None:
            return False
        reserve = self._spec_decode_step_blocks_count()
        return pool.never_fits(request, reserve)

    def _on_kv_oversized(self, request: Request, pool) -> None:
        """Log ``request`` once; under "reject" queue it for a FINISHED_ERROR
        finish in ``update_from_output`` (the path vLLM uses for a failed
        grammar, which also releases the request's connector state)."""
        seen = self._kv_oversize_seen
        if seen is None:
            seen = self._kv_oversize_seen = set()
        reject = self._kv_oversize_policy == partitioned_block_pool.OVERSIZE_REJECT
        if reject:
            self.grammar_compile_error_reqs.add(request.request_id)
        if request.request_id in seen:
            return
        seen.add(request.request_id)
        self._kv_oversize_count += 1
        logger.warning(
            "kv_rank_partitions: request %s needs %d tokens, more than one "
            "partition holds (%d blocks); it can never be admitted: %s "
            "(kv_rank_oversize_count=%d).",
            request.request_id,
            int(getattr(request, "num_tokens", 0) or 0),
            pool.max_partition_blocks,
            "rejected" if reject else "skipped every step",
            self._kv_oversize_count,
        )

    def _fifo_begin_step(self) -> None:
        """paw_remote_fifo: this step's fresh remote-prefill requests of the
        waiting queue, oldest first, keeping them in arrival order inside
        ``self.waiting`` so upstream's head-first scan visits the oldest
        remote request first."""
        waiting = getattr(self, "waiting", None)

        def ordered(r: Request) -> bool:
            # A request that can never be admitted would hold the FIFO head.
            return _is_fresh_remote(r) and not self._kv_oversized(r)

        fresh = [r for r in waiting or () if ordered(r)]
        self._fifo_order = sorted(fresh, key=lambda r: r.arrival_time)
        self._fifo_head = 0
        if self._fifo_step_skipped is None:
            self._fifo_step_skipped = set()
        else:
            self._fifo_step_skipped.clear()
        if (
            waiting
            and len(fresh) > 1
            and getattr(self, "policy", None) == SchedulingPolicy.FCFS
            and any(a is not b for a, b in zip(fresh, self._fifo_order))
        ):
            order_iter = iter(self._fifo_order)
            reordered = [
                next(order_iter) if ordered(r) else r for r in waiting
            ]
            q = cast(FCFSRequestQueue, waiting)
            q.clear()
            q.extend(reordered)

    def _fifo_turn(self, request: Request) -> bool:
        """Whether ``request`` is the oldest fresh remote-prefill request still
        waiting (admitted ones, this step included, have left WAITING; requests
        draining a dedicated partition are bypassed for other partitions this
        step so they never stall unrelated partitions)."""
        order = self._fifo_order or []
        skipped = self._fifo_step_skipped or ()
        while self._fifo_head < len(order) and (
            not _is_fresh_remote(order[self._fifo_head])
            or order[self._fifo_head].request_id in skipped
        ):
            self._fifo_head += 1
        if self._fifo_head >= len(order):
            # Arrived after the step began: none older still waits.
            return True
        return order[self._fifo_head] is request

    def _long_prompts_prefilling(self) -> int:
        """Long prompts admitted earlier, or let through this step, that
        still have prompt tokens to schedule after this step; forgets the
        ones that finished, left, were preempted or were not admitted after
        all. Running requests are scheduled before waiting ones, so a long
        prompt whose rest fits in one chunk takes its last chunk in this
        step, and the next long prompt may fill the step behind it."""
        ids = self._long_ids
        if not ids:
            return 0
        step_ids = self._long_step_ids or set()
        cfg = self.scheduler_config
        chunk = cfg.long_prefill_token_threshold or cfg.max_num_batched_tokens
        running = {r.request_id: r for r in self.running}
        for req_id in list(ids):
            r = running.get(req_id)
            if r is None:
                if req_id not in step_ids:
                    ids.discard(req_id)
            elif req_id not in step_ids and (
                r.num_prompt_tokens - r.num_computed_tokens <= chunk
            ):
                ids.discard(req_id)
        return len(ids)

    def _long_prompt_held(self, request: Request) -> bool:
        """Whether a fresh long prompt waits this step because
        ``_long_cap`` long prompts are still prefilling. A request that holds
        KV blocks or has computed tokens (resumed, preempted, loaded) is
        never held, and nor is a short or warm one."""
        if (
            request.num_computed_tokens > 0
            or request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            or self._holds_kv_blocks(request)
            or (self._long_ids is not None and request.request_id in self._long_ids)
        ):
            return False
        local, external = self._prefix_warmth_parts(request)
        if request.num_prompt_tokens - local - external <= self._long_tokens:
            return False
        if self._long_prompts_prefilling() >= self._long_cap:
            self._long_holds += 1
            return True
        if self._long_ids is None:
            self._long_ids = set()
        if self._long_step_ids is None:
            self._long_step_ids = set()
        self._long_ids.add(request.request_id)
        self._long_step_ids.add(request.request_id)
        return False

    def _held_from_reserve(self, request: Request) -> bool:
        """A fresh long prompt the long-prompt cap will hold reserves no
        budget: a running chunk cut for it would leave the step short. Uses
        the long prompts admitted so far without updating them (the
        admission pass does that)."""
        if self._long_cap <= 0 or len(self._long_ids or ()) < self._long_cap:
            return False
        if (
            request.num_computed_tokens > 0
            or request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            or self._holds_kv_blocks(request)
            or request.request_id in (self._long_ids or ())
        ):
            return False
        local, external = self._prefix_warmth_parts(request)
        return request.num_prompt_tokens - local - external > self._long_tokens

    def _sibling_held(self, request: Request, start: bool = False) -> bool:
        """Whether ``request`` waits this step for a running request to
        schedule the next block of their shared prefix. ``start`` starts (and
        counts) the hold; without it this only checks."""
        first_held = self._sib_first
        if first_held is None:
            first_held = self._sib_first = {}
        now = time.time()
        first = first_held.get(request.request_id)
        if first is not None and now - first >= self._sib_max_s:
            if start and first != _HOLD_EXPIRED:
                # Count each expired hold once.
                first_held[request.request_id] = _HOLD_EXPIRED
                self._sib_expired += 1
            return False
        if not self._sibling_leader_pending(request):
            return False
        if start:
            if first is None:
                first_held[request.request_id] = now
                if len(first_held) > 4 * self.WINDOW:
                    self._sib_prune()
            self._sib_holds += 1
            if self._sib_holds % _LOG_EVERY == 0:
                logger.info(
                    "sibling hold: held_steps=%d held_requests=%d expired=%d",
                    self._sib_holds,
                    len(first_held),
                    self._sib_expired,
                )
        return True

    def _sib_prune(self) -> None:
        """Drop hold state of requests no longer waiting."""
        reqs = getattr(self, "requests", {})
        for state in (self._sib_first, self._sib_local):
            if not state:
                continue
            for req_id in [
                k
                for k in state
                if (r := reqs.get(k)) is None or r.status != RequestStatus.WAITING
            ]:
                del state[req_id]

    def _local_hit(self, request: Request) -> int:
        """Cached prefix tokens of ``request`` it can use: under request-owned
        KV, only those on its (or its would-be) owner partition."""
        kvm = self.kv_cache_manager

        def lookup() -> int:
            result = kvm.coordinator.find_longest_cache_hit(
                request.block_hashes, max(request.num_tokens - 1, 0)
            )
            return int(result[1])

        pool = partitioned_block_pool.pool_of(kvm)
        if pool is None:
            return lookup()
        return pool.owner_hit(request, lookup)

    def _sibling_leader_pending(self, request: Request) -> bool:
        """Whether a running request still has to prefill the scheduler
        block that would extend ``request``'s prefix-cache hit.

        Block hashes chain their parent, so equal hashes at one index mean an
        equal prompt up to there. Blocks are cached when scheduled and are
        hits from the next step on (the TPU same-step patch hides blocks the
        current step has not written). So a shared block past the hit is one
        the running request schedules this step or later, and its hold ends
        the step after the running request has scheduled it.
        """
        if (
            request.status != RequestStatus.WAITING
            or request.num_computed_tokens > 0
            or request.num_preemptions > 0
            or request.skip_reading_prefix_cache
            or self._paw_scoring_broken
        ):
            return False
        kvm = self.kv_cache_manager
        if not kvm.enable_caching:
            return False
        hashes = request.block_hashes
        hash_bs = int(getattr(self, "hash_block_size", 0) or self.block_size)
        sched_bs = int(self.block_size)
        if hash_bs <= 0 or sched_bs % hash_bs:
            return False
        try:
            local_cache = self._sib_local
            if local_cache is None:
                local_cache = self._sib_local = {}
            local = local_cache.get(request.request_id)
            if local is None:
                local = local_cache[request.request_id] = self._local_hit(request)
            # Cheap filter at the last scored hit: a running prefill sharing
            # the block there. Its scheduled blocks only extend the hit.
            i = local // hash_bs
            if i >= len(hashes):
                return False
            h = hashes[i]
            leaders = [
                r
                for r in self.running
                if r is not request
                and r.num_computed_tokens < r.num_prompt_tokens
                and len(r.block_hashes) > i
                and r.block_hashes[i] == h
            ]
            if not leaders:
                return False
            local = local_cache[request.request_id] = self._local_hit(request)
        except Exception:
            logger.exception("sibling hold: prefix lookup failed; hold disabled.")
            self._sib_hold = False
            return False
        # Last hash block of the next scheduler block past the hit; a hit
        # stops one token short of the prompt end.
        j = local // hash_bs + sched_bs // hash_bs - 1
        end = (j + 1) * hash_bs
        if j >= len(hashes) or end > request.num_tokens - 1:
            return False
        hj = hashes[j]
        if not any(
            end <= r.num_prompt_tokens
            and len(r.block_hashes) > j
            and r.block_hashes[j] == hj
            for r in leaders
        ):
            return False
        # The connector loads it: a DMA, not a prefill, so do not wait.
        return local + self._external_warmth(request, local) < end

    def _rank_and_warmth(
        self, request: Request
    ) -> tuple[tuple[int, float, float], int]:
        """Return (sort_key, warmth). Lower sort_key is admitted first."""
        local, external = self._prefix_warmth_parts(request)
        warmth = local + external
        cold_tokens = float(
            request.num_tokens - local - self._paw_external_weight * external
        )
        if request.num_preemptions > 0:
            tier = _TIER_PREEMPTED
        elif self._is_aged(request):
            # Oldest first among aged requests, whatever their warmth.
            return (_TIER_AGED, 0.0, request.arrival_time), warmth
        else:
            tier = _TIER_NORMAL
        return (tier, cold_tokens, request.arrival_time), warmth

    def _is_aged(self, request: Request) -> bool:
        max_wait = self._paw_max_wait_s
        return max_wait > 0 and time.time() - request.arrival_time >= max_wait

    def _prune_external_cache(self, live_ids: set[str]) -> None:
        cache = self._paw_external_cache
        if cache and len(cache) > 4 * self.WINDOW:
            for req_id in [k for k in cache if k not in live_ids]:
                del cache[req_id]

    def _promote_landed_remote_kvs(self, queue: RequestQueue) -> bool:
        """Move requests whose async remote KV load has already landed
        (``finished_recving_kv_req_ids``) ahead of still-blocked
        ``WAITING_FOR_REMOTE_KVS`` requests in ``kv_holding_waiting``,
        preserving relative order among landed requests."""
        if queue is not getattr(self, "kv_holding_waiting", None):
            return False
        finished = getattr(self, "finished_recving_kv_req_ids", None)
        if not finished or len(queue) < 2:
            return False
        items = list(queue)
        landed = [
            r
            for r in items
            if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and r.request_id in finished
        ]
        if not landed:
            return False
        rest = [
            r
            for r in items
            if not (
                r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and r.request_id in finished
            )
        ]
        reordered = landed + rest
        if any(a is not b for a, b in zip(items, reordered)):
            q = cast(FCFSRequestQueue, queue)
            q.clear()
            q.extend(reordered)
        return True

    def _promote_all_waiting(self) -> None:
        """Promote the warmest request in every non-empty waiting queue.

        Upstream Scheduler.schedule() drains ``kv_holding_waiting`` and then
        falls through to ``waiting`` in the same step, so ``waiting`` must be
        promoted even when ``kv_holding_waiting`` is non-empty.
        """
        self._refresh_inflight_loads()
        queues = self._waiting_queues()
        if not queues or self.policy != SchedulingPolicy.FCFS:
            return
        self._paw_step += 1
        live: set[str] = set()
        for q in queues:
            if self._promote_landed_remote_kvs(q):
                live.update(r.request_id for r in islice(q, self.WINDOW))
                continue
            self._promote_warmest(q, live_ids=live)
        self._prune_external_cache(live)

    def _stage3_send_bp_enabled(self) -> bool:
        return (
            self._stage3_max_pending_sends > 0
            or self._stage3_max_pinned_frac > 0.0
        )

    def _refresh_stage3_send_bp(self) -> None:
        self._stage3_bp_admitted_step = 0
        if not self._stage3_send_bp_enabled():
            self._stage3_bp_pending_sends = 0
            self._stage3_bp_pinned_blocks = 0
            return
        connector = getattr(self, "connector", None)
        fn = getattr(connector, "stage3_pending_send_pressure", None)
        if fn is None:
            self._stage3_bp_pending_sends = 0
            self._stage3_bp_pinned_blocks = 0
            return
        sends, pinned = fn(count_blocks=self._stage3_max_pinned_frac > 0.0)
        self._stage3_bp_pending_sends = int(sends)
        self._stage3_bp_pinned_blocks = int(pinned)

    def _is_fresh_stage3_bp_candidate(self, request: Request) -> bool:
        """True only for fresh WAITING requests that do not yet hold KV blocks.
        Already-computed (resumed/preempted) or KV-holding requests always
        proceed so in-flight prefills can finish and free blocks."""
        return (
            request.status == RequestStatus.WAITING
            and request.num_computed_tokens == 0
            and not self._holds_kv_blocks(request)
        )

    def _stage3_send_bp_held(self, request: Request) -> bool:
        del request
        pending = self._stage3_bp_pending_sends
        running_n = len(getattr(self, "running", ()))
        # Never deadlock when 0 sends are pending and nothing is running.
        if pending <= 0 and running_n == 0:
            return False
        held_reason = None
        max_sends = self._stage3_max_pending_sends
        if max_sends > 0:
            effective = pending + running_n + self._stage3_bp_admitted_step
            if effective >= max_sends:
                held_reason = f"sends({pending}+{running_n}+{self._stage3_bp_admitted_step}>={max_sends})"
        if held_reason is None and self._stage3_max_pinned_frac > 0.0 and pending > 0:
            kvm = getattr(self, "kv_cache_manager", None)
            bp = getattr(kvm, "block_pool", None)
            total = int(getattr(bp, "num_gpu_blocks", 0) or 0)
            if total > 0:
                limit = int(self._stage3_max_pinned_frac * total)
                if self._stage3_bp_pinned_blocks >= limit:
                    held_reason = (
                        f"pinned({self._stage3_bp_pinned_blocks}/{total}>="
                        f"{limit})"
                    )
        if held_reason is None:
            return False
        self._stage3_bp_holds += 1
        now = time.monotonic()
        if (
            self._stage3_bp_holds == 1
            or (now - self._stage3_bp_last_log_t) >= 15.0
        ):
            self._stage3_bp_last_log_t = now
            logger.info(
                "PrefixAwareScheduler Stage-3 pin backpressure: holds=%d "
                "reason=%s pending_sends=%d running=%d pinned_blocks=%d",
                self._stage3_bp_holds,
                held_reason,
                pending,
                running_n,
                self._stage3_bp_pinned_blocks,
            )
        return True

    def schedule(self, throttle_prefills: bool = False):
        if self._long_step_ids:
            self._long_step_ids.clear()
        self._promote_all_waiting()
        self._refresh_stage3_send_bp()
        if self._fifo_on:
            self._fifo_begin_step()
        pool = partitioned_block_pool.pool_of(getattr(self, "kv_cache_manager", None))
        if pool is None:
            return self._schedule_long_fill(throttle_prefills)
        active_waiting = {
            r.request_id for q in self._waiting_queues() for r in q
        }
        pool.prune_drain_reservations(active_waiting)
        pool.begin_step()
        try:
            return self._schedule_long_fill(throttle_prefills)
        finally:
            pool.end_step()

    def _schedule_long_fill(self, throttle_prefills: bool):
        """The upstream schedule, under the long-prompt cap's per-step chunk
        threshold (`_long_fill_threshold`) when one applies."""
        fill = self._long_fill_threshold() if self._long_cap > 0 else None
        if fill is None:
            return super().schedule(throttle_prefills)
        cfg = self.scheduler_config
        orig = cfg.long_prefill_token_threshold
        cfg.long_prefill_token_threshold = fill
        try:
            return super().schedule(throttle_prefills)
        finally:
            cfg.long_prefill_token_threshold = orig

    def _long_fill_threshold(self) -> int | None:
        """With the long-prompt cap, the per-request chunk cap for this step:
        the step budget the short prefills cannot use (a chunk at the
        configured threshold for each running or waiting prompt with at most
        ``_long_tokens`` tokens left) spread over the long prompts running
        or about to start (at least one), and at least the configured
        threshold. A capped long prompt then fills the step instead of
        leaving it short. None keeps the configured threshold (none set, or
        it already spans the step)."""
        cfg = self.scheduler_config
        orig = cfg.long_prefill_token_threshold
        if not orig or orig >= cfg.max_num_batched_tokens:
            return None
        longs = min(max(self._long_prompts_prefilling(), 1), self._long_cap)
        ids = self._long_ids or set()
        shorts = sum(
            1
            for r in self.running
            if r.request_id not in ids
            and 0 < r.num_prompt_tokens - r.num_computed_tokens <= self._long_tokens
        )
        for queue in self._waiting_queues():
            for r in queue:
                if r.num_prompt_tokens - r.num_computed_tokens <= self._long_tokens:
                    shorts += 1
        left = cfg.max_num_batched_tokens - orig * shorts
        return max(orig, left // longs)

    def _reserve_prefill_lookahead(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        """The base hook every scheduled request's token count passes; with
        request-owned KV it also caps each owner's rows per step
        (`PartitionedBlockPool.take_step_tokens`)."""
        num_new_tokens = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )
        pool = partitioned_block_pool.pool_of(getattr(self, "kv_cache_manager", None))
        if pool is None:
            return num_new_tokens
        return pool.take_step_tokens(request.request_id, num_new_tokens, request)

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        resumed_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> CachedRequestData:
        """vLLM's builder, minus the token ids no worker reads.

        vLLM copies a request's whole token list into `all_token_ids` whenever
        the request was not scheduled in the previous step. The worker reads
        that entry only to restore the output tokens of a request it re-adds
        (`GPUModelRunner._update_states`: async scheduling and
        num_output_tokens > 0). A chunked prefill that skips steps between its
        chunks (PrefillSpacingScheduler's cadence) has no output tokens, yet
        resent its whole prompt with every chunk, which the engine pickles and
        every worker unpickles before that step's forward. The builder skips
        ids it takes as scheduled last step, so those requests are added to
        that set for the call (checked against vLLM 0.32.0, where nothing else
        in the builder reads it).
        """
        prev = self.prev_step_scheduled_req_ids
        unread = {
            r.request_id
            for r in chain(running_reqs, resumed_reqs)
            if r.num_output_tokens + r.num_output_placeholders == 0
            and r.request_id not in prev
        }
        prev |= unread
        try:
            return super()._make_cached_request_data(
                running_reqs,
                resumed_reqs,
                num_scheduled_tokens,
                spec_decode_tokens,
                req_to_new_blocks,
            )
        finally:
            prev -= unread

    def _promote_warmest(self, queue: RequestQueue, *, live_ids: set[str]) -> None:
        """Promote the request with the fewest uncached tokens within WINDOW."""
        if self.policy != SchedulingPolicy.FCFS or not queue:
            return
        if self._fifo_on and queue is self.waiting:
            # paw_remote_fifo admits fresh remote-prefill requests strictly in
            # arrival order; warmest-first promotion would move younger requests
            # ahead of the oldest waiting remote request every step.
            return
        window = list(islice(queue, self.WINDOW))
        live_ids.update(r.request_id for r in window)
        if len(window) < 2:
            return

        head = window[0]
        scored = [(self._rank_and_warmth(r), r) for r in window]
        (best_rank, best_warmth), best = min(scored, key=lambda t: t[0][0])
        if best_rank[0] == _TIER_AGED:
            self._paw_aged += 1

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
                "cold_frac=%.3f queue_depth=%d aged=%d",
                self._paw_n,
                self._paw_cold_tokens / self._paw_n,
                self._paw_cold_tokens / max(self._paw_prompt_tokens, 1),
                len(queue),
                self._paw_aged,
            )


class PrefixAwareScheduler(_PrefixAwareMixin, AsyncScheduler):
    """Admit ready requests prioritizing fewest uncached prompt tokens."""


class SyncPrefixAwareScheduler(_PrefixAwareMixin, Scheduler):
    """Synchronous counterpart of PrefixAwareScheduler for ``--no-async-scheduling``.

    Select with ``--scheduler-cls
    vllm_torchtpu.core.prefix_aware_scheduler.SyncPrefixAwareScheduler``.
    """


def _is_fresh_remote(request: Any) -> bool:
    """A request still WAITING with nothing computed whose prompt KV a
    prefill instance produces (kv_transfer_params from the prefill: its
    transfer ``uuid``, or vLLM's ``do_remote_prefill``)."""
    if request.status != RequestStatus.WAITING or request.num_computed_tokens:
        return False
    params = getattr(request, "kv_transfer_params", None)
    return isinstance(params, dict) and (
        params.get("uuid") is not None or bool(params.get("do_remote_prefill"))
    )


def _remote_fifo_from_config(vllm_config: Any) -> bool:
    """`paw_remote_fifo` from `--additional-config` (default False)."""
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict) or PAW_REMOTE_FIFO_KEY not in additional:
        return False
    raw = additional[PAW_REMOTE_FIFO_KEY]
    if not isinstance(raw, bool):
        raise ValueError(
            f"additional_config[{PAW_REMOTE_FIFO_KEY!r}] must be true or false, "
            f"got {raw!r}"
        )
    return raw


def _max_wait_from_config(vllm_config: Any) -> float:
    """`paw_max_wait_s` from `--additional-config` (default 60 s, 0 = off)."""
    additional = getattr(vllm_config, "additional_config", None)
    raw = (
        additional.get(PAW_MAX_WAIT_S_KEY, DEFAULT_PAW_MAX_WAIT_S)
        if isinstance(additional, dict)
        else DEFAULT_PAW_MAX_WAIT_S
    )
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"additional_config[{PAW_MAX_WAIT_S_KEY!r}] must be a number of "
            f"seconds, got {raw!r}"
        ) from None
    if value < 0:
        raise ValueError(
            f"additional_config[{PAW_MAX_WAIT_S_KEY!r}] must be >= 0, got {value}"
        )
    return value


def _high_blocks_first(scheduler: Any) -> None:
    """Validation knob ``additional_config["debug_high_blocks_first"]``
    (default 0): reverse the KV block pool's free queue at startup, so the
    first allocations take the HIGHEST block ids. A short workload (a GSM8K
    gate) then exercises page ids near the top of a pool past 2^16 pages
    (the int32-table path) instead of only the low ids."""
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

    pool = scheduler.kv_cache_manager.block_pool
    free = pool.free_block_queue.get_all_free_blocks()
    for block in free:
        block.prev_free_block = block.next_free_block = None
    pool.free_block_queue = FreeKVCacheBlockQueue(free[::-1])
    logger.info(
        "PrefixAwareScheduler: debug_high_blocks_first: %d free blocks, first "
        "allocation takes block %d",
        len(free),
        free[-1].block_id if free else -1,
    )


def _int_from_config(
    vllm_config: Any, key: str, *, default: int, min_value: int
) -> int:
    """Parse an integer ``additional_config[key]`` >= ``min_value``."""
    additional = vllm_config.additional_config if vllm_config is not None else None
    if not isinstance(additional, dict) or key not in additional:
        return default
    raw = additional[key]
    if isinstance(raw, bool):
        raise ValueError(
            f"additional_config[{key!r}] must be an integer >= {min_value}, got {raw!r}"
        )
    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, str):
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(
                f"additional_config[{key!r}] must be an integer >= {min_value}, "
                f"got {raw!r}"
            ) from None
    else:
        raise ValueError(
            f"additional_config[{key!r}] must be an integer >= {min_value}, got {raw!r}"
        )
    if value < min_value:
        raise ValueError(
            f"additional_config[{key!r}] must be >= {min_value}, got {value}"
        )
    return value


def _window_from_config(vllm_config: Any, default: int = DEFAULT_PAW_WINDOW) -> int:
    """`paw_window` from `--additional-config` (default 64, must be >= 1)."""
    return _int_from_config(vllm_config, PAW_WINDOW_KEY, default=default, min_value=1)


def _max_inflight_loads_from_config(
    vllm_config: Any, default: int = DEFAULT_PAW_MAX_INFLIGHT_LOADS
) -> int:
    """`paw_max_inflight_loads` from `--additional-config` (default 0 = off)."""
    return _int_from_config(
        vllm_config, PAW_MAX_INFLIGHT_LOADS_KEY, default=default, min_value=0
    )


def _external_weight_from_config(
    vllm_config: Any, default: float = DEFAULT_PAW_EXTERNAL_WEIGHT
) -> float:
    """`paw_external_weight` from `--additional-config` in [0.0, 1.0]."""
    additional = vllm_config.additional_config if vllm_config is not None else None
    if not isinstance(additional, dict) or PAW_EXTERNAL_WEIGHT_KEY not in additional:
        return default
    raw = additional[PAW_EXTERNAL_WEIGHT_KEY]
    if isinstance(raw, bool):
        raise ValueError(
            f"additional_config[{PAW_EXTERNAL_WEIGHT_KEY!r}] must be a number in "
            f"[0, 1], got {raw!r}"
        )
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"additional_config[{PAW_EXTERNAL_WEIGHT_KEY!r}] must be a number in "
            f"[0, 1], got {raw!r}"
        ) from None
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(
            f"additional_config[{PAW_EXTERNAL_WEIGHT_KEY!r}] must be in [0, 1], "
            f"got {value}"
        )
    return value

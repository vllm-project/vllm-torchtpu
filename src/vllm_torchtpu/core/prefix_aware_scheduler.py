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
while true warmth is kept for budget accounting and telemetry; optional
`paw_max_ext_penalty` (default 0 = uncapped) bounds the total weighted external
token penalty so very long warm conversations stay ranked ahead of cold prompts.

With `paw_max_inflight_loads` in additional config (default 0 = unlimited), at
most that many async external loads admitted through this scheduler's gate may
be in flight (`WAITING_FOR_REMOTE_KVS`) concurrently before further external
load starts are deferred until a gated load completes, preventing offload load
bursts from pinning HBM and starving write-back staging rows.

With `paw_max_inflight_load_blocks` in additional config (default 0 =
unlimited), at most that many distinct external-transfer HBM KV blocks
(newly allocated blocks loaded from host/remote tiers, excluding already
HBM-resident prefix hits) may be in flight across concurrent gated async
external loads (including aborted loads whose HBM free is delayed until DMA
completion). Optional `paw_saturated_inflight_load_blocks` (default 0 = off)
smoothly tightens that cap down toward the saturated floor as ready prefill
compute runway grows (preventing unnecessary DRAM prefetching and HBM prefix
eviction when the TPU is already fed, while opening to the full ceiling when
ready compute runway is low). When zero gated blocks are in flight, a single
request exceeding the cap is still admitted so oversized prompts never
deadlock; when a confirmed external load is deferred by the block cap, its
reservation is persisted across steps so smaller loads cannot starve it. This
gate is intended for host-offload prefill admission (not composed P/D consumer
pulls where P/D tokens exceed the offload probe) and is inactive when the
connector reports no external prefix (e.g. sliding-window or Mamba hybrid
models).

With `paw_external_probe_refresh_steps` (default 8) and
`paw_max_probes_per_step` (default 0 = unlimited), external warmth lookups are
cached for that many steps and capped per step. Once the step probe budget is
exhausted, ranking reuses any stale estimate (or 0 if uncached) and the
in-flight load gate conservatively treats unprobed/stale requests as starting
an external load rather than issuing extra RPCs.

Warmest-first alone starves long cold prompts: while warmer requests keep
arriving they never reach the front, their session stalls, and its cached
prefix ages out. A request that has waited `paw_max_wait_s` seconds (additional
config, default 0 = off) is promoted ahead of every normal request,
oldest first.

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

import heapq
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain, islice
from time import monotonic as _monotonic
from typing import TYPE_CHECKING, Any, cast

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import clear_same_step_unwritten_blocks, envs
from vllm_torchtpu.core import reuse_aware_eviction
from vllm_torchtpu.core.arrival_touch import QueuedPrefixToucher
from vllm_torchtpu.core.eviction_aware_connector import EvictionAwareConnector
from vllm_torchtpu.core.external_prefix_probe import (
    ExternalErasureTracker,
    ExternalPrefixEligibility,
    ExternalPrefixProbe,
    TieredExternalPrefixProbe,
)
from vllm_torchtpu.core.stage3_send_backpressure import (
    Stage3SendBackpressureProbe,
)
from vllm_torchtpu.offload.draft_swa import (
    DraftSwaPrefixGuard,
    get_draft_swa_prefix_guard,
)
from vllm_torchtpu.runner.utils import (
    PAW_EXTERNAL_PROBE_REFRESH_STEPS_KEY,
    PAW_EXTERNAL_WEIGHT_KEY,
    PAW_MAX_EXT_PENALTY_KEY,
    PAW_MAX_INFLIGHT_LOAD_BLOCKS_KEY,
    PAW_MAX_INFLIGHT_LOADS_KEY,
    PAW_MAX_PROBES_PER_STEP_KEY,
    PAW_MAX_WAIT_S_KEY,
    PAW_REMOTE_WEIGHT_KEY,
    PAW_SATURATED_INFLIGHT_LOAD_BLOCKS_KEY,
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

# Maximum weighted token penalty added for external (host/remote) prefix hits
# (additional_config PAW_MAX_EXT_PENALTY_KEY; 0 = uncapped). Bounding the
# external penalty preserves HBM priority over DRAM/remote hits on unaged
# ranking while preventing very long warm conversations from scoring worse than
# cold prompts (under positive SRPT aging, scores below paw_srpt_aging_floor
# age normally).
DEFAULT_PAW_MAX_EXT_PENALTY = 0

# Maximum concurrent in-flight async external KV loads allowed before deferring
# new external-load starts (additional_config PAW_MAX_INFLIGHT_LOADS_KEY;
# 0 = unlimited).
DEFAULT_PAW_MAX_INFLIGHT_LOADS = 0

# Maximum distinct external-transfer KV blocks across concurrent in-flight
# async external loads before deferring further external-load starts
# (additional_config PAW_MAX_INFLIGHT_LOAD_BLOCKS_KEY; 0 = unlimited). When
# zero gated blocks are in flight, a single request exceeding the budget is
# still admitted to avoid deadlocking oversized prompts.
DEFAULT_PAW_MAX_INFLIGHT_LOAD_BLOCKS = 0

# Tighter external-load block cap applied when prefill already has ample ready
# compute runway (additional_config PAW_SATURATED_INFLIGHT_LOAD_BLOCKS_KEY;
# 0 = disabled, uses paw_max_inflight_load_blocks unconditionally).
DEFAULT_PAW_SATURATED_INFLIGHT_LOAD_BLOCKS = 0

# Proactive compute runway horizon (in multiples of max_num_scheduled_tokens)
# over which the supply-aware load cap interpolates from max_blocks (at 0
# ready tokens) down to saturated_blocks (at >= horizon).
_PAW_LOAD_RUNWAY_STEPS = 3
_PAW_DIAG_LOG_INTERVAL_S = 60.0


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
DEFAULT_PAW_EXTERNAL_PROBE_REFRESH_STEPS = _EXTERNAL_PROBE_REFRESH_STEPS
DEFAULT_PAW_MAX_PROBES_PER_STEP = 0

# Sibling hold: first-held time of a request whose hold ran out.
_HOLD_EXPIRED = float("-inf")
# Idle drain cadence throttle (seconds) when Stage-3 backpressure holds all new
# admissions and no running requests remain (caps empty ZMQ polls to ~200 Hz).
_STAGE3_BP_IDLE_SLEEP_S = 0.004
_STAGE3_BP_LOG_INTERVAL_S = 60.0


@dataclass
class _InflightLoadBudget:
    """In-flight external-load gate state shared by admission and reservation."""

    max_loads: int
    max_blocks: int
    loads: int = 0
    blocks: int = 0
    head: tuple[str, int] | None = None
    last_reject_reason: str | None = None

    def try_admit(
        self,
        request_id: str,
        cost_blocks: int,
        *,
        allow_head_latch: bool = True,
    ) -> bool:
        """Attempt to admit an external load, updating counts and head reserve.

        When ``blocks == 0``, a single request exceeding ``max_blocks`` is
        still admitted so oversized prompts never deadlock. When a confirmed
        external load is deferred by ``max_blocks``, the first deferred request
        becomes ``head`` and other loads may backfill only if ``blocks + cost +
        head_cost <= max_blocks`` so smaller arrivals cannot starve larger or
        oversized requests across steps.
        """
        self.last_reject_reason = None
        if self.max_loads > 0 and self.loads >= self.max_loads:
            self.last_reject_reason = "load_cap"
            return False
        if self.max_blocks > 0:
            if self.blocks > 0 and self.blocks + cost_blocks > self.max_blocks:
                if allow_head_latch and (
                    self.head is None or self.head[0] == request_id
                ):
                    self.head = (request_id, cost_blocks)
                self.last_reject_reason = "load_cap"
                return False
            if (
                self.head is not None
                and self.head[0] != request_id
                and self.blocks + cost_blocks + self.head[1] > self.max_blocks
            ):
                self.last_reject_reason = "head_reserve"
                return False
        if self.head is not None and self.head[0] == request_id:
            self.head = None
        self.loads += 1
        self.blocks += cost_blocks
        return True

    def clear_if_head(self, request_id: str) -> None:
        if self.head is not None and self.head[0] == request_id:
            self.head = None


if TYPE_CHECKING:
    _PrefixAwareBase = Scheduler
else:
    _PrefixAwareBase = object


class _PrefixAwareMixin(_PrefixAwareBase):
    """Shared prefix-aware admission policy for sync and async vLLM schedulers."""

    #: Lookahead window of ready requests to evaluate for cached prefix length.
    WINDOW = DEFAULT_PAW_WINDOW

    # Class-level defaults so partially constructed instances (tests) work.
    block_size: int = 0
    _paw_max_wait_s: float = DEFAULT_PAW_MAX_WAIT_S
    _paw_external_weight: float = DEFAULT_PAW_EXTERNAL_WEIGHT
    _paw_remote_weight: float | None = None
    _paw_max_ext_penalty: int = DEFAULT_PAW_MAX_EXT_PENALTY
    _paw_max_inflight_loads: int = DEFAULT_PAW_MAX_INFLIGHT_LOADS
    _paw_max_inflight_load_blocks: int = DEFAULT_PAW_MAX_INFLIGHT_LOAD_BLOCKS
    _paw_saturated_inflight_load_blocks: int = (
        DEFAULT_PAW_SATURATED_INFLIGHT_LOAD_BLOCKS
    )
    _paw_step_max_load_blocks: int = DEFAULT_PAW_MAX_INFLIGHT_LOAD_BLOCKS
    _paw_external_probe_refresh_steps: int = DEFAULT_PAW_EXTERNAL_PROBE_REFRESH_STEPS
    _paw_max_probes_per_step: int = DEFAULT_PAW_MAX_PROBES_PER_STEP
    _paw_step_probes: int = 0
    _paw_inflight_loads: int = 0
    _paw_inflight_load_blocks: int = 0
    _paw_inflight_pinned_blocks: int = 0
    _paw_head_deferred: tuple[str, int] | None = None
    _paw_pending_charge: tuple[Request, int] | None = None
    _paw_in_schedule: bool = False
    _paw_last_step_empty: bool = False
    _paw_step_load_started: bool = False
    _paw_gated_load_ids: set[str] | None = None
    _paw_gated_load_ext_blocks: dict[str, int] | None = None
    _paw_step_has_ext: dict[str, bool] | None = None
    _paw_step_local_hit: dict[str, int] | None = None
    # Periodic in-flight load gate telemetry (60s wall clock).
    _paw_diag_last_log: float = 0.0
    _paw_diag_steps: int = 0
    _paw_diag_empty_wait: int = 0
    _paw_diag_underfed_steps: int = 0
    _paw_diag_head_steps: int = 0
    _paw_diag_probe_cap_steps: int = 0
    _paw_diag_loads_sum: int = 0
    _paw_diag_ext_blks_sum: int = 0
    _paw_diag_pin_blks_sum: int = 0
    _paw_diag_eff_cap_sum: int = 0
    _paw_diag_skip_remote: int = 0
    _paw_diag_skip_load_cap: int = 0
    _paw_diag_skip_head: int = 0
    _paw_diag_skip_unprobed: int = 0
    _paw_diag_skip_sib: int = 0
    _paw_diag_starts: int = 0
    _paw_diag_refunds: int = 0
    _paw_probe: ExternalPrefixProbe | None = None
    _paw_probe_cached: ExternalPrefixProbe | None = None
    _paw_eligibility_probe: ExternalPrefixEligibility | None = None
    _paw_tiered_probe: TieredExternalPrefixProbe | None = None
    _paw_erasure_tracker: ExternalErasureTracker | None = None
    _paw_draft_guard_kvm: KVCacheManager | None = None
    _paw_draft_guard: DraftSwaPrefixGuard | None = None
    _paw_step: int = 0
    _paw_external_cache: dict[str, tuple[int, int, int, int]] | None = None
    _paw_external_remote_cache: dict[str, int] | None = None
    _paw_aged: int = 0
    # Sibling hold (VLLM_TPU_SIBLING_HOLD).
    _sib_hold: bool = False
    _sib_max_s: float = 0.0
    _sib_first: dict[str, float] | None = None
    _sib_local: dict[str, int] | None = None
    _sib_holds: int = 0
    _sib_expired: int = 0
    # Periodic pure-MRU refresh for queued requests
    # (VLLM_TPU_QUEUED_MRU_REFRESH_INTERVAL_S).
    _queued_mru_interval_s: float = 0.0
    _queued_mru_max_per_step: int = 4
    _queued_mru_last_ts: dict[str, float] | None = None
    _queued_mru_toucher_src: Any = None
    _queued_mru_toucher: QueuedPrefixToucher | None = None
    _queued_mru_last_log: float = 0.0
    _queued_mru_reqs: int = 0
    _queued_mru_local: int = 0
    _queued_mru_remote: int = 0
    _queued_mru_elapsed_s: float = 0.0
    # Stage-3 producer pending-send backpressure
    # (VLLM_TPU_STAGE3_SEND_BACKPRESSURE_PAGES).
    _stage3_bp_high: int = 0
    _stage3_bp_low: int = 0
    _stage3_bp_paused: bool = False
    _stage3_bp_prepared: bool = False
    _stage3_bp_probe_src: Any = None
    _stage3_bp_probe: Stage3SendBackpressureProbe | None = None
    _stage3_bp_idle_sleep_s: float = _STAGE3_BP_IDLE_SLEEP_S
    _stage3_bp_pauses: int = 0
    _stage3_bp_steps: int = 0
    _stage3_bp_paused_s: float = 0.0
    _stage3_bp_pause_t0: float | None = None
    _stage3_bp_max_pages: int = 0
    _stage3_bp_last_log: float = 0.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._paw_n = 0
        self._paw_cold_tokens = 0
        self._paw_prompt_tokens = 0
        self._paw_scoring_broken = False
        self._paw_max_wait_s = _max_wait_from_config(getattr(self, "vllm_config", None))
        self.WINDOW = _window_from_config(self.vllm_config, default=type(self).WINDOW)
        self._paw_external_weight = _external_weight_from_config(self.vllm_config)
        self._paw_remote_weight = _remote_weight_from_config(self.vllm_config)
        self._paw_max_ext_penalty = _max_ext_penalty_from_config(self.vllm_config)
        self._paw_max_inflight_loads = _max_inflight_loads_from_config(self.vllm_config)
        self._paw_max_inflight_load_blocks = _max_inflight_load_blocks_from_config(
            self.vllm_config
        )
        self._paw_saturated_inflight_load_blocks = (
            _saturated_inflight_load_blocks_from_config(self.vllm_config)
        )
        if self._paw_saturated_inflight_load_blocks > 0 and (
            self._paw_max_inflight_load_blocks <= 0
            or self._paw_saturated_inflight_load_blocks
            > self._paw_max_inflight_load_blocks
        ):
            raise ValueError(
                f"additional_config[{PAW_SATURATED_INFLIGHT_LOAD_BLOCKS_KEY!r}]="
                f"{self._paw_saturated_inflight_load_blocks} requires "
                f"additional_config[{PAW_MAX_INFLIGHT_LOAD_BLOCKS_KEY!r}]="
                f"{self._paw_max_inflight_load_blocks} >= it (> 0)"
            )
        self._paw_step_max_load_blocks = self._paw_max_inflight_load_blocks
        self._paw_external_probe_refresh_steps = (
            _external_probe_refresh_steps_from_config(self.vllm_config)
        )
        self._paw_max_probes_per_step = _max_probes_per_step_from_config(
            self.vllm_config
        )
        self._paw_step_probes = 0
        self._paw_inflight_loads = 0
        self._paw_inflight_load_blocks = 0
        self._paw_inflight_pinned_blocks = 0
        self._paw_head_deferred = None
        self._paw_pending_charge = None
        self._paw_in_schedule = False
        self._paw_last_step_empty = False
        self._paw_step_load_started = False
        self._paw_gated_load_ids = set()
        self._paw_gated_load_ext_blocks = {}
        self._paw_step_has_ext = {}
        self._paw_step_local_hit = {}
        self._paw_diag_last_log = _monotonic()
        # Before the connector sees the block pool: contiguous_alloc keeps a
        # reference to the free queue this replaces.
        kvm = getattr(self, "kv_cache_manager", None)
        if kvm is not None and reuse_aware_eviction.enabled():
            reuse_aware_eviction.install(kvm)
        connector = getattr(self, "connector", None)
        self._paw_probe = (
            connector if isinstance(connector, ExternalPrefixProbe) else None
        )
        self._paw_probe_cached = None
        self._paw_eligibility_probe = None
        self._paw_tiered_probe = None
        self._paw_erasure_tracker = None
        self._paw_draft_guard_kvm = None
        self._paw_draft_guard = None
        if self._paw_probe is not None:
            self._sync_paw_probe_caps(self._paw_probe)
        if isinstance(connector, EvictionAwareConnector):
            connector.attach_block_pool(self.kv_cache_manager.block_pool)
        self._paw_external_cache = {}
        self._paw_external_remote_cache = {}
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
        self._queued_mru_interval_s = envs.VLLM_TPU_QUEUED_MRU_REFRESH_INTERVAL_S
        self._queued_mru_max_per_step = envs.VLLM_TPU_QUEUED_MRU_MAX_REQS_PER_STEP
        self._queued_mru_last_ts = {}
        self._queued_mru_toucher_src = connector
        self._queued_mru_toucher = (
            connector if isinstance(connector, QueuedPrefixToucher) else None
        )
        self._queued_mru_last_log = time.monotonic()
        if self._queued_mru_interval_s > 0.0:
            logger.info(
                "PrefixAwareScheduler: queued MRU refresh on "
                "(interval=%.1fs, max_reqs_per_step=%d, connector_ready=%s)",
                self._queued_mru_interval_s,
                self._queued_mru_max_per_step,
                self._queued_mru_toucher is not None,
            )
        self._stage3_bp_high = envs.VLLM_TPU_STAGE3_SEND_BACKPRESSURE_PAGES
        raw_low = envs.VLLM_TPU_STAGE3_SEND_BACKPRESSURE_RESUME_PAGES
        if self._stage3_bp_high > 0:
            if raw_low >= self._stage3_bp_high:
                clamped = self._stage3_bp_high - 1
                logger.warning(
                    "VLLM_TPU_STAGE3_SEND_BACKPRESSURE_RESUME_PAGES=%d must be "
                    "< VLLM_TPU_STAGE3_SEND_BACKPRESSURE_PAGES=%d; clamping to %d",
                    raw_low,
                    self._stage3_bp_high,
                    clamped,
                )
                self._stage3_bp_low = clamped
            elif raw_low > 0:
                self._stage3_bp_low = raw_low
            else:
                self._stage3_bp_low = self._stage3_bp_high // 2
        else:
            self._stage3_bp_low = 0
        self._stage3_bp_paused = False
        self._stage3_bp_prepared = False
        self._stage3_bp_probe_src = connector
        self._stage3_bp_probe = (
            connector if isinstance(connector, Stage3SendBackpressureProbe) else None
        )
        vllm_cfg = (
            self.vllm_config if isinstance(self.vllm_config, VllmConfig) else None
        )
        dp_size = (
            int(vllm_cfg.parallel_config.data_parallel_size or 1)
            if vllm_cfg is not None
            else 1
        )
        dp_lockstep = dp_size > 1 and (
            vllm_cfg is not None
            and (
                bool(vllm_cfg.model_config.is_moe)
                or bool(vllm_cfg.parallel_config.enable_expert_parallel)
            )
        )
        self._stage3_bp_idle_sleep_s = 0.0 if dp_lockstep else _STAGE3_BP_IDLE_SLEEP_S
        self._stage3_bp_pauses = 0
        self._stage3_bp_steps = 0
        self._stage3_bp_paused_s = 0.0
        self._stage3_bp_pause_t0 = None
        self._stage3_bp_max_pages = 0
        self._stage3_bp_last_log = time.monotonic()
        if self._stage3_bp_high > 0:
            bp_supported = (
                self._stage3_bp_probe is not None
                and self._stage3_bp_probe.stage3_send_backpressure_supported
            )
            logger.info(
                "PrefixAwareScheduler: Stage-3 send backpressure on "
                "(high_pages=%d, low_pages=%d, connector_ready=%s, idle_sleep_ms=%.1f)",
                self._stage3_bp_high,
                self._stage3_bp_low,
                bp_supported,
                self._stage3_bp_idle_sleep_s * 1e3,
            )
            kv_tc = vllm_cfg.kv_transfer_config if vllm_cfg is not None else None
            if kv_tc is not None and kv_tc.is_kv_producer and not bp_supported:
                logger.warning_once(
                    "VLLM_TPU_STAGE3_SEND_BACKPRESSURE_PAGES=%d is inactive: "
                    "connector does not support unsliced packed Stage-3 early "
                    "source release",
                    self._stage3_bp_high,
                )

        logger.info(
            "PrefixAwareScheduler ACTIVE (window=%d, max_wait=%.0fs, "
            "external_weight=%.2f, remote_weight=%.2f, max_ext_penalty=%d, "
            "max_inflight_loads=%d, max_inflight_load_blocks=%d, "
            "saturated_inflight_load_blocks=%d, "
            "probe_refresh_steps=%d, max_probes_per_step=%d, connector warmth=%s)",
            self.WINDOW,
            self._paw_max_wait_s,
            self._paw_external_weight,
            self._effective_remote_weight(),
            self._paw_max_ext_penalty,
            self._paw_max_inflight_loads,
            self._paw_max_inflight_load_blocks,
            self._paw_saturated_inflight_load_blocks,
            self._paw_external_probe_refresh_steps,
            self._paw_max_probes_per_step,
            self._paw_probe is not None,
        )

    def _effective_remote_weight(self) -> float:
        return (
            self._paw_external_weight
            if self._paw_remote_weight is None
            else self._paw_remote_weight
        )

    def _weighted_cold_tokens(
        self, request: Request, local: int, local_ext: int, remote_ext: int
    ) -> float:
        weighted = float(
            request.num_tokens
            - local
            - self._paw_external_weight * local_ext
            - self._effective_remote_weight() * remote_ext
        )
        cap = self._paw_max_ext_penalty
        if cap <= 0:
            return weighted
        uncached = request.num_tokens - local - local_ext - remote_ext
        return min(weighted, float(uncached + cap))

    def _align_local_for_external_lookup(self, local: int) -> tuple[int, int]:
        """Return ``(block_aligned_local, partial_tail)`` mirroring upstream
        ``Scheduler.schedule()``."""
        partial_tail = local % self.block_size if self.block_size > 0 else 0
        return local - partial_tail, partial_tail

    def _sync_paw_probe_caps(self, probe: ExternalPrefixProbe) -> None:
        self._paw_eligibility_probe = (
            probe if isinstance(probe, ExternalPrefixEligibility) else None
        )
        self._paw_tiered_probe = (
            probe if isinstance(probe, TieredExternalPrefixProbe) else None
        )
        self._paw_erasure_tracker = (
            probe if isinstance(probe, ExternalErasureTracker) else None
        )
        self._paw_probe_cached = probe

    def _clear_paw_probe(self) -> None:
        self._paw_probe = None
        self._paw_probe_cached = None
        self._paw_eligibility_probe = None
        self._paw_tiered_probe = None
        self._paw_erasure_tracker = None

    def _can_have_external_prefix(self, request: Request, local: int) -> bool:
        """O(1) zero-RPC check: whether ``request`` could have an external hit
        past ``local`` tokens."""
        probe = self._paw_probe
        if probe is None or local >= max(request.num_tokens - 1, 0):
            return False
        if self._paw_probe_cached is not probe:
            self._sync_paw_probe_caps(probe)
        eligibility = self._paw_eligibility_probe
        if eligibility is not None:
            return bool(eligibility.has_probeable_external_prefix(request, local))
        return True

    def _prefix_warmth_tiers(
        self, request: Request, *, allow_defer: bool = True
    ) -> tuple[int, int, int]:
        """Return ``(local_hbm_tokens, local_ext_tokens, remote_ext_tokens)``."""
        kvm = self.kv_cache_manager
        if not kvm.enable_caching or request.skip_reading_prefix_cache:
            return 0, 0, 0
        if request.num_computed_tokens > 0:
            return request.num_computed_tokens, 0, 0
        try:
            local = self._local_hit(request)
            if self._paw_step_local_hit is not None:
                self._paw_step_local_hit[request.request_id] = local
            if self._sib_hold and self._sib_local is not None:
                self._sib_local[request.request_id] = local
        except Exception:
            if not self._paw_scoring_broken:
                self._paw_scoring_broken = True
                logger.exception(
                    "PrefixAwareScheduler: warmth scoring failed; falling back to FCFS."
                )
            return 0, 0, 0
        aligned_local, partial_tail = self._align_local_for_external_lookup(local)
        local_ext, remote_ext, deferred = self._external_warmth_tiers_with_status(
            request, aligned_local, allow_defer=allow_defer
        )
        if partial_tail:
            # Mirror upstream Scheduler.schedule(): a strictly longer external
            # hit supersedes the local sub-block tail; otherwise keep the local
            # partial hit and skip external loading.
            if local_ext + remote_ext > partial_tail:
                local = aligned_local
            else:
                local_ext = 0
                remote_ext = 0
        if self._paw_step_has_ext is not None and not deferred:
            self._paw_step_has_ext[request.request_id] = (local_ext + remote_ext) > 0
        return local, local_ext, remote_ext

    def _prefix_warmth_parts(
        self, request: Request, *, allow_defer: bool = True
    ) -> tuple[int, int]:
        """Return ``(local_hbm_tokens, external_tokens)`` cached for ``request``."""
        local, local_ext, remote_ext = self._prefix_warmth_tiers(
            request, allow_defer=allow_defer
        )
        return local, local_ext + remote_ext

    def _external_warmth(
        self, request: Request, local: int, *, allow_defer: bool = True
    ) -> int:
        """Prompt tokens past `local` the KV connector could load (0 if none)."""
        local_ext, remote_ext, _ = self._external_warmth_tiers_with_status(
            request, local, allow_defer=allow_defer
        )
        return local_ext + remote_ext

    def _external_warmth_with_status(
        self, request: Request, local: int, *, allow_defer: bool = True
    ) -> tuple[int, bool]:
        """Return ``(external_tokens, deferred)`` for ``request``."""
        local_ext, remote_ext, deferred = self._external_warmth_tiers_with_status(
            request, local, allow_defer=allow_defer
        )
        return local_ext + remote_ext, deferred

    def _external_warmth_tiers_with_status(
        self, request: Request, local: int, *, allow_defer: bool = True
    ) -> tuple[int, int, bool]:
        """Return ``(local_ext_tokens, remote_ext_tokens, deferred)``."""
        probe = self._paw_probe
        if probe is None or local >= max(request.num_tokens - 1, 0):
            return 0, 0, False
        cache = self._paw_external_cache
        if cache is None:
            cache = self._paw_external_cache = {}
        remote_cache = self._paw_external_remote_cache
        if remote_cache is None:
            remote_cache = self._paw_external_remote_cache = {}
        num_hashes = len(request.block_hashes)
        cached = cache.get(request.request_id)
        if (
            cached is not None
            and cached[0] == local
            and cached[1] == num_hashes
            and self._paw_step - cached[3] < self._paw_external_probe_refresh_steps
        ):
            ext = cached[2]
            if not ext or not remote_cache:
                return ext, 0, False
            rem = min(remote_cache.get(request.request_id, 0), ext)
            return ext - rem, rem, False
        if not self._can_have_external_prefix(request, local):
            return 0, 0, False
        if (
            allow_defer
            and self._paw_max_probes_per_step > 0
            and self._paw_step_probes >= self._paw_max_probes_per_step
        ):
            if cached is not None and cached[1] == num_hashes:
                prev_local, _, prev_ext, _ = cached
                max_ext = max(0, request.num_tokens - local)
                if local >= prev_local:
                    est_ext = max(0, min(prev_local + prev_ext - local, max_ext))
                else:
                    est_ext = min(prev_ext, max_ext)
                est_rem = min(remote_cache.get(request.request_id, 0), est_ext)
                return est_ext - est_rem, est_rem, True
            return 0, 0, True
        self._paw_step_probes += 1
        if self._paw_probe_cached is not probe:
            self._sync_paw_probe_caps(probe)
        tiered = self._paw_tiered_probe
        try:
            if tiered is not None:
                raw_local, raw_remote = tiered.peek_external_prefix_tokens_by_tier(
                    request, local
                )
                loc_ext = int(raw_local)
                rem_ext = int(raw_remote)
            else:
                loc_ext = int(probe.peek_external_prefix_tokens(request, local))
                rem_ext = 0
        except Exception:
            logger.exception(
                "PrefixAwareScheduler: connector warmth probe failed; "
                "ranking by local warmth only."
            )
            self._clear_paw_probe()
            return 0, 0, False
        max_ext = max(0, request.num_tokens - local)
        rem_ext = max(0, min(rem_ext, max_ext))
        loc_ext = max(0, min(loc_ext, max_ext - rem_ext))
        external = loc_ext + rem_ext
        cache[request.request_id] = (local, num_hashes, external, self._paw_step)
        if rem_ext > 0:
            remote_cache[request.request_id] = rem_ext
        else:
            remote_cache.pop(request.request_id, None)
        return loc_ext, rem_ext, False

    def _is_waiting_blocked(self, request: Request) -> bool:
        return is_waiting_request_blocked(self, request)

    def _waiting_queues(self) -> tuple[RequestQueue, ...]:
        return active_waiting_queues(self)

    def _has_inflight_load_cap(self) -> bool:
        return (
            self._paw_max_inflight_loads > 0 or self._paw_max_inflight_load_blocks > 0
        )

    def _tokens_to_blocks(self, num_tokens: int) -> int:
        """Convert token count to HBM blocks across KV cache groups."""
        if num_tokens <= 0:
            return 1
        kvm = self.kv_cache_manager
        if isinstance(kvm, KVCacheManager):
            total = sum(
                cdiv(num_tokens, bs)
                for bs in kvm.coordinator.group_block_sizes
                if bs > 0
            )
            if total > 0:
                return total
        return cdiv(num_tokens, self.block_size) if self.block_size > 0 else 1

    def _effective_max_inflight_load_blocks(self) -> int:
        if self._paw_max_inflight_load_blocks <= 0:
            return 0
        if self._paw_saturated_inflight_load_blocks > 0:
            return self._paw_step_max_load_blocks
        return self._paw_max_inflight_load_blocks

    def _update_step_max_load_blocks(self, queues: Iterable[RequestQueue]) -> int:
        """Compute this step's supply-aware external-load block cap.

        Interpolates linearly from ``paw_max_inflight_load_blocks`` (at 0
        ready compute tokens) down to ``paw_saturated_inflight_load_blocks``
        (at >= ``_PAW_LOAD_RUNWAY_STEPS * max_num_scheduled_tokens``). Each
        compute-ready waiting request is capped at one step budget so a single
        giant cold prompt cannot clamp external-load admission for hot turns.
        """
        max_blk = self._paw_max_inflight_load_blocks
        sat = self._paw_saturated_inflight_load_blocks
        if max_blk <= 0 or sat <= 0 or sat >= max_blk:
            self._paw_step_max_load_blocks = max_blk
            return max_blk
        step_budget = max(int(self.max_num_scheduled_tokens), 1)
        target = _PAW_LOAD_RUNWAY_STEPS * step_budget
        ready = 0
        for r in self.running:
            if r.is_prefill_chunk:
                ready += max(r.num_tokens - r.num_computed_tokens, 0)
                if ready >= target:
                    self._paw_step_max_load_blocks = sat
                    return sat
        room = max(
            min(self.max_num_running_reqs, self.max_num_active_reqs)
            - len(self.running),
            0,
        )
        if room > 0:
            step_local = self._paw_step_local_hit or {}
            slots_left = room
            for q in queues:
                is_holding = q is self.kv_holding_waiting
                for r in islice(q, self.WINDOW):
                    if slots_left <= 0:
                        break
                    if self._is_waiting_blocked(r) or (
                        self._sib_hold
                        and self._sib_max_s > 0
                        and self._sibling_held(r, start=False)
                    ):
                        continue
                    if self._would_start_external_load(r):
                        continue
                    if is_holding or r.num_computed_tokens > 0:
                        cold = max(r.num_tokens - r.num_computed_tokens, 1)
                    else:
                        if (
                            not self.kv_cache_manager.enable_caching
                            or r.skip_reading_prefix_cache
                            or self._paw_scoring_broken
                        ):
                            local = 0
                        else:
                            local = step_local.get(r.request_id)
                            if local is None:
                                try:
                                    local = self._local_hit(r)
                                except Exception:
                                    if not self._paw_scoring_broken:
                                        self._paw_scoring_broken = True
                                        logger.exception(
                                            "PrefixAwareScheduler: warmth scoring "
                                            "failed; falling back to FCFS."
                                        )
                                    local = 0
                        cold = max(r.num_tokens - local, 1)
                    ready += min(cold, step_budget)
                    slots_left -= 1
                    if ready >= target:
                        self._paw_step_max_load_blocks = sat
                        return sat
                if slots_left <= 0:
                    break
        eff = sat + ((max_blk - sat) * max(target - ready, 0)) // target
        self._paw_step_max_load_blocks = eff
        return eff

    def _current_inflight_budget(self) -> _InflightLoadBudget:
        return _InflightLoadBudget(
            max_loads=self._paw_max_inflight_loads,
            max_blocks=self._effective_max_inflight_load_blocks(),
            loads=self._paw_inflight_loads,
            blocks=self._paw_inflight_load_blocks,
            head=self._paw_head_deferred,
        )

    def _settle_pending_charge(self) -> None:
        """Refund or reconcile the previous gated admission.

        Refunds immediately if upstream skipped the request or admitted it
        synchronously instead of entering ``WAITING_FOR_REMOTE_KVS``; otherwise
        reconciles the tentative estimate against actual unhashed external KV
        blocks allocated by ``KVCacheManager``.
        """
        pending = self._paw_pending_charge
        if pending is None:
            return
        self._paw_pending_charge = None
        prev_req, prev_cost = pending
        rid = prev_req.request_id
        if prev_req.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
            self._paw_inflight_loads = max(self._paw_inflight_loads - 1, 0)
            self._paw_inflight_load_blocks = max(
                self._paw_inflight_load_blocks - prev_cost, 0
            )
            if self._paw_gated_load_ids is not None:
                self._paw_gated_load_ids.discard(rid)
            if self._paw_gated_load_ext_blocks is not None:
                self._paw_gated_load_ext_blocks.pop(rid, None)
            if not self._stage3_bp_paused:
                self._paw_diag_refunds += 1
            return
        if self._paw_max_inflight_load_blocks > 0:
            kvm = self.kv_cache_manager
            if isinstance(kvm, KVCacheManager):
                req_blocks = kvm.get_blocks(rid)
                actual_ext = sum(
                    1
                    for g in req_blocks.blocks
                    for b in g
                    if not b.is_null and b.block_hash is None
                )
                if actual_ext > 0 and actual_ext != prev_cost:
                    self._paw_inflight_load_blocks = max(
                        self._paw_inflight_load_blocks - prev_cost + actual_ext, 0
                    )
                    if self._paw_gated_load_ext_blocks is not None:
                        self._paw_gated_load_ext_blocks[rid] = actual_ext

    def _count_inflight_loads_and_blocks(self) -> tuple[int, int, int]:
        """Count unfinished async loads and their distinct external-transfer
        and total-pinned HBM blocks admitted through this scheduler's gate.

        Tracks only request IDs that passed this gate so unrelated remote KV
        transfers (such as P/D consumer pulls) are never counted against the
        host-offload cap. Also retains aborted in-flight loads whose HBM blocks
        are still pinned awaiting delayed free until transfer completion.

        Under upstream ``allocate_slots(..., delay_cache_blocks=True)``, local
        HBM prefix-hit blocks already carry ``block_hash is not None`` whereas
        freshly allocated external load destination blocks have
        ``block_hash is None`` until the transfer lands.
        """
        gated = self._paw_gated_load_ids
        if not gated:
            if self._paw_gated_load_ext_blocks:
                self._paw_gated_load_ext_blocks.clear()
            return 0, 0, 0
        count_blocks = self._paw_max_inflight_load_blocks > 0
        kvm = self.kv_cache_manager
        has_real_kvm = isinstance(kvm, KVCacheManager)
        reqs_by_id: dict[str, Request] = self.__dict__.get("requests") or {}
        if not reqs_by_id:
            reqs_by_id = {
                r.request_id: r
                for r in self.kv_holding_waiting
                if r.request_id in gated
            }
        stored_ext = self._paw_gated_load_ext_blocks or {}
        still_loading: set[str] = set()
        ext_block_ids: set[int] = set()
        pinned_block_ids: set[int] = set()
        fallback_ext = 0
        fallback_pinned = 0
        for rid in gated:
            r = reqs_by_id.get(rid)
            if r is None or rid in self.finished_recving_kv_req_ids:
                continue
            is_loading = r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            is_aborted_holding = False
            req_all_ids: list[int] | None = None
            req_ext_ids: list[int] | None = None
            if has_real_kvm and (is_loading or r.is_finished()):
                req_blocks = kvm.get_blocks(rid)
                non_null = [b for g in req_blocks.blocks for b in g if not b.is_null]
                req_all_ids = [b.block_id for b in non_null]
                req_ext_ids = [b.block_id for b in non_null if b.block_hash is None]
                if not is_loading and req_all_ids:
                    is_aborted_holding = True
            if not (is_loading or is_aborted_holding):
                continue
            still_loading.add(rid)
            if count_blocks:
                if req_all_ids:
                    pinned_block_ids.update(req_all_ids)
                    if req_ext_ids:
                        ext_block_ids.update(req_ext_ids)
                    else:
                        fallback_ext += min(
                            len(req_all_ids), stored_ext.get(rid, len(req_all_ids))
                        )
                else:
                    est = stored_ext.get(
                        rid, self._tokens_to_blocks(r.num_computed_tokens)
                    )
                    fallback_ext += est
                    fallback_pinned += est
        gated.intersection_update(still_loading)
        if self._paw_gated_load_ext_blocks is not None:
            for stale_rid in [
                k for k in self._paw_gated_load_ext_blocks if k not in still_loading
            ]:
                del self._paw_gated_load_ext_blocks[stale_rid]
        return (
            len(still_loading),
            len(ext_block_ids) + fallback_ext,
            len(pinned_block_ids) + fallback_pinned,
        )

    def _refresh_inflight_loads(
        self, *, preserve_head_without_probe: bool = False
    ) -> None:
        kvm = self.__dict__.get("kv_cache_manager")
        if kvm is not None and isinstance(kvm, KVCacheManager):
            clear_same_step_unwritten_blocks(kvm.block_pool)
        self._paw_step_probes = 0
        self._paw_pending_charge = None
        self._paw_step_load_started = False
        self._paw_step_max_load_blocks = self._paw_max_inflight_load_blocks
        self._drop_erased_external_warmth()
        if self._paw_step_has_ext is not None:
            self._paw_step_has_ext.clear()
        if self._paw_step_local_hit is not None:
            self._paw_step_local_hit.clear()
        if self._has_inflight_load_cap():
            (
                self._paw_inflight_loads,
                self._paw_inflight_load_blocks,
                self._paw_inflight_pinned_blocks,
            ) = self._count_inflight_loads_and_blocks()
        else:
            self._paw_inflight_loads = 0
            self._paw_inflight_load_blocks = 0
            self._paw_inflight_pinned_blocks = 0
        head = self._paw_head_deferred
        self._paw_head_deferred = None
        if self._paw_max_inflight_load_blocks > 0 and head is not None:
            head_id = head[0]
            reqs = self.__dict__.get("requests")
            r = reqs.get(head_id) if isinstance(reqs, dict) else None
            if (
                r is not None
                and r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                and self.pause_state == PauseState.UNPAUSED
                and (
                    preserve_head_without_probe
                    or (
                        self._would_start_external_load(r)
                        and (
                            self._paw_step_has_ext is None
                            or head_id in self._paw_step_has_ext
                        )
                        and not (
                            self._sib_hold
                            and self._sib_max_s > 0
                            and self._sibling_held(r, start=False)
                        )
                    )
                )
            ):
                self._paw_head_deferred = (
                    head
                    if preserve_head_without_probe
                    else (head_id, self._estimated_inflight_load_blocks(r))
                )

    def _estimated_inflight_load_blocks(self, request: Request) -> int:
        """Estimated external-transfer KV blocks ``request`` will allocate in
        ``WAITING_FOR_REMOTE_KVS`` once admitted (excluding already-resident
        HBM prefix hits)."""
        max_prefix = max(request.num_tokens - 1, 1)
        step_local = self._paw_step_local_hit
        if step_local is not None and request.request_id in step_local:
            local = step_local[request.request_id]
        else:
            local = self._local_hit(request)
            if step_local is not None:
                step_local[request.request_id] = local
        aligned_local, _ = self._align_local_for_external_lookup(local)
        max_ext = max(max_prefix - aligned_local, 1)
        cache = self._paw_external_cache
        if cache is not None:
            cached = cache.get(request.request_id)
            if cached is not None and cached[1] == len(request.block_hashes):
                prev_local, _, prev_ext, _ = cached
                if aligned_local >= prev_local:
                    est_ext = max(
                        0, min(prev_local + prev_ext - aligned_local, max_ext)
                    )
                else:
                    est_ext = min(prev_ext + (prev_local - aligned_local), max_ext)
                return self._tokens_to_blocks(est_ext)
        return self._tokens_to_blocks(max_ext)

    def _would_start_external_load(self, request: Request) -> bool:
        """Whether admitting ``request`` (WAITING, PREEMPTED, or a failed
        WAITING_FOR_REMOTE_KVS ready to promote, with 0 computed tokens) would
        query the connector for an external prefix load."""
        ready_status = request.status in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        ) or (
            request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and request.request_id in self.finished_recving_kv_req_ids
        )
        if (
            self._paw_probe is None
            or not ready_status
            or request.num_computed_tokens > 0
            or request.skip_reading_prefix_cache
            or self._paw_scoring_broken
            or not self.kv_cache_manager.enable_caching
        ):
            return False
        step_cache = self._paw_step_has_ext
        if step_cache is not None and request.request_id in step_cache:
            return step_cache[request.request_id]
        step_local = self._paw_step_local_hit
        if step_local is not None and request.request_id in step_local:
            local = step_local[request.request_id]
        else:
            try:
                local = self._local_hit(request)
            except Exception:
                if not self._paw_scoring_broken:
                    self._paw_scoring_broken = True
                    logger.exception(
                        "PrefixAwareScheduler: warmth scoring failed; "
                        "falling back to FCFS."
                    )
                return False
            if step_local is not None:
                step_local[request.request_id] = local
        aligned_local, partial_tail = self._align_local_for_external_lookup(local)
        if not self._can_have_external_prefix(request, aligned_local):
            if step_cache is not None:
                step_cache[request.request_id] = False
            return False
        if (
            self._paw_max_probes_per_step > 0
            and self._paw_step_probes >= self._paw_max_probes_per_step
        ):
            # Budget exhausted this step: assume an external load conservatively
            # so neither the probe cap nor the in-flight load cap is bypassed.
            return True
        local_ext, remote_ext, _ = self._external_warmth_tiers_with_status(
            request, aligned_local, allow_defer=False
        )
        has_ext = (local_ext + remote_ext) > partial_tail
        if step_cache is not None:
            step_cache[request.request_id] = has_ext
        return has_ext

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        if self._paw_in_schedule:
            self._settle_pending_charge()
        ready = super()._handle_blocked_waiting_request(request)
        if not ready:
            if not self._stage3_bp_paused:
                self._paw_diag_skip_remote += 1
            return False
        if (
            self._sib_hold
            and self._sib_max_s > 0
            and self._sibling_held(request, start=True)
        ):
            if (
                self._paw_head_deferred is not None
                and self._paw_head_deferred[0] == request.request_id
            ):
                self._paw_head_deferred = None
            if not self._stage3_bp_paused:
                self._paw_diag_skip_sib += 1
            # Skipped for this step only: it stays at its place in the queue.
            return False
        if self._has_inflight_load_cap():
            if self._would_start_external_load(request):
                cost_blocks = (
                    self._estimated_inflight_load_blocks(request)
                    if self._paw_max_inflight_load_blocks > 0
                    else 0
                )
                confirmed_ext = (
                    self._paw_step_has_ext is None
                    or request.request_id in self._paw_step_has_ext
                )
                budget = self._current_inflight_budget()
                admitted = budget.try_admit(
                    request.request_id,
                    cost_blocks,
                    allow_head_latch=confirmed_ext,
                )
                self._paw_head_deferred = budget.head
                if not admitted:
                    if not self._stage3_bp_paused:
                        if budget.last_reject_reason == "head_reserve":
                            self._paw_diag_skip_head += 1
                        else:
                            self._paw_diag_skip_load_cap += 1
                        if not confirmed_ext:
                            self._paw_diag_skip_unprobed += 1
                    return False
                self._paw_inflight_loads = budget.loads
                self._paw_inflight_load_blocks = budget.blocks
                if self._paw_gated_load_ids is None:
                    self._paw_gated_load_ids = set()
                self._paw_gated_load_ids.add(request.request_id)
                if self._paw_gated_load_ext_blocks is None:
                    self._paw_gated_load_ext_blocks = {}
                self._paw_gated_load_ext_blocks[request.request_id] = cost_blocks
                self._paw_step_load_started = True
                if not self._stage3_bp_paused:
                    self._paw_diag_starts += 1
                if self._paw_in_schedule:
                    self._paw_pending_charge = (request, cost_blocks)
            elif (
                self._paw_head_deferred is not None
                and self._paw_head_deferred[0] == request.request_id
            ):
                self._paw_head_deferred = None
        return True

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
        kvm = self.kv_cache_manager
        result = kvm.coordinator.find_longest_cache_hit(
            request.block_hashes, max(request.num_tokens - 1, 0)
        )
        local = int(result[1])
        if local > 0:
            if self._paw_draft_guard_kvm is kvm:
                guard = self._paw_draft_guard
            else:
                guard = get_draft_swa_prefix_guard(kvm)
                if guard is not None:
                    self._paw_draft_guard_kvm = kvm
                    self._paw_draft_guard = guard
            if guard is not None and guard.has_potential_missing():
                hit_blocks = result[0]
                group_blocks = hit_blocks[0] if hit_blocks else ()
                if group_blocks:
                    local = guard.safe_local_prefix_tokens(
                        group_blocks,
                        num_tokens=guard.effective_request_tokens(request),
                        matched_tokens=local,
                        count_stats=False,
                    )
        return local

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
        aligned_local, partial_tail = self._align_local_for_external_lookup(local)
        ext = self._external_warmth(request, aligned_local, allow_defer=False)
        covered = aligned_local + ext if ext > partial_tail else local
        return covered < end

    def _rank_and_warmth(
        self, request: Request
    ) -> tuple[tuple[int, float, float], int]:
        """Return (sort_key, warmth). Lower sort_key is admitted first."""
        local, local_ext, remote_ext = self._prefix_warmth_tiers(request)
        warmth = local + local_ext + remote_ext
        cold_tokens = self._weighted_cold_tokens(request, local, local_ext, remote_ext)
        head = self._paw_head_deferred
        if head is not None and head[0] == request.request_id:
            head_tier = _TIER_PREEMPTED if request.num_preemptions > 0 else _TIER_AGED
            return (head_tier, -math.inf, request.arrival_time), warmth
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
        remote_cache = self._paw_external_remote_cache
        if cache and len(cache) > 4 * self.WINDOW:
            for req_id in [k for k in cache if k not in live_ids]:
                del cache[req_id]
                if remote_cache is not None:
                    remote_cache.pop(req_id, None)

    def _refresh_queued_prefix_mru(self, queues: Iterable[RequestQueue]) -> None:
        """Periodically refresh host DRAM MRU positions (local + peer hints)
        for uncomputed requests sitting in the waiting queues."""
        interval_s = self._queued_mru_interval_s
        max_per_step = self._queued_mru_max_per_step
        if interval_s <= 0.0 or max_per_step <= 0:
            return
        connector = self.__dict__.get("connector")
        if connector is not self._queued_mru_toucher_src:
            self._queued_mru_toucher_src = connector
            self._queued_mru_toucher = (
                connector if isinstance(connector, QueuedPrefixToucher) else None
            )
        toucher = self._queued_mru_toucher
        if toucher is None:
            return
        last_ts = self._queued_mru_last_ts
        if last_ts is None:
            last_ts = {}
            self._queued_mru_last_ts = last_ts
        step_local = self._paw_step_local_hit
        now = time.monotonic()
        due: list[tuple[float, int, Request]] = []
        queued: set[str] | None = set() if len(last_ts) > 1024 else None
        for idx, r in enumerate(chain.from_iterable(queues)):
            if queued is not None:
                queued.add(r.request_id)
            if (
                r.status != RequestStatus.WAITING
                or r.num_computed_tokens > 0
                or r.skip_reading_prefix_cache
                or not r.block_hashes
            ):
                continue
            prev = last_ts.get(r.request_id)
            if prev is not None and (now - prev) < interval_s:
                continue
            # Never-refreshed requests (-inf) go before previously refreshed
            # ones, oldest-refreshed first so deep queue tails never starve.
            due.append((-math.inf if prev is None else prev, idx, r))
        if queued is not None:
            for req_id in [k for k in last_ts if k not in queued]:
                del last_ts[req_id]
        if len(due) > max_per_step:
            selected = heapq.nsmallest(max_per_step, due, key=lambda x: (x[0], x[1]))
        else:
            selected = due
        for _, _, r in selected:
            rid = r.request_id
            t0 = time.perf_counter()
            try:
                if step_local is not None and rid in step_local:
                    local_tokens = step_local[rid]
                else:
                    local_tokens = self._local_hit(r)
                local_n, remote_n = toucher.touch_queued_prefix(r, local_tokens)
            except Exception:
                logger.exception(
                    "queued-mru: refresh failed; disabling queued MRU refresh"
                )
                self._queued_mru_interval_s = 0.0
                return
            self._queued_mru_elapsed_s += time.perf_counter() - t0
            self._queued_mru_reqs += 1
            self._queued_mru_local += local_n
            self._queued_mru_remote += remote_n
            last_ts[rid] = now
        if self._queued_mru_last_log <= 0.0:
            self._queued_mru_last_log = now
        elif now - self._queued_mru_last_log >= 60.0:
            elapsed_log = now - self._queued_mru_last_log
            if self._queued_mru_reqs > 0:
                avg_us = (self._queued_mru_elapsed_s / self._queued_mru_reqs) * 1e6
                logger.info(
                    "queued-mru (%.0fs): reqs=%d local_touched=%d "
                    "remote_sent=%d tracked=%d avg_us=%.1f",
                    elapsed_log,
                    self._queued_mru_reqs,
                    self._queued_mru_local,
                    self._queued_mru_remote,
                    len(last_ts),
                    avg_us,
                )
            self._queued_mru_last_log = now
            self._queued_mru_reqs = 0
            self._queued_mru_local = 0
            self._queued_mru_remote = 0
            self._queued_mru_elapsed_s = 0.0

    def _promote_all_waiting(self) -> None:
        """Promote the warmest request in every non-empty waiting queue.

        Upstream Scheduler.schedule() drains ``kv_holding_waiting`` and then
        falls through to ``waiting`` in the same step, so ``waiting`` must be
        promoted even when ``kv_holding_waiting`` is non-empty.
        """
        self._refresh_inflight_loads()
        queues = self._waiting_queues()
        if not queues or self.policy != SchedulingPolicy.FCFS:
            if (
                self._paw_max_inflight_load_blocks > 0
                and self._paw_saturated_inflight_load_blocks > 0
            ):
                self._update_step_max_load_blocks(queues)
            return
        if not self._paw_last_step_empty:
            self._paw_step += 1
        live: set[str] = set()
        for q in queues:
            self._promote_warmest(q, live_ids=live)
        self._update_step_max_load_blocks(queues)
        self._prune_external_cache(live)
        self._refresh_queued_prefix_mru(queues)

    def _drop_erased_external_warmth(self) -> None:
        """Forget cached connector warmth that covers host blocks the
        connector has since erased (exclusive host tier), so admission and
        sibling hold do not rely on a stale host-hit estimate."""
        probe = self._paw_probe
        if probe is None:
            return
        if self._paw_probe_cached is not probe:
            self._sync_paw_probe_caps(probe)
        tracker = self._paw_erasure_tracker
        if tracker is None:
            return
        erased = tracker.take_erased_block_hashes()
        cache = self._paw_external_cache
        remote_cache = self._paw_external_remote_cache
        if not cache:
            return
        if erased is None:
            cache.clear()
            if remote_cache is not None:
                remote_cache.clear()
            return
        if not erased:
            return
        reqs = self.requests
        hash_bs = int(self.hash_block_size or self.block_size)
        for req_id, (local, _, external, _) in list(cache.items()):
            if external <= 0:
                continue
            request = reqs.get(req_id)
            if request is None:
                del cache[req_id]
                if remote_cache is not None:
                    remote_cache.pop(req_id, None)
                continue
            lo = local // hash_bs
            hi = (local + external) // hash_bs + 1
            if not erased.isdisjoint(request.block_hashes[lo:hi]):
                del cache[req_id]
                if remote_cache is not None:
                    remote_cache.pop(req_id, None)

    def _update_stage3_send_backpressure(self) -> bool:
        """Update hysteresis state for Stage-3 pending-send backpressure."""
        high = self._stage3_bp_high
        if high <= 0:
            return False
        connector = self.__dict__.get("connector")
        if connector is not self._stage3_bp_probe_src:
            self._stage3_bp_probe_src = connector
            self._stage3_bp_probe = (
                connector
                if isinstance(connector, Stage3SendBackpressureProbe)
                else None
            )
        probe = self._stage3_bp_probe
        if probe is None or not probe.stage3_send_backpressure_supported:
            self._stage3_bp_paused = False
            self._stage3_bp_pause_t0 = None
            return False
        pages = int(probe.stage3_pending_send_pages())
        if pages > self._stage3_bp_max_pages:
            self._stage3_bp_max_pages = pages
        now = time.monotonic()
        if not self._stage3_bp_paused and pages >= high:
            self._stage3_bp_paused = True
            self._stage3_bp_pauses += 1
            self._stage3_bp_pause_t0 = now
        elif self._stage3_bp_paused and pages <= self._stage3_bp_low:
            self._stage3_bp_paused = False
            if self._stage3_bp_pause_t0 is not None:
                self._stage3_bp_paused_s += now - self._stage3_bp_pause_t0
                self._stage3_bp_pause_t0 = None
        if self._stage3_bp_paused:
            self._stage3_bp_steps += 1
        if self._stage3_bp_last_log <= 0.0:
            self._stage3_bp_last_log = now
        elif now - self._stage3_bp_last_log >= _STAGE3_BP_LOG_INTERVAL_S:
            elapsed = now - self._stage3_bp_last_log
            paused_s = self._stage3_bp_paused_s
            if self._stage3_bp_pause_t0 is not None:
                paused_s += now - self._stage3_bp_pause_t0
                self._stage3_bp_pause_t0 = now
            if self._stage3_bp_pauses > 0 or self._stage3_bp_steps > 0:
                logger.info(
                    "stage3-bp (%.0fs): pauses=%d steps=%d paused_s=%.2f "
                    "max_pending_pages=%d cur_pages=%d active=%s",
                    elapsed,
                    self._stage3_bp_pauses,
                    self._stage3_bp_steps,
                    paused_s,
                    self._stage3_bp_max_pages,
                    pages,
                    self._stage3_bp_paused,
                )
            self._stage3_bp_last_log = now
            self._stage3_bp_pauses = 0
            self._stage3_bp_steps = 0
            self._stage3_bp_paused_s = 0.0
            self._stage3_bp_max_pages = pages
        return self._stage3_bp_paused

    def _prepare_stage3_bp_step(self) -> None:
        """Keep in-flight load accounting and wall-clock-gated queued MRU
        fresh while paused, without advancing `_paw_step` or probing."""
        self._refresh_inflight_loads(preserve_head_without_probe=True)
        queues = self._waiting_queues()
        if queues and self.policy == SchedulingPolicy.FCFS:
            self._refresh_queued_prefix_mru(queues)

    def _record_paw_gate_diag(
        self, output: SchedulerOutput, *, stage3_paused: bool
    ) -> None:
        """Accumulate O(1) gate telemetry and emit a periodic 60s summary."""
        has_waiting = bool(self.waiting or self.kv_holding_waiting)
        empty_wait = output.total_num_scheduled_tokens == 0 and has_waiting
        self._paw_last_step_empty = empty_wait and not stage3_paused
        if stage3_paused:
            return
        if self._paw_step_load_started and self._paw_max_inflight_load_blocks > 0:
            _, _, self._paw_inflight_pinned_blocks = (
                self._count_inflight_loads_and_blocks()
            )
        self._paw_diag_steps += 1
        if empty_wait:
            self._paw_diag_empty_wait += 1
        eff_cap = self._effective_max_inflight_load_blocks()
        if (
            has_waiting
            and self._paw_saturated_inflight_load_blocks > 0
            and eff_cap > self._paw_saturated_inflight_load_blocks
        ):
            self._paw_diag_underfed_steps += 1
        if self._paw_head_deferred is not None:
            self._paw_diag_head_steps += 1
        if (
            self._paw_max_probes_per_step > 0
            and self._paw_step_probes >= self._paw_max_probes_per_step
        ):
            self._paw_diag_probe_cap_steps += 1
        self._paw_diag_loads_sum += self._paw_inflight_loads
        self._paw_diag_ext_blks_sum += self._paw_inflight_load_blocks
        self._paw_diag_pin_blks_sum += self._paw_inflight_pinned_blocks
        self._paw_diag_eff_cap_sum += eff_cap
        now = _monotonic()
        if self._paw_diag_last_log <= 0.0:
            self._paw_diag_last_log = now
            return
        elapsed = now - self._paw_diag_last_log
        if elapsed < _PAW_DIAG_LOG_INTERVAL_S:
            return
        if self._has_inflight_load_cap() or (
            self._paw_diag_skip_remote
            + self._paw_diag_skip_load_cap
            + self._paw_diag_skip_head
            + self._paw_diag_skip_sib
            + self._paw_diag_empty_wait
            > 0
        ):
            n = max(self._paw_diag_steps, 1)
            logger.info(
                "paw-gate (%.0fs): steps=%d empty_wait=%d underfed=%d "
                "head_steps=%d probe_cap=%d avg=(loads=%.2f ext=%.1f pin=%.1f "
                "eff_cap=%.1f) skips=(remote=%d load_cap=%d head=%d "
                "unprobed=%d sib=%d) starts=%d refunds=%d",
                elapsed,
                self._paw_diag_steps,
                self._paw_diag_empty_wait,
                self._paw_diag_underfed_steps,
                self._paw_diag_head_steps,
                self._paw_diag_probe_cap_steps,
                self._paw_diag_loads_sum / n,
                self._paw_diag_ext_blks_sum / n,
                self._paw_diag_pin_blks_sum / n,
                self._paw_diag_eff_cap_sum / n,
                self._paw_diag_skip_remote,
                self._paw_diag_skip_load_cap,
                self._paw_diag_skip_head,
                self._paw_diag_skip_unprobed,
                self._paw_diag_skip_sib,
                self._paw_diag_starts,
                self._paw_diag_refunds,
            )
        self._paw_diag_last_log = now
        self._paw_diag_steps = 0
        self._paw_diag_empty_wait = 0
        self._paw_diag_underfed_steps = 0
        self._paw_diag_head_steps = 0
        self._paw_diag_probe_cap_steps = 0
        self._paw_diag_loads_sum = 0
        self._paw_diag_ext_blks_sum = 0
        self._paw_diag_pin_blks_sum = 0
        self._paw_diag_eff_cap_sum = 0
        self._paw_diag_skip_remote = 0
        self._paw_diag_skip_load_cap = 0
        self._paw_diag_skip_head = 0
        self._paw_diag_skip_unprobed = 0
        self._paw_diag_skip_sib = 0
        self._paw_diag_starts = 0
        self._paw_diag_refunds = 0

    def schedule(self, throttle_prefills: bool = False):
        prepared = self._stage3_bp_prepared
        stage3_paused = (
            self._stage3_bp_paused
            if prepared
            else self._update_stage3_send_backpressure()
        )
        if stage3_paused:
            if not prepared:
                self._prepare_stage3_bp_step()
        else:
            self._promote_all_waiting()
        prev_pause_state = PauseState.UNPAUSED
        prev_cap_bound = False
        if stage3_paused:
            prev_pause_state = self._pause_state
            prev_cap_bound = self.prefill_capacity_bound
            if prev_pause_state == PauseState.UNPAUSED:
                self._pause_state = PauseState.PAUSED_NEW
        self._paw_in_schedule = True
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self._settle_pending_charge()
            self._paw_in_schedule = False
            if stage3_paused:
                self._pause_state = prev_pause_state
                self.prefill_capacity_bound = prev_cap_bound
        if isinstance(output, SchedulerOutput):
            self._record_paw_gate_diag(output, stage3_paused=stage3_paused)
        if (
            stage3_paused
            and not self.running
            and output.total_num_scheduled_tokens == 0
            and self._stage3_bp_idle_sleep_s > 0.0
        ):
            time.sleep(self._stage3_bp_idle_sleep_s)
        return output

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
        window = list(islice(queue, self.WINDOW))
        live_ids.update(r.request_id for r in window)
        if len(window) < 2:
            if (
                len(window) == 1
                and self._paw_max_inflight_load_blocks > 0
                and self._paw_saturated_inflight_load_blocks > 0
            ):
                self._rank_and_warmth(window[0])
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


def _max_inflight_load_blocks_from_config(
    vllm_config: Any, default: int = DEFAULT_PAW_MAX_INFLIGHT_LOAD_BLOCKS
) -> int:
    """`paw_max_inflight_load_blocks` from `--additional-config` (default 0 = off)."""
    return _int_from_config(
        vllm_config, PAW_MAX_INFLIGHT_LOAD_BLOCKS_KEY, default=default, min_value=0
    )


def _saturated_inflight_load_blocks_from_config(
    vllm_config: Any, default: int = DEFAULT_PAW_SATURATED_INFLIGHT_LOAD_BLOCKS
) -> int:
    """`paw_saturated_inflight_load_blocks` from `--additional-config`
    (default 0 = off)."""
    return _int_from_config(
        vllm_config,
        PAW_SATURATED_INFLIGHT_LOAD_BLOCKS_KEY,
        default=default,
        min_value=0,
    )


def _external_probe_refresh_steps_from_config(
    vllm_config: Any, default: int = DEFAULT_PAW_EXTERNAL_PROBE_REFRESH_STEPS
) -> int:
    """`paw_external_probe_refresh_steps` from `--additional-config` (>= 1)."""
    return _int_from_config(
        vllm_config,
        PAW_EXTERNAL_PROBE_REFRESH_STEPS_KEY,
        default=default,
        min_value=1,
    )


def _max_probes_per_step_from_config(
    vllm_config: Any, default: int = DEFAULT_PAW_MAX_PROBES_PER_STEP
) -> int:
    """`paw_max_probes_per_step` from `--additional-config` (default 0 = off)."""
    return _int_from_config(
        vllm_config, PAW_MAX_PROBES_PER_STEP_KEY, default=default, min_value=0
    )


def _unit_weight_from_config(vllm_config: Any, key: str) -> float | None:
    """Parse an optional ``additional_config[key]`` float in ``[0.0, 1.0]``."""
    additional = vllm_config.additional_config if vllm_config is not None else None
    if not isinstance(additional, dict) or key not in additional:
        return None
    raw = additional[key]
    if isinstance(raw, bool):
        raise ValueError(
            f"additional_config[{key!r}] must be a number in [0, 1], got {raw!r}"
        )
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"additional_config[{key!r}] must be a number in [0, 1], got {raw!r}"
        ) from None
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"additional_config[{key!r}] must be in [0, 1], got {value}")
    return value


def _external_weight_from_config(
    vllm_config: Any, default: float = DEFAULT_PAW_EXTERNAL_WEIGHT
) -> float:
    """`paw_external_weight` from `--additional-config` in [0.0, 1.0]."""
    value = _unit_weight_from_config(vllm_config, PAW_EXTERNAL_WEIGHT_KEY)
    return default if value is None else value


def _remote_weight_from_config(vllm_config: Any) -> float | None:
    """`paw_remote_weight` from `--additional-config` in [0.0, 1.0], or None
    to inherit `paw_external_weight`."""
    return _unit_weight_from_config(vllm_config, PAW_REMOTE_WEIGHT_KEY)


def _max_ext_penalty_from_config(
    vllm_config: Any, default: int = DEFAULT_PAW_MAX_EXT_PENALTY
) -> int:
    """`paw_max_ext_penalty` from `--additional-config` (default 0 = uncapped)."""
    return _int_from_config(
        vllm_config, PAW_MAX_EXT_PENALTY_KEY, default=default, min_value=0
    )

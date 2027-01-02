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

Enable with:
    --scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler
"""

from itertools import islice
from typing import Any, cast

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.request import Request

from vllm_torchtpu.additional_config_flags import (
    PAW_CONNECTOR_WARMTH_KEY,
    additional_config_bool,
)
from vllm_torchtpu.core.external_prefix_probe import ExternalPrefixProbe

logger = init_logger("vllm." + __name__)

_LOG_EVERY = 1000

# Priority tiers: lower values admit earlier.
_TIER_PREEMPTED = 1
_TIER_NORMAL = 2

# Connector probes are cached per request and refreshed after this many
# scheduler steps (`Scheduler.current_step`): the host tier changes slowly, and
# the window is re-scored every step.
_EXTERNAL_PROBE_REFRESH_STEPS = 8


def local_prefix_warmth(kv_cache_manager: Any, request: Any) -> int:
    """Prompt tokens of ``request`` resident in the local KV cache."""
    # Bounded by the request's prefix cache hit limit (0 when it skips
    # prefix cache reads) and by the last token, which is always recomputed.
    max_hit = request.get_max_cache_hit_length()
    if not kv_cache_manager.enable_caching or max_hit <= 0:
        return 0
    if request.num_computed_tokens > 0:
        return request.num_computed_tokens
    result = kv_cache_manager.coordinator.find_longest_cache_hit(
        request.block_hashes, max_hit
    )
    return int(result[1])


def find_external_prefix_probe(connector: Any) -> ExternalPrefixProbe | None:
    """Return the connector or sub-connector implementing ExternalPrefixProbe."""
    if connector is None:
        return None
    members = getattr(connector, "sub_connectors", None)
    for member in [connector] if members is None else members:
        if isinstance(member, ExternalPrefixProbe):
            return member
    return None


def probe_external_prefix_warmth(
    probe: ExternalPrefixProbe | None,
    request: Any,
    local: int,
    *,
    log_prefix: str,
) -> tuple[int, bool]:
    """Probe external prefix tokens past ``local``, clamped to the hit limit.

    Returns ``(tokens, ok)``; ``ok`` is False when the probe raised so callers
    can disable further probing.
    """
    if probe is None or request.skip_reading_external_kv:
        return 0, True
    try:
        external = int(probe.peek_external_prefix_tokens(request, local))
    except Exception:
        logger.exception(
            "%s: connector warmth probe failed; ranking by local warmth only.",
            log_prefix,
        )
        return 0, False
    clamped = max(0, min(external, request.get_max_cache_hit_length() - local))
    return clamped, True


class PrefixAwareScheduler(AsyncScheduler):
    """Admit ready requests prioritizing fewest uncached prompt tokens."""

    #: Lookahead window of ready requests to evaluate for cached prefix length.
    WINDOW = 64

    # Class-level defaults so partially constructed instances (tests) work.
    _paw_probe: ExternalPrefixProbe | None = None
    _paw_external_cache: dict[str, tuple[int, int, int, int]] | None = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._paw_n = 0
        self._paw_cold_tokens = 0
        self._paw_prompt_tokens = 0
        self._paw_scoring_broken = False
        connector_warmth = additional_config_bool(
            self.vllm_config, PAW_CONNECTOR_WARMTH_KEY
        )
        self._paw_probe = (
            find_external_prefix_probe(self.connector) if connector_warmth else None
        )
        self._paw_external_cache = {}

        logger.info(
            "PrefixAwareScheduler ACTIVE (window=%d, connector warmth=%s)",
            self.WINDOW,
            self._paw_probe is not None,
        )

    def _prefix_warmth(self, request: Request) -> int:
        """Prompt tokens of ``request`` resident in the KV cache."""
        kvm = self.kv_cache_manager
        if not kvm.enable_caching or request.get_max_cache_hit_length() <= 0:
            return 0
        if request.num_computed_tokens > 0:
            return request.num_computed_tokens
        try:
            local = local_prefix_warmth(kvm, request)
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
        external, ok = probe_external_prefix_warmth(
            probe, request, local, log_prefix="PrefixAwareScheduler"
        )
        if not ok:
            self._paw_probe = None
            return 0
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
        queue = getattr(self, "kv_holding_waiting", None) or getattr(
            self, "waiting", None
        )
        if queue is not None:
            self._promote_warmest(queue)
        return queue

    def schedule(self, throttle_prefills: bool = False):
        queue = getattr(self, "kv_holding_waiting", None) or getattr(
            self, "waiting", None
        )
        if queue is not None:
            self._promote_warmest(queue)
        return super().schedule(throttle_prefills)

    def _promote_warmest(self, queue: RequestQueue) -> None:
        """Promote the request with the fewest uncached tokens within WINDOW."""
        if self.policy != SchedulingPolicy.FCFS or len(queue) < 2:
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

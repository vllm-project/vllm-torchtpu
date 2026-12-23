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
"""TPU Multi Connector wrapper for combining disagg and offloading."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from vllm_torchtpu.core.arrival_touch import ArrivalLocalToucher
from vllm_torchtpu.core.eviction_aware_connector import (
    EvictionAwareConnector,
    FreeQueueReorderNotifier,
)
from vllm_torchtpu.core.external_prefix_probe import (
    AsyncExternalPrefixProbe,
    ExternalErasureTracker,
    ExternalPrefixEligibility,
    ExternalPrefixProbe,
    TieredExternalPrefixProbe,
)
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.kv_save_nan_check import (
    SupportsWaitForPackedSends,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


@runtime_checkable
class UrgentPackSyncConnector(Protocol):
    """Protocol for staged offloading children that pack reallocated HBM
    blocks before the step's forward and must retire before a sibling
    connector issues out-of-band direct-to-HBM RDMA loads."""

    def has_urgent_packs(self) -> bool: ...

    def sync_urgent_packs(self) -> None: ...


@runtime_checkable
class DirectHbmLoadConnector(Protocol):
    """Protocol for sibling connectors that report whether the current step
    submits out-of-band transfers directly into KV HBM blocks."""

    def has_direct_hbm_loads(self) -> bool: ...


@runtime_checkable
class SuffixComposableConnector(Protocol):
    """Protocol for P/D consumer connectors that can load a suffix past a
    prefix loaded by another MultiConnector child."""

    @property
    def supports_suffix_composition(self) -> bool: ...

    @property
    def suffix_alignment_tokens(self) -> int: ...


_OFFLOAD_CONNECTOR_NAME = "TPURaidenOffloadingConnector"


def _validate_draft_kv_swa_cap_agreement(vllm_config: Any) -> None:
    """Fail closed if TPUMultiConnector mixes draft_kv_swa_cap across children.

    If one child (e.g. offload) omits draft KV before ``first_swa`` while a
    sibling Stage-3 P/D child leaves SWA capping off (or vice versa), stale
    target-only HBM blocks would be exported or stored across tiers.
    """
    kv_tc = vllm_config.kv_transfer_config
    if kv_tc is None or not isinstance(kv_tc.kv_connector_extra_config, Mapping):
        return
    connectors = kv_tc.kv_connector_extra_config.get("connectors")
    if not isinstance(connectors, (list, tuple)):
        return
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        _use_raiden_minimax_admission,
        is_raiden_stage3_connector_config,
    )
    from vllm_torchtpu.offload.draft_swa import parse_draft_kv_swa_cap

    states: list[tuple[str, bool]] = []
    for child in connectors:
        if not isinstance(child, Mapping):
            continue
        name = child.get("kv_connector")
        raw_extra = child.get("kv_connector_extra_config")
        extra = raw_extra if isinstance(raw_extra, Mapping) else None
        is_offload = name == _OFFLOAD_CONNECTOR_NAME
        is_stage3 = is_raiden_stage3_connector_config(name, extra)
        if not (is_offload or is_stage3):
            continue
        enabled = parse_draft_kv_swa_cap(extra)
        if is_stage3 and enabled and not _use_raiden_minimax_admission():
            enabled = False
        states.append((str(name), enabled))
    if len(states) >= 2 and len({flag for _, flag in states}) > 1:
        summary = ", ".join(f"{name}={flag}" for name, flag in states)
        raise ValueError(
            "TPUMultiConnector: draft_kv_swa_cap must agree across "
            f"TPURaidenOffloadingConnector and Raiden Stage-3 children "
            f"(got {summary}); set TPU_RAIDEN_DRAFT_KV_SWA_CAP=1 or enable "
            "draft_kv_swa_cap consistently on every Raiden child"
        )


@dataclass
class TPUMultiKVConnectorMetadata(MultiKVConnectorMetadata):
    """Extends MultiKVConnectorMetadata with extra async-recv barrier counts."""

    extra_async_recvs: dict[str, int] | None = None


class TPUMultiConnector(MultiConnector):
    """MultiConnector combining TPURaidenConnector (disaggregation) with
    TPURaidenOffloadingConnector (offloading).

    Children must be listed explicitly in
    ``kv_connector_extra_config["connectors"]``. No defaults are synthesized:
    upstream classmethods (``get_required_kvcache_layout``,
    ``requires_piecewise_for_cudagraph``) parse the original config before
    the connector is instantiated, so children injected at init time would
    be invisible to them.

    On a decode consumer that combines an ``OffloadingConnector`` with a
    prefix-aware Stage-3 P/D child (``SuffixComposableConnector``), loads
    compose across both children into disjoint block ranges: the local host
    tier restores its prefix hit while Stage-3 pulls only the remaining
    suffix from prefill, and worker completions barrier-join both children
    before releasing the request from ``WAITING_FOR_REMOTE_KVS``.
    """

    def __init__(self, vllm_config, role, kv_cache_config):
        _validate_draft_kv_swa_cap_agreement(vllm_config)
        # MultiConnector replaces kv_transfer_config with each child's config
        # when constructing children. Under single-group DCP, clear
        # prefix_match_unit while constructing children whenever EngineCore
        # itself does not apply fine-grained DCP hashing for this parent
        # config, so an offloading child resolves the exact same
        # tokens_per_hash as EngineCore's block hasher.
        from vllm_torchtpu import _dcp_fine_prefix_match_unit

        clear_pmu = (
            kv_cache_config is not None
            and len(kv_cache_config.kv_cache_groups) == 1
            and vllm_config.parallel_config.decode_context_parallel_size > 1
            and vllm_config.cache_config.prefix_match_unit is not None
            and _dcp_fine_prefix_match_unit(kv_cache_config, vllm_config) is None
        )
        orig_pmu = vllm_config.cache_config.prefix_match_unit if clear_pmu else None
        if clear_pmu:
            vllm_config.cache_config.prefix_match_unit = None
        try:
            super().__init__(vllm_config, role, kv_cache_config)
        finally:
            if clear_pmu:
                vllm_config.cache_config.prefix_match_unit = orig_pmu

        self._composed_pair: tuple[int, int] | None = None
        self._composed_logical_block_tokens: int = 1
        self._composed_loads: dict[str, tuple[int, int]] = {}
        self._composed_hit_sources: dict[str, tuple[int, int]] = {}
        self._extra_async_recvs: dict[str, int] = {}
        self._deferred_finished_recving: set[str] = set()
        self._deferred_failed_recving: set[str] = set()

        # Only a consumer starts from a decode-local hit; on a producer the
        # transfer child always reports False, whatever the other children say.
        if (
            role != KVConnectorRole.SCHEDULER
            or vllm_config.kv_transfer_config.is_kv_producer
        ):
            return

        offload_indices = [
            i
            for i, c in enumerate(self._connectors)
            if isinstance(c, OffloadingConnector)
        ]
        pd_indices = [
            i
            for i, c in enumerate(self._connectors)
            if isinstance(c, SuffixComposableConnector)
            and c.supports_suffix_composition
        ]
        if (
            len(offload_indices) == 1
            and len(pd_indices) == 1
            and offload_indices[0] != pd_indices[0]
        ):
            pd_child = self._connectors[pd_indices[0]]
            assert isinstance(pd_child, SuffixComposableConnector)
            self._composed_pair = (offload_indices[0], pd_indices[0])
            self._composed_logical_block_tokens = int(pd_child.suffix_alignment_tokens)
            logger.info(
                "TPUMultiConnector composed consumer loads enabled: "
                "offload_child=%d (%s), pd_child=%d (%s), "
                "logical_block_tokens=%d",
                offload_indices[0],
                type(self._connectors[offload_indices[0]]).__name__,
                pd_indices[0],
                type(pd_child).__name__,
                self._composed_logical_block_tokens,
            )

        # Upstream reports divergent local hybrid hits only if every child
        # does. A child that cannot turns Stage-3 suffix loads off for the
        # whole engine and decode pulls whole payloads, so say which one.
        capable = {
            type(c).__name__: bool(
                getattr(c, "supports_divergent_local_hybrid_hits", False)
            )
            for c in self._connectors
        }
        if any(capable.values()) and not all(capable.values()):
            logger.warning(
                "Prefix-aware Stage-3 loads are off for this engine: %s cannot "
                "complete divergent local hybrid hits, so decode pulls whole "
                "payloads. Capability per child: %s",
                [name for name, ok in capable.items() if not ok],
                capable,
            )

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if self._composed_pair is None:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        offload_idx, pd_idx = self._composed_pair
        offload_child = self._connectors[offload_idx]
        pd_child = self._connectors[pd_idx]
        req_id = request.request_id
        self._composed_loads.pop(req_id, None)
        self._composed_hit_sources.pop(req_id, None)
        self._requests_to_connector.pop(req_id, None)

        offload_toks, offload_async = offload_child.get_num_new_matched_tokens(
            request, num_computed_tokens
        )
        if offload_toks is None:
            return (None, False)

        aligned_offload = (
            offload_toks == 0 or offload_toks % self._composed_logical_block_tokens == 0
        )
        if offload_toks > 0 and (not aligned_offload or not offload_async):
            pd_toks, pd_async = pd_child.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
            if pd_toks is None:
                return (None, False)
            if pd_toks > 0:
                self._requests_to_connector[req_id] = pd_idx
                return (pd_toks, pd_async)
            self._requests_to_connector[req_id] = offload_idx
            return (offload_toks, offload_async)

        pd_toks, pd_async = pd_child.get_num_new_matched_tokens(
            request, num_computed_tokens + offload_toks
        )
        if pd_toks is None:
            return (None, False)

        if offload_toks > 0 and pd_toks > 0:
            if not (offload_async and pd_async):
                full_pd_toks, full_pd_async = pd_child.get_num_new_matched_tokens(
                    request, num_computed_tokens
                )
                if full_pd_toks is None:
                    return (None, False)
                if full_pd_toks > 0:
                    self._requests_to_connector[req_id] = pd_idx
                    return (full_pd_toks, full_pd_async)
                self._requests_to_connector[req_id] = offload_idx
                return (offload_toks, offload_async)
            self._composed_loads[req_id] = (offload_toks, pd_toks)
            self._requests_to_connector[req_id] = pd_idx
            return (offload_toks + pd_toks, True)

        if offload_toks > 0:
            self._composed_loads[req_id] = (offload_toks, 0)
            self._requests_to_connector[req_id] = offload_idx
            return (offload_toks, offload_async)

        if pd_toks > 0:
            self._requests_to_connector[req_id] = pd_idx
            return (pd_toks, pd_async)

        return (0, False)

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        req_id = request.request_id
        plan = self._composed_loads.pop(req_id, None)
        if plan is None or self._composed_pair is None:
            super().update_state_after_alloc(request, blocks, num_external_tokens)
            return

        offload_idx, pd_idx = self._composed_pair
        if num_external_tokens == 0:
            for c in self._connectors:
                c.update_state_after_alloc(request, blocks, 0)
            return

        offload_toks, pd_toks = plan
        if num_external_tokens != offload_toks + pd_toks:
            raise ValueError(
                "TPUMultiConnector composed load token mismatch for "
                f"req_id={req_id}: scheduler passed {num_external_tokens}, "
                f"planned offload={offload_toks} + pd={pd_toks}"
            )

        self._composed_hit_sources[req_id] = (offload_toks, pd_toks)
        for i, c in enumerate(self._connectors):
            if i == offload_idx:
                c.update_state_after_alloc(request, blocks, offload_toks)
            elif i == pd_idx:
                c.update_state_after_alloc(request, blocks, pd_toks)
            else:
                c.update_state_after_alloc(request, blocks, 0)

        if offload_toks > 0 and pd_toks > 0:
            self._extra_async_recvs[req_id] = 1

    def get_external_cache_hit_sources(
        self,
        request: "Request",
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        split = self._composed_hit_sources.pop(request.request_id, None)
        if split is None or self._composed_pair is None:
            return super().get_external_cache_hit_sources(request, num_external_tokens)

        offload_idx, pd_idx = self._composed_pair
        offload_toks, pd_toks = split
        merged: dict[CacheHitSource, int] = {}
        if offload_toks > 0:
            for src, count in (
                self._connectors[offload_idx]
                .get_external_cache_hit_sources(request, offload_toks)
                .items()
            ):
                merged[src] = merged.get(src, 0) + count
        if pd_toks > 0:
            for src, count in (
                self._connectors[pd_idx]
                .get_external_cache_hit_sources(request, pd_toks)
                .items()
            ):
                merged[src] = merged.get(src, 0) + count
        return merged

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> MultiKVConnectorMetadata:
        base_meta = super().build_connector_meta(scheduler_output)
        if not self._extra_async_recvs:
            return base_meta
        extra_recvs = self._extra_async_recvs
        self._extra_async_recvs = {}
        return TPUMultiKVConnectorMetadata(
            # pyrefly: ignore[unexpected-keyword]
            metadata=base_meta.metadata,
            # pyrefly: ignore[unexpected-keyword]
            extra_async_saves=base_meta.extra_async_saves,
            extra_async_recvs=extra_recvs,
        )

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        if (
            isinstance(connector_metadata, TPUMultiKVConnectorMetadata)
            and connector_metadata.extra_async_recvs
        ):
            self._extra_async_recvs.update(connector_metadata.extra_async_recvs)
        super().bind_connector_metadata(connector_metadata)

    def start_load_kv(self, forward_context, **kwargs) -> None:
        offload_children = [
            c for c in self._connectors if isinstance(c, OffloadingConnector)
        ]
        other_children = [
            c for c in self._connectors if not isinstance(c, OffloadingConnector)
        ]
        for c in offload_children:
            c.start_load_kv(forward_context, **kwargs)
        has_sibling_direct_loads = any(
            c.has_direct_hbm_loads()
            if isinstance(c, DirectHbmLoadConnector)
            else (
                isinstance(c._connector_metadata, TPUConnectorMetadata)
                and bool(c._connector_metadata.reqs_to_load)
            )
            for c in other_children
        )
        if has_sibling_direct_loads:
            # Wait for staged late-store packs to finish reading evicted HBM
            # blocks before a sibling P/D connector submits out-of-band RDMA
            # writes directly into those blocks.
            for c in offload_children:
                if isinstance(c, UrgentPackSyncConnector) and c.has_urgent_packs():
                    c.sync_urgent_packs()
        for c in other_children:
            c.start_load_kv(forward_context, **kwargs)

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        # Mirrors vLLM v0.32.0 MultiConnector.get_transfer_results
        # (multi_connector.py) for finished_sending/_extra_async_saves, adding
        # the symmetric _extra_async_recvs barrier for composed loads; re-sync
        # on vLLM upgrades.
        results = KVConnectorTransferResults()
        for connector in self._connectors:
            child_results = connector.get_transfer_results(finished_req_ids)
            for req_id in child_results.finished_recving | child_results.failed_recving:
                child_finished = req_id in child_results.finished_recving
                child_failed = req_id in child_results.failed_recving
                extra_recv = self._extra_async_recvs.get(req_id)
                if extra_recv is None:
                    if child_finished or req_id in self._deferred_finished_recving:
                        self._deferred_finished_recving.discard(req_id)
                        results.finished_recving.add(req_id)
                    if child_failed or req_id in self._deferred_failed_recving:
                        self._deferred_failed_recving.discard(req_id)
                        results.failed_recving.add(req_id)
                else:
                    assert extra_recv > 0
                    if extra_recv == 1:
                        del self._extra_async_recvs[req_id]
                    else:
                        self._extra_async_recvs[req_id] = extra_recv - 1
                    if child_finished:
                        self._deferred_finished_recving.add(req_id)
                    if child_failed:
                        self._deferred_failed_recving.add(req_id)

            for req_id in child_results.finished_sending:
                extra_pending = self._extra_async_saves.get(req_id)
                if extra_pending is None:
                    results.finished_sending.add(req_id)
                else:
                    assert extra_pending > 0
                    if extra_pending == 1:
                        del self._extra_async_saves[req_id]
                    else:
                        self._extra_async_saves[req_id] = extra_pending - 1
        return results

    def _aggregate_request_finished(
        self,
        request: "Request",
        per_connector_fn: Callable[
            [KVConnectorBase_V1], tuple[bool, dict[str, Any] | None]
        ],
    ) -> tuple[bool, dict[str, Any] | None]:
        req_id = request.request_id
        self._composed_loads.pop(req_id, None)
        self._composed_hit_sources.pop(req_id, None)
        return super()._aggregate_request_finished(request, per_connector_fn)

    def register_runner(self, runner) -> None:
        # torchtpu extension unknown to upstream MultiConnector: forward it to
        # the children, or the Raiden child never gets a runner and fails with
        # "register_runner must be called before transfer" on the first load.
        for c in self._connectors:
            fn = getattr(c, "register_runner", None)
            if fn is not None:
                fn(runner)

    def wait_for_packed_sends(self) -> None:
        """Retire pre-forward async Stage-3 packed sends on child connectors."""
        for c in self._connectors:
            if isinstance(c, SupportsWaitForPackedSends):
                c.wait_for_packed_sends()

    def attach_block_pool(self, block_pool) -> None:
        # Forward EvictionAwareConnector binding to children that implement it
        # (e.g. TPURaidenOffloadingConnector under PrefixAwareScheduler).
        for c in self._connectors:
            if isinstance(c, EvictionAwareConnector):
                c.attach_block_pool(block_pool)

    def mark_free_queue_reordered(self) -> None:
        # Forward external free-queue LRU rotation notifications to offloading
        # children so write-back rescans its eviction window.
        for c in self._connectors:
            if isinstance(c, FreeQueueReorderNotifier):
                c.mark_free_queue_reordered()

    def touch_local_on_arrival(self, request, num_local_tokens: int) -> tuple[int, int]:
        # Forward zero-RPC arrival-time local DRAM & draft sidecar touch.
        dram_total = 0
        sidecar_total = 0
        for c in self._connectors:
            if isinstance(c, ArrivalLocalToucher):
                dram, sidecar = c.touch_local_on_arrival(request, num_local_tokens)
                dram_total += dram
                sidecar_total += sidecar
        return dram_total, sidecar_total

    def has_probeable_external_prefix(self, request, num_local_tokens: int) -> bool:
        # Forward O(1) eligibility checks to offloading children; children that
        # do not implement ExternalPrefixEligibility stay probeable.
        for c in self._connectors:
            if not isinstance(c, ExternalPrefixProbe):
                continue
            if not isinstance(c, ExternalPrefixEligibility):
                return True
            if c.has_probeable_external_prefix(request, num_local_tokens):
                return True
        return False

    @property
    def external_loads_are_async(self) -> bool:
        from vllm_torchtpu.distributed import utils as dist_utils
        from vllm_torchtpu.distributed.kv_transfer.tpu_connector import TPUConnector

        if dist_utils.get_raiden_inline_load() and any(
            isinstance(c, TPUConnector) for c in self._connectors
        ):
            return False
        probes = [
            c for c in self._connectors if isinstance(c, AsyncExternalPrefixProbe)
        ]
        return bool(probes) and all(c.external_loads_are_async for c in probes)

    def peek_external_prefix_tokens_by_tier(
        self, request, num_local_tokens: int
    ) -> tuple[int, int]:
        # Forward tiered warmth probes to offloading children, breaking equal-
        # total ties in favor of fewer remote tokens.
        best_local = 0
        best_remote = 0
        for c in self._connectors:
            if isinstance(c, TieredExternalPrefixProbe):
                loc, rem = c.peek_external_prefix_tokens_by_tier(
                    request, num_local_tokens
                )
            elif isinstance(c, ExternalPrefixProbe):
                loc = int(c.peek_external_prefix_tokens(request, num_local_tokens))
                rem = 0
            else:
                continue
            total = loc + rem
            best_total = best_local + best_remote
            if total > best_total or (total == best_total and rem < best_remote):
                best_local, best_remote = loc, rem
        return best_local, best_remote

    def peek_external_prefix_tokens(self, request, num_local_tokens: int) -> int:
        # Forward ExternalPrefixProbe queries to offloading children so
        # PrefixAwareScheduler can see host-resident prefix tokens.
        best = 0
        for c in self._connectors:
            if isinstance(c, ExternalPrefixProbe):
                best = max(
                    best,
                    int(c.peek_external_prefix_tokens(request, num_local_tokens)),
                )
        return best

    def take_erased_block_hashes(self) -> set[bytes] | None:
        # Forward ExternalErasureTracker drains to every offloading child so
        # PrefixAwareScheduler drops stale external warmth under P/D.
        erased: set[bytes] = set()
        overflow = False
        for c in self._connectors:
            if isinstance(c, ExternalErasureTracker):
                child = c.take_erased_block_hashes()
                if child is None:
                    overflow = True
                elif not overflow:
                    erased.update(child)
        return None if overflow else erased

    def get_block_ids_with_load_errors_group_index(self) -> int | None:
        """Return the KV cache group shared by all children's load errors.

        Failed block ids are unioned by upstream
        ``get_block_ids_with_load_errors``; this index only tells the
        scheduler which group's block table those ids resolve against.
        One scalar cannot scope two groups, so conflicting child indices
        raise instead of mis-scoping.
        """
        index: int | None = None
        for c in self._connectors:
            fn = getattr(c, "get_block_ids_with_load_errors_group_index", None)
            if fn is None:
                continue
            child_index = fn()
            if child_index is None:
                continue
            if index is not None and child_index != index:
                raise RuntimeError(
                    "Conflicting KV-load-error group indices across child "
                    f"connectors: {index} vs {child_index}; cannot scope "
                    "invalid blocks to a single cache group"
                )
            index = child_index
        return index

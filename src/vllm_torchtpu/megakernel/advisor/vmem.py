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
"""VMEM floorplan, collective cost, core legality, and per-token memory modeling."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, gcd, log2
from typing import TYPE_CHECKING, get_args

from ..core import errors
from .constants import (
    ARENA_ALIGN_RESERVE_BYTES,
    ATTN_TILE_TOKENS,
    BF16_BYTES,
    CHIP_KIND_MAP,
    CORE_LIMITS,
    CORE_MODULE_FAMILIES,
    CORE_SUPPORTED_DTYPES,
    CORE_SUPPORTED_KV_DTYPES,
    CORE_SUPPORTED_STATE_DTYPES,
    DEFAULT_MAX_ICI_SLICE_CORES,
    DEFAULT_USABLE_VMEM_MIB,
    DOUBLE_BUFFER_SLOTS,
    DTYPE_BYTES,
    FP32_BYTES,
    FUSED_ELIGIBLE_PHASES,
    GROUPED_MOE_MODES,
    KV_ONLY_DTYPES,
    MIN_VMEM_MIB,
    MULTI_LAYER_FUSED_SCOPES,
    STRUCTURAL_LAYER_TAGS,
    SUBLAYER_BOUNDARIES_PER_LAYER,
    SUPPORTED_ONCHIP_FAMILIES,
    TURBOQUANT_MIN_HEAD_DIM,
    TURBOQUANT_SUPPORTED_PAGE_SIZES,
    VALID_DMA_BUFFERS,
    WORD_ALIGN_BYTES,
    DcpSpan,
    canonical_kv_dtype,
)
from .models import has_dsa_profile
from .specs import (
    FusionScope,
    HostTableBreakSpec,
    MoEMode,
    RingPlan,
    SparseAttnSpec,
    SparseCacheOwner,
    SupportStatus,
    WorkloadSpec,
    default_double_buffer_ring_plan,
    format_parallel_layout_label,
)

if TYPE_CHECKING:
    from ..advisor.models import ModelProfile
    from ..core.exec_spec import Tiles
    from .chips import ChipSpec
    from .roofline import _ScopeContext


@dataclass(frozen=True)
class _AllReduceTransferCost:
    """Single-slice ICI all-reduce volume, hop count, latency, and transfer duration."""

    transfer_time_s: float
    base_latency_s: float
    hop_count: int
    nominal_volume_bytes: float


@dataclass(frozen=True)
class _AdaptiveRingChoice:
    """Selected dense and expert DMA ring buffer counts and VMEM byte totals."""

    dense_slots: int
    expert_slots: int
    ring_bytes: int
    min_ring_bytes: int


@dataclass(frozen=True)
class _ScopeVmemBudget:
    """Per-scope static VMEM bytes, activation traffic, op count, and row tiling."""

    static_vmem_bytes: int
    min_static_vmem_bytes: int
    act_bytes: float
    ops_per_step: int
    max_vmem_tokens: int
    num_vmem_splits: int
    feasible: bool
    reason: str
    selected_dense_slots: int
    selected_expert_slots: int
    dynamic_vmem_bytes: int = 0


@dataclass(frozen=True)
class CoreLegalityContext:
    """Sharded execution counts checked against hardware and core limits."""

    active_tokens: int
    eff_tp: int
    ep_dp: int
    plan_error: str = ""


def effective_tp(workload: WorkloadSpec) -> int:
    """Return effective TP, promoting active DCP when `tp == 1` and active PCP is 1."""
    if workload.tp == 1 and effective_pcp(workload) == 1:
        return effective_dcp(workload)
    return max(1, workload.tp)


def effective_pcp(workload: WorkloadSpec) -> int:
    """Return active PCP ranks (`workload.pcp` in prefill/mixed, else 1)."""
    return max(1, workload.pcp) if workload.phase in ("prefill", "mixed") else 1


def effective_dcp(workload: WorkloadSpec) -> int:
    """Return active DCP ranks (`1` in prefill, else `workload.dcp`)."""
    return 1 if workload.phase == "prefill" else max(1, workload.dcp)


def default_ep_degree(
    profile: ModelProfile,
    tp_degree: int,
    dp_degree: int,
    pcp_degree: int,
) -> int:
    """Return default expert-parallel degree from mesh ranks and model experts."""
    return (
        gcd(
            max(1, tp_degree) * max(1, dp_degree) * max(1, pcp_degree),
            profile.num_experts,
        )
        if profile.num_experts > 0
        else 1
    )


def format_effective_layout_label(workload: WorkloadSpec) -> str:
    """Format the active priced mesh using effective TP, PCP, and DCP ranks."""
    return format_parallel_layout_label(
        replace(
            workload,
            tp=effective_tp(workload),
            pcp=effective_pcp(workload),
            dcp=effective_dcp(workload),
        )
    )


def can_group_moe_in_scope(
    scope: FusionScope,
    effective_tp_ranks: int,
    ep_dp: int,
    max_ici_cores: int | None = None,
) -> bool:
    """Return whether `scope` can group routed tokens inside one ICI slice."""
    ici_limit = DEFAULT_MAX_ICI_SLICE_CORES if max_ici_cores is None else max_ici_cores
    return (
        scope not in MULTI_LAYER_FUSED_SCOPES
        or ep_dp == 1
        or effective_tp_ranks * ep_dp <= ici_limit
    )


def effective_moe_mode_for_scope(
    scope: FusionScope,
    workload: WorkloadSpec,
    effective_tp_ranks: int,
    ep_dp: int,
    max_ici_cores: int | None = None,
) -> MoEMode:
    """Return the physically legal MoE dispatch mode priced for `scope`."""
    if scope == "per_op":
        return "grouped_in_hbm"
    if workload.moe_mode in GROUPED_MOE_MODES and can_group_moe_in_scope(
        scope, effective_tp_ranks, ep_dp, max_ici_cores
    ):
        return "grouped_on_chip"
    return "masked_on_chip"


@dataclass(frozen=True)
class EffectiveMesh:
    """Normalized active parallelism ranks and single-ICI-slice core ceiling."""

    eff_tp: int
    eff_pcp: int
    eff_dcp: int
    eff_kv_split: int
    ep: int
    ep_tp: int
    ep_dp: int
    max_ici_cores: int


def max_ici_slice_cores(chip_spec: ChipSpec | None = None) -> int:
    """Return the maximum core count inside one ICI slice for `chip_spec`."""
    return (
        max(chip_spec.topologies)
        if chip_spec is not None and chip_spec.topologies
        else DEFAULT_MAX_ICI_SLICE_CORES
    )


def resolve_effective_mesh(
    workload: WorkloadSpec, chip_spec: ChipSpec | None = None
) -> EffectiveMesh:
    """Resolve active parallelism ranks, KV split factor, and ICI-slice ceiling."""
    eff_tp, eff_pcp, eff_dcp = (
        effective_tp(workload),
        effective_pcp(workload),
        effective_dcp(workload),
    )
    ep = max(1, workload.ep)
    ep_tp = gcd(ep, eff_tp)
    return EffectiveMesh(
        eff_tp=eff_tp,
        eff_pcp=eff_pcp,
        eff_dcp=eff_dcp,
        eff_kv_split=max(1, workload.kv_split, eff_dcp),
        ep=ep,
        ep_tp=ep_tp,
        ep_dp=ep // ep_tp,
        max_ici_cores=max_ici_slice_cores(chip_spec),
    )


def scope_per_token_vmem_bytes(
    scope: FusionScope,
    scope_context: _ScopeContext,
    workload: WorkloadSpec,
) -> int:
    """Return scope-legal per-token scratchpad bytes matching active MoE dispatch."""
    active_mode = effective_moe_mode_for_scope(
        scope,
        workload,
        scope_context.eff_tp,
        scope_context.ep_dp,
        scope_context.max_ici_cores,
    )
    if active_mode in GROUPED_MOE_MODES:
        return (
            scope_context.per_token_fused_bytes_grouped
            or scope_context.per_token_fused_bytes
        )
    return (
        scope_context.per_token_fused_bytes_masked
        or scope_context.per_token_fused_bytes
    )


def effective_residual_streams(profile: ModelProfile) -> int:
    """Return active residual stream count from `hyper_connection` or `profile`."""
    if profile.hyper_connection is not None:
        return max(1, profile.hyper_connection.num_streams)
    return max(1, profile.residual_streams)


def fit_vmem_budget_bytes(
    tiles: Tiles | None = None,
    ring_plan: RingPlan | None = None,
    chip_spec: ChipSpec | None = None,
    *,
    vmem_budget_mib: float | None = None,
    apply_ring_reserve: bool = True,
) -> int:
    """Compute effective per-core VMEM budget in bytes after core headroom.

    Args:
        tiles: Optional core `Tiles` definition providing `vmem_mib`.
        ring_plan: Optional `RingPlan` carrying `compiler_spill_reserve_bytes`.
        chip_spec: Optional chip hardware specification.
        vmem_budget_mib: Explicit MiB override taking precedence over chip defaults.
        apply_ring_reserve: Whether to subtract `compiler_spill_reserve_bytes`.

    Returns:
        Usable VMEM byte budget available to ring buffers and token scratch.
    """
    selected_ring = ring_plan or default_double_buffer_ring_plan()
    if vmem_budget_mib is not None:
        fit_base = int(vmem_budget_mib * (1 << 20))
    else:
        if tiles is not None:
            if tiles.vmem_mib <= 0:
                return 0
            limit_bytes = tiles.vmem_mib << 20
        elif chip_spec is not None:
            limit_bytes = chip_spec.vmem_usable_bytes
        else:
            limit_bytes = DEFAULT_USABLE_VMEM_MIB << 20
        headroom_bytes = (
            CORE_LIMITS.fit_vmem_headroom_mib << 20
            if tiles is not None
            else (
                chip_spec.vmem_fit_headroom_bytes
                if chip_spec is not None
                else CORE_LIMITS.fit_vmem_headroom_mib << 20
            )
        )
        fit_base = max(0, limit_bytes - headroom_bytes)
    reserve = selected_ring.compiler_spill_reserve_bytes if apply_ring_reserve else 0
    vmem_raw = max(0, fit_base - reserve)
    if chip_spec is not None and tiles is None and vmem_budget_mib is None:
        return min(chip_spec.vmem_usable_bytes, vmem_raw)
    return vmem_raw


def compute_all_reduce_transfer_cost(
    message_bytes: float,
    effective_tp_ranks: int,
    chip_spec: ChipSpec,
    collective_latency_s: float | None = None,
) -> _AllReduceTransferCost:
    """Compute transfer time, latency, hop count, and volume for All-Reduce.

    Models single-slice optical ICI ring/torus reduce-scatter + all-gather
    across `effective_tp_ranks` ranks (`effective_tp_ranks > 1`). Each step
    moves one link's share over `ici_link_bw_bytes_per_s`.

    Returns:
        `_AllReduceTransferCost` with transfer duration, latency, hops, and bytes.
    """
    if effective_tp_ranks <= 1 or message_bytes <= 0.0:
        return _AllReduceTransferCost(0.0, 0.0, 0, 0.0)

    nominal_volume_bytes = (
        2.0 * (effective_tp_ranks - 1) / effective_tp_ranks * message_bytes
    )
    hop_count = round(log2(effective_tp_ranks))
    coll_lat = (
        chip_spec.collective_latency_s
        if collective_latency_s is None
        else collective_latency_s
    )
    transfer_time_s = nominal_volume_bytes / chip_spec.ici_link_bw_bytes_per_s
    base_latency_s = hop_count * coll_lat
    return _AllReduceTransferCost(
        transfer_time_s=transfer_time_s,
        base_latency_s=base_latency_s,
        hop_count=hop_count,
        nominal_volume_bytes=nominal_volume_bytes,
    )


def dsa_query_gather_dim(profile: ModelProfile) -> int:
    """Return per-head query width gathered across DCP ranks for DSA attention."""
    if profile.kv_lora_rank > 0:
        return profile.kv_lora_rank + profile.qk_rope_head_dim
    return profile.head_dim


def wide_dcp_kv_heads_per_rank(
    num_kv_heads: int, tp: int, dcp: int, dcp_span: str = "kv_heads"
) -> int:
    """Return local KV head groups stored per rank under standard or Wide-DCP.

    Under `dcp_span="tp_group"`, when `tp > num_kv_heads`, each KV head is
    replicated `kv_head_replicas = max(1, tp // num_kv_heads)` times across TP
    ranks before DCP shards sequences across replicas, giving
    `dcp_kv_heads = max(1, dcp // kv_head_replicas)` locally cached heads (with
    fractional ratios rounded via `ceil(num_kv_heads * dcp / tp)`).
    """
    if num_kv_heads <= 0:
        return 0
    effective_tp_ranks = max(1, tp)
    effective_dcp_ranks = max(1, dcp)
    if dcp_span == "tp_group":
        return min(
            num_kv_heads,
            max(1, ceil(num_kv_heads * effective_dcp_ranks / effective_tp_ranks)),
        )
    kv_split_tp = min(effective_dcp_ranks, effective_tp_ranks)
    return max(1, ceil(num_kv_heads / max(1, effective_tp_ranks // kv_split_tp)))


def local_sparse_index_heads(
    sparse_attn: SparseAttnSpec, effective_tp_ranks: int
) -> int:
    """Return local sparse-indexer head count per rank for `sparse_attn`."""
    if sparse_attn.kind == "qsa":
        return sparse_attn.index_heads
    return ceil(sparse_attn.index_heads / max(1, effective_tp_ranks))


def synthesize_homogeneous_owners(
    sparse_attn: SparseAttnSpec, profile: ModelProfile, num_attn_layers: int
) -> tuple[tuple[SparseCacheOwner, ...], tuple[SparseCacheOwner, ...]]:
    """Return `(kv_owners, index_owners)` for explicit or homogeneous QSA/MSA specs."""
    has_active_indexer = sparse_attn.index_heads > 0 and sparse_attn.index_dim > 0
    if sparse_attn.kv_owners or sparse_attn.index_owners:
        return (
            sparse_attn.kv_owners,
            sparse_attn.index_owners if has_active_indexer else (),
        )
    if sparse_attn.kind not in ("qsa", "msa"):
        return (), ()
    # Homogeneous MSA caches store 128-token blocks aligned to HBM cachelines.
    kv_rec_tokens = float(ATTN_TILE_TOKENS) if sparse_attn.kind == "msa" else 1.0
    kv_rec_elems = (
        (ATTN_TILE_TOKENS if sparse_attn.kind == "msa" else 1) * 2 * profile.head_dim
    )
    kv_owners = tuple(
        SparseCacheOwner(
            layer_idx,
            kv_rec_tokens,
            kv_rec_elems,
            None,
            0.0,
            "kv_head_group",
            (layer_idx,),
        )
        for layer_idx in range(num_attn_layers)
    )
    if not has_active_indexer:
        return kv_owners, ()
    ratio = (
        float(max(1, sparse_attn.index_compress_ratio))
        if sparse_attn.kind == "qsa"
        else 1.0
    )
    record_elem_bytes = float(FP32_BYTES) if sparse_attn.kind == "qsa" else None
    index_owners = tuple(
        SparseCacheOwner(
            layer_idx,
            ratio,
            sparse_attn.index_kv_heads * sparse_attn.index_dim,
            record_elem_bytes,
            0.0,
            "per_rank",
            (layer_idx,),
        )
        for layer_idx in range(num_attn_layers)
    )
    return kv_owners, index_owners


def effective_host_table_hbm_resident(
    table: HostTableBreakSpec, workload: WorkloadSpec
) -> bool:
    """Return whether `table` is HBM-resident after applying workload overrides."""
    for name, is_hbm in workload.effective_host_table_hbm_overrides:
        if name == table.name:
            return is_hbm
    return table.hbm_resident


def active_fusion_break_layers(
    profile: ModelProfile, workload: WorkloadSpec
) -> tuple[int, ...]:
    """Return sorted 0-based layer indices that force fusion-break boundaries."""
    breaks: set[int] = set()
    for table in profile.host_tables:
        if not effective_host_table_hbm_resident(table, workload):
            for layer_idx in table.layers:
                if 0 < layer_idx < profile.num_layers:
                    breaks.add(layer_idx)
    if (
        workload.effective_execution == "ced"
        and profile.ced_boundary > 0
        and workload.phase in ("prefill", "mixed")
        and 0 < profile.ced_boundary < profile.num_layers
    ):
        breaks.add(profile.ced_boundary)
    return tuple(sorted(breaks))


def fusion_break_layer_groups(
    num_layers: int, break_layers: tuple[int, ...]
) -> tuple[int, ...]:
    """Partition `num_layers` at sorted `break_layers` into contiguous group sizes."""
    if not break_layers or num_layers <= 1:
        return ()
    valid_cuts = sorted(
        {layer_idx for layer_idx in break_layers if 0 < layer_idx < num_layers}
    )
    if not valid_cuts:
        return ()
    bounds = (0, *valid_cuts, num_layers)
    return tuple(high_bound - low_bound for low_bound, high_bound in pairwise(bounds))


def layer_groups_cross_fusion_breaks(
    layer_groups: tuple[int, ...], break_layers: tuple[int, ...]
) -> bool:
    """Return whether any contiguous layer group spans across a fusion break."""
    if not layer_groups or not break_layers:
        return False
    cursor = 0
    for size in layer_groups:
        next_cursor = cursor + size
        if any(cursor < break_layer < next_cursor for break_layer in break_layers):
            return True
        cursor = next_cursor
    return False


def stage_layer_cuts(num_layers: int, pp: int) -> tuple[int, ...]:
    """Return 0-based internal layer cut indices separating `pp` stages."""
    stages = max(1, pp)
    if stages <= 1 or num_layers <= 1:
        return ()
    base, rem = divmod(num_layers, stages)
    cuts: list[int] = []
    cursor = 0
    for stage_idx in range(stages - 1):
        cursor += base + (1 if stage_idx < rem else 0)
        if 0 < cursor < num_layers:
            cuts.append(cursor)
    return tuple(cuts)


def layer_groups_cross_pp_stages(
    layer_groups: tuple[int, ...], num_layers: int, pp: int
) -> bool:
    """Return whether `layer_groups` spans across any PP stage boundary."""
    cuts = stage_layer_cuts(num_layers, pp)
    return bool(cuts) and layer_groups_cross_fusion_breaks(layer_groups, cuts)


def active_layer_groups(
    profile: ModelProfile,
    workload: WorkloadSpec,
    break_layers: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], bool]:
    """Return `(layer_groups, is_explicit_or_break)` for break checks and layout."""
    if workload.layer_groups:
        return workload.layer_groups, True
    pipeline_stages = max(1, workload.pp)
    base, rem = divmod(profile.num_layers, pipeline_stages)
    stage_sizes = [
        base + (1 if stage_idx < rem else 0) for stage_idx in range(pipeline_stages)
    ]
    layers_local = max(stage_sizes, default=0)
    if 0 < workload.segment_layers < layers_local:
        segment_sizes: list[int] = []
        for stage_size in stage_sizes:
            stage_remaining = stage_size
            while stage_remaining > 0:
                segment_size = min(workload.segment_layers, stage_remaining)
                segment_sizes.append(segment_size)
                stage_remaining -= segment_size
        return tuple(segment_sizes), False
    stage_cuts = stage_layer_cuts(profile.num_layers, pipeline_stages)
    breaks = (
        active_fusion_break_layers(profile, workload)
        if break_layers is None
        else break_layers
    )
    valid_breaks = tuple(b for b in breaks if 0 < b < profile.num_layers)
    all_cuts = tuple(sorted(set(stage_cuts) | set(valid_breaks)))
    if not all_cuts:
        return (), False
    groups = fusion_break_layer_groups(profile.num_layers, all_cuts)
    return groups, bool(valid_breaks)


def _dcp_divides_mesh(
    profile: ModelProfile, effective_tp_ranks: int, dcp: int, pcp: int
) -> bool:
    """Return whether `dcp` satisfies the profile's `dcp_span` divisibility rule."""
    if profile.dcp_span == "tp_group":
        if effective_tp_ranks % dcp != 0:
            return False
        if profile.num_kv_heads > 0:
            replicas = max(1, effective_tp_ranks // profile.num_kv_heads)
            return replicas % dcp == 0 or dcp % replicas == 0
        return True
    return (effective_tp_ranks * pcp) % dcp == 0


def _attention_vmem_bytes(
    profile: ModelProfile, tp_ranks: int, dcp: int, kv_split: int
) -> tuple[int, int]:
    """Return `(attn_scratch_bytes, shared_indexer_spine_bytes)` per active token."""
    has_dsa = has_dsa_profile(profile)
    indexer_indices_bytes = (
        WORD_ALIGN_BYTES * ceil(profile.index_topk / kv_split) if has_dsa else 0
    )
    shared_spine = (
        indexer_indices_bytes
        if has_dsa and 0 < profile.num_indexer_layers < profile.num_attention_layers
        else 0
    )
    local_attn_heads = max(1, ceil(profile.num_attention_heads / tp_ranks))
    if profile.kv_lora_rank > 0:
        attn_bytes = 2 * (
            profile.q_lora_rank + profile.kv_lora_rank + profile.qk_rope_head_dim
        ) + 6 * (local_attn_heads * profile.head_dim)
    else:
        local_kv_heads = wide_dcp_kv_heads_per_rank(
            profile.num_kv_heads, tp_ranks, max(1, kv_split, dcp), profile.dcp_span
        )
        attn_bytes = 2 * (
            2 * local_attn_heads + 2 * local_kv_heads
        ) * profile.head_dim + (4 * local_attn_heads * profile.head_dim)
    if profile.o_lora_rank > 0:
        local_o_rank = max(1, ceil(profile.o_groups * profile.o_lora_rank / tp_ranks))
        attn_bytes += local_o_rank * BF16_BYTES
    if profile.sparse_attn is not None:
        sparse_attn = profile.sparse_attn
        kv_owners, index_owners = synthesize_homogeneous_owners(
            sparse_attn, profile, profile.num_attention_layers
        )
        if index_owners:
            local_index_heads = local_sparse_index_heads(sparse_attn, tp_ranks)
            index_kv_elem_bytes = (
                FP32_BYTES if sparse_attn.kind == "qsa" else BF16_BYTES
            )
            attn_bytes += (
                local_index_heads * sparse_attn.index_dim * BF16_BYTES
                + sparse_attn.index_kv_heads
                * sparse_attn.index_dim
                * index_kv_elem_bytes
            )
        if sparse_attn.select_tokens > 0 and kv_owners:
            attn_bytes += WORD_ALIGN_BYTES * ceil(sparse_attn.select_tokens / kv_split)
    normalized_kv_dtype = canonical_kv_dtype(profile.kv_dtype)
    if normalized_kv_dtype in KV_ONLY_DTYPES:
        # Two FP32 staging vectors (K and V) per token for dequant and rotation.
        attn_bytes += 2 * profile.head_dim * FP32_BYTES
    if has_dsa:
        query_gather_dim = dsa_query_gather_dim(profile)
        attn_bytes += (
            BF16_BYTES
            * (
                profile.index_n_heads * profile.index_head_dim
                + profile.index_head_dim
                + profile.index_n_heads
            )
            + (0 if shared_spine else indexer_indices_bytes)
            + (
                BF16_BYTES * (dcp - 1) * local_attn_heads * query_gather_dim
                if dcp > 1
                else 0
            )
        )
    return attn_bytes, shared_spine


def _moe_or_dense_vmem_bytes(
    profile: ModelProfile,
    workload: WorkloadSpec,
    tp_ranks: int,
    ep: int,
    *,
    moe_mode_override: MoEMode | None = None,
) -> int:
    """Return per-token MoE or dense FFN VMEM scratchpad bytes."""
    hidden = profile.hidden_size
    expert_hidden = profile.routed_expert_hidden_size or hidden
    if profile.num_moe_layers <= 0 or profile.num_experts <= 0:
        if profile.intermediate_size <= 0:
            return 0
        return 6 * hidden + 8 * ceil(profile.intermediate_size / tp_ranks)

    ep_tp = gcd(ep, tp_ranks)
    inter_local = ceil(profile.moe_intermediate_size / max(1, tp_ranks // ep_tp))
    shared_local = (
        ceil(profile.shared_expert_intermediate_size / tp_ranks)
        if profile.shared_expert_intermediate_size > 0
        else 0
    )
    router_bytes = 4 * profile.num_experts + 8 * profile.top_k
    active_moe_mode = moe_mode_override or workload.moe_mode
    if active_moe_mode in GROUPED_MOE_MODES:
        eff_top_k = min(profile.top_k, DOUBLE_BUFFER_SLOTS * ep) if ep > 1 else 1
        tile_bytes = (
            8 * expert_hidden
            + ceil(eff_top_k * (6 * expert_hidden + 8 * inter_local) / ep)
            + 8 * shared_local
        )
    else:
        tile_bytes = 16 * expert_hidden + 8 * (inter_local + shared_local)
    if workload.vmem_alias:
        return max(router_bytes + 2 * expert_hidden, tile_bytes)
    return router_bytes + tile_bytes


def compute_per_token_vmem_bytes(
    profile: ModelProfile,
    workload: WorkloadSpec,
    *,
    moe_mode_override: MoEMode | None = None,
) -> dict[str, int]:
    """Compute per-token live VMEM bytes from tensor lifetimes and sharding.

    Returns:
        Mapping of VMEM lifetime component byte counts per active token.
    """
    mesh = resolve_effective_mesh(workload)
    tp_ranks = mesh.eff_tp
    ep = mesh.ep
    dcp = mesh.eff_dcp
    kv_split = mesh.eff_kv_split
    attn_bytes, shared_spine = _attention_vmem_bytes(profile, tp_ranks, dcp, kv_split)
    hyper_connection = profile.hyper_connection
    streams = effective_residual_streams(profile)
    hyper_connection_scratch_bytes = (
        (
            # Two BF16 low-rank dynamic pre/post projection buffers per token.
            2 * hyper_connection.lowrank_dim * BF16_BYTES
            if hyper_connection.kind == "lowrank"
            # Four FP32 (streams, streams) double-buffered Sinkhorn scratch tiles.
            else 4 * streams * streams * FP32_BYTES
        )
        if hyper_connection is not None
        else 0
    )
    residual_bytes = (
        (4 * streams + 2) * profile.hidden_size
        + (6 * profile.hidden_size if tp_ranks > 1 else 0)
        + shared_spine
        + hyper_connection_scratch_bytes
    )
    if profile.num_linear_layers > 0 and profile.linear_value_heads > 0:
        local_key_heads = max(1, ceil(profile.linear_key_heads / tp_ranks))
        local_val_heads = max(1, ceil(profile.linear_value_heads / tp_ranks))
        linear_bytes = 2 * (
            2 * local_key_heads * profile.linear_key_dim
            + 2 * local_val_heads * profile.linear_value_dim
        ) + 4 * (local_val_heads * profile.linear_value_dim)
    else:
        linear_bytes = 0
    moe_bytes = _moe_or_dense_vmem_bytes(
        profile, workload, tp_ranks, ep, moe_mode_override=moe_mode_override
    )
    per_op_bytes = (
        max(attn_bytes, linear_bytes, moe_bytes)
        if workload.vmem_alias
        else (attn_bytes + linear_bytes + moe_bytes)
    )
    total_bytes = residual_bytes + per_op_bytes
    return {
        "residual_buffer_bytes": residual_bytes,
        "attn_scratch_bytes": attn_bytes,
        "linear_attn_scratch_bytes": linear_bytes,
        "moe_scratch_bytes": moe_bytes,
        "total_per_token_bytes": total_bytes,
    }


def is_slice_topology_supported(slice_cores: int, chip_spec: ChipSpec) -> bool:
    """Return True when slice_cores matches a built-in torus or valid multi-slice.

    Returns:
        Boolean indicating whether the slice topology is physically supported.
    """
    if (
        slice_cores < chip_spec.min_slice_cores
        or (slice_cores & (slice_cores - 1)) != 0
    ):
        return False
    if not chip_spec.topologies:
        return True
    max_topo = max(chip_spec.topologies)
    return slice_cores in chip_spec.topologies or (
        slice_cores > max_topo and slice_cores % chip_spec.min_slice_cores == 0
    )


def _scalar_range_issues(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None,
) -> list[tuple[str, str]]:
    """Collect scalar range, buffer count, and VMEM budget violations."""
    issues: list[tuple[str, str]] = []
    pos_fields = (
        profile.num_layers,
        profile.hidden_size,
        profile.num_attention_heads,
        profile.head_dim,
        profile.o_groups,
        workload.batch,
        workload.tp,
        workload.pp,
        workload.dp,
        workload.ep,
        workload.kv_split,
        workload.dcp,
        workload.pcp,
        workload.isl,
    )
    nonneg_fields = (
        profile.num_attention_layers,
        profile.num_linear_layers,
        profile.num_moe_layers,
        workload.osl,
        workload.context,
        workload.spec_tokens,
        workload.chunk_size,
        profile.kv_lora_rank,
        workload.microbatches,
        workload.segment_layers,
        profile.q_lora_rank,
        profile.o_lora_rank,
        profile.qk_rope_head_dim,
        profile.qk_nope_head_dim,
        0 if profile.expert_weight_block_k is None else profile.expert_weight_block_k,
        profile.ced_boundary,
        workload.max_rows_per_call,
        workload.latent_proj_tp,
    )
    if min(*pos_fields) < 1 or min(*nonneg_fields) < 0 or workload.op_overhead_us < 0.0:
        return [("invalid_dimensions", "Dimensions and parallelism must be >= 1")]
    if (
        profile.sparse_attn is not None
        and profile.sparse_attn.kind in ("qsa", "msa")
        and profile.ced_boundary > 0
    ):
        issues.append(
            (
                "ced_incompatible_with_sparse_kind",
                f"ced_boundary > 0 is not supported for sparse_attn "
                f"kind={profile.sparse_attn.kind!r}",
            )
        )
    if (
        profile.sparse_attn is not None
        and profile.sparse_attn.kind == "csa"
        and not (
            profile.sparse_attn.kv_owners or profile.sparse_attn.has_separate_window
        )
    ):
        issues.append(
            (
                "csa_missing_kv_owners_or_window",
                "sparse_attn kind='csa' requires kv_owners or a sliding window",
            )
        )
    if workload.dma_buffers not in VALID_DMA_BUFFERS:
        issues.append(
            (
                "invalid_dma_buffers",
                f"dma_buffers must be 2 or 3, got {workload.dma_buffers!r}",
            )
        )
    if not math.isfinite(workload.hbm_utilization_cap) or not (
        0.0 < workload.hbm_utilization_cap <= 1.0
    ):
        issues.append(
            (
                "invalid_hbm_utilization_cap",
                "hbm_utilization_cap must be in (0, 1], "
                f"got {workload.hbm_utilization_cap!r}",
            )
        )
    if workload.vmem_budget_mib is not None and workload.vmem_budget_mib < MIN_VMEM_MIB:
        issues.append(
            ("invalid_vmem_budget", f"vmem_budget_mib must be >= {MIN_VMEM_MIB}")
        )
    if chip_spec is not None and workload.vmem_budget_mib is not None:
        max_usable_mib = chip_spec.vmem_usable_bytes / (1 << 20)
        if workload.vmem_budget_mib > max_usable_mib:
            phys_mib = chip_spec.vmem_capacity_bytes / (1 << 20)
            issues.append(
                (
                    "vmem_budget_exceeds_chip",
                    f"vmem_budget_mib ({workload.vmem_budget_mib}) exceeds usable VMEM "
                    f"ceiling ({max_usable_mib:.1f} MiB usable out of "
                    f"{phys_mib:.1f} MiB physical) on chip {chip_spec.name!r}",
                )
            )
    if not math.isfinite(workload.prefix_hit_rate) or not (
        0.0 <= workload.prefix_hit_rate < 1.0
    ):
        issues.append(
            ("invalid_prefix_hit_rate", "Invalid parallelism, layers, or dtype")
        )
    if workload.tiles is not None and workload.tiles.vmem_mib < MIN_VMEM_MIB:
        issues.append(
            ("invalid_tiles_vmem_mib", "Invalid parallelism, layers, or dtype")
        )
    return issues


def _workload_coupling_issues(
    profile: ModelProfile,
    workload: WorkloadSpec,
) -> list[tuple[str, str]]:
    """Collect batch, kv_split, verify row-limit, and shorthand coupling errors."""
    issues: list[tuple[str, str]] = []
    if workload.batch < workload.dp or workload.batch % workload.dp != 0:
        issues.append(
            (
                "batch_not_divisible_by_dp",
                f"batch ({workload.batch}) must be >= dp ({workload.dp}) "
                "and divisible by dp",
            )
        )
    if workload.kv_split > 1 and profile.num_kv_heads == 0:
        issues.append(
            (
                "kv_split_without_kv_heads",
                "kv_split > 1 is invalid when model has zero KV heads",
            )
        )
    if workload.dcp > 1 and workload.kv_split > 1 and workload.kv_split != workload.dcp:
        issues.append(
            (
                "dcp_kv_split_mismatch",
                f"kv_split ({workload.kv_split}) must match dcp ({workload.dcp}) "
                "when both > 1",
            )
        )
    if workload.moe_mode == "dense_mlp" and profile.num_moe_layers > 0:
        issues.append(
            (
                "dense_mlp_on_moe_model",
                "moe_mode='dense_mlp' is invalid when model has MoE layers",
            )
        )
    if workload.phase == "verify" and workload.spec_tokens < 1:
        issues.append(
            (
                "verify_without_spec_tokens",
                f"phase='verify' requires spec_tokens >= 1, got {workload.spec_tokens}",
            )
        )
    verify_tokens = max(1, workload.spec_tokens) + 1
    if workload.phase == "verify" and 0 < workload.max_rows_per_call < verify_tokens:
        issues.append(
            (
                "row_limit_below_request",
                f"max_rows_per_call ({workload.max_rows_per_call}) is below one verify "
                f"request ({verify_tokens} rows)",
            )
        )
    if workload.tp == 1 and workload.dcp > 1 and effective_pcp(workload) > 1:
        issues.append(
            (
                "dcp_with_pcp_requires_explicit_tp",
                "tp=1 shorthand with dcp > 1 is invalid when pcp > 1",
            )
        )
    return issues


def _layer_and_dtype_issues(
    profile: ModelProfile,
    workload: WorkloadSpec,
) -> list[tuple[str, str]]:
    """Collect layer-partition, dtype, KV page-size, and MLA KV errors."""
    issues: list[tuple[str, str]] = []
    kv_dtype = canonical_kv_dtype(profile.kv_dtype)
    non_kv_dtypes = tuple(
        dtype_name.lower()
        for dtype_name in (
            profile.weight_dtype,
            profile.expert_dtype or profile.weight_dtype,
            profile.state_dtype,
            *((profile.act_dtype,) if profile.act_dtype else ()),
            *((profile.expert_act_dtype,) if profile.expert_act_dtype else ()),
        )
    )
    layers_bad = (
        profile.num_attention_layers + profile.num_linear_layers > profile.num_layers
        or profile.num_moe_layers > profile.num_layers
        or (profile.num_layers > 0 and profile.ced_boundary >= profile.num_layers)
        or profile.dcp_span not in get_args(DcpSpan)
        or (
            bool(workload.layer_groups)
            and (
                sum(workload.layer_groups) != profile.num_layers
                or min(workload.layer_groups) < 1
            )
        )
    )
    invalid_dtypes = kv_dtype not in DTYPE_BYTES or any(
        dtype_name not in DTYPE_BYTES or dtype_name in KV_ONLY_DTYPES
        for dtype_name in non_kv_dtypes
    )
    if invalid_dtypes or layers_bad:
        issues.append(
            ("invalid_layers_or_dtype", "Invalid parallelism, layers, or dtype")
        )
    if (
        kv_dtype == "turboquant_4bit_nc"
        and workload.kv_page_size not in TURBOQUANT_SUPPORTED_PAGE_SIZES
    ):
        issues.append(
            (
                "unsupported_kv_page_size",
                "kv_dtype='turboquant_4bit_nc' requires kv_page_size in "
                f"{TURBOQUANT_SUPPORTED_PAGE_SIZES}, got {workload.kv_page_size}",
            )
        )
    if kv_dtype == "turboquant_4bit_nc" and (
        profile.head_dim < TURBOQUANT_MIN_HEAD_DIM
        or (profile.head_dim & (profile.head_dim - 1)) != 0
    ):
        issues.append(
            (
                "unsupported_kv_head_dim",
                "kv_dtype='turboquant_4bit_nc' requires power-of-two "
                f"head_dim >= {TURBOQUANT_MIN_HEAD_DIM}, got {profile.head_dim}",
            )
        )
    if kv_dtype in KV_ONLY_DTYPES and profile.kv_lora_rank > 0:
        issues.append(
            (
                "unsupported_mla_kv_dtype",
                f"kv_dtype='{kv_dtype}' does not support MLA "
                f"(kv_lora_rank={profile.kv_lora_rank})",
            )
        )
    return issues


def ced_decoder_rows_for_layer(
    profile: ModelProfile, layer_idx: int, uncached_isl: int
) -> int:
    """Return per-request prompt rows needed by post-CED layer `layer_idx`."""
    sparse = profile.sparse_attn
    if sparse is None or layer_idx < profile.ced_boundary:
        return uncached_isl
    has_window = sparse.window_tokens > 0 and (
        not sparse.window_layers or layer_idx in sparse.window_layers
    )
    if has_window:
        return min(sparse.window_tokens, uncached_isl)
    if sparse.kind == "csa" and sparse.kv_owners:
        if any(owner.layer == layer_idx for owner in sparse.kv_owners):
            return uncached_isl
        return 1
    return uncached_isl


def ced_has_potential_row_reduction(profile: ModelProfile) -> bool:
    """Return whether `profile` has at least one post-CED row-reducing layer."""
    if profile.ced_boundary <= 0:
        return False
    if profile.sparse_attn is not None and profile.sparse_attn.kind in ("qsa", "msa"):
        return False
    probe_isl = max(
        2,
        (profile.sparse_attn.window_tokens + 1)
        if profile.sparse_attn is not None
        else 2,
    )
    return any(
        ced_decoder_rows_for_layer(profile, layer_idx, probe_isl) < probe_isl
        for layer_idx in range(profile.ced_boundary, profile.num_layers)
    )


def _execution_and_host_table_issues(
    profile: ModelProfile,
    workload: WorkloadSpec,
) -> list[tuple[str, str]]:
    """Collect CED execution compatibility and host-table override name errors."""
    issues: list[tuple[str, str]] = []
    if workload.effective_execution == "ced":
        if effective_pcp(workload) > 1:
            issues.append(
                (
                    "ced_incompatible_with_pcp",
                    "execution='ced' does not support pcp > 1",
                )
            )
        if not ced_has_potential_row_reduction(profile):
            issues.append(
                (
                    "ced_without_row_reduction",
                    f"execution='ced' yields zero CED savings on {profile.name!r} "
                    f"(ced_boundary={profile.ced_boundary})",
                )
            )
    known_tables = {table.name for table in profile.host_tables}
    unknown_tables = [
        name
        for name, _ in workload.effective_host_table_hbm_overrides
        if name not in known_tables
    ]
    if unknown_tables:
        issues.append(
            (
                "unknown_host_table",
                f"Unknown host table override(s): {', '.join(unknown_tables)}",
            )
        )
    empty_offload_tables = [
        table.name
        for table in profile.host_tables
        if not table.layers and not effective_host_table_hbm_resident(table, workload)
    ]
    if empty_offload_tables:
        issues.append(
            (
                "empty_host_table_offload_layers",
                "Host-table offload requires non-empty layers for table(s): "
                f"{', '.join(empty_offload_tables)}",
            )
        )
    return issues


def _coupling_and_layer_issues(
    profile: ModelProfile,
    workload: WorkloadSpec,
) -> list[tuple[str, str]]:
    """Collect batch coupling, parallel shorthand, layer group, and dtype errors."""
    return [
        *_workload_coupling_issues(profile, workload),
        *_layer_and_dtype_issues(profile, workload),
        *_execution_and_host_table_issues(profile, workload),
    ]


def _scalar_and_coupling_issues(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None,
) -> list[tuple[str, str]]:
    """Collect hard scalar, budget, coupling, layer, and dtype validation issues."""
    issues = _scalar_range_issues(profile, workload, chip_spec)
    if issues and issues[0][0] == "invalid_dimensions":
        return issues
    issues.extend(_coupling_and_layer_issues(profile, workload))
    return issues


def _topology_issue_pairs(
    tp_ranks: int,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None,
) -> list[tuple[str, bool]]:
    """Collect `(reason_tag, is_hard_error)` pairs for rank powers and slice shape."""
    pairs: list[tuple[str, bool]] = []
    if tp_ranks < 1 or (tp_ranks & (tp_ranks - 1)) != 0:
        pairs.append(("tp_not_power_of_two", True))
    if workload.dp < 1 or (workload.dp & (workload.dp - 1)) != 0:
        pairs.append(("dp_not_power_of_two", True))
    if workload.pcp < 1 or (workload.pcp & (workload.pcp - 1)) != 0:
        pairs.append(("pcp_not_power_of_two", True))
    if chip_spec is not None and not is_slice_topology_supported(
        tp_ranks * workload.dp * workload.pp * effective_pcp(workload), chip_spec
    ):
        pairs.append(("slice_topology_unsupported", False))
    return pairs


def _head_issue_pairs(
    profile: ModelProfile, workload: WorkloadSpec, tp_ranks: int
) -> list[tuple[str, bool]]:
    """Collect `(reason_tag, is_hard_error)` pairs for attention/linear head splits."""
    pairs: list[tuple[str, bool]] = []
    if tp_ranks > 0 and profile.num_attention_heads % tp_ranks != 0:
        pairs.append(("attn_heads_not_divisible_by_tp", False))
    mesh = resolve_effective_mesh(workload)
    kv_split = mesh.eff_kv_split
    kv_tp = max(1, tp_ranks // kv_split)
    if (workload.kv_split > 1 and tp_ranks % workload.kv_split != 0) or (
        tp_ranks * mesh.eff_pcp
    ) % kv_split != 0:
        pairs.append(("kv_heads_not_divisible_by_tp", True))
    elif (profile.num_kv_heads == 0 and workload.kv_split > 1) or (
        profile.num_kv_heads > 0
        and profile.num_kv_heads % kv_tp != 0
        and kv_tp % profile.num_kv_heads != 0
    ):
        pairs.append(("kv_heads_not_divisible_by_tp", False))
    if profile.num_linear_layers > 0:
        if (
            profile.linear_value_heads > 0
            and profile.linear_value_heads % tp_ranks != 0
        ):
            pairs.append(("linear_v_heads_not_divisible_by_tp", False))
        if (
            profile.linear_key_heads > 0
            and profile.linear_key_heads % tp_ranks != 0
            and tp_ranks % profile.linear_key_heads != 0
        ):
            pairs.append(("linear_k_heads_not_divisible_by_tp", False))
    return pairs


def _mesh_issue_pairs(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None,
) -> list[tuple[str, bool]]:
    """Collect `(reason_tag, is_hard_error)` pairs for sharding and topology."""
    tp_ranks = effective_tp(workload)
    pcp_ranks = effective_pcp(workload)
    pairs = _topology_issue_pairs(tp_ranks, workload, chip_spec)
    pairs.extend(_head_issue_pairs(profile, workload, tp_ranks))
    if not _dcp_divides_mesh(profile, tp_ranks, max(1, workload.dcp), pcp_ranks):
        pairs.append(("dcp_not_dividing_tp", True))
    mesh = resolve_effective_mesh(workload, chip_spec)
    if (
        profile.sparse_attn is not None
        and profile.sparse_attn.kind == "csa"
        and (mesh.eff_dcp > 1 or mesh.eff_kv_split > 1)
    ):
        pairs.append(("csa_dcp_unsupported", True))
    if profile.num_experts > 0 and (
        profile.num_experts % max(1, workload.ep) != 0
        or not (1 <= profile.top_k <= profile.num_experts)
    ):
        pairs.append(("experts_not_divisible_by_ep", True))
    if profile.num_experts == 0 and profile.top_k != 0:
        pairs.append(("experts_not_divisible_by_ep", True))
    if (tp_ranks * workload.dp * pcp_ranks) % max(1, workload.ep) != 0:
        pairs.append(("ep_exceeds_slice_ranks", True))
    if workload.pp > profile.num_layers:
        pairs.append(("pp_exceeds_layers", True))
    return pairs


def _mesh_divisibility_reasons(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None = None,
) -> list[str]:
    """Return non-raising sharding divisibility and topology violation codes."""
    return [tag for tag, _ in _mesh_issue_pairs(profile, workload, chip_spec)]


def collect_validation_reasons(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None = None,
) -> tuple[list[str], bool]:
    """Collect unified validation reason tags and whether any hard error failed."""
    scalar_issues = _scalar_and_coupling_issues(profile, workload, chip_spec)
    reasons = [tag for tag, _ in scalar_issues]
    has_hard = bool(scalar_issues)
    if "invalid_dimensions" in reasons:
        return reasons, True
    for tag, hard in _mesh_issue_pairs(profile, workload, chip_spec):
        if tag not in reasons:
            reasons.append(tag)
        has_hard = has_hard or hard
    return reasons, has_hard


def validate_advise_inputs(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None = None,
) -> None:
    """Validate ModelProfile and WorkloadSpec field ranges and physical constraints.

    Raises:
        MegakernelConfigError: If any scalar bound, coupling, layer, or dtype fails.
    """
    scalar_issues = _scalar_and_coupling_issues(profile, workload, chip_spec)
    if scalar_issues:
        raise errors.MegakernelConfigError(scalar_issues[0][1])
    for tag, hard in _mesh_issue_pairs(profile, workload, chip_spec):
        if hard:
            msg = f"Invalid parallelism, layers, or dtype ({tag})"
            raise errors.MegakernelConfigError(msg)


def exceeds_default_buckets(workload: WorkloadSpec, rows_per_call: int) -> bool:
    """Return whether one call is larger than the core's default row buckets.

    Returns:
        True when `rows_per_call` exceeds the phase's default compiled bucket top.
    """
    tops = {
        "decode": CORE_LIMITS.default_decode_bucket_top,
        "verify": CORE_LIMITS.default_verify_bucket_top,
    }
    return rows_per_call > tops.get(workload.phase, rows_per_call)


def evaluate_core_legality(
    scope: FusionScope,
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
    legality_ctx: CoreLegalityContext,
) -> tuple[SupportStatus, tuple[str, ...]]:
    """Evaluate hardware and core-limit legality without runtime declarations.

    Returns:
        `(support_status, blockers)` classification across the 3 support states.
    """
    if scope == "per_op" or workload.batch <= 0:
        return ("baseline", ())
    families = [
        family
        for family in profile.layer_families
        if family not in STRUCTURAL_LAYER_TAGS
    ]
    family_gap = any(
        family in SUPPORTED_ONCHIP_FAMILIES and family not in CORE_MODULE_FAMILIES
        for family in families
    )
    dtype_gap = any(
        dtype.lower() not in CORE_SUPPORTED_DTYPES
        for dtype in (
            profile.weight_dtype,
            profile.expert_dtype or profile.weight_dtype,
            *((profile.expert_act_dtype,) if profile.expert_act_dtype else ()),
        )
    )
    normalized_kv_dtype = canonical_kv_dtype(profile.kv_dtype)
    cache_dtype_gap = (
        profile.num_attention_layers > 0
        and normalized_kv_dtype not in CORE_SUPPORTED_KV_DTYPES
    ) or (
        profile.num_linear_layers > 0
        and profile.state_dtype.strip().lower() not in CORE_SUPPORTED_STATE_DTYPES
    )
    planner_bad = (
        bool(legality_ctx.plan_error)
        or not profile.is_periodic
        or profile.ar_slots_per_layer > CORE_LIMITS.max_ar_slots_per_layer
    )
    breaks = active_fusion_break_layers(profile, workload)
    effective_groups, _ = active_layer_groups(profile, workload, breaks)
    has_active_break = (scope == "whole_step" and bool(breaks)) or (
        scope == "layer_group"
        and bool(breaks)
        and layer_groups_cross_fusion_breaks(effective_groups, breaks)
    )
    checks = (
        (scope in ("single_layer", "layer_group"), "scope_without_core_counterpart"),
        (
            legality_ctx.active_tokens > CORE_LIMITS.max_batch_rows,
            "rows_exceed_core_max_batch_rows",
        ),
        (
            legality_ctx.eff_tp not in CORE_LIMITS.verified_ranks,
            "rank_count_outside_core_grid",
        ),
        (
            CHIP_KIND_MAP.get(chip_spec.name.lower()) not in CORE_LIMITS.chip_kinds,
            "chip_without_core_budget",
        ),
        (workload.pp > 1, "pipeline_parallel_not_in_core"),
        (effective_pcp(workload) > 1, "context_parallel_not_in_core"),
        (workload.phase not in FUSED_ELIGIBLE_PHASES, "phase_not_in_core"),
        (legality_ctx.ep_dp > 1, "all_to_all_not_in_core"),
        (family_gap, "family_not_in_core"),
        (has_active_break, "fusion_break"),
        (dtype_gap, "dtype_not_in_core"),
        (cache_dtype_gap, "kv_or_state_dtype_not_in_core"),
        (planner_bad, "planner_rejected"),
        (
            scope == "whole_step"
            and workload.max_rows_per_call == 0
            and exceeds_default_buckets(workload, legality_ctx.active_tokens),
            "row_limit_not_stated",
        ),
    )
    blockers = tuple(tag for cond, tag in checks if cond)
    if blockers:
        return ("outside_core_limits", blockers)
    return ("within_core_limits", ())


def _vmem_active_tokens(scope_context: _ScopeContext) -> int:
    """Return worst-case active token count governing VMEM scratchpad capacity."""
    if scope_context.active_tokens <= 0:
        return 0
    return (
        scope_context.vmem_active_tokens
        if scope_context.vmem_active_tokens > 0
        else scope_context.active_tokens
    )


def _select_adaptive_ring(
    scope_context: _ScopeContext,
    workload: WorkloadSpec,
    fixed_non_ring_bytes: int,
    *,
    per_token_bytes: int | None = None,
) -> _AdaptiveRingChoice:
    """Select widest `(dense_slots, expert_slots)` fitting `active_tokens` in VMEM."""
    has_moe = scope_context.local_moe_layers > 0
    if workload.tiles is not None:
        ring_cfg: tuple[int, int, int, int] | None = (
            workload.tiles.nbd,
            workload.tiles.nbe,
            workload.tiles.bank,
            workload.tiles.ebank,
        )
    elif workload.ring_plan is not None:
        ring_plan = workload.ring_plan
        ring_cfg = (
            ring_plan.dense_slots,
            ring_plan.expert_slots,
            ring_plan.dense_slot_bytes,
            ring_plan.expert_slot_bytes,
        )
    else:
        ring_cfg = None
    if ring_cfg is not None:
        dense_slots, raw_expert_slots, dense_bank, expert_bank = ring_cfg
        expert_slots = raw_expert_slots if has_moe else 0
        ring_bytes = dense_slots * dense_bank + expert_slots * expert_bank
        return _AdaptiveRingChoice(dense_slots, expert_slots, ring_bytes, ring_bytes)
    min_dense_slots = workload.dma_buffers
    extra = min_dense_slots - DOUBLE_BUFFER_SLOTS
    max_dense_slots = CORE_LIMITS.dense_ring_slots + extra
    min_expert_slots = min_dense_slots if has_moe else 0
    max_expert_slots = (CORE_LIMITS.expert_ring_slots + extra) if has_moe else 0
    min_ring_bytes = (
        min_dense_slots * CORE_LIMITS.dense_slot_bytes
        + min_expert_slots * CORE_LIMITS.expert_slot_bytes
    )
    active_per_token_bytes = (
        scope_context.per_token_fused_bytes
        if per_token_bytes is None
        else per_token_bytes
    )
    vmem_tokens = _vmem_active_tokens(scope_context)
    avail = (
        scope_context.vmem_budget
        - fixed_non_ring_bytes
        - active_per_token_bytes * vmem_tokens
    )
    if avail < min_ring_bytes:
        return _AdaptiveRingChoice(
            min_dense_slots, min_expert_slots, min_ring_bytes, min_ring_bytes
        )
    best_key = (-1, -1, -1)
    best_choice = _AdaptiveRingChoice(
        min_dense_slots, min_expert_slots, min_ring_bytes, min_ring_bytes
    )
    for dense_slots in range(min_dense_slots, max_dense_slots + 1):
        for expert_slots in range(min_expert_slots, max_expert_slots + 1):
            ring_bytes = (
                dense_slots * CORE_LIMITS.dense_slot_bytes
                + expert_slots * CORE_LIMITS.expert_slot_bytes
            )
            if ring_bytes <= avail:
                balance = (
                    dense_slots - min_dense_slots
                    if not has_moe
                    else min(
                        dense_slots - min_dense_slots,
                        expert_slots - min_expert_slots,
                    )
                )
                cand_key = (ring_bytes, balance, dense_slots)
                if cand_key > best_key:
                    best_key = cand_key
                    best_choice = _AdaptiveRingChoice(
                        dense_slots, expert_slots, ring_bytes, min_ring_bytes
                    )
    return best_choice


def _per_op_vmem_budget(
    scope_context: _ScopeContext,
    profile: ModelProfile,
) -> _ScopeVmemBudget:
    """Compute static VMEM, activation bytes, and ops for `per_op` scope."""
    static_vmem_bytes = max(1 << 20, scope_context.single_layer_dense_staging_bytes)
    alpha = FP32_BYTES * profile.hidden_size
    per_op_ok = static_vmem_bytes + alpha <= scope_context.vmem_budget
    max_vmem_tokens = (
        (scope_context.vmem_budget - static_vmem_bytes) // alpha if per_op_ok else 0
    )
    vmem_tokens = _vmem_active_tokens(scope_context)
    pass_tokens = min(vmem_tokens, max_vmem_tokens) if per_op_ok else 0
    return _ScopeVmemBudget(
        static_vmem_bytes=static_vmem_bytes,
        min_static_vmem_bytes=static_vmem_bytes,
        act_bytes=(
            4.0
            * effective_residual_streams(profile)
            * scope_context.layers_local
            * scope_context.token_residual_bytes
            * scope_context.ced_token_scale
        ),
        ops_per_step=SUBLAYER_BOUNDARIES_PER_LAYER * scope_context.layers_local,
        max_vmem_tokens=max_vmem_tokens,
        num_vmem_splits=1,
        feasible=per_op_ok,
        reason="ok" if per_op_ok else "per_op_vmem_overflow",
        selected_dense_slots=0,
        selected_expert_slots=0,
        dynamic_vmem_bytes=alpha * pass_tokens,
    )


def _fused_scope_feasibility_reason(
    scope: FusionScope,
    scope_context: _ScopeContext,
    profile: ModelProfile,
    workload: WorkloadSpec,
) -> tuple[bool, str]:
    """Return `(feasible, reason)` for multi-layer and whole-step fusion scopes."""
    preset_groups = scope_context.num_layer_groups
    breaks = active_fusion_break_layers(profile, workload)
    effective_groups, _ = active_layer_groups(profile, workload, breaks)
    if (
        scope == "layer_group"
        and preset_groups == 0
        and workload.pp == 1
        and scope_context.num_segments == 1
    ):
        return (
            False,
            "No layer grouping: needs a model preset, pp > 1, or segment_layers",
        )
    if (
        scope == "layer_group"
        and workload.pp > 1
        and workload.layer_groups
        and layer_groups_cross_pp_stages(
            workload.layer_groups, profile.num_layers, workload.pp
        )
    ):
        return False, "Layer groups cross pipeline-parallel stage boundary"
    if (
        scope == "layer_group"
        and breaks
        and layer_groups_cross_fusion_breaks(effective_groups, breaks)
    ):
        return False, "Layer groups cross active host-table or CED fusion break"
    if scope == "whole_step" and scope_context.no_whole_step:
        reason = scope_context.plan_error or (
            "Fusion break at host-table or CED boundary"
            if scope_context.has_fusion_break
            else "Bounded by layer groups, single layers, or unmodeled layer family"
        )
        return False, reason
    return True, "ok"


def _scope_vmem_and_ops(
    scope: FusionScope,
    scope_context: _ScopeContext,
    profile: ModelProfile,
    workload: WorkloadSpec,
) -> _ScopeVmemBudget:
    """Compute static VMEM, activation HBM bytes, ops, splits, and ring slots."""
    if scope == "per_op":
        return _per_op_vmem_budget(scope_context, profile)

    feasible, reason = _fused_scope_feasibility_reason(
        scope, scope_context, profile, workload
    )
    preset_groups = scope_context.num_layer_groups
    if (
        workload.moe_mode_explicit
        and workload.moe_mode == "grouped_in_hbm"
        and scope_context.local_moe_layers > 0
        and scope in MULTI_LAYER_FUSED_SCOPES
    ):
        feasible = False
        reason = "moe_call_boundary"

    scratch_op_bytes = (
        max(
            scope_context.gqa_scratch,
            scope_context.gdn_scratch,
            scope_context.ffn_scratch,
        )
        if workload.vmem_alias
        else (
            scope_context.gqa_scratch
            + scope_context.gdn_scratch
            + scope_context.ffn_scratch
        )
    )
    per_token_bytes = scope_per_token_vmem_bytes(scope, scope_context, workload)
    is_single_layer = scope == "single_layer"
    if is_single_layer or (scope == "layer_group" and bool(preset_groups)):
        dense_slots = workload.dma_buffers
        expert_slots = workload.dma_buffers if scope_context.local_moe_layers > 0 else 0
        expert_staging = (
            scope_context.single_layer_expert_staging_bytes
            if scope_context.local_moe_layers > 0
            else 0
        )
        static_vmem_bytes = (
            scope_context.single_layer_dense_staging_bytes
            + expert_staging
            + scratch_op_bytes
        )
        min_static_bytes = static_vmem_bytes
    else:
        arena_reserve = ARENA_ALIGN_RESERVE_BYTES if workload.vmem_fit_headroom else 0
        ring_choice = _select_adaptive_ring(
            scope_context,
            workload,
            scratch_op_bytes + arena_reserve,
            per_token_bytes=per_token_bytes,
        )
        dense_slots = ring_choice.dense_slots
        expert_slots = ring_choice.expert_slots
        static_vmem_bytes = ring_choice.ring_bytes + scratch_op_bytes + arena_reserve
        min_static_bytes = ring_choice.min_ring_bytes + scratch_op_bytes + arena_reserve

    group_count = (
        (preset_groups or scope_context.num_segments) if scope == "layer_group" else 1
    )
    has_collectives = scope_context.eff_tp * workload.ep > 1 and (
        scope_context.local_attn_layers + scope_context.local_linear_layers > 0
    )
    if is_single_layer:
        ops_per_step = scope_context.layers_local
    elif scope == "layer_group" and preset_groups:
        ops_per_step = group_count
    else:
        ops_per_step = group_count * (3 if has_collectives else 1)
    max_vmem_tokens = (
        0
        if min_static_bytes + per_token_bytes > scope_context.vmem_budget
        else max(1, (scope_context.vmem_budget - min_static_bytes) // per_token_bytes)
    )
    if scope in MULTI_LAYER_FUSED_SCOPES and scope_context.single_call_rows:
        max_vmem_tokens = min(max_vmem_tokens, scope_context.single_call_rows)
    vmem_tokens = _vmem_active_tokens(scope_context)
    num_vmem_splits = (
        vmem_tokens if max_vmem_tokens == 0 else ceil(vmem_tokens / max_vmem_tokens)
    )
    if feasible and max_vmem_tokens <= 0:
        feasible, reason = False, "Weight buffers exceed VMEM"
    tile_tokens = ceil(vmem_tokens / max(1, num_vmem_splits))
    pass_tokens = 0 if max_vmem_tokens <= 0 else min(tile_tokens, max_vmem_tokens)
    act_bytes = (
        2.0
        * (scope_context.layers_local if is_single_layer else group_count)
        * scope_context.token_residual_bytes
        * effective_residual_streams(profile)
        * scope_context.ced_token_scale
    )
    return _ScopeVmemBudget(
        static_vmem_bytes=static_vmem_bytes,
        min_static_vmem_bytes=min_static_bytes,
        act_bytes=act_bytes,
        ops_per_step=ops_per_step,
        max_vmem_tokens=max_vmem_tokens,
        num_vmem_splits=num_vmem_splits,
        feasible=feasible,
        reason=reason,
        selected_dense_slots=dense_slots,
        selected_expert_slots=expert_slots,
        dynamic_vmem_bytes=per_token_bytes * pass_tokens,
    )

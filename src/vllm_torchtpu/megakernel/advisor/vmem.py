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

from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, gcd, log2
from typing import TYPE_CHECKING, Protocol, get_args

from ..core import errors
from .constants import (
    ARENA_ALIGN_RESERVE_BYTES,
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
    TURBOQUANT_MIN_HEAD_DIM,
    TURBOQUANT_SUPPORTED_PAGE_SIZES,
    VALID_ACT_DTYPES,
    WORD_ALIGN_BYTES,
    DcpSpan,
    canonical_kv_dtype,
)
from .models import SPARSE_ATTN_POLICIES, has_dsa_profile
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
    effective_dcp,
    effective_pcp,
    effective_tp,
    format_parallel_layout_label,
)

if TYPE_CHECKING:
    from ..core.exec_spec import Tiles
    from .chips import ChipSpec
    from .models import ModelProfile


class VmemScopeInputs(Protocol):
    """Structural interface decoupling `vmem` from concrete `roofline.ScopeContext`."""

    @property
    def eff_tp(self) -> int:
        """Effective TP."""

    @property
    def ep_dp(self) -> int:
        """EP DP group size."""

    @property
    def max_ici_cores(self) -> int:
        """Max ICI cores."""

    @property
    def per_token_fused_bytes_grouped(self) -> int:
        """Grouped VMEM bytes/tok."""

    @property
    def per_token_fused_bytes_masked(self) -> int:
        """Masked VMEM bytes/tok."""

    @property
    def per_token_fused_bytes(self) -> int:
        """Active VMEM bytes/tok."""

    @property
    def active_tokens(self) -> int:
        """Active tokens."""

    @property
    def vmem_budget(self) -> int:
        """VMEM budget bytes."""

    @property
    def local_moe_layers(self) -> int:
        """Local MoE layers."""

    @property
    def local_attn_layers(self) -> int:
        """Local attn layers."""

    @property
    def local_linear_layers(self) -> int:
        """Local linear layers."""

    @property
    def single_layer_dense_staging_bytes(self) -> int:
        """Dense staging bytes."""

    @property
    def single_layer_expert_staging_bytes(self) -> int:
        """Expert staging bytes."""

    @property
    def num_layer_groups(self) -> int:
        """Layer group count."""

    @property
    def num_segments(self) -> int:
        """Segment count."""

    @property
    def gqa_scratch(self) -> int:
        """Attn scratch bytes."""

    @property
    def gdn_scratch(self) -> int:
        """Linear scratch bytes."""

    @property
    def ffn_scratch(self) -> int:
        """FFN scratch bytes."""

    @property
    def layers_local(self) -> int:
        """Local layer count."""

    @property
    def token_residual_bytes(self) -> float:
        """Residual bytes."""

    @property
    def single_call_rows(self) -> int:
        """Max rows per call."""

    @property
    def plan_error(self) -> str:
        """Planner error."""

    @property
    def no_whole_step(self) -> bool:
        """No whole-step flag."""

    @property
    def ced_token_scale(self) -> float:
        """CED active-token scale."""

    @property
    def vmem_active_tokens(self) -> int:
        """Worst-case active tokens governing VMEM."""

    @property
    def ced_layer_scales(self) -> tuple[float, ...]:
        """Per-layer CED active-token scales for the active stage."""

    @property
    def layer_group_spans(self) -> tuple[tuple[int, int], ...]:
        """Stage-local `[start, end)` layer spans for `layer_group` boundaries."""


@dataclass(frozen=True, slots=True)
class _ValidationIssue:
    """Single structured validation issue carrying code, message, and severity."""

    code: str
    message: str
    hard: bool = True


def _invalid_issue(code: str, *, hard: bool = True) -> _ValidationIssue:
    """Build a uniform `_ValidationIssue` for parallelism, layer, or dtype errors."""
    return _ValidationIssue(
        code, f"Invalid parallelism, layers, or dtype ({code})", hard=hard
    )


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
class ScopeVmemBudget:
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
    return EffectiveMesh(
        eff_tp=eff_tp,
        eff_pcp=eff_pcp,
        eff_dcp=eff_dcp,
        eff_kv_split=max(1, workload.kv_split, eff_dcp),
        ep=ep,
        ep_dp=ep // gcd(ep, eff_tp),
        max_ici_cores=max_ici_slice_cores(chip_spec),
    )


def compute_step_token_counts(
    workload: WorkloadSpec, eff_pcp: int | None = None
) -> tuple[int, int, int, int, int, int, int]:
    """Return per-core request and step token breakdown."""
    pcp = effective_pcp(workload) if eff_pcp is None else max(1, eff_pcp)
    uncached_isl = max(1, round(workload.isl * (1.0 - workload.prefix_hit_rate)))
    batch_local = ceil(workload.batch / workload.dp)
    chunk_isl = workload.chunk_size or uncached_isl
    s_tok = workload.spec_tokens
    verify_tokens = (
        max(1, s_tok) + 1
        if workload.phase == "verify"
        else (s_tok + 1 if s_tok > 0 else 1)
    )
    pf_tok = (
        ceil(workload.chunk_size / pcp)
        if workload.chunk_size
        else ceil(
            batch_local * uncached_isl / max(1, (workload.microbatches or 1) * pcp)
        )
    )
    decode_tokens = (
        0
        if workload.phase == "prefill"
        else batch_local * (1 if workload.phase == "decode" else verify_tokens)
    )
    prefill_rows = (
        pf_tok
        if workload.phase == "prefill"
        else (ceil(chunk_isl / pcp) if workload.phase == "mixed" else 0)
    )
    return (
        uncached_isl,
        batch_local,
        chunk_isl,
        verify_tokens,
        decode_tokens,
        prefill_rows,
        decode_tokens + prefill_rows,
    )


def scope_per_token_vmem_bytes(
    scope: FusionScope,
    scope_context: VmemScopeInputs,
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
    return (
        scope_context.per_token_fused_bytes_grouped
        if active_mode in GROUPED_MOE_MODES
        else scope_context.per_token_fused_bytes_masked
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
    """Compute effective per-core VMEM budget in bytes after core headroom."""
    selected_ring = ring_plan or default_double_buffer_ring_plan()
    if vmem_budget_mib is not None:
        fit_base = int(vmem_budget_mib * (1 << 20))
    else:
        if tiles is not None:
            if tiles.vmem_mib <= 0:
                return 0
            limit_bytes = tiles.vmem_mib << 20
            headroom_bytes = CORE_LIMITS.fit_vmem_headroom_mib << 20
        elif chip_spec is not None:
            limit_bytes, headroom_bytes = (
                chip_spec.vmem_usable_bytes,
                chip_spec.vmem_fit_headroom_bytes,
            )
        else:
            limit_bytes, headroom_bytes = (
                DEFAULT_USABLE_VMEM_MIB << 20,
                CORE_LIMITS.fit_vmem_headroom_mib << 20,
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
    """Compute transfer time, latency, hop count, and volume for All-Reduce."""
    if effective_tp_ranks <= 1 or message_bytes <= 0.0:
        return _AllReduceTransferCost(0.0, 0.0, 0, 0.0)
    nominal = 2.0 * (effective_tp_ranks - 1) / effective_tp_ranks * message_bytes
    hops = round(log2(effective_tp_ranks))
    coll_lat = (
        chip_spec.collective_latency_s
        if collective_latency_s is None
        else collective_latency_s
    )
    return _AllReduceTransferCost(
        transfer_time_s=nominal / chip_spec.ici_link_bw_bytes_per_s,
        base_latency_s=hops * coll_lat,
        hop_count=hops,
        nominal_volume_bytes=nominal,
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
    if SPARSE_ATTN_POLICIES[sparse_attn.kind].replicates_index_heads:
        return sparse_attn.index_heads
    return ceil(sparse_attn.index_heads / max(1, effective_tp_ranks))


def local_sparse_index_scoring_heads(
    sparse_attn: SparseAttnSpec,
    effective_tp_ranks: int,
    effective_kv_split: int,
) -> int:
    """Return local sparse-indexer scoring heads per rank across KV splits."""
    if SPARSE_ATTN_POLICIES[sparse_attn.kind].replicates_index_heads:
        return sparse_attn.index_heads
    return min(
        sparse_attn.index_heads,
        ceil(
            sparse_attn.index_heads
            * max(1, effective_kv_split)
            / max(1, effective_tp_ranks)
        ),
    )


def synthesize_homogeneous_owners(
    sparse_attn: SparseAttnSpec, profile: ModelProfile, num_attn_layers: int
) -> tuple[tuple[SparseCacheOwner, ...], tuple[SparseCacheOwner, ...]]:
    """Return `(kv_owners, index_owners)` for explicit or homogeneous QSA/MSA specs."""
    sa = sparse_attn
    has_idx = sa.index_heads > 0 and sa.index_dim > 0
    if sa.kv_owners or sa.index_owners:
        return sa.kv_owners, (sa.index_owners if has_idx else ())
    pol = SPARSE_ATTN_POLICIES[sa.kind]
    if not pol.synthesize_owners:
        return (), ()
    kv_tok = pol.homogeneous_kv_record_tokens
    kv_factor = 1 if sa.shared_kv_mqa else 2
    kv_elems = round(kv_tok) * kv_factor * profile.head_dim
    kv_o = tuple(
        SparseCacheOwner(i, kv_tok, kv_elems, None, 0.0, "kv_head_group", (i,))
        for i in range(num_attn_layers)
    )
    if not has_idx:
        return kv_o, ()
    ratio = (
        float(max(1, sa.index_compress_ratio)) if pol.replicates_index_heads else 1.0
    )
    elem_b = float(FP32_BYTES) if pol.homogeneous_index_fp32_bytes else None
    idx_elems = sa.index_kv_heads * sa.index_dim
    return kv_o, tuple(
        SparseCacheOwner(i, ratio, idx_elems, elem_b, 0.0, "per_rank", (i,))
        for i in range(num_attn_layers)
    )


def dcp_divides_mesh(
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


def effective_host_table_hbm_resident(
    table: HostTableBreakSpec, workload: WorkloadSpec
) -> bool:
    """Return whether `table` is HBM-resident after applying workload overrides."""
    return next(
        (
            is_hbm
            for name, is_hbm in workload.effective_host_table_hbm_overrides
            if name == table.name
        ),
        table.hbm_resident,
    )


def equal_layer_partition(num_layers: int, num_parts: int) -> tuple[int, ...]:
    """Partition `num_layers` into `max(1, num_parts)` parts, extras on first."""
    parts = max(1, num_parts)
    base, rem = divmod(num_layers, parts)
    return tuple(base + (1 if idx < rem else 0) for idx in range(parts))


def _split_fusion_break_layers(
    profile: ModelProfile, workload: WorkloadSpec
) -> tuple[tuple[int, ...], bool]:
    """Return `(host_table_breaks, has_ced_break)` inside `[1, num_layers)`."""
    host = tuple(
        sorted(
            {
                lyr
                for t in profile.host_tables
                if not effective_host_table_hbm_resident(t, workload)
                for lyr in t.layers
                if 0 < lyr < profile.num_layers
            }
        )
    )
    ced = (
        workload.effective_execution == "ced"
        and workload.phase in ("prefill", "mixed")
        and 0 < profile.ced_boundary < profile.num_layers
    )
    return host, ced


def active_fusion_break_layers(
    profile: ModelProfile, workload: WorkloadSpec
) -> tuple[int, ...]:
    """Return sorted 0-based layer indices that force fusion-break boundaries."""
    host, ced = _split_fusion_break_layers(profile, workload)
    return tuple(sorted({*host, profile.ced_boundary} if ced else host))


def fusion_break_layer_groups(
    num_layers: int, break_layers: tuple[int, ...]
) -> tuple[int, ...]:
    """Partition `num_layers` at sorted `break_layers` into contiguous group sizes."""
    cuts = sorted({idx for idx in break_layers if 0 < idx < num_layers})
    if not cuts or num_layers <= 1:
        return ()
    return tuple(hi - lo for lo, hi in pairwise((0, *cuts, num_layers)))


def layer_groups_cross_fusion_breaks(
    layer_groups: tuple[int, ...], break_layers: tuple[int, ...]
) -> bool:
    """Return whether any contiguous layer group spans across a fusion break."""
    if not layer_groups or not break_layers:
        return False
    cur = 0
    for size in layer_groups:
        nxt = cur + size
        if any(cur < brk < nxt for brk in break_layers):
            return True
        cur = nxt
    return False


def stage_layer_cuts(num_layers: int, pp: int) -> tuple[int, ...]:
    """Return 0-based internal layer cut indices separating `pp` stages."""
    stages = max(1, pp)
    if stages <= 1 or num_layers <= 1:
        return ()
    cur = 0
    return tuple(
        cur
        for sz in equal_layer_partition(num_layers, stages)[:-1]
        if 0 < (cur := cur + sz) < num_layers
    )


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
    pp = max(1, workload.pp)
    stage_sizes = equal_layer_partition(profile.num_layers, pp)
    if 0 < workload.segment_layers < max(stage_sizes, default=0):
        seg = workload.segment_layers
        return (
            tuple(
                min(seg, sz - off) for sz in stage_sizes for off in range(0, sz, seg)
            ),
            False,
        )
    breaks = (
        active_fusion_break_layers(profile, workload)
        if break_layers is None
        else break_layers
    )
    valid_breaks = tuple(b for b in breaks if 0 < b < profile.num_layers)
    all_cuts = tuple(sorted({*stage_layer_cuts(profile.num_layers, pp), *valid_breaks}))
    if not all_cuts:
        return (), False
    return fusion_break_layer_groups(profile.num_layers, all_cuts), bool(valid_breaks)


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
    if profile.o_lora_rank > 0 and profile.kv_lora_rank == 0:
        local_o_rank = max(1, ceil(profile.o_groups * profile.o_lora_rank / tp_ranks))
        attn_bytes += local_o_rank * BF16_BYTES
    if profile.sparse_attn is not None:
        sparse_attn = profile.sparse_attn
        kv_owners, index_owners = synthesize_homogeneous_owners(
            sparse_attn, profile, profile.num_attention_layers
        )
        if index_owners:
            local_index_heads = local_sparse_index_scoring_heads(
                sparse_attn, tp_ranks, kv_split
            )
            index_kv_elem_bytes = SPARSE_ATTN_POLICIES[
                sparse_attn.kind
            ].index_kv_vmem_elem_bytes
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
        q_dim = dsa_query_gather_dim(profile)
        attn_bytes += (
            BF16_BYTES
            * (
                profile.index_n_heads * profile.index_head_dim
                + profile.index_head_dim
                + profile.index_n_heads
            )
            + (0 if shared_spine else indexer_indices_bytes)
            + (BF16_BYTES * (dcp - 1) * local_attn_heads * q_dim if dcp > 1 else 0)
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
        # Only ep > 1 stages experts through EP All-to-All buffers; ep == 1 uses 1 slot.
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
    tp_ranks, ep, dcp, kv_split = mesh.eff_tp, mesh.ep, mesh.eff_dcp, mesh.eff_kv_split
    attn_bytes, shared_spine = _attention_vmem_bytes(profile, tp_ranks, dcp, kv_split)
    hc, streams = profile.hyper_connection, effective_residual_streams(profile)
    hc_scratch = (
        0
        if hc is None
        else (
            2 * hc.lowrank_dim * BF16_BYTES
            if hc.kind == "lowrank"
            else 4 * streams * streams * FP32_BYTES
        )
    )
    residual_bytes = (
        (4 * streams + 2) * profile.hidden_size
        + (6 * profile.hidden_size if tp_ranks > 1 else 0)
        + shared_spine
        + hc_scratch
    )
    if profile.num_linear_layers > 0 and profile.linear_value_heads > 0:
        lkh = max(1, ceil(profile.linear_key_heads / tp_ranks))
        lvh = max(1, ceil(profile.linear_value_heads / tp_ranks))
        linear_bytes = 2 * (
            2 * lkh * profile.linear_key_dim + 2 * lvh * profile.linear_value_dim
        ) + 4 * (lvh * profile.linear_value_dim)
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
    return {
        "residual_buffer_bytes": residual_bytes,
        "attn_scratch_bytes": attn_bytes,
        "linear_attn_scratch_bytes": linear_bytes,
        "moe_scratch_bytes": moe_bytes,
        "total_per_token_bytes": residual_bytes + per_op_bytes,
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
    profile: ModelProfile, workload: WorkloadSpec, chip_spec: ChipSpec | None
) -> list[_ValidationIssue]:
    """Collect scalar range and VMEM budget violations."""
    for bk_name, bk_val in (
        ("weight_block_k", profile.weight_block_k),
        ("expert_weight_block_k", profile.expert_weight_block_k),
    ):
        if bk_val is not None and (type(bk_val) is not int or bk_val < 0):
            return [
                _ValidationIssue(
                    "invalid_dimensions", f"{bk_name} must be a non-negative int"
                )
            ]
    pos_ok = (
        min(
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
        >= 1
    )
    nonneg_ok = (
        min(
            profile.num_attention_layers,
            profile.num_linear_layers,
            profile.num_moe_layers,
            profile.kv_lora_rank,
            profile.q_lora_rank,
            profile.o_lora_rank,
            profile.qk_rope_head_dim,
            profile.qk_nope_head_dim,
            profile.ced_boundary,
            workload.osl,
            workload.context,
            workload.spec_tokens,
            workload.chunk_size,
            workload.microbatches,
            workload.segment_layers,
            workload.max_rows_per_call,
            workload.latent_proj_tp,
        )
        >= 0
    )
    if (
        not pos_ok
        or not nonneg_ok
        or (workload.op_overhead_us is not None and workload.op_overhead_us < 0.0)
    ):
        return [
            _ValidationIssue(
                "invalid_dimensions", "Dimensions and parallelism must be >= 1"
            )
        ]
    issues: list[_ValidationIssue] = []
    if (
        profile.q_lora_rank > 0
        and profile.kv_lora_rank == 0
        and profile.o_lora_rank == 0
    ):
        issues.append(
            _ValidationIssue(
                "q_lora_requires_mla_or_o_lora",
                f"q_lora_rank ({profile.q_lora_rank}) requires kv_lora_rank > 0 or "
                "o_lora_rank > 0",
            )
        )
    if profile.o_lora_rank > 0 and profile.kv_lora_rank > 0:
        issues.append(
            _ValidationIssue(
                "o_lora_incompatible_with_mla",
                f"o_lora_rank ({profile.o_lora_rank}) unsupported with "
                f"kv_lora_rank ({profile.kv_lora_rank})",
            )
        )
    if (
        profile.sparse_attn is not None
        and not SPARSE_ATTN_POLICIES[profile.sparse_attn.kind].allows_ced
        and profile.ced_boundary > 0
    ):
        issues.append(
            _ValidationIssue(
                "ced_incompatible_with_sparse_kind",
                f"ced_boundary > 0 is not supported for sparse_attn "
                f"kind={profile.sparse_attn.kind!r}",
            )
        )
    if chip_spec is not None and workload.vmem_budget_mib is not None:
        max_usable_mib = chip_spec.vmem_usable_bytes / (1 << 20)
        if workload.vmem_budget_mib > max_usable_mib:
            phys_mib = chip_spec.vmem_capacity_bytes / (1 << 20)
            issues.append(
                _ValidationIssue(
                    "vmem_budget_exceeds_chip",
                    f"vmem_budget_mib ({workload.vmem_budget_mib}) exceeds usable VMEM "
                    f"ceiling ({max_usable_mib:.1f} MiB usable out of "
                    f"{phys_mib:.1f} MiB physical) on chip {chip_spec.name!r}",
                )
            )
    if workload.tiles is not None and workload.tiles.vmem_mib < MIN_VMEM_MIB:
        issues.append(
            _ValidationIssue(
                "invalid_tiles_vmem_mib",
                f"tiles.vmem_mib must be >= {MIN_VMEM_MIB}, "
                f"got {workload.tiles.vmem_mib!r}",
            )
        )
    elif chip_spec is not None and workload.tiles is not None:
        max_usable_mib = chip_spec.vmem_usable_bytes / (1 << 20)
        if workload.tiles.vmem_mib > max_usable_mib:
            issues.append(
                _ValidationIssue(
                    "tiles_vmem_exceeds_chip",
                    f"tiles.vmem_mib={workload.tiles.vmem_mib:g} exceeds "
                    f"{chip_spec.name} usable VMEM ({max_usable_mib:.1f} MiB)",
                )
            )
    return issues


def _workload_coupling_issues(
    profile: ModelProfile, workload: WorkloadSpec
) -> list[_ValidationIssue]:
    """Collect batch, kv_split, verify row-limit, and shorthand coupling errors."""
    vtok = max(1, workload.spec_tokens) + 1
    checks = (
        (
            workload.batch < workload.dp or workload.batch % workload.dp != 0,
            "batch_not_divisible_by_dp",
            f"batch ({workload.batch}) must be >= dp ({workload.dp}) "
            "and divisible by dp",
        ),
        (
            workload.kv_split > 1 and profile.num_kv_heads == 0,
            "kv_split_without_kv_heads",
            "kv_split > 1 is invalid when model has zero KV heads",
        ),
        (
            workload.dcp > 1
            and workload.kv_split > 1
            and workload.kv_split != workload.dcp,
            "dcp_kv_split_mismatch",
            f"kv_split ({workload.kv_split}) must match dcp ({workload.dcp}) "
            "when both > 1",
        ),
        (
            workload.moe_mode == "dense_mlp" and profile.num_moe_layers > 0,
            "dense_mlp_on_moe_model",
            "moe_mode='dense_mlp' is invalid when model has MoE layers",
        ),
        (
            workload.phase == "verify" and workload.spec_tokens < 1,
            "verify_without_spec_tokens",
            f"phase='verify' requires spec_tokens >= 1, got {workload.spec_tokens}",
        ),
        (
            workload.phase == "verify" and 0 < workload.max_rows_per_call < vtok,
            "row_limit_below_request",
            f"max_rows_per_call ({workload.max_rows_per_call}) is below one verify "
            f"request ({vtok} rows)",
        ),
        (
            workload.tp == 1 and workload.dcp > 1 and effective_pcp(workload) > 1,
            "dcp_with_pcp_requires_explicit_tp",
            "tp=1 shorthand with dcp > 1 is invalid when pcp > 1",
        ),
        (
            workload.dispatch_regime == "zero_floor"
            and workload.op_overhead_us is not None
            and workload.op_overhead_us > 0.0,
            "zero_floor_with_op_overhead",
            "dispatch_regime='zero_floor' conflicts with positive op_overhead_us",
        ),
    )
    return [_ValidationIssue(code, msg) for cond, code, msg in checks if cond]


def _layer_and_dtype_issues(
    profile: ModelProfile, workload: WorkloadSpec
) -> list[_ValidationIssue]:
    """Collect layer-partition, dtype, KV page-size, and MLA KV errors."""
    kv_dt = canonical_kv_dtype(profile.kv_dtype)
    non_kv = tuple(
        d.lower()
        for d in (
            profile.weight_dtype,
            profile.expert_dtype or profile.weight_dtype,
            profile.state_dtype,
            *((profile.act_dtype,) if profile.act_dtype else ()),
            *((profile.expert_act_dtype,) if profile.expert_act_dtype else ()),
        )
    )
    act_bad = any(
        v and v.strip().lower() not in VALID_ACT_DTYPES
        for v in (profile.act_dtype, profile.expert_act_dtype)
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
    bad_dtypes = (
        kv_dt not in DTYPE_BYTES
        or any(d not in DTYPE_BYTES or d in KV_ONLY_DTYPES for d in non_kv)
        or act_bad
    )
    hd, min_hd = profile.head_dim, TURBOQUANT_MIN_HEAD_DIM
    checks = (
        (
            bad_dtypes or layers_bad,
            "invalid_layers_or_dtype",
            "Invalid parallelism, layers, or dtype",
        ),
        (
            kv_dt == "turboquant_4bit_nc"
            and workload.kv_page_size not in TURBOQUANT_SUPPORTED_PAGE_SIZES,
            "unsupported_kv_page_size",
            f"kv_dtype='turboquant_4bit_nc' requires kv_page_size in "
            f"{TURBOQUANT_SUPPORTED_PAGE_SIZES}, got {workload.kv_page_size}",
        ),
        (
            kv_dt == "turboquant_4bit_nc" and (hd < min_hd or (hd & (hd - 1)) != 0),
            "unsupported_kv_head_dim",
            "kv_dtype='turboquant_4bit_nc' requires power-of-two "
            f"head_dim >= {min_hd}, got {hd}",
        ),
        (
            kv_dt in KV_ONLY_DTYPES and profile.kv_lora_rank > 0,
            "unsupported_mla_kv_dtype",
            f"kv_dtype='{kv_dt}' does not support MLA "
            f"(kv_lora_rank={profile.kv_lora_rank})",
        ),
    )
    return [_ValidationIssue(code, msg) for cond, code, msg in checks if cond]


def ced_decoder_rows_for_layer(
    profile: ModelProfile, layer_idx: int, uncached_isl: int
) -> int:
    """Return per-request prompt rows needed by post-CED layer `layer_idx`."""
    sp = profile.sparse_attn
    if sp is None or layer_idx < profile.ced_boundary:
        return uncached_isl
    pol = SPARSE_ATTN_POLICIES[sp.kind]
    if not pol.allows_ced or (
        pol.requires_explicit_kv_source
        and any(o.layer == layer_idx for o in sp.kv_owners)
    ):
        return uncached_isl
    if sp.window_tokens > 0 and (not sp.window_layers or layer_idx in sp.window_layers):
        return min(sp.window_tokens, uncached_isl)
    return 1 if pol.requires_explicit_kv_source and sp.kv_owners else uncached_isl


def ced_has_potential_row_reduction(profile: ModelProfile) -> bool:
    """Return whether `profile` has at least one post-CED row-reducing layer."""
    if profile.ced_boundary <= 0:
        return False
    sp = profile.sparse_attn
    if sp is not None and not SPARSE_ATTN_POLICIES[sp.kind].allows_ced:
        return False
    probe_isl = max(2, (sp.window_tokens + 1) if sp is not None else 2)
    return any(
        ced_decoder_rows_for_layer(profile, lyr, probe_isl) < probe_isl
        for lyr in range(profile.ced_boundary, profile.num_layers)
    )


def _host_table_issues(
    profile: ModelProfile, workload: WorkloadSpec
) -> list[_ValidationIssue]:
    """Collect unknown host-table overrides and empty-layer offload errors."""
    known = {t.name for t in profile.host_tables}
    unknown = [
        n for n, _ in workload.effective_host_table_hbm_overrides if n not in known
    ]
    empty = [
        t.name
        for t in profile.host_tables
        if not t.layers and not effective_host_table_hbm_resident(t, workload)
    ]
    specs = (
        (unknown, "unknown_host_table", "Unknown host table override(s): "),
        (
            empty,
            "empty_host_table_offload_layers",
            "Host-table offload requires non-empty layers for table(s): ",
        ),
    )
    return [
        _ValidationIssue(code, pfx + ", ".join(names))
        for names, code, pfx in specs
        if names
    ]


def _execution_issues(
    profile: ModelProfile, workload: WorkloadSpec
) -> list[_ValidationIssue]:
    """Collect CED execution mode compatibility errors."""
    if workload.effective_execution != "ced":
        return []
    if effective_pcp(workload) > 1:
        return [
            _ValidationIssue(
                "ced_incompatible_with_pcp", "execution='ced' rejects pcp > 1"
            )
        ]
    if not ced_has_potential_row_reduction(profile):
        return [
            _ValidationIssue(
                "ced_without_row_reduction", f"zero CED savings on {profile.name!r}"
            )
        ]
    if workload.phase in ("prefill", "mixed"):
        uncached = max(1, round(workload.isl * (1.0 - workload.prefix_hit_rate)))
        if not any(
            ced_decoder_rows_for_layer(profile, lyr, uncached) < uncached
            for lyr in range(profile.ced_boundary, profile.num_layers)
        ):
            msg = f"zero CED savings on {profile.name!r} at uncached_isl={uncached}"
            return [_ValidationIssue("ced_without_row_reduction", msg)]
    return []


def _scalar_and_coupling_issues(
    profile: ModelProfile, workload: WorkloadSpec, chip_spec: ChipSpec | None
) -> list[_ValidationIssue]:
    """Collect hard scalar, budget, coupling, layer, and dtype validation issues."""
    issues = _scalar_range_issues(profile, workload, chip_spec)
    if issues and issues[0].code == "invalid_dimensions":
        return issues
    return [
        *issues,
        *_workload_coupling_issues(profile, workload),
        *_layer_and_dtype_issues(profile, workload),
        *_execution_issues(profile, workload),
        *_host_table_issues(profile, workload),
    ]


def _mesh_issues(
    profile: ModelProfile, workload: WorkloadSpec, chip_spec: ChipSpec | None
) -> list[_ValidationIssue]:
    """Collect `_ValidationIssue` records for sharding divisibility and topology."""
    mesh = resolve_effective_mesh(workload)
    tp, pcp = mesh.eff_tp, mesh.eff_pcp
    kv_split, kv_tp = mesh.eff_kv_split, max(1, tp // mesh.eff_kv_split)
    slice_ranks = tp * workload.dp * pcp
    topo_bad = chip_spec is not None and not is_slice_topology_supported(
        slice_ranks * workload.pp, chip_spec
    )
    kv_split_bad = workload.kv_split > 1 and tp % workload.kv_split != 0
    kv_pcp_bad = not kv_split_bad and (tp * pcp) % kv_split != 0
    kvh = profile.num_kv_heads
    kv_head_bad = (
        not kv_split_bad
        and not kv_pcp_bad
        and (
            (kvh == 0 and workload.kv_split > 1)
            or (kvh > 0 and kvh % kv_tp != 0 and kv_tp % kvh != 0)
        )
    )
    lin, lvh, lkh = (
        profile.num_linear_layers > 0,
        profile.linear_value_heads,
        profile.linear_key_heads,
    )
    exp, ep, top_k = profile.num_experts, max(1, workload.ep), profile.top_k
    checks: tuple[tuple[bool, str, bool], ...] = (
        (tp < 1 or (tp & (tp - 1)) != 0, "tp_not_power_of_two", True),
        (
            workload.dp < 1 or (workload.dp & (workload.dp - 1)) != 0,
            "dp_not_power_of_two",
            True,
        ),
        (
            workload.dcp < 1 or (workload.dcp & (workload.dcp - 1)) != 0,
            "dcp_not_power_of_two",
            True,
        ),
        (
            workload.pcp < 1 or (workload.pcp & (workload.pcp - 1)) != 0,
            "pcp_not_power_of_two",
            True,
        ),
        (topo_bad, "slice_topology_unsupported", False),
        (
            not dcp_divides_mesh(profile, tp, mesh.eff_dcp, pcp),
            "dcp_not_dividing_tp",
            True,
        ),
        (
            profile.sparse_attn is not None
            and not SPARSE_ATTN_POLICIES[profile.sparse_attn.kind].allows_dcp
            and (mesh.eff_dcp > 1 or mesh.eff_kv_split > 1),
            "csa_dcp_unsupported",
            True,
        ),
        (
            tp > 0 and profile.num_attention_heads % tp != 0,
            "attn_heads_not_divisible_by_tp",
            False,
        ),
        (kv_split_bad, "tp_not_divisible_by_kv_split", True),
        (kv_pcp_bad, "kv_heads_not_divisible_by_tp", True),
        (kv_head_bad, "kv_heads_not_divisible_by_tp", False),
        (
            lin and lvh > 0 and lvh % tp != 0,
            "linear_v_heads_not_divisible_by_tp",
            False,
        ),
        (
            lin and lkh > 0 and lkh % tp != 0 and tp % lkh != 0,
            "linear_k_heads_not_divisible_by_tp",
            False,
        ),
        (exp > 0 and exp % ep != 0, "experts_not_divisible_by_ep", True),
        (
            (exp > 0 and not (1 <= top_k <= exp)) or (exp <= 0 and top_k != 0),
            "top_k_exceeds_experts",
            True,
        ),
        (workload.ep > slice_ranks, "ep_exceeds_slice_ranks", True),
        (
            workload.ep <= slice_ranks and slice_ranks % ep != 0,
            "slice_ranks_not_divisible_by_ep",
            True,
        ),
        (workload.pp > profile.num_layers, "pp_exceeds_layers", True),
    )
    return [_invalid_issue(code, hard=hard) for cond, code, hard in checks if cond]


def mesh_divisibility_reasons(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None = None,
) -> list[str]:
    """Return non-raising sharding divisibility and topology violation codes."""
    return [issue.code for issue in _mesh_issues(profile, workload, chip_spec)]


def _collect_validation_issues(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None = None,
) -> list[_ValidationIssue]:
    """Collect deduplicated ordered `_ValidationIssue` items in one pass."""
    issues = _scalar_and_coupling_issues(profile, workload, chip_spec)
    if issues and issues[0].code == "invalid_dimensions":
        return issues
    seen_codes = {issue.code for issue in issues}
    for issue in _mesh_issues(profile, workload, chip_spec):
        if issue.code not in seen_codes:
            seen_codes.add(issue.code)
            issues.append(issue)
    return issues


def collect_validation_reasons(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None = None,
) -> tuple[list[str], bool]:
    """Collect unified validation reason tags and whether any hard error failed."""
    issues = _collect_validation_issues(profile, workload, chip_spec)
    return [issue.code for issue in issues], any(issue.hard for issue in issues)


def validate_advise_inputs(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec | None = None,
) -> None:
    """Validate ModelProfile and WorkloadSpec field ranges and physical constraints."""
    for issue in _collect_validation_issues(profile, workload, chip_spec):
        if issue.hard:
            raise errors.MegakernelConfigError(issue.message)


def exceeds_default_buckets(workload: WorkloadSpec, rows_per_call: int) -> bool:
    """Return whether one call is larger than the core's default row buckets."""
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
    family_gap = any(family not in CORE_MODULE_FAMILIES for family in families)
    dtype_gap = any(
        dtype.lower() not in CORE_SUPPORTED_DTYPES
        for dtype in (
            profile.weight_dtype,
            profile.expert_dtype or profile.weight_dtype,
            *((profile.act_dtype,) if profile.act_dtype else ()),
            *((profile.expert_act_dtype,) if profile.expert_act_dtype else ()),
        )
    )
    norm_kv = canonical_kv_dtype(profile.kv_dtype)
    cache_gap = (
        profile.num_attention_layers > 0 and norm_kv not in CORE_SUPPORTED_KV_DTYPES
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
    has_active_break = bool(breaks) and (
        scope == "whole_step"
        or (
            scope == "layer_group"
            and layer_groups_cross_fusion_breaks(effective_groups, breaks)
        )
    )
    rows, eff_tp = legality_ctx.active_tokens, legality_ctx.eff_tp
    checks = (
        (scope in ("single_layer", "layer_group"), "scope_without_core_counterpart"),
        (rows > CORE_LIMITS.max_batch_rows, "rows_exceed_core_max_batch_rows"),
        (eff_tp not in CORE_LIMITS.verified_ranks, "rank_count_outside_core_grid"),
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
        (cache_gap, "kv_or_state_dtype_not_in_core"),
        (planner_bad, "planner_rejected"),
        (
            scope == "whole_step"
            and workload.max_rows_per_call == 0
            and exceeds_default_buckets(workload, rows),
            "row_limit_not_stated",
        ),
    )
    blockers = tuple(tag for cond, tag in checks if cond)
    return ("outside_core_limits", blockers) if blockers else ("within_core_limits", ())


def _explicit_ring_choice(
    workload: WorkloadSpec, *, has_moe: bool
) -> _AdaptiveRingChoice | None:
    """Return fixed DMA ring choice from explicit `tiles` or `ring_plan`, if any."""
    if workload.tiles is not None:
        cfg = (
            workload.tiles.nbd,
            workload.tiles.nbe,
            workload.tiles.bank,
            workload.tiles.ebank,
        )
    elif workload.ring_plan is not None:
        plan = workload.ring_plan
        cfg = (
            plan.dense_slots,
            plan.expert_slots,
            plan.dense_slot_bytes,
            plan.expert_slot_bytes,
        )
    else:
        return None
    dense_slots, raw_exp_slots, dense_bank, expert_bank = cfg
    expert_slots = raw_exp_slots if has_moe else 0
    ring_bytes = dense_slots * dense_bank + expert_slots * expert_bank
    return _AdaptiveRingChoice(dense_slots, expert_slots, ring_bytes, ring_bytes)


def _vmem_active_tokens(scope_context: VmemScopeInputs) -> int:
    """Return worst-case active token count governing VMEM scratchpad capacity."""
    if scope_context.active_tokens <= 0:
        return 0
    return (
        scope_context.vmem_active_tokens
        if scope_context.vmem_active_tokens > 0
        else scope_context.active_tokens
    )


def select_adaptive_ring(
    scope_context: VmemScopeInputs,
    workload: WorkloadSpec,
    fixed_non_ring_bytes: int,
    *,
    per_token_bytes: int | None = None,
    ring_tokens: int | None = None,
) -> _AdaptiveRingChoice:
    """Select monotone widest `(dense_slots, expert_slots)` fitting `ring_tokens`."""
    has_moe = scope_context.local_moe_layers > 0
    if (explicit := _explicit_ring_choice(workload, has_moe=has_moe)) is not None:
        return explicit
    min_dense_slots = workload.dma_buffers
    extra = min_dense_slots - DOUBLE_BUFFER_SLOTS
    max_dense_slots = CORE_LIMITS.dense_ring_slots + extra
    min_expert_slots, max_expert_slots = (
        (min_dense_slots, CORE_LIMITS.expert_ring_slots + extra) if has_moe else (0, 0)
    )
    min_ring_bytes = (
        min_dense_slots * CORE_LIMITS.dense_slot_bytes
        + min_expert_slots * CORE_LIMITS.expert_slot_bytes
    )
    active_per_token_bytes = (
        scope_context.per_token_fused_bytes
        if per_token_bytes is None
        else per_token_bytes
    )
    tokens_in_pass = (
        _vmem_active_tokens(scope_context) if ring_tokens is None else ring_tokens
    )
    avail = (
        scope_context.vmem_budget
        - fixed_non_ring_bytes
        - active_per_token_bytes * tokens_in_pass
    )
    if avail < min_ring_bytes:
        return _AdaptiveRingChoice(
            min_dense_slots,
            min_expert_slots,
            min_ring_bytes,
            min_ring_bytes,
        )
    dense_slots, expert_slots = min_dense_slots, min_expert_slots
    while True:
        can_dense = dense_slots < max_dense_slots
        can_expert = has_moe and expert_slots < max_expert_slots
        next_dense_cost = (dense_slots + 1) * CORE_LIMITS.dense_slot_bytes
        next_expert_cost = (expert_slots + 1) * CORE_LIMITS.expert_slot_bytes
        if can_dense and can_expert and next_dense_cost + next_expert_cost <= avail:
            dense_slots += 1
            expert_slots += 1
        elif (
            can_dense
            and next_dense_cost + expert_slots * CORE_LIMITS.expert_slot_bytes <= avail
        ):
            dense_slots += 1
        elif (
            can_expert
            and dense_slots * CORE_LIMITS.dense_slot_bytes + next_expert_cost <= avail
        ):
            expert_slots += 1
        else:
            break
    ring_bytes = (
        dense_slots * CORE_LIMITS.dense_slot_bytes
        + expert_slots * CORE_LIMITS.expert_slot_bytes
    )
    return _AdaptiveRingChoice(dense_slots, expert_slots, ring_bytes, min_ring_bytes)


def _per_op_vmem_budget(
    scope_context: VmemScopeInputs,
    profile: ModelProfile,
) -> ScopeVmemBudget:
    """Compute static VMEM, activation bytes, and ops for `per_op` scope."""
    static_vmem_bytes = max(1 << 20, scope_context.single_layer_dense_staging_bytes)
    alpha = FP32_BYTES * profile.hidden_size
    per_op_ok = static_vmem_bytes + alpha <= scope_context.vmem_budget
    max_vmem_tokens = (
        (scope_context.vmem_budget - static_vmem_bytes) // alpha if per_op_ok else 0
    )
    vmem_tokens = _vmem_active_tokens(scope_context)
    pass_tokens = min(vmem_tokens, max_vmem_tokens) if per_op_ok else 0
    return ScopeVmemBudget(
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


def _whole_step_break_reason(
    scope_context: VmemScopeInputs, profile: ModelProfile, workload: WorkloadSpec
) -> str:
    """Build exact active cause string when `whole_step` fusion is disabled."""
    causes: list[str] = []
    if scope_context.plan_error:
        causes.append(scope_context.plan_error)
    if workload.pp > 1:
        causes.append(f"pp={workload.pp} > 1")
    if scope_context.num_segments > 1:
        causes.append(f"segment_layers ({scope_context.num_segments} segments)")
    if len(workload.layer_groups) > 1:
        causes.append(f"layer_groups ({len(workload.layer_groups)} groups)")
    if profile.num_layers == 1:
        causes.append("single-layer model")
    host_breaks, ced_break = _split_fusion_break_layers(profile, workload)
    if host_breaks:
        layers_label = ",".join(str(layer_idx) for layer_idx in host_breaks)
        causes.append(f"host-table break (layers=[{layers_label}])")
    if ced_break:
        causes.append(f"ced_boundary={profile.ced_boundary}")
    return "Whole-step fusion bounded by " + ", ".join(causes)


def _compute_pass_token_counts(
    scope: FusionScope,
    scope_context: VmemScopeInputs,
    min_static_bytes: int,
    per_token_bytes: int,
) -> tuple[int, int, int]:
    """Return `(max_vmem_tokens, num_vmem_splits, pass_tokens)` from min static."""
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
    tile_tokens = ceil(vmem_tokens / max(1, num_vmem_splits))
    pass_tokens = 0 if max_vmem_tokens <= 0 else min(tile_tokens, max_vmem_tokens)
    return max_vmem_tokens, num_vmem_splits, pass_tokens


def _fused_scope_feasibility_reason(
    scope: FusionScope,
    scope_context: VmemScopeInputs,
    profile: ModelProfile,
    workload: WorkloadSpec,
) -> tuple[bool, str]:
    """Return initial structural `(feasible, reason)` for a fused scope."""
    breaks = active_fusion_break_layers(profile, workload)
    effective_groups, _ = active_layer_groups(profile, workload, breaks)
    if (
        scope == "layer_group"
        and scope_context.num_layer_groups == 0
        and workload.pp == 1
        and scope_context.num_segments == 1
    ):
        return (
            False,
            "No layer grouping: needs layer_groups, pp > 1, segment_layers, "
            "or a fusion break",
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
        return False, _whole_step_break_reason(scope_context, profile, workload)
    return True, "ok"


def _scope_feasibility_check(
    scope: FusionScope,
    scope_context: VmemScopeInputs,
    profile: ModelProfile,
    workload: WorkloadSpec,
) -> tuple[bool, str]:
    """Return initial `(feasible, reason)` structural checks for a fused scope."""
    feasible, reason = _fused_scope_feasibility_reason(
        scope, scope_context, profile, workload
    )
    if (
        workload.moe_mode_explicit
        and workload.moe_mode == "grouped_in_hbm"
        and scope_context.local_moe_layers > 0
        and scope in MULTI_LAYER_FUSED_SCOPES
    ):
        feasible = False
        reason = (
            "moe_call_boundary"
            if reason == "ok" or reason.startswith("No layer grouping")
            else f"{reason}; moe_call_boundary"
        )
    return feasible, reason


def _fused_ced_act_factor(
    scope: FusionScope,
    group_count: int,
    ced_layer_scales: tuple[float, ...],
    layer_group_spans: tuple[tuple[int, int], ...],
) -> float:
    """Return entry/exit residual-stream factor for fused CED scopes."""
    if not ced_layer_scales:
        return 2.0 * group_count
    if scope == "whole_step":
        return ced_layer_scales[0] + ced_layer_scales[-1]
    if layer_group_spans:
        return sum(
            ced_layer_scales[start] + ced_layer_scales[end - 1]
            for start, end in layer_group_spans
            if start < end
        )
    return 2.0 * group_count


def scope_vmem_and_ops(
    scope: FusionScope,
    scope_context: VmemScopeInputs,
    profile: ModelProfile,
    workload: WorkloadSpec,
) -> ScopeVmemBudget:
    """Compute static VMEM, activation HBM bytes, ops, splits, and ring slots."""
    if scope == "per_op":
        return _per_op_vmem_budget(scope_context, profile)
    feasible, reason = _scope_feasibility_check(scope, scope_context, profile, workload)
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
    is_single_layer, preset_groups = (
        scope == "single_layer",
        scope_context.num_layer_groups,
    )
    fixed_ring = is_single_layer or (scope == "layer_group" and bool(preset_groups))
    has_moe = scope_context.local_moe_layers > 0
    arena_reserve = ARENA_ALIGN_RESERVE_BYTES if workload.vmem_fit_headroom else 0
    if fixed_ring:
        expert_staging = (
            scope_context.single_layer_expert_staging_bytes if has_moe else 0
        )
        min_static_bytes = (
            scope_context.single_layer_dense_staging_bytes
            + expert_staging
            + scratch_op_bytes
        )
    else:
        explicit_ring = _explicit_ring_choice(workload, has_moe=has_moe)
        min_ring_bytes = (
            explicit_ring.min_ring_bytes
            if explicit_ring is not None
            else workload.dma_buffers * CORE_LIMITS.dense_slot_bytes
            + (workload.dma_buffers if has_moe else 0) * CORE_LIMITS.expert_slot_bytes
        )
        min_static_bytes = min_ring_bytes + scratch_op_bytes + arena_reserve
    max_vmem_tokens, num_vmem_splits, pass_tokens = _compute_pass_token_counts(
        scope, scope_context, min_static_bytes, per_token_bytes
    )
    if fixed_ring:
        dense_slots = workload.dma_buffers
        expert_slots = workload.dma_buffers if has_moe else 0
        static_vmem_bytes = min_static_bytes
    else:
        ring = select_adaptive_ring(
            scope_context,
            workload,
            scratch_op_bytes + arena_reserve,
            per_token_bytes=per_token_bytes,
            ring_tokens=max(1, pass_tokens),
        )
        dense_slots, expert_slots = ring.dense_slots, ring.expert_slots
        static_vmem_bytes = ring.ring_bytes + scratch_op_bytes + arena_reserve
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
    if max_vmem_tokens <= 0:
        feasible = False
        reason = (
            "Weight buffers exceed VMEM"
            if min_static_bytes > scope_context.vmem_budget
            else "Static + 1-token activation scratchpad exceeds VMEM"
        )
    act_factor = (
        2.0 * scope_context.layers_local * scope_context.ced_token_scale
        if is_single_layer
        else _fused_ced_act_factor(
            scope,
            group_count,
            scope_context.ced_layer_scales,
            scope_context.layer_group_spans,
        )
    )
    act_bytes = (
        act_factor
        * scope_context.token_residual_bytes
        * effective_residual_streams(profile)
    )
    return ScopeVmemBudget(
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

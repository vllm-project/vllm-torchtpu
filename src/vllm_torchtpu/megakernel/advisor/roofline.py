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
"""First-principles physics roofline, scope assessment, and hardware bounds."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from math import ceil, gcd
from typing import TYPE_CHECKING

from vllm_torchtpu.megakernel.core import errors

from .chips import ChipSpec, resolve_chip_spec
from .constants import (
    AR_BYTE_MATCH_MAX_RATIO,
    AR_BYTE_MATCH_MIN_RATIO,
    ATTN_TILE_TOKENS,
    BF16_BYTES,
    BOUNDARY_SYNC_HOP_FACTOR,
    COLLECTIVE_OP_ALL_REDUCE,
    COLLECTIVE_PATH_IN_KERNEL,
    COLLECTIVE_PATH_XLA,
    COMPILED_XLA_GAP_P50_US,
    COMPILED_XLA_GAP_P90_US,
    DCP_COLLECTIVES_PER_ATTN_LAYER,
    DCP_ELIGIBLE_PHASES,
    DCP_LSE_MERGE_VEC_OPS,
    DEFAULT_LAUNCH_GAP_UPPER_US,
    DEFAULT_LAUNCH_GAP_VAL_US,
    DEFAULT_MAX_ICI_SLICE_CORES,
    DEFAULT_PCIE_H2D_BW_BRACKET,
    DEFAULT_PCIE_H2D_BW_BYTES_PER_S,
    DENSE_FFN_TILE_CAP,
    DSA_OUTPUT_RESCALE_VEC_OPS,
    DSA_SOFTMAX_VEC_OPS,
    DSA_UNPACK_MASK_VEC_OPS,
    DTYPE_BYTES,
    FIRST_SLOT_LAYER_WEIGHT_DIVISOR,
    FP8_DTYPES,
    FP32_BYTES,
    GDN_STREAMED_HEADS_CAP,
    GROUPED_MOE_MODES,
    HBM_CACHELINE_BYTES,
    INDEXER_HEAD_REDUCE_VEC_OPS,
    INDEXER_RADIX_BUCKETS,
    INDEXER_RADIX_PASS_VEC_OPS,
    INDEXER_RADIX_PASSES,
    INDEXER_SCALE_VEC_OPS,
    INT4_INDEX_SCALE_OVERHEAD_BYTES,
    INT4_SCALE_PAGE_BYTES_PER_TOK,
    INT4_SCALE_PAGE_MAX_KV_HEADS,
    LSE_SCALARS_PER_HEAD,
    MEGACORE_CORES,
    MIN_FIRST_DMA_SLOT_BYTES,
    MSA_VERIFY_BLOCK_TOKENS,
    MULTI_LAYER_FUSED_SCOPES,
    PER_OP_COLLECTIVE_CALL_FACTOR,
    PER_OP_DSA_KV_ROUNDTRIP_FACTOR,
    PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES,
    RECURRENT_STATE_RW_PASSES,
    RMSNORM_RESIDUAL_VEC_OPS_PER_ELEM,
    SINKHORN_VECTOR_OPS_PER_ENTRY_ITERATION,
    SUB_BYTE_EXPERT_DTYPES,
    SUB_BYTE_UNPACK_VEC_OPS_PER_ELEM,
    SUBCHANNEL_BLOCK_K_THRESHOLD,
    SUBCHANNEL_VPU_OPS_PER_BLOCK,
    SUBLAYER_BOUNDARIES_PER_LAYER,
    SWIGLU_ACT_VEC_OPS_PER_ELEM,
    TURBOQUANT_DEFAULT_PAGE_SIZE,
    TURBOQUANT_HEADER_BYTES,
    TURBOQUANT_SUBLANE_WORDS,
    TURBOQUANT_SUPPORTED_PAGE_SIZES,
    TURBOQUANT_WORD_BYTES,
    UNFUSED_EAGER_GAP_US,
    VECTOR_MAX_ELEMENTS_PER_WORD,
    VECTOR_SUB_BYTE_ELEMENTS_PER_WORD,
    canonical_kv_dtype,
)
from .models import (
    ModelProfile,
    has_dsa_profile,
    hyper_connection_param_count,
    hyper_connection_total_params,
    indexer_record_bytes,
    resolve_model_profile,
)
from .specs import (
    FusionScope,
    MeasurementsData,
    ScopeEstimate,
    SparseAttnSpec,
    SparseCacheOwner,
    WorkloadSpec,
    default_double_buffer_ring_plan,
    load_measurements,
    measurements_for_workload,
)
from .vmem import (
    CoreLegalityContext,
    _scope_vmem_and_ops,
    _ScopeVmemBudget,
    active_fusion_break_layers,
    active_layer_groups,
    ced_decoder_rows_for_layer,
    ced_has_potential_row_reduction,
    compute_all_reduce_transfer_cost,
    compute_per_token_vmem_bytes,
    dsa_query_gather_dim,
    effective_dcp,
    effective_host_table_hbm_resident,
    effective_moe_mode_for_scope,
    effective_residual_streams,
    evaluate_core_legality,
    fit_vmem_budget_bytes,
    local_sparse_index_heads,
    resolve_effective_mesh,
    synthesize_homogeneous_owners,
    validate_advise_inputs,
    wide_dcp_kv_heads_per_rank,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from .specs import CollectiveCall


@dataclass(frozen=True)
class _CollectiveSummary:
    """Computed collective sync, comm, hop, and calibrated AR totals for a band."""

    sync_stage_s: float
    comm_s: float
    xla_ar_factor: int
    measured_ar_total_s: float
    has_measured_ar: bool
    eff_num_ar: int
    step_hops: int
    has_dcp_collectives: bool
    ar_strict_saving_s: float


@dataclass(frozen=True)
class _TimingPointResult:
    """Full timing breakdown for one roofline point prior to display rounding."""

    step_us: float
    roof_us: float
    hbm_s: float
    chain_s: float
    comm_s: float
    fill_drain_s: float
    launch_us: float
    compute_s: float
    routed_hbm_s: float
    mxu_s: float
    vec_s: float
    dsa_hbm_s: float
    pcie_h2d_s: float = 0.0


@dataclass(frozen=True)
class _RawStepMetrics:
    """Unrounded metrics accumulated without rounding drift across microbatches."""

    step_weight_bytes: float
    act_bytes: float
    roof_floor_us: float
    step_bound_us: float
    step_achievable_us: float
    step_upper_us: float
    compute_us: float
    hbm_us: float
    comm_us: float
    chain_us: float
    fill_drain_us: float
    launch_us: float
    step_achievable_upper_us: float
    step_weight_strict_bytes: float
    step_floor_strict_us: float


@dataclass(frozen=True)
class _ScopeEvalConfig:
    """Scope-evaluation control flags and baseline reference floor."""

    sub_pure_us: float = 0.0
    bf16_attention_upper: bool = True
    upper_boundary_fill: bool = True
    upper_per_op_coll_factor: bool = True
    measurements: MeasurementsData | None = None


@dataclass(frozen=True)
class StageSlice:
    """Contiguous decoder layer slice `[start_layer, end_layer)` for one PP stage."""

    stage_index: int
    start_layer: int
    end_layer: int
    num_layers: int
    attn_layers: int
    linear_layers: int
    moe_layers: int
    indexer_layers: int
    ced_encoder_layers: int = 0
    ced_decoder_layers: int = 0
    kv_owners: tuple[SparseCacheOwner, ...] = ()
    index_owners: tuple[SparseCacheOwner, ...] = ()
    window_layers: tuple[int, ...] = ()


@dataclass(frozen=True)
class StagePlan:
    """Contiguous `divmod(L, pp)` stage split with slowest-stage selection."""

    pp: int
    stages: tuple[StageSlice, ...]
    slowest_stage: StageSlice
    handoff_count: int
    peak_hbm_bytes: float | None = None


def _stage_slice_owners(
    owners: tuple[SparseCacheOwner, ...], start: int, end: int
) -> tuple[SparseCacheOwner, ...]:
    """Return sparse cache owners active or resident on `[start, end)`."""
    return tuple(
        owner
        for owner in owners
        if (
            start <= owner.layer < end
            or not owner.users
            or any(start <= user < end for user in owner.users)
        )
    )


def _stage_csa_owner_work(stage: StageSlice) -> float:
    """Return stage sparse KV and indexer read work weighted by compression."""
    total = 0.0
    for owner in (*stage.kv_owners, *stage.index_owners):
        users_in_stage = (
            sum(1 for u in owner.users if stage.start_layer <= u < stage.end_layer)
            if owner.users
            else 1
        )
        if users_in_stage > 0:
            total += float(users_in_stage) / max(1.0, owner.record_tokens)
    return total


def _stage_per_op_io_rank(
    stage: StageSlice,
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
    raw_plan: StagePlan,
) -> tuple[float, float, float]:
    """Return `(floor_step_us, max_io_s, hbm_used)` for per-stage PP ranking."""
    ctx = _ScopeContextBuilder(
        profile,
        workload,
        chip_spec,
        stage_slice=stage,
        stage_plan=raw_plan,
    ).build("", None)
    pricer = _ScopePricer("per_op", ctx, profile, workload)
    return pricer.floor_io_rank()


def _stage_slowest_key(
    stage: StageSlice,
    io_rank: tuple[float, float, float] | None = None,
) -> tuple[object, ...]:
    """Rank PP stage bottleneck precedence from floor step time or layer count."""
    if io_rank is not None:
        floor_step_us, max_io_s, _hbm_used = io_rank
        return (
            round(floor_step_us, 6),
            round(max_io_s, 12),
            stage.num_layers,
            stage.ced_encoder_layers,
            _stage_csa_owner_work(stage),
            -stage.stage_index,
        )
    return (stage.num_layers, -stage.stage_index)


def _split_residual(rem: int, room: list[int]) -> list[int]:
    """Allocate `rem` integer units proportionally within stage `room` caps."""
    total = sum(room)
    if rem <= 0 or total <= 0:
        return [0] * len(room)
    target = min(rem, total)
    out = [min(c, (target * c) // total) for c in room]
    left = target - sum(out)
    order = sorted(
        range(len(room)),
        key=lambda idx: ((target * room[idx]) % total, -idx),
        reverse=True,
    )
    while left > 0:
        for idx in order:
            if left <= 0:
                break
            if out[idx] < room[idx]:
                out[idx] += 1
                left -= 1
    return out


def build_stage_plan(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
) -> StagePlan:
    """Partition layers across `pp` stages and identify the bottleneck stage."""
    pp, total = max(1, workload.pp), profile.num_layers
    idx_tot = profile.num_indexer_layers if has_dsa_profile(profile) else 0
    base, rem = divmod(total, pp)
    caps = [base + (1 if s < rem else 0) for s in range(pp)]
    n0, rest = caps[0], caps[1:]
    s0_a = min(n0, ceil(profile.num_attention_layers * n0 / total))
    s0_m = min(n0, ceil(profile.num_moe_layers * n0 / total))
    s0_l = min(n0 - s0_a, ceil(profile.num_linear_layers * n0 / total))
    s0_x = min(s0_a, ceil(idx_tot * n0 / total))
    a_r = _split_residual(profile.num_attention_layers - s0_a, rest)
    l_r = _split_residual(
        profile.num_linear_layers - s0_l,
        [c - a for c, a in zip(rest, a_r, strict=True)],
    )
    m_r = _split_residual(profile.num_moe_layers - s0_m, rest)
    x_r = _split_residual(idx_tot - s0_x, a_r)
    attns, lins, moes, idxs = [s0_a, *a_r], [s0_l, *l_r], [s0_m, *m_r], [s0_x, *x_r]
    sparse = profile.sparse_attn
    cur, stages = 0, []
    for i, n in enumerate(caps):
        end = cur + n
        enc_layers = (
            max(0, min(end, profile.ced_boundary) - cur)
            if profile.ced_boundary > 0
            else 0
        )
        dec_layers = n - enc_layers
        stage_kv = (
            _stage_slice_owners(sparse.kv_owners, cur, end)
            if sparse is not None
            else ()
        )
        stage_idx = (
            _stage_slice_owners(sparse.index_owners, cur, end)
            if sparse is not None
            else ()
        )
        stage_win = (
            tuple(layer for layer in sparse.window_layers if cur <= layer < end)
            if sparse is not None and sparse.window_layers
            else ()
        )
        stages.append(
            StageSlice(
                i,
                cur,
                end,
                n,
                attns[i],
                lins[i],
                moes[i],
                idxs[i],
                ced_encoder_layers=enc_layers,
                ced_decoder_layers=dec_layers,
                kv_owners=stage_kv,
                index_owners=stage_idx,
                window_layers=stage_win,
            )
        )
        cur = end
    st_tuple = tuple(stages)
    peak_hbm_bytes: float | None = None
    has_sparse_owners = profile.sparse_attn is not None and bool(
        profile.sparse_attn.kv_owners or profile.sparse_attn.index_owners
    )
    if pp > 1 and (
        profile.host_tables or profile.ced_boundary > 0 or has_sparse_owners
    ):
        raw_plan = StagePlan(pp, st_tuple, st_tuple[0], max(0, pp - 1))
        stage_ranks = [
            (
                stage,
                _stage_per_op_io_rank(stage, profile, workload, chip_spec, raw_plan),
            )
            for stage in st_tuple
        ]
        slowest = max(
            stage_ranks,
            key=lambda item: _stage_slowest_key(item[0], item[1]),
        )[0]
        if profile.host_tables:
            peak_hbm_bytes = max(rank[2] for _, rank in stage_ranks)
    else:
        slowest = max(
            st_tuple,
            key=lambda s: _stage_slowest_key(s),
        )
    return StagePlan(
        pp,
        st_tuple,
        slowest,
        max(0, pp - 1),
        peak_hbm_bytes=peak_hbm_bytes,
    )


def stage_layer_groups(
    layer_groups: tuple[int, ...], stage: StageSlice
) -> tuple[int, ...]:
    """Clip global `layer_groups` spans to `[stage.start_layer, stage.end_layer)`."""
    clipped: list[int] = []
    cur = 0
    for size in layer_groups:
        if (ovl := min(cur + size, stage.end_layer) - max(cur, stage.start_layer)) > 0:
            clipped.append(ovl)
        cur += size
    return tuple(clipped)


@dataclass(frozen=True)
class _LayerParamParts:
    """Sharded per-layer head, parameter, and expert counts for a model slice."""

    nh_local: int
    kvh_local: int
    q_dim: int
    vh_local: int
    kh_local: int
    i_exp_local: int
    attn_params: float
    linear_attn_params: float
    dense_ffn_params: float
    shared_expert_params: float
    routed_expert_params: float
    latent_proj_params: float
    indexer_query_proj_params: float
    indexer_key_weight_proj_params: float
    experts_local: int
    ep_dp: int


@dataclass(frozen=True)
class _ScopeContext:
    """Per-core weight, state, FLOP, collective, and VMEM terms for one workload."""

    vmem_budget: int
    single_layer_dense_staging_bytes: int
    single_layer_expert_staging_bytes: int
    first_slot_bytes: float
    gqa_scratch: int
    gdn_scratch: int
    ffn_scratch: int
    layers_local: int
    num_segments: int
    num_layer_groups: int
    local_moe_layers: int
    local_attn_layers: int
    local_linear_layers: int
    active_tokens: int
    single_call_rows: int
    eff_ctx: int
    batch_local: int
    verify_tokens: int
    nh_local: int
    q_dim: int
    base_dense_params: float
    per_token_fused_bytes: int
    token_residual_bytes: float
    w_static: float
    exp_bytes: float
    experts_local: int
    ep_dp: int
    eff_tp: int
    row_floor: int
    num_ar: int
    ar_hops: int
    ar_intra_hops: int
    ar_transfer_time_s: float
    ar_transfer_strict_s: float
    ar_base_lat_s: float
    egress_bw: float
    lat_coll: float
    lat_coll_upper: float
    launch_gap_upper_us: float
    pp_stage_time: float
    pcp_ring_time: float
    a2a_time: float
    flops_dense: float
    flops_kv: float
    flops_moe: float
    weight_dense_flops_per_tok: float
    weight_moe_flops_per_tok: float
    peak_w: float
    peak_e: float
    bf16_peak: float
    kv_cache_read_bytes: float
    recurrent_state_rw_bytes: float
    bw_hbm: float
    hbm_used: float
    no_whole_step: bool
    attn_is_bf16: bool
    plan_error: str
    chip_spec: ChipSpec
    measured_ar_xla_s: float | None = None
    measured_ar_in_kernel_s: float | None = None
    local_indexer_layers: int = 0
    has_dsa: bool = False
    is_sparse_gather: bool = False
    indexer_ctx_local: float = 0.0
    dsa_kv_gather_bytes: float = 0.0
    dsa_kv_strict_bytes: float = 0.0
    dsa_kv_gather_roundtrip_bytes: float = 0.0
    vec_ops_pre_dsa_extra: float = 0.0
    vec_ops_dsa: float = 0.0
    vec_ops_indexer_radix: float = 0.0
    dcp_query_all_gather_transfer_s: float = 0.0
    dcp_query_all_gather_hops: int = 0
    dcp_post_attn_transfer_s: float = 0.0
    dcp_post_attn_hops: int = 0
    dcp_hops: int = 0
    per_token_fused_bytes_masked: int = 0
    per_token_fused_bytes_grouped: int = 0
    real_step_tokens: float = 0.0
    eff_pcp: int = 1
    eff_dcp: int = 1
    max_ici_cores: int = DEFAULT_MAX_ICI_SLICE_CORES
    stage_plan: StagePlan | None = None
    decode_tokens: int = 0
    has_fusion_break: bool = False
    host_h2d_time_s: float = 0.0
    ced_token_scale: float = 1.0
    vmem_active_tokens: int = 0
    host_h2d_bytes: float = 0.0
    pcie_bw_nominal: float = DEFAULT_PCIE_H2D_BW_BYTES_PER_S
    pcie_bw_upper_lo: float = DEFAULT_PCIE_H2D_BW_BRACKET[0]
    host_table_ar_calls: int = 0
    host_table_ar_hops: int = 0
    host_table_ar_bytes: float = 0.0
    host_table_ar_transfer_s: float = 0.0
    host_table_ar_strict_s: float = 0.0


@dataclass(frozen=True)
class _EvaluatedScopes:
    """Evaluated scope estimates, unrounded step times, and prepared context."""

    estimates: tuple[ScopeEstimate, ...]
    raw_step_map: dict[FusionScope, float]
    scope_context: _ScopeContext
    effective_workload: WorkloadSpec
    eval_workload: WorkloadSpec
    launch_gap_us: float
    launch_gap_upper_us: float
    measured_ar_xla_s: float | None
    measured_ar_in_kernel_s: float | None
    step_coverage: float | None
    collective_latency_s: float


def _align_up(value: float, unit: int) -> float:
    """Round non-negative `value` up to a multiple of positive integer `unit`."""
    return float(ceil(value / unit) * unit)


def _core_time(hbm_s: float, chain_s: float, comm_s: float, *, fused: bool) -> float:
    """Return core step time across HBM, causal compute chain, and collectives."""
    return max(hbm_s, chain_s + comm_s) if fused else max(hbm_s, chain_s) + comm_s


def _dense_attn_matmul_s(
    ctx: _ScopeContext,
    eta_dense: float,
    *,
    bf16_attn: bool,
    kv_only: bool = False,
) -> float:
    """Return dense or attention matmul duration in seconds at target efficiency."""
    use_bf16 = bf16_attn and ctx.flops_kv > 0
    kv_peak = ctx.bf16_peak if use_bf16 else ctx.peak_w
    if kv_only:
        return (ctx.flops_kv / kv_peak / eta_dense) if ctx.flops_kv > 0 else 0.0
    if use_bf16:
        return (
            (ctx.flops_dense - ctx.flops_kv) / ctx.peak_w + ctx.flops_kv / kv_peak
        ) / eta_dense
    return (ctx.flops_dense / ctx.peak_w) / eta_dense


def _is_calibrated_trace(meas: MeasurementsData | None) -> bool:
    """Return True when `meas` represents a calibrated empirical trace."""
    return meas is not None and meas.source_kind != "architectural_prior"


def _ar_call_matches(
    call: CollectiveCall,
    path: str,
    effective_tp_ranks: int,
    expected_bytes: float,
) -> bool:
    """Return True when a calibrated AR call matches op, path, ranks, and bytes."""
    if (
        call.op != COLLECTIVE_OP_ALL_REDUCE
        or call.path != path
        or call.group_size != effective_tp_ranks
    ):
        return False
    if expected_bytes <= 0.0:
        return call.bytes is None or call.bytes <= 0
    if call.bytes is None or call.bytes <= 0:
        return False
    min_match_bytes = AR_BYTE_MATCH_MIN_RATIO * expected_bytes
    max_match_bytes = AR_BYTE_MATCH_MAX_RATIO * expected_bytes
    return min_match_bytes <= call.bytes <= max_match_bytes


def _resolve_measured_all_reduce_s(
    meas: MeasurementsData | None,
    effective_tp_ranks: int,
    path: str,
    expected_bytes: float,
) -> float | None:
    """Resolve measured all-reduce call duration in seconds matching shape and bytes."""
    if meas is None or not _is_calibrated_trace(meas) or effective_tp_ranks <= 1:
        return None
    matched = [
        call
        for call in meas.collective_calls
        if _ar_call_matches(call, path, effective_tp_ranks, expected_bytes)
    ]
    if not matched:
        return None
    values = [
        call.mean_latency_us if call.mean_latency_us is not None else call.latency_us
        for call in matched
    ]
    total_n = sum(call.n for call in matched)
    combined_us = (
        sum(val * call.n for val, call in zip(values, matched, strict=True)) / total_n
        if total_n > 0
        else sum(values) / len(values)
    )
    return combined_us * 1e-6


def _experts_hit(
    tokens_ep: int, top_k: int, num_experts: int, experts_local: int
) -> float:
    """Return expected active experts on one rank under uniform routing."""
    miss = (1.0 - min(1.0, top_k / num_experts)) ** tokens_ep
    return max(1.0, experts_local * (1.0 - miss))


def experts_hit_busiest(
    tokens_ep: int,
    top_k: int,
    num_experts: int,
    experts_local: int,
    owner_groups: int,
) -> float:
    """Return expected per-rank active experts on the busiest owner group.

    Models per-expert selection probability ``hit = 1 - (1 - min(1, top_k /
    num_experts)) ** tokens_ep``, treats the ``owner_groups`` disjoint expert
    groups of size ``E_g = num_experts // owner_groups`` as independent
    ``Binomial(E_g, hit)`` draws so ``E[max] = sum_{m=0}^{E_g - 1} (1 -
    F(m) ** owner_groups)`` in ``lgamma`` log space, and scales to per-rank
    expert equivalents by ``experts_local / E_g`` (floored at ``1.0``).

    Returns:
        Expected active experts on the busiest expert owner group.

    Raises:
        ValueError: When expert or owner group counts are non-positive or ordered wrong.
    """
    if num_experts <= 0 or experts_local <= 0 or owner_groups > num_experts:
        msg = (
            "experts_hit_busiest requires num_experts > 0, experts_local > 0, "
            f"and owner_groups <= num_experts; got num_experts={num_experts}, "
            f"experts_local={experts_local}, owner_groups={owner_groups}"
        )
        raise ValueError(msg)
    if owner_groups <= 1:
        return _experts_hit(tokens_ep, top_k, num_experts, experts_local)
    experts_per_group = num_experts // owner_groups
    hit = 1.0 - (1.0 - min(1.0, top_k / num_experts)) ** tokens_ep
    if hit <= 0.0:
        return 1.0
    if hit >= 1.0:
        return max(1.0, float(experts_local))
    log_fact_total = math.lgamma(experts_per_group + 1)
    log_hit = math.log(hit)
    log_miss = math.log1p(-hit)
    cdf = 0.0
    expected_group_max = 0.0
    for count in range(experts_per_group):
        log_pmf = (
            log_fact_total
            - math.lgamma(count + 1)
            - math.lgamma(experts_per_group - count + 1)
            + count * log_hit
            + (experts_per_group - count) * log_miss
        )
        cdf = min(1.0, cdf + math.exp(log_pmf))
        expected_group_max += 1.0 - cdf**owner_groups
    return max(1.0, expected_group_max * (experts_local / experts_per_group))


def compute_break_even_host_head_delta_us(
    scope_device_us: float,
    per_op_device_us: float,
) -> float:
    """Return host-dispatch delta (us) needed for a fused scope to break even.

    Returns:
        Non-negative latency saving threshold in microseconds.
    """
    return round(max(0.0, scope_device_us - per_op_device_us), 2)


def is_hbm_pool_overflow(
    hbm_used_bytes: float,
    hbm_capacity_bytes: float,
    hbm_utilization_cap: float,
) -> bool:
    """Return whether used HBM bytes exceed the capped HBM pool."""
    return hbm_used_bytes > hbm_utilization_cap * hbm_capacity_bytes


@dataclass(frozen=True, slots=True)
class SubchannelDequantSpec:
    """Weight and block-quantization geometry for shared subchannel VPU pricing."""

    streamed_elems: float
    block_k: int
    weight_bytes: float


def subchannel_dequant_time_s(
    spec: SubchannelDequantSpec,
    matmul_flops: float,
    vec_rate: float,
    *,
    strict: bool,
) -> float:
    """Return sub-channel dequant VPU seconds bounded by Strategy A and Strategy B.

    Strategy A: ``streamed_elems / (VECTOR_MAX_ELEMENTS_PER_WORD * vec_rate)``.
    Strategy B: ``matmul_flops / block_k / base_rate``.
    """
    if not (
        0 < spec.block_k < SUBCHANNEL_BLOCK_K_THRESHOLD
        and spec.weight_bytes < float(BF16_BYTES)
        and vec_rate > 0.0
    ):
        return 0.0
    base_rate = VECTOR_MAX_ELEMENTS_PER_WORD * vec_rate if strict else vec_rate
    strat_a_s = max(0.0, spec.streamed_elems) / (
        VECTOR_MAX_ELEMENTS_PER_WORD * vec_rate
    )
    strat_b_s = (max(0.0, matmul_flops) / spec.block_k) / base_rate
    return min(strat_a_s, strat_b_s)


def turboquant_slot_bytes(
    head_dim: int, kv_page_size: int = TURBOQUANT_DEFAULT_PAGE_SIZE
) -> float:
    """Return packed 4-bit TurboQuant KV bytes per token per KV head."""
    if kv_page_size not in TURBOQUANT_SUPPORTED_PAGE_SIZES:
        msg = (
            "turboquant_4bit_nc requires kv_page_size in "
            f"{TURBOQUANT_SUPPORTED_PAGE_SIZES}, got {kv_page_size}"
        )
        raise errors.MegakernelConfigError(msg)
    # Packed 4-bit K + V per token plus 6B metadata header, padded to 8-word sublanes.
    kv_payload_bytes = round(2 * head_dim * DTYPE_BYTES["turboquant_4bit_nc"])
    slot_size = kv_payload_bytes + TURBOQUANT_HEADER_BYTES
    raw_words = ceil(kv_page_size * slot_size / TURBOQUANT_WORD_BYTES)
    aligned_words = (
        (raw_words + TURBOQUANT_SUBLANE_WORDS - 1) // TURBOQUANT_SUBLANE_WORDS
    ) * TURBOQUANT_SUBLANE_WORDS
    return float(aligned_words * TURBOQUANT_WORD_BYTES) / float(kv_page_size)


def compute_hadamard_kv_bf16_flops(
    kv_dtype: str,
    head_dims: tuple[int, int, int],
    active_tokens: int,
    local_attn_layers: int,
) -> float:
    """Return matrix-unit BF16 Hadamard rotation FLOPs for 4-bit KV cache dtypes."""
    local_attn_heads, local_kv_heads, head_dim = head_dims
    dtype_name = canonical_kv_dtype(kv_dtype)
    if dtype_name == "int4_per_token_head":
        # Online rotation of Q, O, K, and V: 2 attn projections + 2 KV projections.
        rotated_heads = 2 * local_attn_heads + 2 * local_kv_heads
    elif dtype_name == "turboquant_4bit_nc":
        # Norm-corrected TurboQuant rotates Q and K once each (skips V/O rotation).
        rotated_heads = local_attn_heads + local_kv_heads
    else:
        return 0.0
    return float(
        2 * head_dim * head_dim * rotated_heads * active_tokens * local_attn_layers
    )


def compute_hyper_connection_terms(
    profile: ModelProfile,
    layers_local: int,
    eff_tp: int,
    active_tokens: int,
    *,
    include_final_mixer: bool = True,
) -> tuple[int, float, float]:
    """Return per-rank HC BF16 parameter count, matmul FLOPs, and Sinkhorn ops."""
    hyper_connection = profile.hyper_connection
    if (
        hyper_connection is None
        or hyper_connection.num_streams <= 1
        or layers_local <= 0
    ):
        return 0, 0.0, 0.0
    tp_ranks = max(1, eff_tp)
    streams = hyper_connection.num_streams
    hidden_local = ceil(profile.hidden_size / tp_ranks)
    mixer_scale = 1.0 if include_final_mixer else 0.0
    params_local = hyper_connection_param_count(
        hyper_connection, layers_local, hidden_local, final_mixer_scale=mixer_scale
    )
    if hyper_connection.kind == "lowrank":
        return params_local, 2.0 * float(params_local) * float(active_tokens), 0.0
    flops = 2.0 * float(params_local) * float(active_tokens) + 2.0 * float(
        SUBLAYER_BOUNDARIES_PER_LAYER * layers_local * active_tokens
    ) * float(streams * streams * hidden_local)
    sinkhorn_vector_ops = float(
        SUBLAYER_BOUNDARIES_PER_LAYER
        * layers_local
        * active_tokens
        * streams
        * streams
        * SINKHORN_VECTOR_OPS_PER_ENTRY_ITERATION
        * hyper_connection.sinkhorn_iters
    )
    return params_local, flops, sinkhorn_vector_ops


def compute_attention_params(
    profile: ModelProfile, eff_tp: int, kv_split: int, dcp: int = 1
) -> tuple[int, int, int, float]:
    """Compute local head counts, Q projection dim, and attention parameter count.

    Local K/V projections keep full weight rows per rank across DCP context shards on
    the `kv_heads` span (`max(1, eff_tp // kv_split)`); on `tp_group`, each rank owns
    `ceil(num_kv_heads / eff_tp)` KV weight heads regardless of `dcp`.
    """
    head_dim = profile.head_dim
    kv_lora = profile.kv_lora_rank
    qk_nope = profile.qk_nope_head_dim or head_dim
    qk_rope = profile.qk_rope_head_dim
    local_attn_heads = max(1, ceil(profile.num_attention_heads / eff_tp))
    local_kv_heads = wide_dcp_kv_heads_per_rank(
        profile.num_kv_heads, eff_tp, max(1, kv_split, dcp), profile.dcp_span
    )
    local_kv_weight_heads = (
        max(1, ceil(profile.num_kv_heads / eff_tp))
        if profile.dcp_span == "tp_group"
        else local_kv_heads
    )
    q_dim = local_attn_heads * head_dim
    hidden = profile.hidden_size
    attn_gate_params = hidden * q_dim if profile.has_attn_output_gate else 0
    if profile.o_lora_rank > 0 and kv_lora == 0:
        q_projection_params = (
            profile.q_lora_rank * hidden + q_dim * profile.q_lora_rank
            if profile.q_lora_rank > 0
            else q_dim * hidden
        )
        shared_mqa = (
            profile.sparse_attn is not None and profile.sparse_attn.shared_kv_mqa
        )
        kv_projection_params = (
            (1 if shared_mqa else 2) * local_kv_weight_heads * head_dim * hidden
        )
        o_lora_a_params = profile.o_lora_rank * q_dim
        o_lora_b_params = hidden * max(
            1, ceil(profile.o_groups * profile.o_lora_rank / eff_tp)
        )
        return (
            local_attn_heads,
            local_kv_heads,
            q_dim,
            float(
                q_projection_params
                + kv_projection_params
                + o_lora_a_params
                + o_lora_b_params
                + attn_gate_params
            ),
        )
    total_q_dim = local_attn_heads * (qk_nope + qk_rope)
    mla_proj_params = (
        profile.q_lora_rank * (hidden + total_q_dim)
        if profile.q_lora_rank
        else hidden * total_q_dim
    ) + hidden * (kv_lora + qk_rope + q_dim)
    attention_params = (
        mla_proj_params
        + kv_lora * local_attn_heads * (qk_nope + head_dim)
        + attn_gate_params
        if kv_lora
        else hidden * 2 * (q_dim + local_kv_weight_heads * head_dim) + attn_gate_params
    )
    return local_attn_heads, local_kv_heads, q_dim, float(attention_params)


def _sparse_indexer_proj_params(
    sparse_attn: SparseAttnSpec,
    profile: ModelProfile,
    effective_tp_ranks: int,
    index_layers: int,
    index_owner_count: int | None = None,
) -> tuple[float, float]:
    """Return `(query_proj_params_per_layer, key_weight_bf16_params_per_layer)`."""
    if sparse_attn.index_heads <= 0 or sparse_attn.index_dim <= 0 or index_layers <= 0:
        return 0.0, 0.0
    if sparse_attn.kind == "qsa":
        # QSA index projection uses ReplicatedLinear across TP ranks.
        indexer_projection_params = float(
            (sparse_attn.index_heads + sparse_attn.index_kv_heads)
            * sparse_attn.index_dim
            * profile.hidden_size
        )
        return 0.0, indexer_projection_params
    if sparse_attn.kind == "msa":
        local_q_heads = local_sparse_index_heads(sparse_attn, effective_tp_ranks)
        indexer_projection_params = float(
            (local_q_heads + sparse_attn.index_kv_heads)
            * sparse_attn.index_dim
            * profile.hidden_size
        )
        return indexer_projection_params, 0.0
    owner_count = (
        len(sparse_attn.index_owners)
        if index_owner_count is None
        else index_owner_count
    )
    indexer_query_params = float(
        ceil(sparse_attn.index_heads * sparse_attn.index_dim / effective_tp_ranks)
        * (profile.q_lora_rank or profile.hidden_size)
    )
    indexer_key_weight_params = (
        (float(owner_count) / float(index_layers))
        * profile.hidden_size
        * (
            sparse_attn.index_dim
            + local_sparse_index_heads(sparse_attn, effective_tp_ranks)
        )
    )
    return indexer_query_params, indexer_key_weight_params


def _compute_layer_parts(
    profile: ModelProfile,
    sharding: tuple[int, int, int, int, int],
) -> _LayerParamParts:
    """Compute sharded layer head counts, FFN/MoE dimensions, and parameter totals."""
    tp_ranks, kv_split, ep, eff_latent_tp, dcp = sharding
    local_attn_heads, local_kv_heads, q_dim, attn_params = compute_attention_params(
        profile, tp_ranks, kv_split, dcp
    )
    hidden = profile.hidden_size
    has_linear = profile.num_linear_layers > 0
    local_key_heads = (
        max(1, ceil(profile.linear_key_heads / tp_ranks)) if has_linear else 0
    )
    local_val_heads = (
        max(1, ceil(profile.linear_value_heads / tp_ranks)) if has_linear else 0
    )
    z_dim = local_val_heads * profile.linear_value_dim
    qkv_proj_dim = 2 * local_key_heads * profile.linear_key_dim + z_dim
    linear_attn_params = float(hidden * (qkv_proj_dim + 2 * z_dim) * has_linear)
    has_moe = profile.num_moe_layers != 0 and profile.num_experts > 0
    experts_local = (profile.num_experts // ep) if has_moe else 0
    ep_tp = gcd(ep, tp_ranks)
    ep_dp = ep // ep_tp
    dense_ffn_params = (
        float(3 * hidden * ceil(profile.intermediate_size / tp_ranks))
        if profile.intermediate_size > 0
        else 0.0
    )
    shared_expert_params = (
        float(3 * hidden * ceil(profile.shared_expert_intermediate_size / tp_ranks))
        if profile.shared_expert_intermediate_size > 0
        else 0.0
    )
    local_moe_inter = (
        ceil(profile.moe_intermediate_size / max(1, tp_ranks // ep_tp))
        if has_moe
        else 0
    )
    routed_hidden = profile.routed_expert_hidden_size or hidden
    routed_expert_params = float(3 * routed_hidden * local_moe_inter)
    latent_proj_params = (
        (2.0 * hidden * profile.routed_expert_hidden_size) / eff_latent_tp
        if 0 < profile.routed_expert_hidden_size < hidden and has_moe
        else 0.0
    )
    idx_active = has_dsa_profile(profile)
    indexer_query_proj_params = (
        float(
            (profile.q_lora_rank or hidden)
            * profile.index_n_heads
            * profile.index_head_dim
        )
        if idx_active
        else 0.0
    )
    indexer_key_weight_proj_params = (
        float(hidden * (profile.index_head_dim + profile.index_n_heads))
        if idx_active
        else 0.0
    )
    return _LayerParamParts(
        nh_local=local_attn_heads,
        kvh_local=local_kv_heads,
        q_dim=q_dim,
        vh_local=local_val_heads,
        kh_local=local_key_heads,
        i_exp_local=local_moe_inter,
        attn_params=attn_params,
        linear_attn_params=linear_attn_params,
        dense_ffn_params=dense_ffn_params,
        shared_expert_params=shared_expert_params,
        routed_expert_params=routed_expert_params,
        latent_proj_params=latent_proj_params,
        indexer_query_proj_params=indexer_query_proj_params,
        indexer_key_weight_proj_params=indexer_key_weight_proj_params,
        experts_local=experts_local,
        ep_dp=ep_dp,
    )


def compute_decoder_param_count(profile: ModelProfile) -> int:
    """Return unsharded decoder-only parameter count using advisor physics math.

    Uses the exact same layer parameter builder as `_ScopeContextBuilder` at
    `tp=1, ep=1, dcp=1` so weight totals stay in sync with HuggingFace totals.

    Returns:
        Total unsharded decoder parameter count.
    """
    local_attn = profile.num_attention_layers
    local_moe = max(0, profile.num_moe_layers)
    local_lin = profile.num_linear_layers
    sparse = profile.sparse_attn
    local_indexer = _count_local_indexer_layers(profile, profile.num_layers, local_attn)
    parts = _compute_layer_parts(profile, (1, 1, 1, 1, 1))
    indexer_query_params, indexer_key_weight_params = (
        _sparse_indexer_proj_params(
            sparse,
            profile,
            1,
            local_indexer,
            len(sparse.index_owners),
        )
        if sparse is not None
        else (parts.indexer_query_proj_params, parts.indexer_key_weight_proj_params)
    )
    base_dense = (
        local_attn * parts.attn_params
        + local_indexer * indexer_query_params
        + local_lin * parts.linear_attn_params
        + (profile.num_layers - local_moe) * parts.dense_ffn_params
        + local_moe * (parts.shared_expert_params + parts.latent_proj_params)
    )
    total = (
        base_dense
        + local_moe * profile.num_experts * parts.routed_expert_params
        + local_moe * profile.hidden_size * profile.num_experts
        + local_indexer * indexer_key_weight_params
        + hyper_connection_total_params(profile)
        + sum(host_table.dense_proj_params for host_table in profile.host_tables)
    )
    return round(total)


def _owner_rank_layout(
    owner: SparseCacheOwner,
    profile: ModelProfile,
    effective_tp_ranks: int,
    kv_group_heads: int,
) -> tuple[float, int]:
    """Return `(replication_multiplier, stored_kv_heads_per_rank)` for `owner`."""
    if owner.replication == "kv_head_group":
        return float(kv_group_heads), kv_group_heads
    if owner.replication == "tp_sharded":
        stored_kv_heads = max(
            1, ceil(profile.num_kv_heads / max(1, effective_tp_ranks))
        )
        return 1.0 / max(1, effective_tp_ranks), stored_kv_heads
    return 1.0, profile.num_kv_heads


def _owner_stored_tokens_per_record(
    owner: SparseCacheOwner,
    profile: ModelProfile,
    replication_multiplier: float,
    stored_kv_heads: int,
    *,
    is_index: bool,
) -> float:
    """Return stored token vector count per `owner` record from `record_elems`."""
    record_tokens = max(1.0, owner.record_tokens)
    per_rank_elems = float(owner.record_elems) * (
        1.0 if owner.replication == "kv_head_group" else replication_multiplier
    )
    if is_index:
        sparse = profile.sparse_attn
        if sparse is not None and sparse.index_dim > 0:
            heads_in_record = (
                1
                if owner.replication == "kv_head_group" or sparse.index_kv_heads <= 0
                else sparse.index_kv_heads
            )
            elems_per_vec = float(heads_in_record * sparse.index_dim)
        else:
            elems_per_vec = float(max(1, profile.index_head_dim or owner.record_elems))
    elif profile.kv_lora_rank > 0:
        elems_per_vec = float(max(1, profile.kv_lora_rank + profile.qk_rope_head_dim))
    else:
        shared_mqa = (
            profile.sparse_attn is not None and profile.sparse_attn.shared_kv_mqa
        )
        tok_width = profile.head_dim if shared_mqa else (2 * profile.head_dim)
        heads_in_record = (
            1 if owner.replication == "kv_head_group" else max(1, stored_kv_heads)
        )
        elems_per_vec = float(max(1, heads_in_record * tok_width))
    return min(record_tokens, max(1.0, per_rank_elems / max(1.0, elems_per_vec)))


def owner_record_bytes(
    owner: SparseCacheOwner,
    profile: ModelProfile,
    workload: WorkloadSpec,
    kv_cache_config: tuple[str, float, int, int, bool],
) -> float:
    """Return per-record bytes on one rank for a KV or index `SparseCacheOwner`."""
    kv_dtype, kv_bytes_per_elem, effective_tp_ranks, kv_group_heads, is_index = (
        kv_cache_config
    )
    replication_multiplier, stored_kv_heads = _owner_rank_layout(
        owner, profile, effective_tp_ranks, kv_group_heads
    )
    if owner.elem_bytes is not None:
        return (
            owner.record_elems * owner.elem_bytes + owner.record_overhead_bytes
        ) * replication_multiplier
    stored_tokens = _owner_stored_tokens_per_record(
        owner,
        profile,
        replication_multiplier,
        stored_kv_heads,
        is_index=is_index,
    )
    if is_index:
        if kv_dtype == "int4_per_token_head":
            return (
                owner.record_elems * kv_bytes_per_elem
                + INT4_INDEX_SCALE_OVERHEAD_BYTES * stored_tokens
                + owner.record_overhead_bytes
            ) * replication_multiplier
        # TurboQuant keeps sparse index keys in FP8 rather than 4-bit.
        index_elem_bytes = (
            DTYPE_BYTES["fp8"]
            if kv_dtype == "turboquant_4bit_nc"
            else kv_bytes_per_elem
        )
        return (
            owner.record_elems * index_elem_bytes + owner.record_overhead_bytes
        ) * replication_multiplier
    if kv_dtype == "turboquant_4bit_nc":
        heads_per_record = owner.record_elems / max(1, 2 * profile.head_dim)
        return (
            heads_per_record
            * turboquant_slot_bytes(profile.head_dim, workload.kv_page_size)
            + owner.record_overhead_bytes
        ) * replication_multiplier
    if kv_dtype == "int4_per_token_head":
        scale_tiles = max(1, ceil(stored_kv_heads / INT4_SCALE_PAGE_MAX_KV_HEADS))
        return (
            owner.record_elems * kv_bytes_per_elem + owner.record_overhead_bytes
        ) * replication_multiplier + (
            scale_tiles * INT4_SCALE_PAGE_BYTES_PER_TOK * stored_tokens
        )
    return (
        owner.record_elems * kv_bytes_per_elem + owner.record_overhead_bytes
    ) * replication_multiplier


def _count_local_indexer_layers(
    profile: ModelProfile,
    layers_local: int,
    local_attn: int,
    stage_slice: StageSlice | None = None,
) -> int:
    """Return active local indexer layer count for sparse or legacy DSA models."""
    sparse = profile.sparse_attn
    if sparse is None:
        if not has_dsa_profile(profile):
            return 0
        if stage_slice is not None:
            return stage_slice.indexer_layers
        return min(
            local_attn,
            ceil(
                profile.num_indexer_layers * layers_local / max(1, profile.num_layers)
            ),
        )
    active_layers = 0
    if sparse.index_heads > 0 and sparse.index_dim > 0 and local_attn > 0:
        _, index_owners = synthesize_homogeneous_owners(sparse, profile, local_attn)
        if sparse.index_owners and any(owner.users for owner in index_owners):
            start = 0 if stage_slice is None else stage_slice.start_layer
            end = profile.num_layers if stage_slice is None else stage_slice.end_layer
            unique_users = {
                layer_idx
                for owner in index_owners
                for layer_idx in owner.users
                if start <= layer_idx < end
            }
            active_layers = min(local_attn, len(unique_users))
        elif index_owners:
            active_layers = local_attn
    return active_layers


def _ced_decoder_token_fractions(
    profile: ModelProfile,
    workload: WorkloadSpec,
    layers_local: int,
    token_counts: tuple[int, int, int],
    stage_slice: StageSlice | None = None,
) -> tuple[float, float, int]:
    """Return `(ced_scale, dec_prefill_rows, vmem_active_tokens)`."""
    batch_local, prefill_chunk_tokens, decode_tokens_in_step = token_counts
    active_tokens = prefill_chunk_tokens + decode_tokens_in_step
    if (
        workload.effective_execution != "ced"
        or workload.phase not in ("prefill", "mixed")
        or active_tokens <= 0
        or layers_local <= 0
        or not ced_has_potential_row_reduction(profile)
    ):
        return 1.0, float(prefill_chunk_tokens), active_tokens
    if stage_slice is not None:
        enc_layers_local = stage_slice.ced_encoder_layers
        dec_layers_local = stage_slice.ced_decoder_layers
        dec_start = max(stage_slice.start_layer, profile.ced_boundary)
        dec_end = stage_slice.end_layer
    else:
        enc_layers_local = min(
            layers_local,
            ceil(profile.ced_boundary * layers_local / max(1, profile.num_layers)),
        )
        dec_layers_local = max(0, layers_local - enc_layers_local)
        dec_start = max(0, profile.num_layers - dec_layers_local)
        dec_end = profile.num_layers
    if dec_layers_local <= 0 or dec_end <= dec_start:
        return 1.0, float(prefill_chunk_tokens), active_tokens
    uncached_isl = max(1, round(workload.isl * (1.0 - workload.prefix_hit_rate)))
    dec_rows = [
        ced_decoder_rows_for_layer(profile, layer_idx, uncached_isl)
        for layer_idx in range(dec_start, dec_end)
    ]
    avg_rows_per_req = float(sum(dec_rows)) / float(len(dec_rows))
    dec_prefill_rows = _amortized_ced_decoder_prefill_rows(
        prefill_chunk_tokens, avg_rows_per_req, uncached_isl
    )
    decoder_tokens_per_layer = float(decode_tokens_in_step) + dec_prefill_rows
    ced_scale = (
        float(enc_layers_local) * float(active_tokens)
        + float(dec_layers_local) * decoder_tokens_per_layer
    ) / float(layers_local * active_tokens)
    if enc_layers_local > 0:
        vmem_active_tokens = active_tokens
    else:
        if workload.phase == "mixed" or workload.chunk_size > 0:
            req_cap = min(
                batch_local,
                max(1, ceil(prefill_chunk_tokens / uncached_isl)),
            )
        else:
            req_cap = max(1, ceil(batch_local / max(1, workload.microbatches or 1)))
        vmem_prefill_rows = min(prefill_chunk_tokens, req_cap * max(dec_rows))
        vmem_active_tokens = decode_tokens_in_step + vmem_prefill_rows
    return ced_scale, dec_prefill_rows, vmem_active_tokens


@dataclass(frozen=True, slots=True)
class _HostTableTerms:
    """Per-stage host/HBM table HBM, H2D, projection, and TP collective totals."""

    hbm_bytes: float
    read_bytes: float
    h2d_bytes: float
    h2d_time_s: float
    local_proj_params: int
    proj_flops: float
    ar_bytes: float
    ar_calls: int


def _host_table_shard_divisor(
    shard_axis: str, effective_tp_ranks: int, dp: int, cores_per_host: int
) -> int:
    """Return per-core HBM shard divisor for a host or HBM lookup table."""
    tp_ranks = max(1, effective_tp_ranks)
    host_cores = max(1, cores_per_host)
    if shard_axis == "tp":
        return tp_ranks
    if shard_axis == "dp_local":
        return max(1, min(dp, max(1, host_cores // tp_ranks)))
    return max(1, min(tp_ranks * dp, host_cores))


def _amortized_ced_decoder_prefill_rows(
    prefill_rows: int, rows_per_request: float, uncached_isl: int
) -> float:
    """Return amortized CED decoder prompt rows over one prefill chunk."""
    return float(prefill_rows) * min(1.0, float(rows_per_request) / float(uncached_isl))


def _host_table_layer_ced_scale(
    profile: ModelProfile,
    layer_idx: int,
    token_counts: tuple[int, int, int, int],
    *,
    ced_active: bool,
) -> float:
    """Return active-token CED scale factor for host-table lookups at `layer_idx`."""
    uncached_isl, prefill_rows, decode_tokens, active_tokens = token_counts
    if not ced_active or active_tokens <= 0 or layer_idx < profile.ced_boundary:
        return 1.0
    rows = ced_decoder_rows_for_layer(profile, layer_idx, uncached_isl)
    dec_prefill = _amortized_ced_decoder_prefill_rows(prefill_rows, rows, uncached_isl)
    return (float(decode_tokens) + dec_prefill) / float(active_tokens)


def _host_table_stage_fractions(
    profile: ModelProfile,
    layers: tuple[int, ...],
    stage_slice: StageSlice,
    pp_stages: int,
    ced_terms: tuple[bool, float, tuple[int, int, int, int]],
) -> tuple[float, float, int]:
    """Return `(stage_frac, stage_ced_frac, stage_layer_count)` for one table."""
    ced_active, ced_scale, token_counts = ced_terms
    if not layers:
        stage_frac = 1.0 / float(max(1, pp_stages))
        return stage_frac, stage_frac * ced_scale, 1
    layer_count = len(layers)
    stage_layers = [
        layer_idx
        for layer_idx in layers
        if stage_slice.start_layer <= layer_idx < stage_slice.end_layer
    ]
    if not stage_layers:
        return 0.0, 0.0, 0
    stage_frac = float(len(stage_layers)) / float(layer_count)
    scaled_sum = sum(
        _host_table_layer_ced_scale(
            profile, layer_idx, token_counts, ced_active=ced_active
        )
        for layer_idx in stage_layers
    )
    return stage_frac, scaled_sum / float(layer_count), len(stage_layers)


def _compute_host_table_context_terms(
    profile: ModelProfile,
    workload: WorkloadSpec,
    stage_slice: StageSlice,
    eval_dims: tuple[int, int, int, int, int, int],
    chip_spec: ChipSpec,
) -> _HostTableTerms:
    """Compute host-table HBM, PCIe H2D, projection FLOPs, and TP AR terms."""
    if not profile.host_tables:
        return _HostTableTerms(0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0)
    (
        effective_tp_ranks,
        batch_local,
        active_tokens,
        uncached_isl,
        prefill_rows,
        decode_tokens,
    ) = eval_dims
    pp_stages = max(1, workload.pp)
    ced_active = (
        workload.effective_execution == "ced"
        and workload.phase in ("prefill", "mixed")
        and active_tokens > 0
        and profile.ced_boundary > 0
        and ced_has_potential_row_reduction(profile)
    )
    ced_scale, _, _ = _ced_decoder_token_fractions(
        profile,
        workload,
        stage_slice.num_layers,
        (batch_local, prefill_rows, decode_tokens),
        stage_slice=stage_slice,
    )
    token_counts = (uncached_isl, prefill_rows, decode_tokens, active_tokens)
    stage_hbm = stage_read = stage_h2d_bytes = proj_flops = ar_bytes = 0.0
    stage_proj = ar_calls = 0
    for host_table in profile.host_tables:
        is_hbm = effective_host_table_hbm_resident(host_table, workload)
        if not host_table.layers and not is_hbm:
            msg = (
                "Host-table offload requires non-empty layers for table "
                f"{host_table.name!r}"
            )
            raise errors.MegakernelConfigError(msg)
        stage_frac, stage_ced_frac, stage_layer_count = _host_table_stage_fractions(
            profile,
            host_table.layers,
            stage_slice,
            pp_stages,
            (ced_active, ced_scale, token_counts),
        )
        if stage_frac <= 0.0:
            continue
        divisor = _host_table_shard_divisor(
            host_table.shard_axis,
            effective_tp_ranks,
            workload.dp,
            chip_spec.cores_per_host,
        )
        raw_proj_params = host_table.dense_proj_params * stage_frac
        # Replicated dense projections stay unsharded across TP ranks.
        proj_params = (
            ceil(raw_proj_params)
            if host_table.replicated_projection
            else ceil(raw_proj_params / max(1, effective_tp_ranks))
        )
        stage_proj += proj_params
        stage_hbm += (
            float(host_table.state_bytes_per_request * batch_local) * stage_frac
        )
        ced_ratio = stage_ced_frac / stage_frac
        proj_flops += 2.0 * float(active_tokens) * float(proj_params) * ced_ratio
        step_lookup_bytes = (
            float(active_tokens) * host_table.h2d_bytes_per_token * stage_ced_frac
        )
        if is_hbm:
            stage_hbm += (
                float(host_table.table_bytes_total) / float(divisor)
            ) * stage_frac
            if host_table.shard_axis == "tp":
                stage_read += step_lookup_bytes / float(divisor)
                if effective_tp_ranks > 1 and step_lookup_bytes > 0.0:
                    # Dequantized TP rows in activation BF16 undergo TP all-reduce.
                    ar_bytes += step_lookup_bytes * float(BF16_BYTES)
                    ar_calls += stage_layer_count
            else:
                stage_read += step_lookup_bytes
        else:
            stage_h2d_bytes += step_lookup_bytes
    return _HostTableTerms(
        hbm_bytes=stage_hbm + stage_proj * float(BF16_BYTES),
        read_bytes=stage_read,
        h2d_bytes=stage_h2d_bytes,
        h2d_time_s=stage_h2d_bytes / chip_spec.pcie_h2d_bw_bytes_per_s,
        local_proj_params=stage_proj,
        proj_flops=proj_flops,
        ar_bytes=ar_bytes,
        ar_calls=ar_calls,
    )


def kv_bytes_per_token(
    profile: ModelProfile,
    workload: WorkloadSpec,
    local_kv_heads: int,
    kv_bytes: float,
    token_split_divisor: int,
) -> tuple[str, float]:
    """Return normalized `kv_dtype` and per-token KV cache bytes per layer."""
    kv_dtype = canonical_kv_dtype(profile.kv_dtype)
    if profile.kv_lora_rank == 0 and kv_dtype == "turboquant_4bit_nc":
        bytes_per_token = (
            local_kv_heads
            * turboquant_slot_bytes(profile.head_dim, workload.kv_page_size)
            * profile.kv_compress_factor
            / token_split_divisor
        )
        return kv_dtype, bytes_per_token
    if profile.kv_lora_rank == 0 and kv_dtype == "int4_per_token_head":
        scale_tiles = max(1, ceil(local_kv_heads / INT4_SCALE_PAGE_MAX_KV_HEADS))
        bytes_per_token = (
            (
                2.0 * local_kv_heads * profile.head_dim * kv_bytes
                + scale_tiles * INT4_SCALE_PAGE_BYTES_PER_TOK
            )
            * profile.kv_compress_factor
            / token_split_divisor
        )
        return kv_dtype, bytes_per_token
    unscaled_kv_elems = (
        (profile.kv_lora_rank + profile.qk_rope_head_dim)
        if profile.kv_lora_rank
        else 2.0 * local_kv_heads * profile.head_dim
    )
    return (
        kv_dtype,
        unscaled_kv_elems * kv_bytes * profile.kv_compress_factor / token_split_divisor,
    )


@dataclass(frozen=True, slots=True)
class _WeightParamTotals:
    """Per-rank parameter, static weight byte, and host-table totals."""

    hc_matmul_flops: float
    hc_sinkhorn_vector_ops: float
    host_table_hbm_bytes: float
    host_table_read_bytes: float
    host_h2d_bytes: float
    host_h2d_time_s: float
    local_table_proj_params: int
    host_table_proj_flops: float
    host_table_ar_calls: int
    host_table_ar_bytes: float
    base_dense_params: float
    static_weight_bytes: float
    exp_bytes: float
    layer_dense_weight_bytes: int


@dataclass(frozen=True, slots=True)
class _KvAndStateBytes:
    """Resident and per-step read bytes for KV cache and recurrent state."""

    token_split_divisor: int
    kv_dtype: str
    kv_bytes_per_tok: float
    resident_kv_bytes: float
    kv_cache_read_bytes: float
    recurrent_state_rw_bytes: float


@dataclass(frozen=True, slots=True)
class _StepFlops:
    """Scaled dense, KV, and routed-MoE FLOPs with CED scale factor."""

    flops_dense: float
    flops_kv: float
    flops_moe: float
    ced_scale: float
    weight_dense_flops_per_tok: float
    weight_moe_flops_per_tok: float


@dataclass(frozen=True, slots=True)
class _VmemAndFusionLayout:
    """Scratch sizes, VMEM budget, staging caps, and fusion group counts."""

    vmem_budget: int
    single_layer_dense_staging_bytes: int
    single_layer_expert_staging_bytes: int
    first_slot_bytes: float
    gqa_scratch: int
    gdn_scratch: int
    ffn_scratch: int
    num_segments: int
    num_layer_groups: int
    single_call_rows: int
    per_token_fused_bytes: int
    row_floor: int
    has_fusion_break: bool
    per_token_fused_bytes_masked: int = 0
    per_token_fused_bytes_grouped: int = 0


class _ScopeContextBuilder:
    """Assembles per-core weights, FLOPs, VMEM scratches, and collectives."""

    def __init__(
        self,
        profile: ModelProfile,
        workload: WorkloadSpec,
        chip_spec: ChipSpec,
        stage_slice: StageSlice | None = None,
        *,
        include_pp_handoff: bool = True,
        stage_plan: StagePlan | None = None,
    ) -> None:
        """Initialize workload geometry, sharding counts, and layer parts."""
        self.profile, self.workload, self.chip_spec = profile, workload, chip_spec
        mesh = resolve_effective_mesh(workload, chip_spec)
        self.eff_tp, self.kv_split, self.eff_pcp, self.eff_dcp, self.max_ici_cores = (
            mesh.eff_tp,
            mesh.eff_kv_split,
            mesh.eff_pcp,
            mesh.eff_dcp,
            mesh.max_ici_cores,
        )
        self.kv_seq_split = max(1, self.kv_split, self.eff_pcp)
        self.include_pp_handoff = include_pp_handoff
        self.stage_slice_explicit = stage_slice is not None
        self.stage_plan = (
            stage_plan
            if stage_plan is not None
            else build_stage_plan(profile, workload, chip_spec)
        )
        self.active_stage = stage_slice or self.stage_plan.slowest_stage
        self.uncached_isl = max(
            1, round(workload.isl * (1.0 - workload.prefix_hit_rate))
        )
        uncached_isl = self.uncached_isl
        self.batch_local = ceil(workload.batch / workload.dp)
        self.prefill_tokens_per_req = (
            workload.chunk_size or self.uncached_isl
            if workload.phase in ("prefill", "mixed")
            else 0
        )
        self.chunk_tokens = ceil(
            (workload.chunk_size or self.uncached_isl) / self.eff_pcp
        )
        self.layers_local = self.active_stage.num_layers
        self.eff_ctx = workload.context or (
            workload.isl + (0 if workload.phase == "prefill" else workload.osl // 2)
        )
        spec_tok = workload.spec_tokens
        self.verify_tokens = (
            max(1, spec_tok) + 1
            if workload.phase == "verify"
            else (spec_tok + 1 if spec_tok > 0 else 1)
        )
        prefill_tokens = (
            ceil(workload.chunk_size / self.eff_pcp)
            if workload.chunk_size
            else ceil(
                self.batch_local
                * self.uncached_isl
                / max(1, (workload.microbatches or 1) * self.eff_pcp)
            )
        )
        self.decode_tokens = (
            0
            if workload.phase == "prefill"
            else self.batch_local
            * (1 if workload.phase == "decode" else self.verify_tokens)
        )
        self.prefill_rows = (
            prefill_tokens
            if workload.phase == "prefill"
            else (self.chunk_tokens if workload.phase == "mixed" else 0)
        )
        self.active_tokens = self.decode_tokens + self.prefill_rows
        self.real_step_tokens = (
            float(
                workload.chunk_size
                or (self.batch_local * uncached_isl)
                / max(1, workload.microbatches or 1)
            )
            if workload.phase == "prefill"
            else float(
                self.decode_tokens
                + (
                    workload.chunk_size or uncached_isl
                    if workload.phase == "mixed"
                    else 0
                )
            )
        )
        self.kv_read_batches = (
            min(
                float(self.batch_local),
                max(
                    1.0,
                    (prefill_tokens * self.eff_pcp) / max(1, self.uncached_isl),
                ),
            )
            if workload.phase == "prefill"
            else float(self.batch_local)
        )
        self.local_attn = self.active_stage.attn_layers
        self.local_moe = self.active_stage.moe_layers
        self.local_lin = self.active_stage.linear_layers
        self.local_indexer = (
            _count_local_indexer_layers(
                profile,
                self.layers_local,
                self.local_attn,
                stage_slice=self.active_stage,
            )
            if profile.sparse_attn is not None
            else self.active_stage.indexer_layers
        )
        (
            self.ced_scale,
            self.dec_prefill_rows,
            self.vmem_active_tokens,
        ) = _ced_decoder_token_fractions(
            profile,
            workload,
            self.layers_local,
            (self.batch_local, self.prefill_rows, self.decode_tokens),
            stage_slice=self.active_stage,
        )
        cores_per_chip = chip_spec.cores_per_device * chip_spec.devices_per_chip
        eff_latent_tp = (
            workload.latent_proj_tp
            if workload.latent_proj_tp > 0
            else (
                MEGACORE_CORES
                if cores_per_chip >= MEGACORE_CORES and self.eff_tp >= MEGACORE_CORES
                else 1
            )
        )
        self.parts = _compute_layer_parts(
            profile,
            (
                self.eff_tp,
                self.kv_split,
                workload.ep,
                eff_latent_tp,
                effective_dcp(workload),
            ),
        )
        self.token_residual_bytes = (
            self.active_tokens * profile.hidden_size * float(BF16_BYTES)
        )

    def _ced_prefill_gather_blocks(self, rows_per_req: float) -> float:
        """Return prefill gather block count for a layer with `rows_per_req`."""
        if self.prefill_rows <= 0:
            return 0.0
        if self.workload.chunk_size > 0 or self.workload.phase == "mixed":
            return float(ceil(rows_per_req / ATTN_TILE_TOKENS)) * (
                float(self.prefill_rows) / float(self.uncached_isl)
            )
        return float(
            ceil(
                (float(self.prefill_rows) * rows_per_req / float(self.uncached_isl))
                / ATTN_TILE_TOKENS
            )
        )

    def _build_sparse_attn_terms(
        self,
        sparse_attn: SparseAttnSpec,
        kv_bytes_per_element: float,
        unbounded_attn_tokens: float,
    ) -> dict[str, float | bool]:
        """Price QSA, CSA2+SWA, and MSA sparse caches, scans, and attended tokens."""
        profile, workload, parts = self.profile, self.workload, self.parts
        kv_dtype = canonical_kv_dtype(profile.kv_dtype)
        attended_cap_tokens = sparse_attn.window_tokens + sparse_attn.select_tokens
        attended_tokens = (
            min(unbounded_attn_tokens, float(attended_cap_tokens))
            if attended_cap_tokens > 0
            else unbounded_attn_tokens
        )
        kv_seq_split = float(self.kv_seq_split)
        active_token_divisor = float(self.kv_split)
        has_explicit_owners = bool(sparse_attn.kv_owners or sparse_attn.index_owners)
        pp_layer_fraction = (
            float(self.layers_local) / max(1, profile.num_layers)
            if has_explicit_owners
            else 1.0
        )
        stage = self.active_stage
        kv_owners, index_owners = synthesize_homogeneous_owners(
            sparse_attn, profile, self.local_attn
        )
        has_separate_swa = sparse_attn.has_separate_window
        # When SWA reads its own cache (`has_separate_swa`), SWA covers
        # `min(C, W)` tokens and main KV owners read at most `select_tokens`
        # from the remaining `max(0, C - W)` outside-window tokens.
        kv_owner_attended_tokens = (
            min(
                max(0.0, unbounded_attn_tokens - float(sparse_attn.window_tokens)),
                float(sparse_attn.select_tokens),
            )
            if has_separate_swa
            else attended_tokens
        )
        is_gather = (
            sparse_attn.select_tokens > 0
            and bool(kv_owners)
            and unbounded_attn_tokens > float(attended_cap_tokens)
        )
        proj_kvh = (
            max(1, ceil(profile.num_kv_heads / self.eff_tp))
            if profile.num_kv_heads > 0
            else parts.kvh_local
        )
        kv_cache_config = (
            kv_dtype,
            kv_bytes_per_element,
            self.eff_tp,
            parts.kvh_local,
            False,
        )
        index_cache_config = (
            kv_dtype,
            kv_bytes_per_element,
            self.eff_tp,
            parts.kvh_local,
            True,
        )
        window_layer_count = (
            len(stage.window_layers)
            if sparse_attn.window_layers
            else (self.local_attn if has_separate_swa else 0)
        )
        swa_rank_scale = (
            1.0
            if sparse_attn.shared_kv_mqa
            else (parts.kvh_local / max(1, profile.num_kv_heads))
        )
        window_ring_rank_scale = (
            1.0
            if sparse_attn.shared_kv_mqa
            else (proj_kvh / max(1, profile.num_kv_heads))
        )
        swa_unit_bytes = (
            window_layer_count
            * (min(self.eff_ctx, sparse_attn.window_tokens) / kv_seq_split)
            * sparse_attn.window_bytes_per_token
            * swa_rank_scale
        )
        swa_resident_bytes = self.batch_local * swa_unit_bytes
        swa_read = self.kv_read_batches * swa_unit_bytes
        window_ring_bytes_per_token = (
            window_layer_count
            * sparse_attn.window_bytes_per_token
            * window_ring_rank_scale
            if has_separate_swa
            else 0.0
        )
        compressed_owners = [o for o in kv_owners if o.record_tokens > 1.0]
        ring_pp_scale = (
            sum(
                o.record_tokens
                for o in compressed_owners
                if stage.start_layer <= o.layer < stage.end_layer
            )
            / sum(o.record_tokens for o in compressed_owners)
            if has_explicit_owners and compressed_owners
            else pp_layer_fraction
        )
        ring_resident_bytes = (
            float(self.batch_local * sparse_attn.kv_owner_ring_bytes_per_req)
            * swa_rank_scale
            * ring_pp_scale
            / kv_seq_split
        )
        decode_gather_blocks = (
            float(self.batch_local * ceil(self.verify_tokens / MSA_VERIFY_BLOCK_TOKENS))
            if sparse_attn.kind == "msa" and workload.phase in ("verify", "mixed")
            else float(self.decode_tokens)
        )
        gather_blocks = decode_gather_blocks + (
            float(ceil(self.prefill_rows / ATTN_TILE_TOKENS))
            if self.prefill_rows > 0
            else 0.0
        )
        avg_dec_rows_per_req = (
            self.dec_prefill_rows * float(self.uncached_isl) / float(self.prefill_rows)
            if self.prefill_rows > 0
            else float(self.uncached_isl)
        )
        dec_gather_blocks = decode_gather_blocks + self._ced_prefill_gather_blocks(
            avg_dec_rows_per_req
        )
        (
            kv_resident_bytes,
            kv_read_strict,
            kv_read_gather,
            kv_ring_bytes_per_tok,
            unpack_ops,
        ) = self._accumulate_sparse_kv_owners(
            kv_owners,
            kv_cache_config,
            (
                kv_owner_attended_tokens,
                kv_seq_split,
                active_token_divisor,
                gather_blocks,
                decode_gather_blocks,
                dec_gather_blocks,
                float(proj_kvh),
            ),
            is_gather=is_gather,
        )
        (
            index_resident_bytes,
            index_read_bytes,
            indexer_flops,
            scanned_records_local,
        ) = self._accumulate_sparse_index_owners(
            sparse_attn,
            index_owners,
            index_cache_config,
            (
                unbounded_attn_tokens,
                kv_seq_split,
                active_token_divisor,
                pp_layer_fraction,
            ),
        )
        index_owner_count = (
            sum(
                1
                for owner in sparse_attn.index_owners
                if stage.start_layer <= owner.layer < stage.end_layer
            )
            if sparse_attn.index_owners
            and any(owner.users for owner in sparse_attn.index_owners)
            else len(sparse_attn.index_owners)
        )
        indexer_query_params, indexer_key_weight_params = _sparse_indexer_proj_params(
            sparse_attn,
            profile,
            self.eff_tp,
            self.local_indexer,
            index_owner_count,
        )
        indexer_ctx_local = (
            scanned_records_local / self.local_indexer
            if self.local_indexer > 0
            else 0.0
        )
        dcp = self.eff_dcp
        local_index_heads = local_sparse_index_heads(sparse_attn, self.eff_tp)
        vec_ops_radix = (
            INDEXER_RADIX_PASSES
            * INDEXER_RADIX_PASS_VEC_OPS
            * float(self.active_tokens)
            * scanned_records_local
            if is_gather and self.local_indexer > 0
            else 0.0
        )
        vec_ops_pre_extra = (
            (INDEXER_HEAD_REDUCE_VEC_OPS * local_index_heads + INDEXER_SCALE_VEC_OPS)
            * float(self.active_tokens)
            * scanned_records_local
            if self.local_indexer > 0
            else 0.0
        ) + vec_ops_radix
        sel_pad = _align_up(attended_tokens / active_token_divisor, ATTN_TILE_TOKENS)
        heads_with_dcp = parts.nh_local * dcp
        dsa_value_dim = (
            profile.kv_lora_rank if profile.kv_lora_rank > 0 else profile.head_dim
        )
        vec_ops_dsa = unpack_ops + float(
            self.local_attn * self.active_tokens
        ) * self.ced_scale * (
            DSA_SOFTMAX_VEC_OPS * heads_with_dcp * sel_pad
            + DSA_OUTPUT_RESCALE_VEC_OPS * heads_with_dcp * dsa_value_dim
            + (
                DCP_LSE_MERGE_VEC_OPS * dcp * parts.nh_local * dsa_value_dim
                if dcp > 1
                else 0.0
            )
        )
        return {
            "has_sparse_or_dsa": True,
            "has_legacy_dsa": False,
            "is_sparse_gather": is_gather,
            "indexer_ctx_local": indexer_ctx_local,
            "attn_ctx": attended_tokens,
            "indexer_query_proj_params": indexer_query_params,
            "indexer_key_weight_proj_params": indexer_key_weight_params,
            "indexer_k_read_bytes": index_read_bytes,
            "indexer_k_resident_bytes": (
                swa_resident_bytes
                + ring_resident_bytes
                + kv_resident_bytes
                + index_resident_bytes
            ),
            "dsa_kv_gather_bytes": kv_read_gather,
            "dsa_kv_strict_bytes": kv_read_strict,
            "swa_read_bytes": swa_read,
            "dsa_kv_gather_roundtrip_bytes": kv_read_gather if is_gather else 0.0,
            "flops_indexer_score": indexer_flops,
            "vec_ops_pre_dsa_extra": vec_ops_pre_extra,
            "vec_ops_dsa": vec_ops_dsa,
            "vec_ops_indexer_radix": vec_ops_radix,
            "sparse_kv_ring_bytes_per_tok": kv_ring_bytes_per_tok,
            "window_ring_bytes_per_token": window_ring_bytes_per_token,
        }

    def _owner_gather_weights(
        self,
        owner: SparseCacheOwner,
        block_counts: tuple[float, float, float],
        *,
        has_explicit: bool,
    ) -> tuple[float, float]:
        """Return `(eff_strict_users, eff_gather_blocks)` for one KV cache owner."""
        gather_blocks, decode_gather_blocks, dec_gather_blocks = block_counts
        stage = self.active_stage
        if owner.users:
            stage_users = (
                tuple(
                    u for u in owner.users if stage.start_layer <= u < stage.end_layer
                )
                if has_explicit
                else owner.users
            )
            eff_strict_users = float(len(stage_users))
            if self.ced_scale >= 1.0:
                return eff_strict_users, eff_strict_users * gather_blocks
            eff_gather_blocks = 0.0
            for user_layer in stage_users:
                if user_layer < self.profile.ced_boundary:
                    eff_gather_blocks += gather_blocks
                else:
                    user_rows = float(
                        ced_decoder_rows_for_layer(
                            self.profile, user_layer, self.uncached_isl
                        )
                    )
                    eff_gather_blocks += (
                        decode_gather_blocks
                        + self._ced_prefill_gather_blocks(user_rows)
                    )
            return eff_strict_users, eff_gather_blocks
        read_weight = (
            float(self.layers_local) / max(1, self.profile.num_layers)
            if has_explicit
            else 1.0
        )
        if self.ced_scale >= 1.0:
            return read_weight, read_weight * gather_blocks
        enc_frac = min(
            1.0,
            float(self.profile.ced_boundary) / max(1, self.profile.num_layers),
        )
        return read_weight, read_weight * (
            enc_frac * gather_blocks + (1.0 - enc_frac) * dec_gather_blocks
        )

    def _owner_kv_unpack_ops(
        self,
        owner: SparseCacheOwner,
        eff_gather_blocks: float,
        gather_selected_records: float,
    ) -> float:
        """Return gather KV unpack and mask VPU ops for one sparse KV owner."""
        if eff_gather_blocks <= 0.0:
            return 0.0
        rep_mult, stored_kvh = _owner_rank_layout(
            owner, self.profile, self.eff_tp, self.parts.kvh_local
        )
        stored_vecs = _owner_stored_tokens_per_record(
            owner, self.profile, rep_mult, stored_kvh, is_index=False
        )
        if owner.replication == "kv_head_group":
            elems_per_vec = (owner.record_elems / stored_vecs) * float(
                self.parts.kvh_local
            )
        elif owner.replication == "tp_sharded":
            elems_per_vec = (owner.record_elems / stored_vecs) / float(
                max(1, self.eff_tp)
            )
        else:
            elems_per_vec = owner.record_elems / stored_vecs
        return (
            eff_gather_blocks
            * DSA_UNPACK_MASK_VEC_OPS
            * _align_up(gather_selected_records * stored_vecs, ATTN_TILE_TOKENS)
            * _align_up(elems_per_vec, ATTN_TILE_TOKENS)
        )

    def _accumulate_sparse_kv_owners(
        self,
        kv_owners: tuple[SparseCacheOwner, ...],
        kv_cache_config: tuple[str, float, int, int, bool],
        scale_terms: tuple[float, float, float, float, float, float, float],
        *,
        is_gather: bool,
    ) -> tuple[float, float, float, float, float]:
        """Accumulate resident, strict/gather read, ring bytes, and unpack vec ops."""
        (
            attended_tokens,
            kv_seq_split,
            active_token_divisor,
            gather_blocks,
            decode_gather_blocks,
            dec_gather_blocks,
            proj_kvh_float,
        ) = scale_terms
        kv_dtype, kv_bytes_per_element, _, _, _ = kv_cache_config
        ring_kv_cache_config = (
            kv_dtype,
            kv_bytes_per_element,
            self.eff_tp,
            int(proj_kvh_float),
            False,
        )
        sparse = self.profile.sparse_attn
        has_explicit = bool(
            sparse is not None and (sparse.kv_owners or sparse.index_owners)
        )
        stage = self.active_stage
        kv_resident_bytes = kv_read_strict = kv_read_gather = 0.0
        kv_ring_bytes_per_tok = unpack_ops = 0.0
        block_counts = (gather_blocks, decode_gather_blocks, dec_gather_blocks)
        for owner in kv_owners:
            residency_weight = (
                1.0
                if not has_explicit
                or stage.start_layer <= owner.layer < stage.end_layer
                else 0.0
            )
            record_bytes = owner_record_bytes(
                owner, self.profile, self.workload, kv_cache_config
            )
            ring_record_bytes = owner_record_bytes(
                owner, self.profile, self.workload, ring_kv_cache_config
            )
            record_tokens = max(1.0, owner.record_tokens)
            kv_ring_bytes_per_tok += (
                ring_record_bytes / record_tokens
            ) * residency_weight
            kv_resident_bytes += (
                self.batch_local
                * ((self.eff_ctx / record_tokens) / kv_seq_split)
                * record_bytes
                * residency_weight
            )
            eff_strict_users, eff_gather_blocks = self._owner_gather_weights(
                owner, block_counts, has_explicit=has_explicit
            )
            strict_selected_records = (attended_tokens / record_tokens) / kv_seq_split
            strict_read_bytes = (
                eff_strict_users
                * self.kv_read_batches
                * strict_selected_records
                * record_bytes
            )
            kv_read_strict += strict_read_bytes
            gather_selected_records = (
                attended_tokens / record_tokens
            ) / active_token_divisor
            kv_read_gather += (
                eff_gather_blocks
                * gather_selected_records
                * _align_up(record_bytes, HBM_CACHELINE_BYTES)
                if is_gather
                else strict_read_bytes
            )
            if is_gather:
                unpack_ops += self._owner_kv_unpack_ops(
                    owner, eff_gather_blocks, gather_selected_records
                )
        return (
            kv_resident_bytes,
            kv_read_strict,
            kv_read_gather,
            kv_ring_bytes_per_tok,
            unpack_ops,
        )

    def _accumulate_sparse_index_owners(
        self,
        sparse_attn: SparseAttnSpec,
        index_owners: tuple[SparseCacheOwner, ...],
        index_cache_config: tuple[str, float, int, int, bool],
        scale_terms: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        """Accumulate resident, read, scoring FLOP, and local scan record terms."""
        (
            unbounded_attn_tokens,
            kv_seq_split,
            active_token_divisor,
            pp_layer_fraction,
        ) = scale_terms
        has_explicit = bool(sparse_attn.kv_owners or sparse_attn.index_owners)
        stage = self.active_stage
        index_resident_bytes = index_read_bytes = indexer_flops = 0.0
        scanned_records_local = 0.0
        local_index_heads = local_sparse_index_heads(sparse_attn, self.eff_tp)
        for owner in index_owners:
            residency_weight = (
                1.0
                if not has_explicit
                or stage.start_layer <= owner.layer < stage.end_layer
                else 0.0
            )
            record_bytes = owner_record_bytes(
                owner, self.profile, self.workload, index_cache_config
            )
            record_tokens = max(1.0, owner.record_tokens)
            index_resident_bytes += (
                self.batch_local
                * ((self.eff_ctx / record_tokens) / kv_seq_split)
                * record_bytes
                * residency_weight
            )
            scanned_records = unbounded_attn_tokens / record_tokens
            if owner.max_scan_records is not None:
                scanned_records = min(scanned_records, float(owner.max_scan_records))
            if owner.users:
                stage_users = (
                    tuple(
                        u
                        for u in owner.users
                        if stage.start_layer <= u < stage.end_layer
                    )
                    if has_explicit
                    else owner.users
                )
                eff_unique_user_layers = float(len(stage_users))
                if self.ced_scale < 1.0 and self.active_tokens > 0:
                    eff_user_layers = 0.0
                    for user_layer in stage_users:
                        if user_layer < self.profile.ced_boundary:
                            eff_user_layers += 1.0
                        else:
                            user_rows = float(
                                ced_decoder_rows_for_layer(
                                    self.profile, user_layer, self.uncached_isl
                                )
                            )
                            user_prefill = float(self.prefill_rows) * min(
                                1.0, user_rows / float(self.uncached_isl)
                            )
                            eff_user_layers += (
                                float(self.decode_tokens) + user_prefill
                            ) / float(self.active_tokens)
                else:
                    eff_user_layers = eff_unique_user_layers
            else:
                eff_unique_user_layers = pp_layer_fraction if has_explicit else 1.0
                eff_user_layers = eff_unique_user_layers * self.ced_scale
            index_read_bytes += (
                eff_unique_user_layers
                * self.kv_read_batches
                * (scanned_records / kv_seq_split)
                * record_bytes
            )
            owner_scanned_records_local = eff_user_layers * (
                scanned_records / active_token_divisor
            )
            scanned_records_local += owner_scanned_records_local
            indexer_flops += (
                2.0
                * self.active_tokens
                * local_index_heads
                * sparse_attn.index_dim
                * owner_scanned_records_local
            )
        return (
            index_resident_bytes,
            index_read_bytes,
            indexer_flops,
            scanned_records_local,
        )

    def _build_dsa_terms(
        self, kv_bytes_per_elem: float
    ) -> tuple[dict[str, float | bool], dict[str, int | float]]:
        """Compute DSA sparse traffic, indexer FLOP/vector ops, and DCP exchanges."""
        profile, workload, parts = self.profile, self.workload, self.parts
        raw_attn_ctx = (
            max(0, self.eff_ctx - self.prefill_tokens_per_req)
            + (self.prefill_tokens_per_req + 1) / 2.0
            if workload.phase == "prefill" and self.prefill_tokens_per_req > 1
            else float(self.eff_ctx)
        )
        if profile.sparse_attn is not None:
            sparse_terms = self._build_sparse_attn_terms(
                profile.sparse_attn, kv_bytes_per_elem, raw_attn_ctx
            )
            dcp = self.eff_dcp
            sparse_dcp_hops = (
                round(math.log2(dcp))
                if bool(sparse_terms["is_sparse_gather"])
                and self.local_indexer > 0
                and dcp > 1
                and (dcp & (dcp - 1)) == 0
                and workload.phase in DCP_ELIGIBLE_PHASES
                else 0
            )
            return (
                sparse_terms,
                {
                    "query_s": 0.0,
                    "query_hops": 0,
                    "post_s": 0.0,
                    "post_hops": 0,
                    "dcp_hops": sparse_dcp_hops,
                },
            )
        if not has_dsa_profile(profile):
            dsa_fields: dict[str, float | bool] = {
                "has_sparse_or_dsa": False,
                "has_legacy_dsa": False,
                "is_sparse_gather": False,
                "indexer_ctx_local": 0.0,
                "attn_ctx": raw_attn_ctx * profile.kv_compress_factor,
                "indexer_k_read_bytes": 0.0,
                "indexer_k_resident_bytes": 0.0,
                "dsa_kv_gather_bytes": 0.0,
                "dsa_kv_strict_bytes": 0.0,
                "dsa_kv_gather_roundtrip_bytes": 0.0,
                "flops_indexer_score": 0.0,
            }
            return dsa_fields, {
                "query_s": 0.0,
                "query_hops": 0,
                "post_s": 0.0,
                "post_hops": 0,
                "dcp_hops": 0,
            }

        kv_lora, qk_rope = profile.kv_lora_rank, profile.qk_rope_head_dim
        dcp = effective_dcp(workload)
        is_sparse_gather = raw_attn_ctx > profile.index_topk
        kv_seq_split = self.kv_seq_split
        active_kv_split = self.kv_split
        active_idx_ctx_local = raw_attn_ctx / active_kv_split
        selected_topk = min(raw_attn_ctx, float(profile.index_topk))
        active_sel_topk = selected_topk / active_kv_split
        idx_record_bytes = float(indexer_record_bytes(profile.index_head_dim))
        indexer_k_read_bytes = (
            self.local_indexer
            * self.kv_read_batches
            * (raw_attn_ctx / kv_seq_split)
            * idx_record_bytes
        )
        indexer_k_resident_bytes = (
            self.local_indexer
            * self.batch_local
            * (self.eff_ctx / kv_seq_split)
            * idx_record_bytes
        )
        raw_kv_elems = (
            float(kv_lora + qk_rope)
            if kv_lora > 0
            else 2.0 * parts.kvh_local * profile.head_dim
        )
        dsa_entry_bytes = (
            _align_up(kv_lora * kv_bytes_per_elem, HBM_CACHELINE_BYTES)
            + _align_up(qk_rope * kv_bytes_per_elem, HBM_CACHELINE_BYTES)
            if kv_lora > 0
            else _align_up(raw_kv_elems * kv_bytes_per_elem, HBM_CACHELINE_BYTES)
        )
        dsa_kv_strict_bytes = (
            self.local_attn
            * self.kv_read_batches
            * (selected_topk / kv_seq_split)
            * raw_kv_elems
            * kv_bytes_per_elem
            * profile.kv_compress_factor
        )
        gather_blocks = float(self.decode_tokens) + (
            ceil(self.prefill_rows / ATTN_TILE_TOKENS) if self.prefill_rows > 0 else 0
        )
        gather_layer_blocks = float(self.local_attn) * gather_blocks
        dsa_kv_gather_bytes = (
            gather_layer_blocks * active_sel_topk * dsa_entry_bytes
            if is_sparse_gather
            else dsa_kv_strict_bytes
        )
        flops_indexer_score = (
            2.0
            * self.local_indexer
            * self.active_tokens
            * profile.index_n_heads
            * profile.index_head_dim
            * active_idx_ctx_local
        )
        vec_ops_radix = (
            INDEXER_RADIX_PASSES
            * INDEXER_RADIX_PASS_VEC_OPS
            * self.local_indexer
            * self.active_tokens
            * active_idx_ctx_local
            if is_sparse_gather
            else 0.0
        )
        vec_ops_pre_extra = (
            INDEXER_HEAD_REDUCE_VEC_OPS * profile.index_n_heads + INDEXER_SCALE_VEC_OPS
        ) * (
            self.local_indexer * self.active_tokens * active_idx_ctx_local
        ) + vec_ops_radix
        sel_topk_pad = _align_up(active_sel_topk, ATTN_TILE_TOKENS)
        kv_elem_pad = _align_up(raw_kv_elems, ATTN_TILE_TOKENS)
        heads_with_dcp = parts.nh_local * dcp
        dsa_value_dim = kv_lora if kv_lora > 0 else profile.head_dim
        unpack_ops = (
            gather_layer_blocks * DSA_UNPACK_MASK_VEC_OPS * sel_topk_pad * kv_elem_pad
            if is_sparse_gather
            else 0.0
        )
        vec_ops_dsa = unpack_ops + self.local_attn * self.active_tokens * (
            DSA_SOFTMAX_VEC_OPS * heads_with_dcp * sel_topk_pad
            + DSA_OUTPUT_RESCALE_VEC_OPS * heads_with_dcp * dsa_value_dim
            + (
                DCP_LSE_MERGE_VEC_OPS * dcp * parts.nh_local * dsa_value_dim
                if dcp > 1
                else 0.0
            )
        )
        dsa_fields = {
            "has_sparse_or_dsa": True,
            "has_legacy_dsa": True,
            "is_sparse_gather": is_sparse_gather,
            "indexer_ctx_local": active_idx_ctx_local,
            "attn_ctx": selected_topk * profile.kv_compress_factor,
            "indexer_k_read_bytes": indexer_k_read_bytes,
            "indexer_k_resident_bytes": indexer_k_resident_bytes,
            "dsa_kv_gather_bytes": dsa_kv_gather_bytes,
            "dsa_kv_strict_bytes": dsa_kv_strict_bytes,
            "dsa_kv_gather_roundtrip_bytes": (
                dsa_kv_gather_bytes if is_sparse_gather else 0.0
            ),
            "flops_indexer_score": flops_indexer_score,
            "vec_ops_pre_dsa_extra": vec_ops_pre_extra,
            "vec_ops_dsa": vec_ops_dsa,
            "vec_ops_indexer_radix": vec_ops_radix,
        }
        if dcp <= 1:
            return dsa_fields, {
                "query_s": 0.0,
                "query_hops": 0,
                "post_s": 0.0,
                "post_hops": 0,
                "dcp_hops": 0,
            }
        dcp_hops = round(math.log2(dcp))
        out_merge_dim = kv_lora if kv_lora > 0 else profile.head_dim
        egress_bw = self.chip_spec.ici_egress_bw_bytes_per_s
        query_bytes = (
            self.local_attn
            * (dcp - 1)
            * self.active_tokens
            * parts.nh_local
            * dsa_query_gather_dim(profile)
            * float(BF16_BYTES)
        )
        post_bytes = (
            self.local_attn
            * (dcp - 1)
            * self.active_tokens
            * parts.nh_local
            * (out_merge_dim * float(BF16_BYTES) + float(FP32_BYTES))
        ) + (
            self.local_indexer
            * (dcp - 1)
            * self.active_tokens
            * min(profile.index_topk, INDEXER_RADIX_PASSES * INDEXER_RADIX_BUCKETS)
            * float(FP32_BYTES)
            if is_sparse_gather
            else 0.0
        )
        return dsa_fields, {
            "query_s": query_bytes / egress_bw,
            "query_hops": self.local_attn * dcp_hops,
            "post_s": post_bytes / egress_bw,
            "post_hops": (
                self.local_attn + (self.local_indexer if is_sparse_gather else 0)
            )
            * dcp_hops,
            "dcp_hops": dcp_hops,
        }

    def _build_weight_and_param_totals(
        self,
        dtype_bytes: tuple[float, float],
        index_query_params: float,
        index_key_weight_params: float,
    ) -> _WeightParamTotals:
        """Compute parameter counts, static weight bytes, and host-table terms."""
        profile, workload, chip_spec, parts = (
            self.profile,
            self.workload,
            self.chip_spec,
            self.parts,
        )
        w_bytes, e_bytes = dtype_bytes
        is_final_stage = self.active_stage.end_layer >= profile.num_layers
        hc_local_params, hc_matmul_flops, hc_sinkhorn_vector_ops = (
            compute_hyper_connection_terms(
                profile,
                self.layers_local,
                self.eff_tp,
                self.active_tokens,
                include_final_mixer=is_final_stage,
            )
        )
        base_dense_params = (
            self.local_attn * parts.attn_params
            + self.local_indexer * index_query_params
            + self.local_lin * parts.linear_attn_params
            + (self.layers_local - self.local_moe) * parts.dense_ffn_params
            + self.local_moe * (parts.shared_expert_params + parts.latent_proj_params)
        )
        non_table_static_bytes = (
            base_dense_params * w_bytes
            + self.local_moe
            * profile.hidden_size
            * profile.num_experts
            * float(BF16_BYTES)
            + self.local_indexer * index_key_weight_params * float(BF16_BYTES)
            + hc_local_params * float(BF16_BYTES)
        )
        exp_bytes = parts.routed_expert_params * e_bytes
        table_terms = _compute_host_table_context_terms(
            profile,
            workload,
            self.active_stage,
            (
                self.eff_tp,
                self.batch_local,
                self.active_tokens,
                self.uncached_isl,
                self.prefill_rows,
                self.decode_tokens,
            ),
            chip_spec,
        )
        static_weight_bytes = (
            non_table_static_bytes + table_terms.local_proj_params * float(BF16_BYTES)
        )
        hc_per_layer_bf16_bytes = (
            ceil(hc_local_params / max(1, self.layers_local)) * float(BF16_BYTES)
            if hc_local_params > 0
            else 0.0
        )
        layer_dense_weight_bytes = int(
            (
                max(
                    parts.attn_params
                    + (index_query_params if self.local_indexer > 0 else 0.0),
                    parts.linear_attn_params,
                )
                + (
                    (parts.shared_expert_params + parts.latent_proj_params)
                    if self.local_moe > 0
                    else parts.dense_ffn_params
                )
            )
            * w_bytes
            + (
                index_key_weight_params * float(BF16_BYTES)
                if self.local_indexer > 0
                else 0.0
            )
            + hc_per_layer_bf16_bytes
        )
        return _WeightParamTotals(
            hc_matmul_flops=hc_matmul_flops,
            hc_sinkhorn_vector_ops=hc_sinkhorn_vector_ops,
            host_table_hbm_bytes=table_terms.hbm_bytes,
            host_table_read_bytes=table_terms.read_bytes,
            host_h2d_bytes=table_terms.h2d_bytes,
            host_h2d_time_s=table_terms.h2d_time_s,
            local_table_proj_params=table_terms.local_proj_params,
            host_table_proj_flops=table_terms.proj_flops,
            host_table_ar_calls=table_terms.ar_calls,
            host_table_ar_bytes=table_terms.ar_bytes,
            base_dense_params=base_dense_params,
            static_weight_bytes=static_weight_bytes,
            exp_bytes=exp_bytes,
            layer_dense_weight_bytes=layer_dense_weight_bytes,
        )

    def _build_kv_and_state_bytes(
        self,
        kv_bytes_per_element: float,
        state_bytes_per_elem: float,
        sparse_terms: Mapping[str, float | bool],
    ) -> _KvAndStateBytes:
        """Compute KV cache resident/read bytes and recurrent state traffic."""
        profile, workload, parts = self.profile, self.workload, self.parts
        has_sparse_or_dsa = bool(sparse_terms["has_sparse_or_dsa"])
        has_legacy_dsa = bool(sparse_terms["has_legacy_dsa"])
        token_split_divisor = self.kv_seq_split
        kv_dtype, kv_bytes_per_tok = kv_bytes_per_token(
            profile,
            workload,
            parts.kvh_local,
            kv_bytes_per_element,
            token_split_divisor,
        )
        full_kv_resident = (
            self.local_attn * self.batch_local * self.eff_ctx * kv_bytes_per_tok
        )
        full_kv_read = (
            self.local_attn * self.kv_read_batches * self.eff_ctx * kv_bytes_per_tok
        )
        if profile.sparse_attn is not None:
            resident_kv_bytes = float(sparse_terms["indexer_k_resident_bytes"])
        elif has_legacy_dsa:
            resident_kv_bytes = full_kv_resident + float(
                sparse_terms["indexer_k_resident_bytes"]
            )
        else:
            resident_kv_bytes = full_kv_resident
        kv_cache_read_bytes = (
            float(sparse_terms["indexer_k_read_bytes"])
            + float(sparse_terms["dsa_kv_gather_bytes"])
            + float(sparse_terms.get("swa_read_bytes", 0.0))
            if has_sparse_or_dsa
            else full_kv_read
        )
        z_dim = parts.vh_local * profile.linear_value_dim
        qkv_proj_dim = 2 * parts.kh_local * profile.linear_key_dim + z_dim
        recurrent_state_rw_bytes = (
            RECURRENT_STATE_RW_PASSES
            * self.local_lin
            * self.batch_local
            * (
                z_dim * profile.linear_key_dim
                + qkv_proj_dim * profile.linear_conv_kernel
            )
            * state_bytes_per_elem
        )
        return _KvAndStateBytes(
            token_split_divisor=token_split_divisor,
            kv_dtype=kv_dtype,
            kv_bytes_per_tok=kv_bytes_per_tok,
            resident_kv_bytes=resident_kv_bytes,
            kv_cache_read_bytes=kv_cache_read_bytes,
            recurrent_state_rw_bytes=recurrent_state_rw_bytes,
        )

    def _build_step_flops(
        self,
        kv_dtype: str,
        sparse_terms: Mapping[str, float | bool],
        index_key_weight_params: float,
        weight_totals: _WeightParamTotals,
    ) -> _StepFlops:
        """Compute dense, KV-attention, and MoE FLOPs with CED scaling."""
        profile, parts = self.profile, self.parts
        kv_lora = profile.kv_lora_rank
        qk_nope = profile.qk_nope_head_dim or profile.head_dim
        mla_attn_dim = self.decode_tokens * (
            2 * kv_lora + profile.qk_rope_head_dim
        ) + self.prefill_rows * (qk_nope + profile.qk_rope_head_dim + profile.head_dim)
        local_kv_weight_heads = (
            max(1, ceil(profile.num_kv_heads / self.eff_tp))
            if profile.dcp_span == "tp_group"
            else parts.kvh_local
        )
        hadamard_flops = compute_hadamard_kv_bf16_flops(
            kv_dtype,
            (parts.nh_local, local_kv_weight_heads, profile.head_dim),
            self.active_tokens,
            self.local_attn,
        )
        flops_kv = (
            2.0
            * self.local_attn
            * float(sparse_terms["attn_ctx"])
            * (
                parts.nh_local * mla_attn_dim
                if kv_lora
                else 2.0 * self.active_tokens * parts.q_dim
            )
            + hadamard_flops
        )
        hc_flops_per_tok = (
            weight_totals.hc_matmul_flops / float(self.active_tokens)
            if self.active_tokens > 0
            else 0.0
        )
        base_dense_flops_per_tok = (
            2.0
            * (
                weight_totals.base_dense_params
                + self.local_moe * profile.hidden_size * profile.num_experts
                + self.local_indexer * index_key_weight_params
            )
            + hc_flops_per_tok
        )
        weight_dense_flops_per_tok = (
            base_dense_flops_per_tok + 2.0 * weight_totals.local_table_proj_params
        )
        flops_indexer_score = float(sparse_terms["flops_indexer_score"])
        flops_dense_core = base_dense_flops_per_tok * self.active_tokens + flops_kv
        weight_moe_flops_per_tok = (
            2.0
            * parts.ep_dp
            * self.local_moe
            * profile.top_k
            * parts.routed_expert_params
            * parts.experts_local
            / profile.num_experts
            if parts.experts_local > 0
            else 0.0
        )
        flops_moe = weight_moe_flops_per_tok * self.active_tokens
        ced_scale = self.ced_scale
        if ced_scale < 1.0:
            flops_kv *= ced_scale
            flops_dense_core *= ced_scale
            flops_moe *= ced_scale
        flops_dense = (
            flops_dense_core + weight_totals.host_table_proj_flops + flops_indexer_score
        )
        return _StepFlops(
            flops_dense=flops_dense,
            flops_kv=flops_kv,
            flops_moe=flops_moe,
            ced_scale=ced_scale,
            weight_dense_flops_per_tok=weight_dense_flops_per_tok,
            weight_moe_flops_per_tok=weight_moe_flops_per_tok,
        )

    def _build_vmem_and_fusion_layout(
        self,
        layer_dense_weight_bytes: int,
        expert_bytes: float,
    ) -> _VmemAndFusionLayout:
        """Compute VMEM budget, scratch buffers, staging sizes, and fusion groups."""
        profile, workload, chip_spec, parts = (
            self.profile,
            self.workload,
            self.chip_spec,
            self.parts,
        )
        kv_lora = profile.kv_lora_rank
        gqa_scratch = (
            2 * ATTN_TILE_TOKENS * (FP32_BYTES * max(profile.head_dim, kv_lora))
            + 2 * ATTN_TILE_TOKENS * ATTN_TILE_TOKENS * FP32_BYTES
            if self.local_attn > 0
            else 0
        )
        gdn_scratch = (
            FP32_BYTES
            * min(parts.vh_local, GDN_STREAMED_HEADS_CAP)
            * profile.linear_key_dim
            * profile.linear_value_dim
            if self.local_lin > 0
            else 0
        )
        ffn_scratch = (
            2 * ATTN_TILE_TOKENS * parts.i_exp_local * FP32_BYTES
            if self.local_moe > 0
            else (2 * ATTN_TILE_TOKENS * DENSE_FFN_TILE_CAP * FP32_BYTES)
        )
        ring_plan = workload.ring_plan or default_double_buffer_ring_plan(
            workload.dma_buffers
        )
        vmem_budget = fit_vmem_budget_bytes(
            tiles=workload.tiles,
            ring_plan=ring_plan,
            chip_spec=chip_spec,
            vmem_budget_mib=workload.vmem_budget_mib,
            apply_ring_reserve=bool(workload.vmem_fit_headroom),
        )
        dense_bank = (
            workload.tiles.bank
            if workload.tiles is not None
            else ring_plan.dense_slot_bytes
        )
        expert_bank = (
            workload.tiles.ebank
            if workload.tiles is not None
            else ring_plan.expert_slot_bytes
        )
        first_slot_bytes = float(
            min(
                dense_bank,
                max(
                    MIN_FIRST_DMA_SLOT_BYTES,
                    layer_dense_weight_bytes // FIRST_SLOT_LAYER_WEIGHT_DIVISOR,
                ),
            )
        )
        num_segments = (
            ceil(self.layers_local / workload.segment_layers)
            if 0 < workload.segment_layers < self.layers_local
            else 1
        )
        row_limit = (
            workload.max_rows_per_call if workload.phase in ("decode", "verify") else 0
        )
        tokens_per_req = (
            max(1, workload.spec_tokens) + 1 if workload.phase == "verify" else 1
        )
        single_call_rows = (row_limit // tokens_per_req) * tokens_per_req
        eff_expert_dt = (
            (profile.expert_dtype or profile.weight_dtype)
            if self.local_moe > 0
            else profile.weight_dtype
        )
        buf_slots = workload.dma_buffers
        per_token_masked = compute_per_token_vmem_bytes(
            profile, workload, moe_mode_override="masked_on_chip"
        )["total_per_token_bytes"]
        per_token_grouped = compute_per_token_vmem_bytes(
            profile, workload, moe_mode_override="grouped_on_chip"
        )["total_per_token_bytes"]
        per_token_fused = (
            per_token_grouped
            if workload.moe_mode in GROUPED_MOE_MODES
            else per_token_masked
        )
        breaks = active_fusion_break_layers(profile, workload)
        effective_layer_groups, is_explicit_or_break = active_layer_groups(
            profile, workload, breaks
        )
        if not is_explicit_or_break:
            num_layer_groups = 0
        elif self.stage_slice_explicit:
            num_layer_groups = len(
                stage_layer_groups(effective_layer_groups, self.active_stage)
            )
        else:
            num_layer_groups = max(
                (
                    len(stage_layer_groups(effective_layer_groups, stage))
                    for stage in self.stage_plan.stages
                ),
                default=0,
            )
        return _VmemAndFusionLayout(
            vmem_budget=vmem_budget,
            single_layer_dense_staging_bytes=min(
                buf_slots * dense_bank, buf_slots * layer_dense_weight_bytes
            ),
            single_layer_expert_staging_bytes=min(
                buf_slots * expert_bank, int(buf_slots * expert_bytes)
            ),
            first_slot_bytes=first_slot_bytes,
            gqa_scratch=gqa_scratch,
            gdn_scratch=gdn_scratch,
            ffn_scratch=ffn_scratch,
            num_segments=num_segments,
            num_layer_groups=num_layer_groups,
            single_call_rows=single_call_rows,
            per_token_fused_bytes=per_token_fused,
            row_floor=chip_spec.matmul_row_tile(eff_expert_dt),
            has_fusion_break=bool(breaks),
            per_token_fused_bytes_masked=per_token_masked,
            per_token_fused_bytes_grouped=per_token_grouped,
        )

    def build(
        self, plan_error: str = "", meas: MeasurementsData | None = None
    ) -> _ScopeContext:
        """Build immutable `_ScopeContext` across physics, VMEM, and collectives."""
        profile, workload, chip_spec, parts = (
            self.profile,
            self.workload,
            self.chip_spec,
            self.parts,
        )
        w_bytes = DTYPE_BYTES[profile.weight_dtype.lower()]
        e_bytes = DTYPE_BYTES[(profile.expert_dtype or profile.weight_dtype).lower()]
        canonical_kv_dtype_name = canonical_kv_dtype(profile.kv_dtype)
        kv_bytes = DTYPE_BYTES[canonical_kv_dtype_name]
        st_bytes = DTYPE_BYTES[profile.state_dtype.lower()]
        dsa, dsa_dcp = self._build_dsa_terms(kv_bytes)
        has_sparse_or_dsa = bool(dsa["has_sparse_or_dsa"])
        indexer_query_params = float(
            dsa.get("indexer_query_proj_params", parts.indexer_query_proj_params)
        )
        indexer_key_weight_params = float(
            dsa.get(
                "indexer_key_weight_proj_params", parts.indexer_key_weight_proj_params
            )
        )
        kv_state = self._build_kv_and_state_bytes(kv_bytes, st_bytes, dsa)
        weight_totals = self._build_weight_and_param_totals(
            (w_bytes, e_bytes),
            indexer_query_params,
            indexer_key_weight_params,
        )
        host_ar_cost = compute_all_reduce_transfer_cost(
            weight_totals.host_table_ar_bytes, self.eff_tp, chip_spec
        )
        step_flops = self._build_step_flops(
            kv_state.kv_dtype, dsa, indexer_key_weight_params, weight_totals
        )
        vmem_layout = self._build_vmem_and_fusion_layout(
            weight_totals.layer_dense_weight_bytes, weight_totals.exp_bytes
        )
        ar_cost = compute_all_reduce_transfer_cost(
            self.token_residual_bytes, self.eff_tp, chip_spec
        )
        ar_hops = round(math.log2(self.eff_tp)) if self.eff_tp > 1 else 0
        pcp_tokens = (
            self.active_tokens if workload.phase == "prefill" else self.chunk_tokens
        )
        pcp_ring_tokens = (self.eff_pcp - 1) * pcp_tokens
        if profile.sparse_attn is not None:
            pcp_ring_bytes_per_tok = float(dsa["sparse_kv_ring_bytes_per_tok"])
        else:
            proj_kvh = (
                max(1, ceil(profile.num_kv_heads / self.eff_tp))
                if profile.num_kv_heads > 0
                else parts.kvh_local
            )
            _, ring_kv_bytes_per_tok = kv_bytes_per_token(
                profile,
                workload,
                proj_kvh,
                kv_bytes,
                kv_state.token_split_divisor,
            )
            pcp_ring_bytes_per_tok = (
                self.local_attn * ring_kv_bytes_per_tok * kv_state.token_split_divisor
            )
        pcp_ring_bytes = pcp_ring_tokens * pcp_ring_bytes_per_tok
        if (
            profile.sparse_attn is not None
            and profile.sparse_attn.has_separate_window
            and self.eff_pcp > 1
        ):
            prefill_requests = (
                self.kv_read_batches
                if workload.phase == "prefill"
                else min(
                    float(self.batch_local),
                    max(
                        1.0,
                        (self.chunk_tokens * self.eff_pcp) / max(1, self.uncached_isl),
                    ),
                )
            )
            window_ring_tokens = min(
                prefill_requests * profile.sparse_attn.window_tokens,
                float(pcp_ring_tokens),
            )
            pcp_ring_bytes += window_ring_tokens * float(
                dsa["window_ring_bytes_per_token"]
            )
        pcp_ring_time = (
            pcp_ring_bytes / chip_spec.ici_link_bw_bytes_per_s
            if self.eff_pcp > 1 and self.local_attn > 0
            else 0.0
        )
        ced_scale = step_flops.ced_scale
        stage_hbm_used = (
            weight_totals.static_weight_bytes
            - weight_totals.local_table_proj_params * float(BF16_BYTES)
            + self.local_moe * parts.experts_local * weight_totals.exp_bytes
            + kv_state.resident_kv_bytes
            + kv_state.recurrent_state_rw_bytes / RECURRENT_STATE_RW_PASSES
            + weight_totals.host_table_hbm_bytes
        )
        return _ScopeContext(
            vmem_budget=vmem_layout.vmem_budget,
            single_layer_dense_staging_bytes=(
                vmem_layout.single_layer_dense_staging_bytes
            ),
            single_layer_expert_staging_bytes=(
                vmem_layout.single_layer_expert_staging_bytes
            ),
            first_slot_bytes=vmem_layout.first_slot_bytes,
            gqa_scratch=vmem_layout.gqa_scratch,
            gdn_scratch=vmem_layout.gdn_scratch,
            ffn_scratch=vmem_layout.ffn_scratch,
            layers_local=self.layers_local,
            num_segments=vmem_layout.num_segments,
            num_layer_groups=vmem_layout.num_layer_groups,
            local_moe_layers=self.local_moe,
            local_attn_layers=self.local_attn,
            local_linear_layers=self.local_lin,
            active_tokens=self.active_tokens,
            single_call_rows=vmem_layout.single_call_rows,
            eff_ctx=self.eff_ctx,
            batch_local=self.batch_local,
            verify_tokens=self.verify_tokens,
            nh_local=parts.nh_local,
            q_dim=parts.q_dim,
            base_dense_params=weight_totals.base_dense_params,
            per_token_fused_bytes=vmem_layout.per_token_fused_bytes,
            token_residual_bytes=self.token_residual_bytes,
            w_static=weight_totals.static_weight_bytes,
            exp_bytes=weight_totals.exp_bytes,
            experts_local=parts.experts_local,
            ep_dp=parts.ep_dp,
            eff_tp=self.eff_tp,
            row_floor=vmem_layout.row_floor,
            num_ar=(
                profile.ar_slots_per_layer * self.layers_local if self.eff_tp > 1 else 0
            ),
            ar_hops=ar_cost.hop_count,
            ar_intra_hops=ar_hops,
            ar_transfer_time_s=ar_cost.transfer_time_s * ced_scale,
            ar_transfer_strict_s=(
                ar_cost.nominal_volume_bytes / chip_spec.ici_egress_bw_bytes_per_s
            )
            * ced_scale,
            ar_base_lat_s=ar_cost.base_latency_s,
            egress_bw=chip_spec.ici_egress_bw_bytes_per_s,
            lat_coll=chip_spec.collective_latency_s,
            lat_coll_upper=chip_spec.collective_latency_us_bracket[1] * 1e-6,
            launch_gap_upper_us=max(
                workload.op_overhead_us, DEFAULT_LAUNCH_GAP_UPPER_US
            ),
            pp_stage_time=(
                self.token_residual_bytes / chip_spec.ici_link_bw_bytes_per_s
                + chip_spec.collective_latency_s
                if workload.pp > 1 and self.include_pp_handoff
                else 0.0
            ),
            pcp_ring_time=pcp_ring_time,
            a2a_time=(
                2.0
                * (parts.ep_dp - 1)
                / parts.ep_dp
                * min(max(1, profile.top_k), parts.ep_dp)
                * self.token_residual_bytes
                / chip_spec.ici_egress_bw_bytes_per_s
                * ced_scale
                if parts.ep_dp > 1
                else 0.0
            ),
            flops_dense=step_flops.flops_dense,
            flops_kv=step_flops.flops_kv,
            flops_moe=step_flops.flops_moe,
            weight_dense_flops_per_tok=step_flops.weight_dense_flops_per_tok,
            weight_moe_flops_per_tok=step_flops.weight_moe_flops_per_tok,
            peak_w=chip_spec.peak_flops(profile.weight_dtype, profile.act_dtype),
            peak_e=chip_spec.peak_flops(
                profile.expert_dtype or profile.weight_dtype,
                profile.expert_act_dtype or profile.act_dtype,
            ),
            bf16_peak=chip_spec.bf16_flops_per_s,
            attn_is_bf16=profile.act_dtype.lower() not in FP8_DTYPES
            or kv_state.kv_dtype not in FP8_DTYPES,
            kv_cache_read_bytes=(
                kv_state.kv_cache_read_bytes + weight_totals.host_table_read_bytes
            ),
            recurrent_state_rw_bytes=kv_state.recurrent_state_rw_bytes,
            bw_hbm=chip_spec.hbm_bw_bytes_per_s,
            hbm_used=(
                stage_hbm_used
                if self.stage_slice_explicit or self.stage_plan.peak_hbm_bytes is None
                else max(stage_hbm_used, self.stage_plan.peak_hbm_bytes)
            ),
            no_whole_step=(
                workload.pp > 1
                or vmem_layout.num_segments > 1
                or len(workload.layer_groups) > 1
                or vmem_layout.has_fusion_break
                or profile.num_layers == 1
                or bool(plan_error)
            ),
            plan_error=plan_error,
            chip_spec=chip_spec,
            measured_ar_xla_s=_resolve_measured_all_reduce_s(
                meas, self.eff_tp, COLLECTIVE_PATH_XLA, self.token_residual_bytes
            ),
            measured_ar_in_kernel_s=_resolve_measured_all_reduce_s(
                meas, self.eff_tp, COLLECTIVE_PATH_IN_KERNEL, self.token_residual_bytes
            ),
            local_indexer_layers=self.local_indexer,
            has_dsa=has_sparse_or_dsa,
            is_sparse_gather=bool(dsa["is_sparse_gather"]),
            indexer_ctx_local=float(dsa["indexer_ctx_local"]),
            dsa_kv_gather_bytes=float(dsa["dsa_kv_gather_bytes"]),
            dsa_kv_strict_bytes=float(dsa["dsa_kv_strict_bytes"]),
            dsa_kv_gather_roundtrip_bytes=float(dsa["dsa_kv_gather_roundtrip_bytes"]),
            vec_ops_pre_dsa_extra=float(dsa.get("vec_ops_pre_dsa_extra", 0.0))
            + weight_totals.hc_sinkhorn_vector_ops * ced_scale,
            vec_ops_dsa=float(dsa.get("vec_ops_dsa", 0.0)),
            vec_ops_indexer_radix=float(dsa.get("vec_ops_indexer_radix", 0.0)),
            dcp_query_all_gather_transfer_s=float(dsa_dcp["query_s"]),
            dcp_query_all_gather_hops=int(dsa_dcp["query_hops"]),
            dcp_post_attn_transfer_s=float(dsa_dcp["post_s"]),
            dcp_post_attn_hops=int(dsa_dcp["post_hops"]),
            dcp_hops=int(dsa_dcp["dcp_hops"]),
            per_token_fused_bytes_masked=vmem_layout.per_token_fused_bytes_masked,
            per_token_fused_bytes_grouped=vmem_layout.per_token_fused_bytes_grouped,
            real_step_tokens=self.real_step_tokens,
            eff_pcp=self.eff_pcp,
            eff_dcp=self.eff_dcp,
            max_ici_cores=self.max_ici_cores,
            stage_plan=self.stage_plan,
            decode_tokens=self.decode_tokens,
            has_fusion_break=vmem_layout.has_fusion_break,
            host_h2d_time_s=weight_totals.host_h2d_time_s,
            ced_token_scale=ced_scale,
            vmem_active_tokens=self.vmem_active_tokens,
            host_h2d_bytes=weight_totals.host_h2d_bytes,
            pcie_bw_nominal=chip_spec.pcie_h2d_bw_bytes_per_s,
            pcie_bw_upper_lo=min(
                chip_spec.pcie_h2d_bw_bytes_per_s, chip_spec.pcie_h2d_bw_bracket[0]
            ),
            host_table_ar_calls=weight_totals.host_table_ar_calls,
            host_table_ar_hops=host_ar_cost.hop_count,
            host_table_ar_bytes=weight_totals.host_table_ar_bytes,
            host_table_ar_transfer_s=host_ar_cost.transfer_time_s,
            host_table_ar_strict_s=(
                host_ar_cost.nominal_volume_bytes / chip_spec.ici_egress_bw_bytes_per_s
                if weight_totals.host_table_ar_bytes > 0.0
                else 0.0
            ),
        )


def _build_scope_context(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
    plan_error: str = "",
    meas: MeasurementsData | None = None,
) -> _ScopeContext:
    """Assemble `_ScopeContext` for `profile`, `workload`, and `chip_spec`."""
    return _ScopeContextBuilder(profile, workload, chip_spec).build(plan_error, meas)


def _non_overlapped_sync_parts(
    ctx: _ScopeContext,
    *,
    n_splits: int = 1,
    xla_ar_factor: int = 1,
) -> float:
    """Return `pp_and_a2a_sync_s` for non-overlapped ICI pipeline and MoE dispatch."""
    a2a_sync_s = (
        ctx.local_moe_layers
        * (ctx.a2a_time + 2 * n_splits * xla_ar_factor * ctx.lat_coll)
        if ctx.local_moe_layers > 0 and ctx.ep_dp > 1
        else 0.0
    )
    return ctx.pp_stage_time + a2a_sync_s


def _per_op_non_overlapped_comm_us(ctx: _ScopeContext) -> float:
    """Return non-overlapped collective duration in us for `per_op` floor."""
    return _non_overlapped_sync_parts(ctx, n_splits=1, xla_ar_factor=1) * 1e6


class _ScopePricer:
    """Prices all five roofline bands and classifies the binding hardware unit."""

    def __init__(
        self,
        scope: FusionScope,
        scope_context: _ScopeContext,
        profile: ModelProfile,
        workload: WorkloadSpec,
    ) -> None:
        """Compute VMEM tiling, MoE padding, collectives, and vector rates per scope."""
        self.scope = scope
        self.profile = profile
        self.workload = workload
        self.ctx = scope_context
        self.expert_mode = (
            "none"
            if scope_context.local_moe_layers <= 0
            else ("ep" if workload.ep > 1 else "tp")
        )
        self.vmem_budget: _ScopeVmemBudget = _scope_vmem_and_ops(
            scope, self.ctx, profile, self.workload
        )
        self.n_ops = self.vmem_budget.ops_per_step
        self.n_splits = self.vmem_budget.num_vmem_splits
        self.is_fused_multi = scope in MULTI_LAYER_FUSED_SCOPES
        self.overlapped_comm = self.is_fused_multi and self.n_splits == 1
        self.tiled = self.is_fused_multi and self.n_splits > 1
        self.boundary_count = max(0, self.n_ops - 1)
        self.host_head_us = (
            workload.host_head_per_op_us
            if scope == "per_op"
            else workload.host_head_fused_us
        )

        # Resolve routed weight traffic, padding, and activation HBM traffic.
        tile_tokens = ceil(self.ctx.active_tokens / max(1, self.n_splits))
        active_moe_mode = effective_moe_mode_for_scope(
            scope,
            self.workload,
            self.ctx.eff_tp,
            self.ctx.ep_dp,
            self.ctx.max_ici_cores,
        )
        grouped_moe = scope == "per_op" or active_moe_mode in GROUPED_MOE_MODES
        w_step, moe_pad = self._moe_weights_and_padding(
            tile_tokens,
            grouped=grouped_moe,
            n_splits=self.n_splits,
        )
        if scope == "per_op":
            _, masked_pad = self._moe_weights_and_padding(tile_tokens, grouped=False)
            moe_pad = min(moe_pad, masked_pad)
        self.step_weights_bytes = w_step
        self.moe_pad_factor = moe_pad
        self.step_weights_strict_bytes = self._strict_moe_weights()
        extra_act = (
            2.0
            * effective_residual_streams(profile)
            * self.ctx.layers_local
            * self.ctx.token_residual_bytes
            * self.ctx.ced_token_scale
            if self.tiled
            else 0.0
        )
        dsa_per_op_act = (
            PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
            * self.ctx.local_indexer_layers
            * self.ctx.active_tokens
            * self.ctx.indexer_ctx_local
            + PER_OP_DSA_KV_ROUNDTRIP_FACTOR * self.ctx.dsa_kv_gather_roundtrip_bytes
            if scope == "per_op" and self.ctx.has_dsa and self.ctx.is_sparse_gather
            else 0.0
        )
        self.act_bytes = max(self.vmem_budget.act_bytes, extra_act) + dsa_per_op_act
        self.eff_state_bytes = (
            self.ctx.kv_cache_read_bytes + self.ctx.recurrent_state_rw_bytes
        )
        self.routed_ach_ratio = self._routed_achievable_ratio()
        self.vec_ops_dense, self.vec_rate = self._dense_vec_ops_and_rate()
        self.floor_coll = self._collective_summary(
            per_op_call_factor=1, allow_measured_ar=True
        )
        self.has_any_collectives = (
            (self.ctx.num_ar > 0 and self.ctx.eff_tp > 1)
            or self.ctx.host_table_ar_calls > 0
            or self.ctx.a2a_time > 0
            or self.ctx.pcp_ring_time > 0
            or self.ctx.pp_stage_time > 0
            or self.ctx.dcp_hops > 0
            or self.floor_coll.has_dcp_collectives
        )
        self.indexer_extra_hops = (
            (INDEXER_RADIX_PASSES - 1)
            * self.ctx.local_indexer_layers
            * self.n_splits
            * self.ctx.dcp_hops
            if scope != "per_op"
            and self.ctx.has_dsa
            and self.ctx.is_sparse_gather
            and self.ctx.dcp_hops > 0
            else 0
        )

    def _strict_moe_weights(self) -> float:
        """Return strict lower-bound step weight bytes under balanced routing."""
        if self.ctx.experts_local == 0:
            return self.ctx.w_static
        e_strict = min(
            float(self.ctx.experts_local),
            max(
                1.0,
                self.profile.top_k
                * self.ctx.experts_local
                / max(1, self.profile.num_experts),
            ),
        )
        return (
            self.ctx.w_static
            + self.ctx.local_moe_layers * e_strict * self.ctx.exp_bytes
        )

    def _pass_moe_pad_factor(self, pass_tokens: int, *, grouped: bool) -> float:
        """Return MoE matmul padding factor for one pass of `pass_tokens`."""
        experts_local, ep_dp = self.ctx.experts_local, self.ctx.ep_dp
        if experts_local == 0 or pass_tokens <= 0:
            return 1.0
        tokens_ep = pass_tokens * ep_dp
        experts_hit = _experts_hit(
            tokens_ep, self.profile.top_k, self.profile.num_experts, experts_local
        )
        pairs = max(
            1.0,
            tokens_ep * self.profile.top_k * experts_local / self.profile.num_experts,
        )
        if grouped:
            avg_m = max(1.0, pairs / experts_hit)
            return ceil(avg_m / self.ctx.row_floor) * self.ctx.row_floor / avg_m
        padded_tokens_ep = ceil(tokens_ep / self.ctx.row_floor) * self.ctx.row_floor
        return max(1.0, (padded_tokens_ep * experts_hit) / pairs)

    def _moe_weights_and_padding(
        self,
        tile_tokens: int,
        *,
        grouped: bool,
        n_splits: int = 1,
    ) -> tuple[float, float]:
        """Return step weight bytes read and the MoE matmul padding factor."""
        experts_local, ep_dp = self.ctx.experts_local, self.ctx.ep_dp
        if experts_local == 0:
            return self.ctx.w_static, 1.0
        hit = _experts_hit(
            self.ctx.active_tokens * ep_dp,
            self.profile.top_k,
            self.profile.num_experts,
            experts_local,
        )
        w_step = (
            self.ctx.w_static + self.ctx.local_moe_layers * hit * self.ctx.exp_bytes
        )
        if not grouped and n_splits > 1:
            max_rows_ep = self.vmem_budget.max_vmem_tokens * ep_dp
            tot_pad_rows = (
                ceil(self.ctx.active_tokens * ep_dp / self.ctx.row_floor)
                * self.ctx.row_floor
                if max_rows_ep >= self.ctx.row_floor
                else n_splits * self.ctx.row_floor
            )
            full_pairs = max(
                1.0,
                self.ctx.active_tokens
                * ep_dp
                * self.profile.top_k
                * experts_local
                / self.profile.num_experts,
            )
            moe_pad = max(1.0, (tot_pad_rows * hit) / full_pairs)
        elif n_splits <= 1 or self.ctx.active_tokens % n_splits == 0:
            moe_pad = self._pass_moe_pad_factor(tile_tokens, grouped=grouped)
        else:
            q, r = divmod(self.ctx.active_tokens, n_splits)
            hi_pad = self._pass_moe_pad_factor(q + 1, grouped=grouped)
            lo_pad = self._pass_moe_pad_factor(q, grouped=grouped) if q > 0 else 0.0
            moe_pad = (
                r * (q + 1) * hi_pad + (n_splits - r) * q * lo_pad
            ) / self.ctx.active_tokens
        return w_step, moe_pad

    def _routed_achievable_ratio(self) -> float:
        """Return busiest-rank to mean routed-expert load imbalance ratio."""
        if self.ctx.experts_local <= 0:
            return 1.0
        tokens_ep = self.ctx.active_tokens * self.ctx.ep_dp
        owner_groups = 1 if self.expert_mode == "tp" else self.workload.ep
        return experts_hit_busiest(
            tokens_ep,
            self.profile.top_k,
            self.profile.num_experts,
            self.ctx.experts_local,
            owner_groups,
        ) / _experts_hit(
            tokens_ep,
            self.profile.top_k,
            self.profile.num_experts,
            self.ctx.experts_local,
        )

    def _dense_vec_ops_and_rate(self) -> tuple[float, float]:
        """Return dense vector element ops per step and base word-op vector rate."""
        profile, ctx = self.profile, self.ctx
        chip_spec = ctx.chip_spec
        vec_rate = chip_spec.vector_f32_ops_per_s
        eff_tp = max(1, ctx.eff_tp)
        tokens = ctx.active_tokens * ctx.ced_token_scale
        dense_inter = (
            ceil(profile.intermediate_size / eff_tp)
            if profile.intermediate_size > 0
            else 0
        )
        shared_inter = (
            ceil(profile.shared_expert_intermediate_size / eff_tp)
            if profile.shared_expert_intermediate_size > 0
            else 0
        )
        streams = effective_residual_streams(profile)
        vec_ops_dense = (
            RMSNORM_RESIDUAL_VEC_OPS_PER_ELEM
            * streams
            * tokens
            * (profile.hidden_size / eff_tp)
            * ctx.layers_local
            + SWIGLU_ACT_VEC_OPS_PER_ELEM
            * tokens
            * dense_inter
            * (ctx.layers_local - ctx.local_moe_layers)
            + SWIGLU_ACT_VEC_OPS_PER_ELEM * tokens * shared_inter * ctx.local_moe_layers
            + ctx.vec_ops_pre_dsa_extra
            + ctx.vec_ops_dsa
        )
        return vec_ops_dense, vec_rate

    def _collective_summary(
        self, *, per_op_call_factor: int, allow_measured_ar: bool
    ) -> _CollectiveSummary:
        """Compute sync-stage, comm, xla-factor, and strict-saving collective terms."""
        ctx = self.ctx
        eff_num_ar = ctx.num_ar
        n_splits = self.n_splits
        measured_ar_s = (
            (
                ctx.measured_ar_xla_s
                if self.scope == "per_op"
                else ctx.measured_ar_in_kernel_s
            )
            if allow_measured_ar
            else None
        )
        has_measured_ar = measured_ar_s is not None and ctx.eff_tp > 1
        strict_ar_call_s = ctx.ar_transfer_strict_s + ctx.ar_base_lat_s
        if has_measured_ar and measured_ar_s is not None:
            clamped_ar_s = max(measured_ar_s, strict_ar_call_s)
            measured_ar_total_s = eff_num_ar * (
                clamped_ar_s + max(0, n_splits - 1) * ctx.ar_base_lat_s
            )
            ar_strict_saving_s = eff_num_ar * max(0.0, clamped_ar_s - strict_ar_call_s)
        else:
            measured_ar_total_s = 0.0
            ar_strict_saving_s = eff_num_ar * max(
                0.0, ctx.ar_transfer_time_s - ctx.ar_transfer_strict_s
            )

        xla_ar_factor = (
            per_op_call_factor if self.scope == "per_op" and ctx.eff_tp > 1 else 1
        )
        host_ar_hops = (
            ctx.host_table_ar_calls * n_splits * xla_ar_factor * ctx.host_table_ar_hops
        )
        host_ar_xla_hbm_s = (
            (2.0 * ctx.host_table_ar_bytes / ctx.bw_hbm)
            if self.scope == "per_op"
            and ctx.eff_tp > 1
            and ctx.host_table_ar_bytes > 0.0
            else 0.0
        )
        host_ar_s = (
            ctx.host_table_ar_transfer_s
            + host_ar_hops * ctx.lat_coll
            + host_ar_xla_hbm_s
        )
        ar_strict_saving_s += max(
            0.0, ctx.host_table_ar_transfer_s - ctx.host_table_ar_strict_s
        )
        xla_hbm_coll_s = (
            (2.0 * eff_num_ar * ctx.token_residual_bytes * ctx.ced_token_scale)
            / ctx.bw_hbm
            if not has_measured_ar and self.scope == "per_op" and ctx.eff_tp > 1
            else 0.0
        )
        step_call_mult = per_op_call_factor if self.scope == "per_op" else 1
        step_transfer_s, step_hops, has_dcp = self._non_dsa_dcp_gather_terms(
            step_call_mult
        )
        if ctx.has_dsa and ctx.dcp_post_attn_hops > 0:
            step_hops += n_splits * xla_ar_factor * ctx.dcp_post_attn_hops
            step_transfer_s += ctx.dcp_post_attn_transfer_s
            has_dcp = True
        if ctx.eff_pcp > 1 and ctx.local_attn_layers > 0:
            step_hops += (
                n_splits * xla_ar_factor * (ctx.eff_pcp - 1) * ctx.local_attn_layers
            )
        step_coll_s = step_transfer_s + step_hops * ctx.lat_coll

        ar_and_pcp_s = (
            (
                measured_ar_total_s
                if has_measured_ar
                else eff_num_ar
                * (
                    ctx.ar_transfer_time_s
                    + n_splits * xla_ar_factor * ctx.ar_base_lat_s
                )
                + xla_hbm_coll_s
            )
            + host_ar_s
            + ctx.pcp_ring_time
            + step_coll_s
        )
        pp_and_a2a_s = _non_overlapped_sync_parts(
            ctx, n_splits=n_splits, xla_ar_factor=xla_ar_factor
        )
        if self.overlapped_comm:
            sync_stage_s = pp_and_a2a_s
            comm_s = ar_and_pcp_s
        else:
            sync_stage_s = 0.0
            comm_s = ar_and_pcp_s + pp_and_a2a_s
        return _CollectiveSummary(
            sync_stage_s=sync_stage_s,
            comm_s=comm_s,
            xla_ar_factor=xla_ar_factor,
            measured_ar_total_s=measured_ar_total_s,
            has_measured_ar=has_measured_ar,
            eff_num_ar=eff_num_ar,
            step_hops=step_hops,
            has_dcp_collectives=has_dcp,
            ar_strict_saving_s=ar_strict_saving_s,
        )

    def _non_dsa_dcp_gather_terms(self, step_call_mult: int) -> tuple[float, int, bool]:
        """Compute non-DSA cross-DCP gather transfer seconds and hops on egress ICI."""
        ctx, profile, workload = self.ctx, self.profile, self.workload
        dcp = effective_dcp(workload)
        has_non_dsa_dcp = (
            not (ctx.has_dsa and profile.sparse_attn is None)
            and ctx.local_attn_layers > 0
            and dcp > 1
            and (dcp & (dcp - 1)) == 0
            and workload.phase in DCP_ELIGIBLE_PHASES
        )
        if not has_non_dsa_dcp:
            return 0.0, 0, False
        if profile.kv_lora_rank > 0:
            q_head_dim = profile.kv_lora_rank + profile.qk_rope_head_dim
            out_head_dim = profile.kv_lora_rank
        else:
            q_head_dim = (
                profile.qk_nope_head_dim + profile.qk_rope_head_dim
            ) or profile.head_dim
            out_head_dim = profile.head_dim
        bytes_per_head_tok = float(BF16_BYTES) * q_head_dim + float(FP32_BYTES) * (
            out_head_dim + LSE_SCALARS_PER_HEAD
        )
        gather_tokens = ctx.decode_tokens if ctx.eff_pcp > 1 else ctx.active_tokens
        wire_bytes = (
            ctx.local_attn_layers
            * (dcp - 1)
            * gather_tokens
            * ctx.ced_token_scale
            * ctx.nh_local
            * bytes_per_head_tok
        )
        dcp_hops = round(math.log2(dcp))
        calls_per_layer = DCP_COLLECTIVES_PER_ATTN_LAYER * (
            step_call_mult if self.scope == "per_op" else 1
        )
        return (
            wire_bytes / ctx.egress_bw,
            ctx.local_attn_layers * calls_per_layer * self.n_splits * dcp_hops,
            True,
        )

    def _boundary_fill_drain_s(
        self,
        sync_stage_s: float,
        eta_pair: tuple[float, float],
        sync_hop_factor: float,
        *,
        include_first_slot_hbm: bool,
    ) -> float:
        """Return inter-call cold-slot fill, row-tile sync, and stage sync seconds."""
        eta_hbm, eta_ici = eta_pair
        first_slot_s = (
            (self.ctx.first_slot_bytes / self.ctx.bw_hbm) / eta_hbm
            if include_first_slot_hbm
            else 0.0
        )
        coll_hop_s = (
            (sync_hop_factor * self.ctx.lat_coll) / eta_ici
            if self.has_any_collectives
            else 0.0
        )
        per_call_s = first_slot_s + coll_hop_s
        tiled_sync_s = (
            (self.n_splits - 1) * 2 * self.ctx.layers_local * coll_hop_s
            if self.tiled
            else 0.0
        )
        return self.boundary_count * per_call_s + sync_stage_s + tiled_sync_s

    def _upper_collective_extras(self, coll: _CollectiveSummary) -> tuple[float, float]:
        """Return extra all-reduce, step, and all-to-all seconds at upper latency."""
        extra_lat_s = max(0.0, self.ctx.lat_coll_upper - self.ctx.lat_coll)
        ar_hops = (
            (
                0
                if coll.has_measured_ar
                else coll.eff_num_ar
                * self.n_splits
                * coll.xla_ar_factor
                * self.ctx.ar_intra_hops
            )
            + self.ctx.host_table_ar_calls
            * self.n_splits
            * coll.xla_ar_factor
            * self.ctx.host_table_ar_hops
        )
        ar_extra_s = (ar_hops + coll.step_hops) * extra_lat_s
        a2a_extra_s = (
            (2 * self.ctx.local_moe_layers * self.n_splits * coll.xla_ar_factor)
            if self.ctx.local_moe_layers > 0 and self.ctx.ep_dp > 1
            else 0
        ) * extra_lat_s
        return ar_extra_s, a2a_extra_s

    def _dsa_stage_seconds(
        self,
        band_name: str,
        eta_triple: tuple[float, float, float],
        xla_ar_factor: int,
        lat_coll_s: float,
    ) -> tuple[float, float, float, float]:
        """Return pre-DSA and scattered-KV DSA `(total_s, mxu_s, vec_s, hbm_s)`."""
        if not self.ctx.has_dsa:
            return 0.0, 0.0, 0.0, 0.0
        eta_dense, eta_hbm, eta_ici = eta_triple
        is_strict = band_name == "strict"
        eff_vec_rate = (
            VECTOR_MAX_ELEMENTS_PER_WORD * self.vec_rate if is_strict else self.vec_rate
        )
        vec_pre_dsa = max(0.0, self.vec_ops_dense - self.ctx.vec_ops_dsa)
        if is_strict:
            vec_pre_dsa = max(0.0, vec_pre_dsa - self.ctx.vec_ops_indexer_radix)
        t_matmul_pre = (
            (self.ctx.flops_dense - self.ctx.flops_kv) / self.ctx.peak_w
        ) / eta_dense
        bf16_attn = self.ctx.attn_is_bf16 or (
            band_name in ("upper", "ach_upper")
            and self.workload.phase in ("prefill", "mixed")
        )
        t_matmul_dsa = _dense_attn_matmul_s(
            self.ctx, eta_dense, bf16_attn=bf16_attn, kv_only=True
        )
        dense_sub_s = self._dense_subchannel_time_s(strict=is_strict)
        vec_pre_s = (vec_pre_dsa / eff_vec_rate + dense_sub_s) / eta_dense
        vec_dsa_s = (self.ctx.vec_ops_dsa / eff_vec_rate) / eta_dense
        dcp_gather_s = (
            (
                self.ctx.dcp_query_all_gather_transfer_s
                + self.n_splits
                * xla_ar_factor
                * self.ctx.dcp_query_all_gather_hops
                * lat_coll_s
            )
            / eta_ici
            if self.ctx.dcp_query_all_gather_hops > 0
            else 0.0
        )
        dsa_bytes = (
            self.ctx.dsa_kv_strict_bytes if is_strict else self.ctx.dsa_kv_gather_bytes
        )
        dsa_hbm_s = (dsa_bytes / self.ctx.bw_hbm) / eta_hbm
        total_s = max(t_matmul_pre, vec_pre_s, dcp_gather_s) + max(
            t_matmul_dsa, vec_dsa_s, dsa_hbm_s
        )
        return total_s, t_matmul_pre + t_matmul_dsa, vec_pre_s + vec_dsa_s, dsa_hbm_s

    def _moe_vector_time_s(
        self, routed_bytes: float, routed_scale: float, *, strict: bool
    ) -> float:
        """Return MoE vector seconds summing base, unpack, and subchannel terms."""
        if self.ctx.local_moe_layers <= 0:
            return 0.0
        expert_dt = (self.profile.expert_dtype or self.profile.weight_dtype).lower()
        unpack_ops = (
            SUB_BYTE_UNPACK_VEC_OPS_PER_ELEM
            * max(0.0, routed_bytes / DTYPE_BYTES[expert_dt])
            if expert_dt in SUB_BYTE_EXPERT_DTYPES
            else 0.0
        )
        # Count 2x router softmax/top-k (2*E + 3*K) and combine (3*H) vector ops.
        base_ops = (
            2.0
            * self.ctx.local_moe_layers
            * self.ctx.active_tokens
            * self.ctx.ced_token_scale
            * (
                2 * self.profile.num_experts
                + 3 * self.profile.top_k
                + 3 * self.profile.hidden_size
            )
        )
        unpack_rate = VECTOR_SUB_BYTE_ELEMENTS_PER_WORD * self.vec_rate
        base_rate = (
            VECTOR_MAX_ELEMENTS_PER_WORD * self.vec_rate if strict else self.vec_rate
        )
        expert_bytes = DTYPE_BYTES[expert_dt]
        expert_block_k = (
            self.profile.weight_block_k
            if self.profile.expert_weight_block_k is None
            else self.profile.expert_weight_block_k
        )
        subchannel_s = subchannel_dequant_time_s(
            SubchannelDequantSpec(
                streamed_elems=max(0.0, routed_bytes) / expert_bytes,
                block_k=expert_block_k,
                weight_bytes=expert_bytes,
            ),
            routed_scale * self.ctx.flops_moe,
            self.vec_rate,
            strict=strict,
        )
        return base_ops / base_rate + unpack_ops / unpack_rate + subchannel_s

    def _dense_subchannel_time_s(self, *, strict: bool) -> float:
        """Return dense weight subchannel dequant VPU seconds for one step."""
        elems = self.ctx.base_dense_params
        return subchannel_dequant_time_s(
            SubchannelDequantSpec(
                streamed_elems=elems,
                block_k=self.profile.weight_block_k,
                weight_bytes=DTYPE_BYTES[self.profile.weight_dtype.lower()],
            ),
            SUBCHANNEL_VPU_OPS_PER_BLOCK * self.ctx.active_tokens * elems,
            self.vec_rate,
            strict=strict,
        )

    def _price_band(
        self,
        band_name: str,
        scope_cfg: _ScopeEvalConfig,
        upper_coll: _CollectiveSummary,
        ach_coll: _CollectiveSummary,
    ) -> _TimingPointResult:
        """Price one named band across HBM, compute chain, collectives, and launch."""
        is_strict = band_name == "strict"
        apply_eff = band_name in ("achievable", "ach_upper")
        is_upper = band_name in ("upper", "ach_upper")
        eff = self.workload.efficiency
        eta_dense = eff.eta_dense if apply_eff else 1.0
        eta_hbm = eff.eta_hbm if apply_eff else 1.0
        eta_ici = eff.eta_ici if apply_eff else 1.0
        eta_moe = (
            (eff.eta_moe_grouped if self.ctx.local_moe_layers > 0 else eff.eta_dense)
            if apply_eff
            else 1.0
        )
        routed_scale = self.routed_ach_ratio if apply_eff else 1.0
        w_used = (
            self.step_weights_strict_bytes if is_strict else self.step_weights_bytes
        )
        eff_state = (
            self.eff_state_bytes
            - self.ctx.dsa_kv_gather_bytes
            + self.ctx.dsa_kv_strict_bytes
            if is_strict and self.ctx.has_dsa
            else self.eff_state_bytes
        )
        routed_bytes = max(0.0, w_used - self.ctx.w_static) * routed_scale
        extra_routed = (
            max(0.0, w_used - self.ctx.w_static) * (routed_scale - 1.0)
            if apply_eff
            else 0.0
        )
        hbm_s = (
            (w_used + eff_state + self.act_bytes + extra_routed) / self.ctx.bw_hbm
        ) / eta_hbm
        eff_pcie_bw = (
            self.ctx.pcie_bw_upper_lo if is_upper else self.ctx.pcie_bw_nominal
        )
        # ASSUMED: reuse the HBM memory-transfer efficiency bracket (eta_hbm) for
        # PCIe H2D DMA until trace-calibrated on [32, 64] GB/s Gen5 x16 bandwidth.
        pcie_h2d_s = (
            ((self.ctx.host_h2d_bytes / eff_pcie_bw) / eta_hbm)
            if self.ctx.host_h2d_bytes > 0.0
            else 0.0
        )
        routed_hbm_s = (routed_bytes / self.ctx.bw_hbm) / eta_hbm

        dense_vec_rate = (
            VECTOR_MAX_ELEMENTS_PER_WORD * self.vec_rate if is_strict else self.vec_rate
        )
        vec_ops_eff = (
            max(0.0, self.vec_ops_dense - self.ctx.vec_ops_indexer_radix)
            if is_strict
            else self.vec_ops_dense
        )
        bf16_upper = scope_cfg.bf16_attention_upper and self.workload.phase in (
            "prefill",
            "mixed",
        )
        dense_mxu_s = _dense_attn_matmul_s(
            self.ctx,
            eta_dense,
            bf16_attn=self.ctx.attn_is_bf16 or (is_upper and bf16_upper),
        )
        dense_sub_s = self._dense_subchannel_time_s(strict=is_strict)
        dense_vec_s = (vec_ops_eff / dense_vec_rate + dense_sub_s) / eta_dense
        dense_stage_s = max(dense_mxu_s, dense_vec_s)

        pad_factor = 1.0 if is_strict else self.moe_pad_factor
        moe_mxu_s = (
            (pad_factor * routed_scale * self.ctx.flops_moe) / self.ctx.peak_e
        ) / eta_moe
        moe_vec_s = (
            self._moe_vector_time_s(routed_bytes, routed_scale, strict=is_strict)
            / eta_dense
        )

        lat_s = self.ctx.lat_coll_upper if is_upper else self.ctx.lat_coll
        xla_factor = (
            ach_coll.xla_ar_factor
            if apply_eff
            else (
                upper_coll.xla_ar_factor if is_upper else self.floor_coll.xla_ar_factor
            )
        )
        dsa_total_s, dsa_mxu_s, dsa_vec_s, dsa_hbm_s = self._dsa_stage_seconds(
            band_name, (eta_dense, eta_hbm, eta_ici), xla_factor, lat_s
        )
        chain_s = max(dense_stage_s, dsa_total_s) + max(
            routed_hbm_s, moe_mxu_s, moe_vec_s
        )
        comm_s, fill_drain_s, launch_us, host_us = self._band_collectives_and_launch(
            band_name, (eta_ici, eta_hbm), scope_cfg, (upper_coll, ach_coll)
        )
        core_s = _core_time(
            max(hbm_s, pcie_h2d_s), chain_s, comm_s, fused=self.overlapped_comm
        )
        roof_us = (core_s + fill_drain_s) * 1e6
        return _TimingPointResult(
            step_us=roof_us + launch_us + host_us,
            roof_us=roof_us,
            hbm_s=hbm_s,
            chain_s=chain_s,
            comm_s=comm_s,
            fill_drain_s=fill_drain_s,
            launch_us=launch_us,
            compute_s=dense_stage_s + max(moe_mxu_s, moe_vec_s),
            routed_hbm_s=routed_hbm_s,
            mxu_s=(dsa_mxu_s if self.ctx.has_dsa else dense_mxu_s) + moe_mxu_s,
            vec_s=(dsa_vec_s if self.ctx.has_dsa else dense_vec_s) + moe_vec_s,
            dsa_hbm_s=dsa_hbm_s,
            pcie_h2d_s=pcie_h2d_s,
        )

    def _band_collectives_and_launch(
        self,
        band_name: str,
        eta_pair: tuple[float, float],
        scope_cfg: _ScopeEvalConfig,
        coll_pair: tuple[_CollectiveSummary, _CollectiveSummary],
    ) -> tuple[float, float, float, float]:
        """Resolve `(comm_s, fill_drain_s, launch_us, host_us)` for one band."""
        eta_ici, eta_hbm = eta_pair
        upper_coll, ach_coll = coll_pair
        floor_fill = self._boundary_fill_drain_s(
            self.floor_coll.sync_stage_s, (1.0, 1.0), 0.0, include_first_slot_hbm=False
        )
        if band_name == "strict":
            return (
                max(0.0, self.floor_coll.comm_s - self.floor_coll.ar_strict_saving_s),
                floor_fill,
                self.n_ops * self.workload.op_overhead_us,
                0.0,
            )
        if band_name == "floor":
            return (
                self.floor_coll.comm_s,
                floor_fill,
                self.n_ops * self.workload.op_overhead_us,
                self.host_head_us,
            )
        is_upper = band_name in ("upper", "ach_upper")
        if band_name in ("achievable", "ach_upper"):
            ar_extra_ach, a2a_extra_ach = self._upper_collective_extras(ach_coll)
            unmeasured_comm = max(0.0, ach_coll.comm_s - ach_coll.measured_ar_total_s)
            extra_hops_s = self.indexer_extra_hops * (
                self.ctx.lat_coll_upper if is_upper else self.ctx.lat_coll
            )
            comm_s = (
                ach_coll.measured_ar_total_s
                + (unmeasured_comm + (ar_extra_ach if is_upper else 0.0) + extra_hops_s)
                / eta_ici
            )
            ach_fill = self._boundary_fill_drain_s(
                ach_coll.sync_stage_s,
                (eta_hbm, eta_ici),
                BOUNDARY_SYNC_HOP_FACTOR,
                include_first_slot_hbm=True,
            )
            sync_extra = (
                ach_coll.sync_stage_s * (1.0 / eta_ici - 1.0)
                if self.overlapped_comm
                else 0.0
            )
            a2a_extra = a2a_extra_ach / eta_ici if is_upper else 0.0
            if self.overlapped_comm:
                fill_drain_s = ach_fill + sync_extra + a2a_extra
            else:
                comm_s += a2a_extra
                fill_drain_s = ach_fill
            gap = (
                self.ctx.launch_gap_upper_us
                if is_upper
                else self.workload.op_overhead_us
            )
            return comm_s, fill_drain_s, self.n_ops * gap, self.host_head_us

        ar_extra_upper_s, a2a_extra_upper_s = self._upper_collective_extras(upper_coll)
        upper_fill = (
            self._boundary_fill_drain_s(
                upper_coll.sync_stage_s,
                (1.0, 1.0),
                BOUNDARY_SYNC_HOP_FACTOR,
                include_first_slot_hbm=True,
            )
            if scope_cfg.upper_boundary_fill
            else upper_coll.sync_stage_s
        )
        comm_s = upper_coll.comm_s + ar_extra_upper_s
        if self.overlapped_comm:
            fill_drain_s = upper_fill + a2a_extra_upper_s
        else:
            comm_s += a2a_extra_upper_s
            fill_drain_s = upper_fill
        return (
            comm_s,
            fill_drain_s,
            self.n_ops * self.ctx.launch_gap_upper_us,
            self.host_head_us,
        )

    def _classify_binding_unit(self, floor_pt: _TimingPointResult) -> str:
        """Classify dominant bottleneck unit from floor component durations."""
        io_s = max(floor_pt.hbm_s, floor_pt.pcie_h2d_s)
        core_s = _core_time(
            io_s,
            floor_pt.chain_s,
            floor_pt.comm_s,
            fused=self.overlapped_comm,
        )
        step_dev_s = core_s + floor_pt.fill_drain_s
        if self.host_head_us * 1e-6 > step_dev_s:
            return "host"
        if (floor_pt.launch_us + self.host_head_us) * 1e-6 > step_dev_s:
            return "launch"
        if not self.overlapped_comm and floor_pt.comm_s + floor_pt.fill_drain_s > max(
            io_s, floor_pt.chain_s
        ):
            return "comm"
        if self.overlapped_comm and (
            floor_pt.fill_drain_s > max(io_s, floor_pt.chain_s + floor_pt.comm_s)
            or (
                floor_pt.chain_s + floor_pt.comm_s > io_s
                and floor_pt.comm_s + floor_pt.fill_drain_s > floor_pt.chain_s
            )
        ):
            return "comm"
        if io_s >= floor_pt.chain_s + (
            floor_pt.comm_s if self.overlapped_comm else 0.0
        ):
            return "pcie" if floor_pt.pcie_h2d_s > floor_pt.hbm_s else "hbm"
        return max(
            (floor_pt.mxu_s, "matmul"),
            (floor_pt.vec_s, "vector"),
            (floor_pt.routed_hbm_s + floor_pt.dsa_hbm_s, "hbm"),
            key=lambda item: item[0],
        )[1]

    def floor_io_rank(self) -> tuple[float, float, float]:
        """Return `(floor_step_us, max_io_s, hbm_used)` for per-stage PP ranking."""
        floor_pt = self._price_band(
            "floor", _ScopeEvalConfig(), self.floor_coll, self.floor_coll
        )
        return (
            floor_pt.step_us,
            max(floor_pt.hbm_s, floor_pt.pcie_h2d_s),
            self.ctx.hbm_used,
        )

    def price(
        self, scope_cfg: _ScopeEvalConfig
    ) -> tuple[ScopeEstimate, float, float, _RawStepMetrics]:
        """Price all five bands and return `(ScopeEstimate, step_us, sub_us, raw)`."""
        upper_coll = (
            self._collective_summary(
                per_op_call_factor=PER_OP_COLLECTIVE_CALL_FACTOR,
                allow_measured_ar=True,
            )
            if scope_cfg.upper_per_op_coll_factor
            else self.floor_coll
        )
        ach_coll = self._collective_summary(
            per_op_call_factor=PER_OP_COLLECTIVE_CALL_FACTOR, allow_measured_ar=True
        )
        strict_pt = self._price_band("strict", scope_cfg, upper_coll, ach_coll)
        floor_pt = self._price_band("floor", scope_cfg, upper_coll, ach_coll)
        upper_pt = self._price_band("upper", scope_cfg, upper_coll, ach_coll)
        ach_pt = self._price_band("achievable", scope_cfg, upper_coll, ach_coll)
        ach_upper_pt = self._price_band("ach_upper", scope_cfg, upper_coll, ach_coll)

        step_upper_us = max(floor_pt.step_us, upper_pt.step_us)
        step_ach_upper_us = max(ach_pt.step_us, step_upper_us, ach_upper_pt.step_us)
        new_sub_pure_us = (
            floor_pt.roof_us if self.scope == "per_op" else scope_cfg.sub_pure_us
        )
        raw = _RawStepMetrics(
            step_weight_bytes=self.step_weights_bytes,
            act_bytes=self.act_bytes,
            roof_floor_us=floor_pt.roof_us,
            step_bound_us=floor_pt.step_us,
            step_achievable_us=ach_pt.step_us,
            step_upper_us=step_upper_us,
            compute_us=floor_pt.compute_s * 1e6,
            hbm_us=floor_pt.hbm_s * 1e6,
            comm_us=floor_pt.comm_s * 1e6,
            chain_us=floor_pt.chain_s * 1e6,
            fill_drain_us=floor_pt.fill_drain_s * 1e6,
            launch_us=floor_pt.launch_us,
            step_achievable_upper_us=step_ach_upper_us,
            step_weight_strict_bytes=self.step_weights_strict_bytes,
            step_floor_strict_us=strict_pt.step_us,
        )
        estimate = _build_scope_estimate(
            self.scope,
            self.ctx,
            self.profile,
            self.workload,
            _EstimateBuildParams(
                raw=raw,
                vmem_budget=self.vmem_budget,
                moe_pad_factor=self.moe_pad_factor,
                sub_pure_us=new_sub_pure_us,
                expert_mode=self.expert_mode,
                binding_unit=self._classify_binding_unit(floor_pt),
            ),
        )
        return estimate, floor_pt.step_us, new_sub_pure_us, raw


@dataclass(frozen=True)
class _EstimateBuildParams:
    """Bundled unrounded metrics and classification fields for `ScopeEstimate`."""

    raw: _RawStepMetrics
    vmem_budget: _ScopeVmemBudget
    moe_pad_factor: float
    sub_pure_us: float
    expert_mode: str
    binding_unit: str
    host_head_us: float = 0.0
    legality_active_tokens: int | None = None


def _build_scope_estimate(
    scope: FusionScope,
    ctx: _ScopeContext,
    profile: ModelProfile,
    workload: WorkloadSpec,
    params: _EstimateBuildParams,
) -> ScopeEstimate:
    """Assemble `ScopeEstimate` with core legality, critical weight, and break-even."""
    raw = params.raw
    vmem_budget = params.vmem_budget
    delta_ops = (
        SUBLAYER_BOUNDARIES_PER_LAYER * ctx.layers_local - vmem_budget.ops_per_step
    )
    break_even = (
        round(max(0.0, (raw.roof_floor_us - params.sub_pure_us) / delta_ops), 3)
        if delta_ops > 0
        else 0.0
    )
    act_saved = (
        4.0
        * effective_residual_streams(profile)
        * ctx.layers_local
        * ctx.token_residual_bytes
        * ctx.ced_token_scale
        - raw.act_bytes
    )
    delta_hbm_bytes = ctx.bw_hbm * max(0, delta_ops) * workload.op_overhead_us * 1e-6
    critical_weight_gb = (
        round(
            ((act_saved + delta_hbm_bytes) / (vmem_budget.num_vmem_splits - 1)) / 1e9,
            4,
        )
        if vmem_budget.num_vmem_splits > 1 and params.host_head_us == 0.0
        else None
    )
    per_call_rows = (
        params.legality_active_tokens
        if params.legality_active_tokens is not None
        else ctx.active_tokens
    )
    support_status, blockers = evaluate_core_legality(
        scope,
        profile,
        workload,
        ctx.chip_spec,
        CoreLegalityContext(
            active_tokens=per_call_rows,
            eff_tp=ctx.eff_tp,
            ep_dp=ctx.ep_dp,
            plan_error=ctx.plan_error,
        ),
    )
    head_us = params.host_head_us or (
        workload.host_head_per_op_us
        if scope == "per_op"
        else workload.host_head_fused_us
    )
    return ScopeEstimate(
        scope=scope,
        feasible=vmem_budget.feasible,
        reason=vmem_budget.reason,
        ops_per_step=vmem_budget.ops_per_step,
        vmem_static_mib=round(vmem_budget.static_vmem_bytes / (1 << 20), 3),
        vmem_dynamic_mib=round(vmem_budget.dynamic_vmem_bytes / (1 << 20), 3),
        max_vmem_tokens=vmem_budget.max_vmem_tokens,
        num_vmem_splits=vmem_budget.num_vmem_splits,
        step_weight_gb=round(raw.step_weight_bytes / 1e9, 4),
        critical_weight_gb=critical_weight_gb,
        act_hbm_mb=round(raw.act_bytes / 1e6, 3),
        moe_flop_factor=round(params.moe_pad_factor, 3),
        roof_floor_us=round(raw.roof_floor_us, 2),
        step_bound_us=round(raw.step_bound_us + params.host_head_us, 2),
        selected_dense_slots=vmem_budget.selected_dense_slots,
        selected_expert_slots=vmem_budget.selected_expert_slots,
        step_achievable_us=round(raw.step_achievable_us + params.host_head_us, 2),
        break_even_op_overhead_us=break_even,
        step_upper_us=round(raw.step_upper_us + params.host_head_us, 2),
        compute_us=round(raw.compute_us, 2),
        hbm_us=round(raw.hbm_us, 2),
        comm_us=round(raw.comm_us, 2),
        chain_us=round(raw.chain_us, 2),
        fill_drain_us=round(raw.fill_drain_us, 2),
        launch_us=round(raw.launch_us, 2),
        step_achievable_upper_us=round(
            raw.step_achievable_upper_us + params.host_head_us, 2
        ),
        support=support_status,
        blockers=blockers,
        step_weight_strict_gb=round(raw.step_weight_strict_bytes / 1e9, 5),
        step_floor_strict_us=round(raw.step_floor_strict_us, 2),
        expert_mode=params.expert_mode,
        host_head_us=round(head_us, 2),
        ranking_metric="step_bound_us",
        binding_unit=params.binding_unit,
        vmem_min_static_mib=round(vmem_budget.min_static_vmem_bytes / (1 << 20), 3),
    )


def _sum_raw_step_metrics(
    full_raw: _RawStepMetrics,
    full_calls: int,
    rest_raw: _RawStepMetrics | None,
) -> _RawStepMetrics:
    """Combine `full_calls` full-batch metrics with an optional remainder batch."""
    full_map = asdict(full_raw)
    rest_map = asdict(rest_raw) if rest_raw is not None else {}
    combined = {
        metric_field.name: (
            full_calls * float(full_map[metric_field.name])
            + float(rest_map.get(metric_field.name, 0.0))
        )
        for metric_field in fields(_RawStepMetrics)
    }
    return _RawStepMetrics(**combined)


def _evaluate_fused_scope_microbatched(
    scope: FusionScope,
    scope_context: _ScopeContext,
    profile: ModelProfile,
    workload: WorkloadSpec,
    scope_cfg: _ScopeEvalConfig,
) -> tuple[ScopeEstimate, float, float]:
    """Price a multi-layer fused scope above its single-call row limit."""
    tokens_per_req = scope_context.active_tokens // scope_context.batch_local
    per_call = scope_context.single_call_rows // tokens_per_req
    full_calls = scope_context.batch_local // per_call
    rest_reqs = scope_context.batch_local % per_call
    parts: list[tuple[ScopeEstimate, float, float, _RawStepMetrics]] = []
    for requests in (per_call, rest_reqs):
        if requests == 0:
            continue
        sub_wl = replace(workload, batch=requests * workload.dp, host_head_fused_us=0.0)
        built_sub = _build_scope_context(
            profile,
            sub_wl,
            scope_context.chip_spec,
            scope_context.plan_error,
            meas=scope_cfg.measurements,
        )
        sub_ctx = replace(
            built_sub,
            first_slot_bytes=(
                0.0
                if scope_context.first_slot_bytes == 0.0
                else built_sub.first_slot_bytes
            ),
            lat_coll=scope_context.lat_coll,
            lat_coll_upper=scope_context.lat_coll_upper,
            ar_base_lat_s=scope_context.ar_base_lat_s,
            pp_stage_time=(
                0.0 if scope_context.pp_stage_time == 0.0 else built_sub.pp_stage_time
            ),
            launch_gap_upper_us=scope_context.launch_gap_upper_us,
        )
        parts.append(_ScopePricer(scope, sub_ctx, profile, sub_wl).price(scope_cfg))

    full_est, full_step_us, sub_pure_us, full_raw = parts[0]
    rest_est, rest_step_us, _, rest_raw = (
        parts[1] if parts[1:] else (None, 0.0, 0.0, None)
    )
    summed_raw = _sum_raw_step_metrics(full_raw, full_calls, rest_raw)
    step_head_us = workload.host_head_fused_us
    if step_head_us > summed_raw.roof_floor_us:
        binding_unit = "host"
    elif summed_raw.launch_us + step_head_us > summed_raw.roof_floor_us:
        binding_unit = "launch"
    else:
        binding_unit = full_est.binding_unit
    calls = [full_est] * full_calls + ([rest_est] if rest_est is not None else [])
    combined_budget = _ScopeVmemBudget(
        static_vmem_bytes=0,
        min_static_vmem_bytes=0,
        act_bytes=summed_raw.act_bytes,
        ops_per_step=sum(call.ops_per_step for call in calls),
        max_vmem_tokens=full_est.max_vmem_tokens,
        num_vmem_splits=sum(call.num_vmem_splits for call in calls),
        feasible=all(call.feasible for call in calls),
        reason=next(
            (call.reason for call in calls if not call.feasible), full_est.reason
        ),
        selected_dense_slots=full_est.selected_dense_slots,
        selected_expert_slots=full_est.selected_expert_slots,
    )
    expert_mode = (
        "none"
        if scope_context.local_moe_layers <= 0
        else ("ep" if workload.ep > 1 else "tp")
    )
    combined = _build_scope_estimate(
        scope,
        scope_context,
        profile,
        workload,
        _EstimateBuildParams(
            raw=summed_raw,
            vmem_budget=combined_budget,
            moe_pad_factor=full_est.moe_flop_factor,
            sub_pure_us=sub_pure_us,
            expert_mode=expert_mode,
            binding_unit=binding_unit,
            host_head_us=step_head_us,
            legality_active_tokens=min(
                scope_context.active_tokens, scope_context.single_call_rows
            ),
        ),
    )
    return (
        replace(
            combined,
            vmem_static_mib=full_est.vmem_static_mib,
            vmem_dynamic_mib=full_est.vmem_dynamic_mib,
            vmem_min_static_mib=full_est.vmem_min_static_mib,
        ),
        full_calls * full_step_us + rest_step_us + step_head_us,
        sub_pure_us,
    )


def _evaluate_scopes(
    scope_context: _ScopeContext,
    profile: ModelProfile,
    workload: WorkloadSpec,
    *,
    upper_priors: tuple[bool, bool] = (True, True),
    measurements: MeasurementsData | None = None,
) -> tuple[list[ScopeEstimate], dict[FusionScope, float]]:
    """Evaluate every FusionScope against VMEM, HBM, and matmul bounds."""
    scopes_order: tuple[FusionScope, ...] = (
        "per_op",
        "single_layer",
        "layer_group",
        "whole_step",
    )
    raw_estimates: list[ScopeEstimate] = []
    raw_step_map: dict[FusionScope, float] = {}
    sub_pure_us = 0.0
    upper_boundary_fill, upper_per_op_coll_factor = upper_priors
    for scope in scopes_order:
        cfg = _ScopeEvalConfig(
            sub_pure_us=sub_pure_us,
            upper_boundary_fill=upper_boundary_fill,
            upper_per_op_coll_factor=upper_per_op_coll_factor,
            measurements=measurements,
        )
        if (
            scope in MULTI_LAYER_FUSED_SCOPES
            and 0 < scope_context.single_call_rows < scope_context.active_tokens
        ):
            scope_est, step_us, sub_pure_us = _evaluate_fused_scope_microbatched(
                scope, scope_context, profile, workload, cfg
            )
        else:
            scope_est, step_us, sub_pure_us, _ = _ScopePricer(
                scope, scope_context, profile, workload
            ).price(cfg)
        raw_estimates.append(scope_est)
        raw_step_map[scope] = step_us
    per_op_dev_us = raw_step_map["per_op"] - workload.host_head_per_op_us
    estimates = [
        scope_est
        if scope_est.scope == "per_op" or not scope_est.feasible
        else replace(
            scope_est,
            break_even_host_head_delta_us=compute_break_even_host_head_delta_us(
                raw_step_map[scope_est.scope] - workload.host_head_fused_us,
                per_op_dev_us,
            ),
        )
        for scope_est in raw_estimates
    ]
    return estimates, raw_step_map


def _resolve_scalar_launch_gap(
    workload: WorkloadSpec,
    meas: MeasurementsData | None,
) -> tuple[float, float, bool]:
    """Return `(floor_or_prior_us, upper_gap_us, apply_override)` for launch gap."""
    if workload.dispatch_regime == "zero_floor":
        return 0.0, 0.0, True
    if workload.dispatch_regime == "unfused_eager":
        val = (
            workload.op_overhead_us
            if workload.op_overhead_us > 0.0
            else UNFUSED_EAGER_GAP_US
        )
        return val, max(val, DEFAULT_LAUNCH_GAP_UPPER_US), True
    if meas is not None and meas.launch_gap_p50_us is not None:
        lo = meas.launch_gap_p50_us
        hi = max(lo, meas.launch_gap_p90_us or lo)
        return lo, hi, _is_calibrated_trace(meas)
    if workload.dispatch_regime == "compiled_xla":
        val = (
            workload.op_overhead_us
            if workload.op_overhead_us > 0.0
            else COMPILED_XLA_GAP_P50_US
        )
        return val, max(val, COMPILED_XLA_GAP_P90_US), True
    if workload.op_overhead_us > 0.0:
        return (
            workload.op_overhead_us,
            max(workload.op_overhead_us, DEFAULT_LAUNCH_GAP_UPPER_US),
            False,
        )
    return DEFAULT_LAUNCH_GAP_VAL_US, DEFAULT_LAUNCH_GAP_UPPER_US, False


def _prepare_scope_evaluation(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
    *,
    plan_error: str = "",
    measurements: MeasurementsData | None = None,
) -> tuple[_ScopeContext, WorkloadSpec, float, float, float | None]:
    """Build context and apply calibrated dispatch/gap bounds without duplication."""
    scope_context = _build_scope_context(
        profile, workload, chip_spec, plan_error=plan_error, meas=measurements
    )
    gap_lo_us, gap_hi_us, apply_override = _resolve_scalar_launch_gap(
        workload, measurements
    )
    if apply_override:
        eval_workload = replace(workload, op_overhead_us=gap_lo_us)
        eval_ctx = replace(scope_context, launch_gap_upper_us=gap_hi_us)
    else:
        eval_workload = workload
        eval_ctx = scope_context
    step_coverage = (
        round(workload.step_coverage, 4)
        if workload.step_coverage is not None
        else (
            round(measurements.step_coverage, 4)
            if measurements is not None and measurements.step_coverage is not None
            else None
        )
    )
    return (
        eval_ctx,
        eval_workload,
        gap_lo_us,
        eval_ctx.launch_gap_upper_us,
        step_coverage,
    )


@dataclass(frozen=True)
class PipelineScopeTotals:
    """Exact StagePlan E2E latency, achievable time, and op totals per scope."""

    e2e_bound_us: float
    e2e_upper_us: float
    e2e_achievable_us: float
    e2e_ops: int
    host_head_us: float


def evaluate_pipeline_stage_totals(
    profile: ModelProfile,
    eval_workload: WorkloadSpec,
    chip_spec: ChipSpec,
    stage0_estimates: tuple[ScopeEstimate, ...],
    stage_opts: tuple[float | None, MeasurementsData | None] = (None, None),
) -> dict[FusionScope, PipelineScopeTotals]:
    """Sum exact per-stage `ScopeEstimate` timings across `StagePlan` for `pp > 1`."""
    launch_gap_upper_us, measurements = stage_opts
    stage_plan = build_stage_plan(profile, eval_workload, chip_spec)
    gap_hi = (
        max(eval_workload.op_overhead_us, DEFAULT_LAUNCH_GAP_UPPER_US)
        if launch_gap_upper_us is None
        else launch_gap_upper_us
    )
    mb_extra = max(
        0,
        (
            max(1, eval_workload.microbatches)
            if eval_workload.phase == "prefill" and eval_workload.chunk_size == 0
            else 1
        )
        - 1,
    )
    acc: list[list[float]] = [[0.0, 0.0, 0.0, 0.0] for _ in stage0_estimates]
    slowest_by_scope: list[tuple[tuple[float, int], ScopeEstimate] | None] = [
        None for _ in stage0_estimates
    ]
    eff_groups, has_explicit_or_break = active_layer_groups(
        profile, eval_workload, active_fusion_break_layers(profile, eval_workload)
    )
    max_stage_groups = (
        max(
            (len(stage_layer_groups(eff_groups, s)) for s in stage_plan.stages),
            default=0,
        )
        if has_explicit_or_break
        else 0
    )
    cache: dict[tuple[object, ...], tuple[ScopeEstimate, ...]] = {}
    for idx, stage in enumerate(stage_plan.stages):
        inc = idx < stage_plan.pp - 1
        is_final = stage.end_layer >= profile.num_layers
        stage_groups = stage_layer_groups(eff_groups, stage)
        stage_slice_key = (
            (stage.start_layer, stage.end_layer)
            if profile.sparse_attn is not None
            or profile.ced_boundary > 0
            or bool(profile.host_tables)
            else ()
        )
        key = (
            stage.num_layers,
            stage.attn_layers,
            stage.linear_layers,
            stage.moe_layers,
            stage.indexer_layers,
            stage_slice_key,
            stage_groups,
            inc,
            is_final,
        )
        if key not in cache:
            if (
                stage == stage_plan.slowest_stage
                and inc
                and (not has_explicit_or_break or len(stage_groups) == max_stage_groups)
            ):
                cache[key] = stage0_estimates
            else:
                sub_ctx = replace(
                    _ScopeContextBuilder(
                        profile,
                        eval_workload,
                        chip_spec,
                        stage_slice=stage,
                        include_pp_handoff=inc,
                        stage_plan=stage_plan,
                    ).build("", measurements),
                    launch_gap_upper_us=gap_hi,
                )
                cache[key] = tuple(
                    _evaluate_scopes(
                        sub_ctx, profile, eval_workload, measurements=measurements
                    )[0]
                )
        for i, est in enumerate(cache[key]):
            row = acc[i]
            step_no_head = est.step_bound_us - est.host_head_us
            row[0] += step_no_head
            row[1] += max(est.step_bound_us, est.step_upper_us) - est.host_head_us
            row[2] += est.step_achievable_us - est.host_head_us
            row[3] += est.ops_per_step
            cand_key = (step_no_head, -idx)
            prev_slow = slowest_by_scope[i]
            if prev_slow is None or cand_key > prev_slow[0]:
                slowest_by_scope[i] = (cand_key, est)
    if mb_extra > 0:
        for i, slow_entry in enumerate(slowest_by_scope):
            if slow_entry is None:
                continue
            _, est = slow_entry
            row = acc[i]
            row[0] += mb_extra * (est.step_bound_us - est.host_head_us)
            row[1] += mb_extra * (
                max(est.step_bound_us, est.step_upper_us) - est.host_head_us
            )
            row[2] += mb_extra * (est.step_achievable_us - est.host_head_us)
            row[3] += mb_extra * est.ops_per_step
    return {
        est0.scope: PipelineScopeTotals(
            acc[i][0] + est0.host_head_us,
            acc[i][1] + est0.host_head_us,
            acc[i][2] + est0.host_head_us,
            round(acc[i][3]),
            est0.host_head_us,
        )
        for i, est0 in enumerate(stage0_estimates)
    }


def _evaluate_scopes_with_context(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
    *,
    plan_error: str = "",
    measurements: MeasurementsData | None = None,
) -> _EvaluatedScopes:
    """Validate inputs, prepare context, and evaluate all four fusion scopes."""
    effective_workload = workload
    if (
        measurements is not None
        and measurements.ring_plan is not None
        and effective_workload.ring_plan is None
    ):
        effective_workload = replace(
            effective_workload, ring_plan=measurements.ring_plan
        )
    validate_advise_inputs(profile, effective_workload, chip_spec)
    scope_context, eval_workload, gap_us, gap_upper_us, step_cov = (
        _prepare_scope_evaluation(
            profile,
            effective_workload,
            chip_spec,
            plan_error=plan_error,
            measurements=measurements,
        )
    )
    estimates_list, raw_step_map = _evaluate_scopes(
        scope_context, profile, eval_workload, measurements=measurements
    )
    return _EvaluatedScopes(
        estimates=tuple(estimates_list),
        raw_step_map=raw_step_map,
        scope_context=scope_context,
        effective_workload=effective_workload,
        eval_workload=eval_workload,
        launch_gap_us=gap_us,
        launch_gap_upper_us=gap_upper_us,
        measured_ar_xla_s=scope_context.measured_ar_xla_s,
        measured_ar_in_kernel_s=scope_context.measured_ar_in_kernel_s,
        step_coverage=step_cov,
        collective_latency_s=scope_context.lat_coll,
    )


def evaluate_scopes(
    profile: ModelProfile | str | Mapping[str, object],
    workload: WorkloadSpec,
    chip_spec: ChipSpec | str,
    measurements: MeasurementsData | str | Path | Mapping[str, object] | None = None,
) -> tuple[ScopeEstimate, ...]:
    """Evaluate all four fusion scopes from first-principles hardware physics.

    Returns:
        Tuple of `ScopeEstimate` records ordered from `per_op` to `whole_step`.
    """
    resolved_profile = resolve_model_profile(profile)
    resolved_chip = resolve_chip_spec(chip_spec)
    resolved_measurements = (
        load_measurements(
            measurements,
            chip_name=resolved_chip.name,
            model_name=resolved_profile.name,
            phase_name=workload.phase,
        )
        if measurements is not None
        else None
    )
    scoped_measurements = measurements_for_workload(
        resolved_measurements,
        workload,
        require_source_dims=False,
        profile=resolved_profile,
        chip_name=resolved_chip.name,
    )
    return _evaluate_scopes_with_context(
        resolved_profile,
        workload,
        resolved_chip,
        measurements=scoped_measurements,
    ).estimates

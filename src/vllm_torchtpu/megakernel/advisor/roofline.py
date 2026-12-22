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
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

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
    DCP_COLLECTIVES_PER_ATTN_LAYER,
    DCP_ELIGIBLE_PHASES,
    DCP_LSE_MERGE_VEC_OPS,
    DEFAULT_MAX_ICI_SLICE_CORES,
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
    INT4_SCALE_PAGE_BYTES_PER_TOK,
    INT4_SCALE_PAGE_MAX_KV_HEADS,
    KV_ONLY_DTYPES,
    LSE_SCALARS_PER_HEAD,
    MEGACORE_CORES,
    MIN_FIRST_DMA_SLOT_BYTES,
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
    VECTOR_MAX_ELEMENTS_PER_WORD,
    VECTOR_SUB_BYTE_ELEMENTS_PER_WORD,
    canonical_kv_dtype,
)
from .models import (
    HC_POLICIES,
    ModelProfile,
    canonicalize_model_name,
    effective_expert_weight_block_k,
    has_dsa_profile,
    hyper_connection_param_count,
    indexer_record_bytes,
    resolve_model_profile,
)
from .specs import (
    DEFAULT_COST_MODEL_PRIORS,
    CostModelPriors,
    FusionScope,
    MeasurementScopeTarget,
    MeasurementsData,
    ProvenanceTag,
    ScopeEstimate,
    WorkloadSpec,
    default_double_buffer_ring_plan,
    resolve_scoped_measurements,
)
from .vmem import (
    ScopeVmemBudget,
    compute_all_reduce_transfer_cost,
    compute_per_token_vmem_bytes,
    dsa_query_gather_dim,
    effective_dcp,
    effective_moe_mode_for_scope,
    effective_residual_streams,
    fit_vmem_budget_bytes,
    resolve_effective_mesh,
    scope_vmem_and_ops,
    validate_advise_inputs,
    wide_dcp_kv_heads_per_rank,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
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
    dsa_dcp_gather_s: float = 0.0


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


@dataclass(frozen=True, slots=True)
class ScopeEvalOptions:
    """Execution context options for `evaluate_scopes_with_context`."""

    plan_error: str = ""
    measurements: MeasurementsData | None = None
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS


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


@dataclass(frozen=True)
class StagePlan:
    """Contiguous `divmod(L, pp)` stage split with stage 0 as slowest stage."""

    pp: int
    stages: tuple[StageSlice, ...]
    slowest_stage: StageSlice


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


def build_stage_plan(profile: ModelProfile, workload: WorkloadSpec) -> StagePlan:
    """Partition layers across `pp` stages keeping stage 0 as slowest stage."""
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
    cur, stages = 0, []
    for i, n in enumerate(caps):
        stages.append(
            StageSlice(i, cur, cur + n, n, attns[i], lins[i], moes[i], idxs[i])
        )
        cur += n
    st_tuple = tuple(stages)
    return StagePlan(
        pp=pp,
        stages=st_tuple,
        slowest_stage=max(st_tuple, key=lambda s: (s.num_layers, -s.stage_index)),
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
class ScopeContext:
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
    peak_attn: float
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
    # Consumed by stacked follow-up PR #4121 (per-stage PP evaluation).
    stage_slice: StageSlice | None = None
    include_pp_handoff: bool = True
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS


@dataclass(frozen=True)
class EvaluatedScopes:
    """Evaluated scope estimates, unrounded step times, and prepared context."""

    estimates: tuple[ScopeEstimate, ...]
    raw_step_map: dict[FusionScope, float]
    scope_context: ScopeContext
    effective_workload: WorkloadSpec
    eval_workload: WorkloadSpec
    launch_gap_upper_us: float
    measured_ar_xla_s: float | None
    measured_ar_in_kernel_s: float | None
    step_coverage: float | None
    collective_latency_s: float


def _align_up(value: float, unit: int) -> float:
    """Round non-negative `value` up to a multiple of positive integer `unit`."""
    return float(ceil(value / unit) * unit)


def critical_path_core_time(
    hbm_val: float, chain_val: float, comm_val: float, *, fused: bool
) -> float:
    """Return critical-path duration combining HBM, compute chain, and comm."""
    return (
        max(hbm_val, chain_val + comm_val)
        if fused
        else max(hbm_val, chain_val) + comm_val
    )


def _dense_attn_matmul_s(
    ctx: ScopeContext,
    eta_dense: float,
    *,
    bf16_attn: bool,
    kv_only: bool = False,
    bf16_dense_weights: bool = False,
) -> float:
    """Return dense or attention matmul duration in seconds at target efficiency."""
    kv_peak = (
        min(ctx.peak_attn, ctx.bf16_peak)
        if bf16_attn and ctx.flops_kv > 0
        else ctx.peak_attn
    )
    if kv_only:
        return (ctx.flops_kv / kv_peak / eta_dense) if ctx.flops_kv > 0 else 0.0
    dense_peak = min(ctx.peak_w, ctx.bf16_peak) if bf16_dense_weights else ctx.peak_w
    if ctx.flops_kv > 0:
        return (
            (ctx.flops_dense - ctx.flops_kv) / dense_peak + ctx.flops_kv / kv_peak
        ) / eta_dense
    return (ctx.flops_dense / dense_peak) / eta_dense


def is_calibrated_trace(meas: MeasurementsData | None) -> bool:
    """Return True when `meas` represents a calibrated empirical trace."""
    return (
        meas is not None
        and meas.source_kind != "architectural_prior"
        and any(
            (
                meas.launch_gap_p50_us is not None,
                bool(meas.collective_calls),
                meas.step_time_us is not None,
                meas.per_op_step_us is not None,
                meas.step_coverage is not None,
                meas.host_head_p50_us is not None,
                meas.dcn_bw_gbps is not None,
                meas.ring_plan is not None,
            )
        )
    )


def ar_call_matches(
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


def matching_ar_calls(
    calls: Sequence[CollectiveCall],
    path: str,
    effective_tp_ranks: int,
    expected_bytes: float,
) -> list[CollectiveCall]:
    """Return calibrated AR calls matching shape/bytes, falling back to `bytes == 0`."""
    sized = [
        call
        for call in calls
        if ar_call_matches(call, path, effective_tp_ranks, expected_bytes)
    ]
    if sized or expected_bytes <= 0.0:
        return sized
    has_sized_entry = any(
        call.op == COLLECTIVE_OP_ALL_REDUCE
        and call.path == path
        and call.group_size == effective_tp_ranks
        and call.bytes is not None
        and call.bytes > 0
        for call in calls
    )
    if has_sized_entry:
        return []
    return [
        call
        for call in calls
        if call.op == COLLECTIVE_OP_ALL_REDUCE
        and call.path == path
        and call.group_size == effective_tp_ranks
        and call.bytes == 0
    ]


def _resolve_measured_all_reduce_s(
    meas: MeasurementsData | None,
    effective_tp_ranks: int,
    path: str,
    expected_bytes: float,
) -> float | None:
    """Resolve measured all-reduce call duration in seconds matching shape and bytes."""
    if meas is None or not is_calibrated_trace(meas) or effective_tp_ranks <= 1:
        return None
    matched = matching_ar_calls(
        meas.collective_calls, path, effective_tp_ranks, expected_bytes
    )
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
    """Return non-negative host-dispatch delta (us) for a fused scope to break even."""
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
    """Weight and block-quantization geometry for shared subchannel vector pricing."""

    streamed_elems: float
    block_k: int
    weight_bytes: float


def _subchannel_dequant_strategies_s(
    spec: SubchannelDequantSpec, matmul_flops: float, vec_rate: float, *, strict: bool
) -> tuple[float, float]:
    """Return `(strategy_a_s, strategy_b_s)` vector seconds for subchannel dequant."""
    if not (
        0 < spec.block_k < SUBCHANNEL_BLOCK_K_THRESHOLD
        and spec.weight_bytes < float(BF16_BYTES)
        and vec_rate > 0.0
    ):
        return 0.0, 0.0
    base_rate = VECTOR_MAX_ELEMENTS_PER_WORD * vec_rate if strict else vec_rate
    strat_a_s = max(0.0, spec.streamed_elems) / (
        VECTOR_MAX_ELEMENTS_PER_WORD * vec_rate
    )
    strat_b_s = (max(0.0, matmul_flops) / spec.block_k) / base_rate
    return strat_a_s, strat_b_s


def subchannel_dequant_time_s(
    spec: SubchannelDequantSpec, matmul_flops: float, vec_rate: float, *, strict: bool
) -> float:
    """Return sub-channel dequant vector seconds bounded by Strategy A and B."""
    return min(
        *_subchannel_dequant_strategies_s(spec, matmul_flops, vec_rate, strict=strict)
    )


def _select_dense_subchannel_branch(
    mxu_pair_s: tuple[float, float],
    vec_inputs: tuple[float, float, float],
    subchannel_strategies_s: tuple[float, float],
    *,
    strict: bool,
) -> tuple[float, float, float]:
    """Return `(matmul_s, vec_s, stage_s)` pairing Strategy A with BF16 dense matmul."""
    mxu_fp8_s, mxu_bf16_s = mxu_pair_s
    vec_ops, vec_rate, eta_dense = vec_inputs
    strat_a_s, strat_b_s = subchannel_strategies_s
    if strict or (strat_a_s == 0.0 and strat_b_s == 0.0):
        vec_s = (vec_ops / vec_rate + min(strat_a_s, strat_b_s)) / eta_dense
        return mxu_fp8_s, vec_s, max(mxu_fp8_s, vec_s)
    vec_a_s = (vec_ops / vec_rate + strat_a_s) / eta_dense
    stage_a_s = max(mxu_bf16_s, vec_a_s)
    vec_b_s = (vec_ops / vec_rate + strat_b_s) / eta_dense
    stage_b_s = max(mxu_fp8_s, vec_b_s)
    if stage_a_s < stage_b_s:
        return mxu_bf16_s, vec_a_s, stage_a_s
    return mxu_fp8_s, vec_b_s, stage_b_s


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
    slot_size = (
        round(2 * head_dim * DTYPE_BYTES["turboquant_4bit_nc"])
        + TURBOQUANT_HEADER_BYTES
    )
    raw_words = ceil(kv_page_size * slot_size / TURBOQUANT_WORD_BYTES)
    aligned = (
        (raw_words + TURBOQUANT_SUBLANE_WORDS - 1) // TURBOQUANT_SUBLANE_WORDS
    ) * TURBOQUANT_SUBLANE_WORDS
    return float(aligned * TURBOQUANT_WORD_BYTES) / float(kv_page_size)


@dataclass(frozen=True, slots=True)
class KvDtypeSpec:
    """Declarative slot-sizing and Hadamard rotation policy for KV cache dtypes."""

    canon_dtype: str
    hadamard_q_mult: int
    hadamard_kv_mult: int
    bytes_per_token_fn: Callable[[ModelProfile, WorkloadSpec, int, float], float]


def _turboquant_kv_bytes_per_token(
    profile: ModelProfile,
    workload: WorkloadSpec,
    local_kv_heads: int,
    _kv_bytes: float,
) -> float:
    """Return unsplit TurboQuant 4-bit KV bytes per token for `local_kv_heads`."""
    return local_kv_heads * turboquant_slot_bytes(
        profile.head_dim, workload.kv_page_size
    )


def _int4_kv_bytes_per_token(
    profile: ModelProfile,
    _workload: WorkloadSpec,
    local_kv_heads: int,
    kv_bytes: float,
) -> float:
    """Return unsplit packed int4 + scale page bytes per token for `local_kv_heads`."""
    scale_tiles = max(1, ceil(local_kv_heads / INT4_SCALE_PAGE_MAX_KV_HEADS))
    return (
        2.0 * local_kv_heads * profile.head_dim * kv_bytes
        + scale_tiles * INT4_SCALE_PAGE_BYTES_PER_TOK
    )


KV_DTYPE_SPECS: MappingProxyType[str, KvDtypeSpec] = MappingProxyType(
    {
        "turboquant_4bit_nc": KvDtypeSpec(
            canon_dtype="turboquant_4bit_nc",
            hadamard_q_mult=1,
            hadamard_kv_mult=1,
            bytes_per_token_fn=_turboquant_kv_bytes_per_token,
        ),
        "int4_per_token_head": KvDtypeSpec(
            canon_dtype="int4_per_token_head",
            hadamard_q_mult=2,
            hadamard_kv_mult=2,
            bytes_per_token_fn=_int4_kv_bytes_per_token,
        ),
    }
)


def compute_hadamard_kv_bf16_flops(
    kv_dtype: str,
    head_dims: tuple[int, int, int],
    active_tokens: int,
    local_attn_layers: int,
) -> float:
    """Return matrix-unit BF16 Hadamard rotation FLOPs for 4-bit KV cache dtypes."""
    local_attn_heads, local_kv_heads, head_dim = head_dims
    dtype_name = canonical_kv_dtype(kv_dtype)
    spec = KV_DTYPE_SPECS.get(dtype_name)
    if spec is None:
        return 0.0
    rotated_heads = (
        spec.hadamard_q_mult * local_attn_heads + spec.hadamard_kv_mult * local_kv_heads
    )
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
    policy = HC_POLICIES[hyper_connection.kind]
    mixer_scale = 1.0 if (include_final_mixer and policy.supports_final_mixer) else 0.0
    params_local = hyper_connection_param_count(
        hyper_connection, layers_local, hidden_local, final_mixer_scale=mixer_scale
    )
    if not policy.has_sinkhorn_mixing:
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
        (max(1, ceil(profile.num_kv_heads / eff_tp)) if profile.num_kv_heads > 0 else 0)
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
        kv_projection_params = 2 * local_kv_weight_heads * head_dim * hidden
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


def _compute_layer_parts(
    profile: ModelProfile, sharding: tuple[int, int, int, int, int]
) -> _LayerParamParts:
    """Compute sharded layer head counts, FFN/MoE dimensions, and parameter totals."""
    tp_ranks, kv_split, ep, eff_latent_tp, dcp = sharding
    nh_local, kvh_local, q_dim, attn_params = compute_attention_params(
        profile, tp_ranks, kv_split, dcp
    )
    hidden = profile.hidden_size
    has_lin = profile.num_linear_layers > 0
    kh_local = max(1, ceil(profile.linear_key_heads / tp_ranks)) if has_lin else 0
    vh_local = max(1, ceil(profile.linear_value_heads / tp_ranks)) if has_lin else 0
    z_dim = vh_local * profile.linear_value_dim
    lin_params = float(
        hidden * (2 * kh_local * profile.linear_key_dim + 3 * z_dim) * has_lin
    )
    has_moe = profile.num_moe_layers != 0 and profile.num_experts > 0
    experts_local = (profile.num_experts // ep) if has_moe else 0
    ep_tp = gcd(ep, tp_ranks)
    ep_dp = ep // ep_tp
    dense_ffn = (
        float(3 * hidden * ceil(profile.intermediate_size / tp_ranks))
        if profile.intermediate_size > 0
        else 0.0
    )
    shared_exp = (
        float(3 * hidden * ceil(profile.shared_expert_intermediate_size / tp_ranks))
        if profile.shared_expert_intermediate_size > 0
        else 0.0
    )
    i_exp_local = (
        ceil(profile.moe_intermediate_size / max(1, tp_ranks // ep_tp))
        if has_moe
        else 0
    )
    routed_exp = float(3 * (profile.routed_expert_hidden_size or hidden) * i_exp_local)
    latent_proj = (
        (2.0 * hidden * profile.routed_expert_hidden_size) / eff_latent_tp
        if 0 < profile.routed_expert_hidden_size < hidden and has_moe
        else 0.0
    )
    idx_active = has_dsa_profile(profile)
    idx_q_proj = (
        float(
            (profile.q_lora_rank or hidden)
            * profile.index_n_heads
            * profile.index_head_dim
        )
        if idx_active
        else 0.0
    )
    idx_k_proj = (
        float(hidden * (profile.index_head_dim + profile.index_n_heads))
        if idx_active
        else 0.0
    )
    return _LayerParamParts(
        nh_local,
        kvh_local,
        q_dim,
        vh_local,
        kh_local,
        i_exp_local,
        attn_params,
        lin_params,
        dense_ffn,
        shared_exp,
        routed_exp,
        latent_proj,
        idx_q_proj,
        idx_k_proj,
        experts_local,
        ep_dp,
    )


def recurrent_state_bytes_per_layer_req(
    profile: ModelProfile,
    vh_local: int,
    kh_local: int,
    state_bytes_per_elem: float,
) -> float:
    """Return per-layer per-request linear-attention recurrent state bytes."""
    z_dim = vh_local * profile.linear_value_dim
    qkv_proj_dim = 2 * kh_local * profile.linear_key_dim + z_dim
    return (
        z_dim * profile.linear_key_dim + qkv_proj_dim * profile.linear_conv_kernel
    ) * state_bytes_per_elem


def kv_bytes_per_token(
    profile: ModelProfile,
    workload: WorkloadSpec,
    local_kv_heads: int,
    kv_bytes: float,
    token_split_divisor: int,
) -> tuple[str, float]:
    """Return normalized `kv_dtype` and per-token KV cache bytes per layer."""
    kv_dtype = canonical_kv_dtype(profile.kv_dtype)
    if profile.kv_lora_rank == 0 and (spec := KV_DTYPE_SPECS.get(kv_dtype)) is not None:
        raw_bytes = spec.bytes_per_token_fn(profile, workload, local_kv_heads, kv_bytes)
        bytes_per_token = raw_bytes * profile.kv_compress_factor / token_split_divisor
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


def compute_disagg_wire_payload_bytes(
    profile: ModelProfile,
    isl: int,
    *,
    kv_page_size: int = TURBOQUANT_DEFAULT_PAGE_SIZE,
) -> tuple[float, float]:
    """Return `(kv_wire_bytes, state_wire_bytes)` per request for P/D handoff."""
    kv_dtype = canonical_kv_dtype(profile.kv_dtype)
    kv_bytes = DTYPE_BYTES[kv_dtype]
    state_bytes = DTYPE_BYTES[profile.state_dtype.lower()]
    workload = WorkloadSpec(kv_page_size=kv_page_size)
    _, kv_bytes_per_tok = kv_bytes_per_token(
        profile, workload, profile.num_kv_heads, kv_bytes, 1
    )
    kv_wire = profile.num_attention_layers * isl * kv_bytes_per_tok
    if has_dsa_profile(profile):
        kv_wire += (
            profile.num_indexer_layers
            * isl
            * indexer_record_bytes(profile.index_head_dim)
        )
    state_wire = profile.num_linear_layers * recurrent_state_bytes_per_layer_req(
        profile,
        profile.linear_value_heads,
        profile.linear_key_heads,
        state_bytes,
    )
    return kv_wire, state_wire


def compute_dcn_transfer_ms(total_bytes: float, bw_gbps: float) -> float:
    """Compute DCN link transfer latency in milliseconds for `total_bytes`."""
    return round((total_bytes / max(1.0, (bw_gbps / 8.0) * 1e9)) * 1e3, 2)


@dataclass(frozen=True, slots=True)
class _DsaTerms:
    """Sparse DSA indexer and KV gather physics terms."""

    attn_ctx: float
    has_dsa: bool = False
    is_sparse_gather: bool = False
    indexer_ctx_local: float = 0.0
    indexer_k_read_bytes: float = 0.0
    indexer_k_resident_bytes: float = 0.0
    dsa_kv_gather_bytes: float = 0.0
    dsa_kv_strict_bytes: float = 0.0
    flops_indexer_score: float = 0.0
    vec_ops_pre_dsa_extra: float = 0.0
    vec_ops_dsa: float = 0.0
    vec_ops_indexer_radix: float = 0.0


@dataclass(frozen=True, slots=True)
class _DsaDcpTerms:
    """Cross-DCP gather transfer duration and hop counts for DSA attention."""

    query_s: float = 0.0
    query_hops: int = 0
    post_s: float = 0.0
    post_hops: int = 0
    dcp_hops: int = 0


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
        priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
    ) -> None:
        """Initialize workload geometry, sharding counts, and layer parts."""
        self.profile, self.workload, self.chip_spec = profile, workload, chip_spec
        self.priors = priors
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
        self.stage_plan = build_stage_plan(profile, workload)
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
        self.local_indexer = self.active_stage.indexer_layers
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

    def _build_dsa_terms(
        self, kv_bytes_per_elem: float
    ) -> tuple[_DsaTerms, _DsaDcpTerms]:
        """Compute DSA sparse traffic, indexer FLOP/vector ops, and DCP exchanges."""
        profile, workload, parts = self.profile, self.workload, self.parts
        raw_attn_ctx = (
            max(0, self.eff_ctx - self.prefill_tokens_per_req)
            + (self.prefill_tokens_per_req + 1) / 2.0
            if workload.phase == "prefill" and self.prefill_tokens_per_req > 1
            else float(self.eff_ctx)
        )
        if not has_dsa_profile(profile):
            return _DsaTerms(
                attn_ctx=raw_attn_ctx * profile.kv_compress_factor
            ), _DsaDcpTerms()

        kv_lora, qk_rope = profile.kv_lora_rank, profile.qk_rope_head_dim
        dcp = effective_dcp(workload)
        is_sparse_gather = raw_attn_ctx > profile.index_topk
        kv_seq_split = max(1, self.kv_split, self.eff_pcp)
        active_kv_split = max(1, self.kv_split)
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
        dsa_kv_gather_bytes = (
            self.local_attn * gather_blocks * active_sel_topk * dsa_entry_bytes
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
            self.local_attn
            * gather_blocks
            * DSA_UNPACK_MASK_VEC_OPS
            * sel_topk_pad
            * kv_elem_pad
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
        dsa_terms = _DsaTerms(
            attn_ctx=selected_topk * profile.kv_compress_factor,
            has_dsa=True,
            is_sparse_gather=is_sparse_gather,
            indexer_ctx_local=active_idx_ctx_local,
            indexer_k_read_bytes=indexer_k_read_bytes,
            indexer_k_resident_bytes=indexer_k_resident_bytes,
            dsa_kv_gather_bytes=dsa_kv_gather_bytes,
            dsa_kv_strict_bytes=dsa_kv_strict_bytes,
            flops_indexer_score=flops_indexer_score,
            vec_ops_pre_dsa_extra=vec_ops_pre_extra,
            vec_ops_dsa=vec_ops_dsa,
            vec_ops_indexer_radix=vec_ops_radix,
        )
        if dcp <= 1:
            return dsa_terms, _DsaDcpTerms()
        dcp_hops = round(math.log2(dcp))
        out_merge_dim = kv_lora if kv_lora > 0 else profile.head_dim
        egress_bw = self.chip_spec.ici_egress_bw_bytes_per_s
        gather_tokens = self.decode_tokens if self.eff_pcp > 1 else self.active_tokens
        query_bytes = (
            self.local_attn
            * (dcp - 1)
            * gather_tokens
            * parts.nh_local
            * dsa_query_gather_dim(profile)
            * float(BF16_BYTES)
        )
        post_bytes = self.local_attn * (dcp - 1) * gather_tokens * parts.nh_local * (
            out_merge_dim * float(BF16_BYTES) + float(FP32_BYTES)
        ) + (
            self.local_indexer
            * (dcp - 1)
            * gather_tokens
            * min(profile.index_topk, INDEXER_RADIX_PASSES * INDEXER_RADIX_BUCKETS)
            * float(FP32_BYTES)
            if is_sparse_gather
            else 0.0
        )
        return dsa_terms, _DsaDcpTerms(
            query_bytes / egress_bw,
            self.local_attn * dcp_hops,
            post_bytes / egress_bw,
            (self.local_attn + (self.local_indexer if is_sparse_gather else 0))
            * dcp_hops,
            dcp_hops,
        )

    def _build_vmem_and_fusion_layout(
        self, layer_dense_weight_bytes: int, expert_bytes: float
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
        first_slot = float(
            min(
                dense_bank,
                max(
                    MIN_FIRST_DMA_SLOT_BYTES,
                    layer_dense_weight_bytes // FIRST_SLOT_LAYER_WEIGHT_DIVISOR,
                ),
            )
        )
        num_seg = (
            ceil(self.layers_local / workload.segment_layers)
            if 0 < workload.segment_layers < self.layers_local
            else 1
        )
        row_limit = (
            workload.max_rows_per_call if workload.phase in ("decode", "verify") else 0
        )
        tok_per_req = (
            max(1, workload.spec_tokens) + 1 if workload.phase == "verify" else 1
        )
        eff_exp_dt = (
            (profile.expert_dtype or profile.weight_dtype)
            if self.local_moe > 0
            else profile.weight_dtype
        )
        bufs = workload.dma_buffers
        pt_masked = compute_per_token_vmem_bytes(
            profile, workload, moe_mode_override="masked_on_chip"
        )["total_per_token_bytes"]
        pt_grouped = compute_per_token_vmem_bytes(
            profile, workload, moe_mode_override="grouped_on_chip"
        )["total_per_token_bytes"]
        pt_fused = pt_grouped if workload.moe_mode in GROUPED_MOE_MODES else pt_masked
        return _VmemAndFusionLayout(
            vmem_budget,
            min(bufs * dense_bank, bufs * layer_dense_weight_bytes),
            min(bufs * expert_bank, int(bufs * expert_bytes)),
            first_slot,
            gqa_scratch,
            gdn_scratch,
            ffn_scratch,
            num_seg,
            len(stage_layer_groups(workload.layer_groups, self.active_stage)),
            (row_limit // tok_per_req) * tok_per_req,
            pt_fused,
            chip_spec.matmul_row_tile(eff_exp_dt),
            pt_masked,
            pt_grouped,
        )

    def build(
        self, plan_error: str = "", meas: MeasurementsData | None = None
    ) -> ScopeContext:
        """Build immutable `ScopeContext` across physics, VMEM, and collectives."""
        profile, workload, chip_spec, parts = (
            self.profile,
            self.workload,
            self.chip_spec,
            self.parts,
        )
        w_bytes = DTYPE_BYTES[profile.weight_dtype.lower()]
        e_bytes = DTYPE_BYTES[(profile.expert_dtype or profile.weight_dtype).lower()]
        kv_bytes = DTYPE_BYTES[canonical_kv_dtype(profile.kv_dtype)]
        st_bytes = DTYPE_BYTES[profile.state_dtype.lower()]
        dsa, dsa_dcp = self._build_dsa_terms(kv_bytes)
        is_final = self.active_stage.end_layer >= profile.num_layers
        hc_params, hc_flops, hc_vec = compute_hyper_connection_terms(
            profile,
            self.layers_local,
            self.eff_tp,
            self.active_tokens,
            include_final_mixer=is_final,
        )
        base_dense = (
            self.local_attn * parts.attn_params
            + self.local_indexer * parts.indexer_query_proj_params
            + self.local_lin * parts.linear_attn_params
            + (self.layers_local - self.local_moe) * parts.dense_ffn_params
            + self.local_moe * (parts.shared_expert_params + parts.latent_proj_params)
        )
        w_static = (
            base_dense * w_bytes
            + self.local_moe
            * profile.hidden_size
            * profile.num_experts
            * float(BF16_BYTES)
            + self.local_indexer
            * parts.indexer_key_weight_proj_params
            * float(BF16_BYTES)
            + hc_params * float(BF16_BYTES)
        )
        exp_bytes = parts.routed_expert_params * e_bytes
        hc_per_layer = (
            ceil(hc_params / max(1, self.layers_local)) * float(BF16_BYTES)
            if hc_params > 0
            else 0.0
        )
        layer_dense_w = int(
            (
                max(
                    parts.attn_params
                    + (
                        parts.indexer_query_proj_params
                        if self.local_indexer > 0
                        else 0.0
                    ),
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
                parts.indexer_key_weight_proj_params * float(BF16_BYTES)
                if self.local_indexer > 0
                else 0.0
            )
            + hc_per_layer
        )
        tok_split = self.kv_seq_split
        kv_dtype, kv_per_tok = kv_bytes_per_token(
            profile, workload, parts.kvh_local, kv_bytes, tok_split
        )
        res_kv = self.local_attn * self.batch_local * self.eff_ctx * kv_per_tok + (
            dsa.indexer_k_resident_bytes if dsa.has_dsa else 0.0
        )
        kv_read = (
            dsa.indexer_k_read_bytes + dsa.dsa_kv_gather_bytes
            if dsa.has_dsa
            else self.local_attn * self.kv_read_batches * self.eff_ctx * kv_per_tok
        )
        rec_rw = (
            RECURRENT_STATE_RW_PASSES
            * self.local_lin
            * self.batch_local
            * recurrent_state_bytes_per_layer_req(
                profile, parts.vh_local, parts.kh_local, st_bytes
            )
        )
        kv_lora = profile.kv_lora_rank
        qk_nope = profile.qk_nope_head_dim or profile.head_dim
        mla_dim = self.decode_tokens * (
            2 * kv_lora + profile.qk_rope_head_dim
        ) + self.prefill_rows * (qk_nope + profile.qk_rope_head_dim + profile.head_dim)
        loc_kv_w_heads = (
            (
                max(1, ceil(profile.num_kv_heads / self.eff_tp))
                if profile.num_kv_heads > 0
                else 0
            )
            if profile.dcp_span == "tp_group"
            else parts.kvh_local
        )
        flops_kv = 2.0 * self.local_attn * dsa.attn_ctx * (
            parts.nh_local * mla_dim
            if kv_lora
            else 2.0 * self.active_tokens * parts.q_dim
        ) + compute_hadamard_kv_bf16_flops(
            kv_dtype,
            (parts.nh_local, loc_kv_w_heads, profile.head_dim),
            self.active_tokens,
            self.local_attn,
        )
        hc_per_tok = (
            hc_flops / float(self.active_tokens) if self.active_tokens > 0 else 0.0
        )
        wd_per_tok = (
            2.0
            * (
                base_dense
                + self.local_moe * profile.hidden_size * profile.num_experts
                + self.local_indexer * parts.indexer_key_weight_proj_params
            )
            + hc_per_tok
        )
        flops_dense = (
            wd_per_tok * self.active_tokens + flops_kv + dsa.flops_indexer_score
        )
        wm_per_tok = (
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
        flops_moe = wm_per_tok * self.active_tokens
        vmem_layout = self._build_vmem_and_fusion_layout(layer_dense_w, exp_bytes)
        ar_cost = compute_all_reduce_transfer_cost(
            self.token_residual_bytes, self.eff_tp, chip_spec
        )
        ar_hops = round(math.log2(self.eff_tp)) if self.eff_tp > 1 else 0
        pcp_tokens = (
            self.active_tokens if workload.phase == "prefill" else self.chunk_tokens
        )
        pcp_bytes = (
            (self.eff_pcp - 1) * pcp_tokens * self.local_attn * kv_per_tok * tok_split
        )
        pcp_time = (
            pcp_bytes / chip_spec.ici_link_bw_bytes_per_s
            if self.eff_pcp > 1 and self.local_attn > 0
            else 0.0
        )
        return ScopeContext(
            vmem_budget=vmem_layout.vmem_budget,
            single_layer_dense_staging_bytes=vmem_layout.single_layer_dense_staging_bytes,
            single_layer_expert_staging_bytes=vmem_layout.single_layer_expert_staging_bytes,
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
            base_dense_params=base_dense,
            per_token_fused_bytes=vmem_layout.per_token_fused_bytes,
            token_residual_bytes=self.token_residual_bytes,
            w_static=w_static,
            exp_bytes=exp_bytes,
            experts_local=parts.experts_local,
            ep_dp=parts.ep_dp,
            eff_tp=self.eff_tp,
            row_floor=vmem_layout.row_floor,
            num_ar=profile.ar_slots_per_layer * self.layers_local
            if self.eff_tp > 1
            else 0,
            ar_hops=ar_cost.hop_count,
            ar_intra_hops=ar_hops,
            ar_transfer_time_s=ar_cost.transfer_time_s,
            ar_transfer_strict_s=ar_cost.nominal_volume_bytes
            / chip_spec.ici_egress_bw_bytes_per_s,
            ar_base_lat_s=ar_cost.base_latency_s,
            egress_bw=chip_spec.ici_egress_bw_bytes_per_s,
            lat_coll=chip_spec.collective_latency_s,
            lat_coll_upper=max(
                chip_spec.collective_latency_s,
                (
                    self.priors.collective_latency_us_bracket[1]
                    if self.priors.collective_latency_us_bracket is not None
                    else chip_spec.collective_latency_us_bracket[1]
                )
                * 1e-6,
            ),
            launch_gap_upper_us=max(
                0.0 if workload.op_overhead_us is None else workload.op_overhead_us,
                self.priors.default_launch_gap_upper_us,
            ),
            pp_stage_time=(
                self.token_residual_bytes / chip_spec.ici_link_bw_bytes_per_s
                + chip_spec.collective_latency_s
                if workload.pp > 1 and self.include_pp_handoff
                else 0.0
            ),
            pcp_ring_time=pcp_time,
            a2a_time=(
                2.0
                * (parts.ep_dp - 1)
                / parts.ep_dp
                * min(max(1, profile.top_k), parts.ep_dp)
                * self.token_residual_bytes
                / chip_spec.ici_egress_bw_bytes_per_s
                if parts.ep_dp > 1
                else 0.0
            ),
            flops_dense=flops_dense,
            flops_kv=flops_kv,
            flops_moe=flops_moe,
            weight_dense_flops_per_tok=wd_per_tok,
            weight_moe_flops_per_tok=wm_per_tok,
            peak_w=chip_spec.peak_flops(profile.weight_dtype, profile.act_dtype),
            peak_e=chip_spec.peak_flops(
                profile.expert_dtype or profile.weight_dtype,
                profile.expert_act_dtype or profile.act_dtype,
            ),
            peak_attn=chip_spec.peak_flops(
                "bf16" if kv_dtype in KV_ONLY_DTYPES else kv_dtype, profile.act_dtype
            ),
            bf16_peak=chip_spec.bf16_flops_per_s,
            attn_is_bf16=profile.act_dtype.lower() not in FP8_DTYPES
            or kv_dtype not in FP8_DTYPES,
            kv_cache_read_bytes=kv_read,
            recurrent_state_rw_bytes=rec_rw,
            bw_hbm=chip_spec.hbm_bw_bytes_per_s,
            hbm_used=w_static
            + self.local_moe * parts.experts_local * exp_bytes
            + res_kv
            + rec_rw / RECURRENT_STATE_RW_PASSES,
            no_whole_step=(
                workload.pp > 1
                or vmem_layout.num_segments > 1
                or len(workload.layer_groups) > 1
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
            has_dsa=dsa.has_dsa,
            is_sparse_gather=dsa.is_sparse_gather,
            indexer_ctx_local=dsa.indexer_ctx_local,
            dsa_kv_gather_bytes=dsa.dsa_kv_gather_bytes,
            dsa_kv_strict_bytes=dsa.dsa_kv_strict_bytes,
            vec_ops_pre_dsa_extra=dsa.vec_ops_pre_dsa_extra + hc_vec,
            vec_ops_dsa=dsa.vec_ops_dsa,
            vec_ops_indexer_radix=dsa.vec_ops_indexer_radix,
            dcp_query_all_gather_transfer_s=dsa_dcp.query_s,
            dcp_query_all_gather_hops=dsa_dcp.query_hops,
            dcp_post_attn_transfer_s=dsa_dcp.post_s,
            dcp_post_attn_hops=dsa_dcp.post_hops,
            dcp_hops=dsa_dcp.dcp_hops,
            per_token_fused_bytes_masked=vmem_layout.per_token_fused_bytes_masked,
            per_token_fused_bytes_grouped=vmem_layout.per_token_fused_bytes_grouped,
            real_step_tokens=self.real_step_tokens,
            eff_pcp=self.eff_pcp,
            eff_dcp=self.eff_dcp,
            max_ici_cores=self.max_ici_cores,
            stage_plan=self.stage_plan,
            decode_tokens=self.decode_tokens,
            stage_slice=self.active_stage,
            include_pp_handoff=self.include_pp_handoff,
            priors=self.priors,
        )


def _build_scope_context(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
    plan_error: str = "",
    meas: MeasurementsData | None = None,
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> ScopeContext:
    """Assemble `ScopeContext` for `profile`, `workload`, and `chip_spec`."""
    return _ScopeContextBuilder(profile, workload, chip_spec, priors=priors).build(
        plan_error, meas
    )


def _non_overlapped_sync_parts(
    ctx: ScopeContext,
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


def per_op_non_overlapped_comm_us(ctx: ScopeContext) -> float:
    """Return non-overlapped collective duration in us for `per_op` floor."""
    return _non_overlapped_sync_parts(ctx, n_splits=1, xla_ar_factor=1) * 1e6


class _ScopePricer:
    """Prices all five roofline bands and classifies the binding hardware unit."""

    def __init__(
        self,
        scope: FusionScope,
        scope_context: ScopeContext,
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
        self.vmem_budget: ScopeVmemBudget = scope_vmem_and_ops(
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
            if self.tiled
            else 0.0
        )
        dsa_per_op_act = (
            PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
            * self.ctx.local_indexer_layers
            * self.ctx.active_tokens
            * self.ctx.indexer_ctx_local
            + PER_OP_DSA_KV_ROUNDTRIP_FACTOR * self.ctx.dsa_kv_gather_bytes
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
        tokens = ctx.active_tokens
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
        xla_hbm_coll_s = (
            (2.0 * eff_num_ar * ctx.token_residual_bytes) / ctx.bw_hbm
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
            sync_stage_s,
            comm_s,
            xla_ar_factor,
            measured_ar_total_s,
            has_measured_ar,
            eff_num_ar,
            step_hops,
            has_dcp,
            ar_strict_saving_s,
        )

    def _non_dsa_dcp_gather_terms(self, step_call_mult: int) -> tuple[float, int, bool]:
        """Compute non-DSA cross-DCP gather transfer seconds and hops on egress ICI."""
        ctx, profile, workload = self.ctx, self.profile, self.workload
        dcp = effective_dcp(workload)
        has_non_dsa_dcp = (
            not ctx.has_dsa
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
            0
            if coll.has_measured_ar
            else coll.eff_num_ar
            * self.n_splits
            * coll.xla_ar_factor
            * self.ctx.ar_intra_hops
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
    ) -> tuple[float, float, float, float, float]:
        """Return pre-DSA and scattered DSA `(total, matmul, vec, hbm, dcp)` seconds."""
        if not self.ctx.has_dsa:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        eta_dense, eta_hbm, eta_ici = eta_triple
        is_strict = band_name == "strict"
        eff_vec_rate = (
            VECTOR_MAX_ELEMENTS_PER_WORD * self.vec_rate if is_strict else self.vec_rate
        )
        vec_pre_dsa = max(0.0, self.vec_ops_dense - self.ctx.vec_ops_dsa)
        if is_strict:
            vec_pre_dsa = max(0.0, vec_pre_dsa - self.ctx.vec_ops_indexer_radix)
        dense_only_flops = max(0.0, self.ctx.flops_dense - self.ctx.flops_kv)
        t_matmul_pre_fp8 = (dense_only_flops / self.ctx.peak_w) / eta_dense
        t_matmul_pre_bf16 = (
            dense_only_flops / min(self.ctx.peak_w, self.ctx.bf16_peak)
        ) / eta_dense
        t_matmul_pre, vec_pre_s, pre_stage_s = _select_dense_subchannel_branch(
            (t_matmul_pre_fp8, t_matmul_pre_bf16),
            (vec_pre_dsa, eff_vec_rate, eta_dense),
            self._dense_subchannel_strategies_s(strict=is_strict),
            strict=is_strict,
        )
        bf16_attn = self.ctx.attn_is_bf16 or (
            band_name in ("upper", "ach_upper")
            and self.workload.phase in ("prefill", "mixed")
        )
        t_matmul_dsa = _dense_attn_matmul_s(
            self.ctx, eta_dense, bf16_attn=bf16_attn, kv_only=True
        )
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
        total_s = max(pre_stage_s, dcp_gather_s) + max(
            t_matmul_dsa, vec_dsa_s, dsa_hbm_s
        )
        return (
            total_s,
            t_matmul_pre + t_matmul_dsa,
            vec_pre_s + vec_dsa_s,
            dsa_hbm_s,
            dcp_gather_s,
        )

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
        expert_block_k = effective_expert_weight_block_k(self.profile)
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

    def _dense_subchannel_strategies_s(self, *, strict: bool) -> tuple[float, float]:
        """Return dense weight subchannel dequant Strategy A and B vector seconds."""
        elems = self.ctx.base_dense_params
        return _subchannel_dequant_strategies_s(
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
        bf16_attn_eff = self.ctx.attn_is_bf16 or (is_upper and bf16_upper)
        mxu_fp8_s = _dense_attn_matmul_s(
            self.ctx,
            eta_dense,
            bf16_attn=bf16_attn_eff,
        )
        mxu_bf16_s = _dense_attn_matmul_s(
            self.ctx,
            eta_dense,
            bf16_attn=bf16_attn_eff,
            bf16_dense_weights=True,
        )
        dense_mxu_s, dense_vec_s, dense_stage_s = _select_dense_subchannel_branch(
            (mxu_fp8_s, mxu_bf16_s),
            (vec_ops_eff, dense_vec_rate, eta_dense),
            self._dense_subchannel_strategies_s(strict=is_strict),
            strict=is_strict,
        )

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
        dsa_total_s, dsa_mxu_s, dsa_vec_s, dsa_hbm_s, dsa_dcp_gather_s = (
            self._dsa_stage_seconds(
                band_name, (eta_dense, eta_hbm, eta_ici), xla_factor, lat_s
            )
        )
        chain_s = max(dense_stage_s, dsa_total_s) + max(
            routed_hbm_s, moe_mxu_s, moe_vec_s
        )
        comm_s, fill_drain_s, launch_us, host_us = self._band_collectives_and_launch(
            band_name, (eta_ici, eta_hbm), scope_cfg, (upper_coll, ach_coll)
        )
        core_s = critical_path_core_time(
            hbm_s, chain_s, comm_s, fused=self.overlapped_comm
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
            dsa_dcp_gather_s=dsa_dcp_gather_s,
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
        gap_floor = (
            0.0
            if self.workload.op_overhead_us is None
            else self.workload.op_overhead_us
        )
        floor_fill = self._boundary_fill_drain_s(
            self.floor_coll.sync_stage_s, (1.0, 1.0), 0.0, include_first_slot_hbm=False
        )
        if band_name in ("strict", "floor"):
            comm = max(
                0.0,
                self.floor_coll.comm_s
                - (
                    self.floor_coll.ar_strict_saving_s if band_name == "strict" else 0.0
                ),
            )
            host = 0.0 if band_name == "strict" else self.host_head_us
            return comm, floor_fill, self.n_ops * gap_floor, host
        is_upper = band_name in ("upper", "ach_upper")
        if band_name in ("achievable", "ach_upper"):
            ar_ex, a2a_ex = self._upper_collective_extras(ach_coll)
            unmeas = max(0.0, ach_coll.comm_s - ach_coll.measured_ar_total_s)
            extra_hops_s = self.indexer_extra_hops * (
                self.ctx.lat_coll_upper if is_upper else self.ctx.lat_coll
            )
            comm = (
                ach_coll.measured_ar_total_s
                + (unmeas + (ar_ex if is_upper else 0.0) + extra_hops_s) / eta_ici
            )
            fill = self._boundary_fill_drain_s(
                ach_coll.sync_stage_s,
                (eta_hbm, eta_ici),
                BOUNDARY_SYNC_HOP_FACTOR,
                include_first_slot_hbm=True,
            )
            a2a = a2a_ex / eta_ici if is_upper else 0.0
            if self.overlapped_comm:
                fill += ach_coll.sync_stage_s * (1.0 / eta_ici - 1.0) + a2a
            else:
                comm += a2a
            gap = self.ctx.launch_gap_upper_us if is_upper else gap_floor
            return comm, fill, self.n_ops * gap, self.host_head_us
        ar_up, a2a_up = self._upper_collective_extras(upper_coll)
        up_fill = (
            self._boundary_fill_drain_s(
                upper_coll.sync_stage_s,
                (1.0, 1.0),
                BOUNDARY_SYNC_HOP_FACTOR,
                include_first_slot_hbm=True,
            )
            if scope_cfg.upper_boundary_fill
            else upper_coll.sync_stage_s
        )
        comm = upper_coll.comm_s + ar_up + (0.0 if self.overlapped_comm else a2a_up)
        fill = up_fill + (a2a_up if self.overlapped_comm else 0.0)
        return comm, fill, self.n_ops * self.ctx.launch_gap_upper_us, self.host_head_us

    def _classify_binding_unit(self, floor_pt: _TimingPointResult) -> str:
        """Classify dominant bottleneck unit from floor component durations."""
        core_s = critical_path_core_time(
            floor_pt.hbm_s,
            floor_pt.chain_s,
            floor_pt.comm_s,
            fused=self.overlapped_comm,
        )
        step_dev_s = core_s + floor_pt.fill_drain_s
        host_s = self.host_head_us * 1e-6
        launch_s = floor_pt.launch_us * 1e-6
        if host_s > step_dev_s and host_s >= launch_s:
            return "host"
        if launch_s > step_dev_s:
            return "launch"
        eff_comm_s = floor_pt.comm_s + floor_pt.dsa_dcp_gather_s
        if not self.overlapped_comm and eff_comm_s + floor_pt.fill_drain_s > max(
            floor_pt.hbm_s, floor_pt.chain_s
        ):
            return "comm"
        if self.overlapped_comm and (
            floor_pt.fill_drain_s
            > max(floor_pt.hbm_s, floor_pt.chain_s + floor_pt.comm_s)
            or (
                floor_pt.chain_s + floor_pt.comm_s > floor_pt.hbm_s
                and eff_comm_s + floor_pt.fill_drain_s > floor_pt.chain_s
            )
        ):
            return "comm"
        if floor_pt.hbm_s >= floor_pt.chain_s + (
            floor_pt.comm_s if self.overlapped_comm else 0.0
        ):
            return "hbm"
        return max(
            (floor_pt.mxu_s, "matmul"),
            (floor_pt.vec_s, "vector"),
            (floor_pt.routed_hbm_s + floor_pt.dsa_hbm_s, "hbm"),
            (floor_pt.dsa_dcp_gather_s, "comm"),
            key=lambda item: item[0],
        )[1]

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
            self.step_weights_bytes,
            self.act_bytes,
            floor_pt.roof_us,
            floor_pt.step_us,
            ach_pt.step_us,
            step_upper_us,
            floor_pt.compute_s * 1e6,
            floor_pt.hbm_s * 1e6,
            floor_pt.comm_s * 1e6,
            floor_pt.chain_s * 1e6,
            floor_pt.fill_drain_s * 1e6,
            floor_pt.launch_us,
            step_ach_upper_us,
            self.step_weights_strict_bytes,
            strict_pt.step_us,
        )
        estimate = _build_scope_estimate(
            self.scope,
            self.ctx,
            self.profile,
            self.workload,
            _EstimateBuildParams(
                raw,
                self.vmem_budget,
                self.moe_pad_factor,
                new_sub_pure_us,
                self.expert_mode,
                self._classify_binding_unit(floor_pt),
            ),
        )
        return estimate, floor_pt.step_us, new_sub_pure_us, raw


@dataclass(frozen=True)
class _EstimateBuildParams:
    """Bundled unrounded metrics and classification fields for `ScopeEstimate`."""

    raw: _RawStepMetrics
    vmem_budget: ScopeVmemBudget
    moe_pad_factor: float
    sub_pure_us: float
    expert_mode: str
    binding_unit: str
    host_head_us: float = 0.0


def _build_scope_estimate(
    scope: FusionScope,
    ctx: ScopeContext,
    profile: ModelProfile,
    workload: WorkloadSpec,
    params: _EstimateBuildParams,
) -> ScopeEstimate:
    """Assemble `ScopeEstimate` physics bounds, critical weight, and break-even."""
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
        - raw.act_bytes
    )
    gap_floor_us = 0.0 if workload.op_overhead_us is None else workload.op_overhead_us
    delta_hbm_bytes = ctx.bw_hbm * max(0, delta_ops) * gap_floor_us * 1e-6
    critical_weight_gb = (
        round(
            ((act_saved + delta_hbm_bytes) / (vmem_budget.num_vmem_splits - 1)) / 1e9,
            4,
        )
        if vmem_budget.num_vmem_splits > 1 and params.host_head_us == 0.0
        else None
    )
    support_status = "baseline"
    blockers: tuple[str, ...] = ()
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
    scope_context: ScopeContext,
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
        built_sub = _ScopeContextBuilder(
            profile,
            sub_wl,
            scope_context.chip_spec,
            stage_slice=scope_context.stage_slice,
            include_pp_handoff=scope_context.include_pp_handoff,
            priors=scope_context.priors,
        ).build(scope_context.plan_error, scope_cfg.measurements)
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
    if step_head_us > summed_raw.roof_floor_us and step_head_us >= summed_raw.launch_us:
        binding_unit = "host"
    elif summed_raw.launch_us > summed_raw.roof_floor_us:
        binding_unit = "launch"
    else:
        binding_unit = full_est.binding_unit
    calls = [full_est] * full_calls + ([rest_est] if rest_est is not None else [])
    combined_budget = ScopeVmemBudget(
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


def evaluate_scopes_for_context(
    scope_context: ScopeContext,
    profile: ModelProfile,
    workload: WorkloadSpec,
    *,
    upper_priors: tuple[bool, bool] = (True, True),
    measurements: MeasurementsData | None = None,
) -> tuple[list[ScopeEstimate], dict[FusionScope, float]]:
    """Evaluate every FusionScope against VMEM, HBM, and matmul bounds."""
    raw_estimates: list[ScopeEstimate] = []
    raw_step_map: dict[FusionScope, float] = {}
    sub_pure_us = 0.0
    upper_fill, upper_coll = upper_priors
    is_microbatched = 0 < scope_context.single_call_rows < scope_context.active_tokens
    for scope in ("per_op", "single_layer", "layer_group", "whole_step"):
        cfg = _ScopeEvalConfig(
            sub_pure_us,
            bf16_attention_upper=True,
            upper_boundary_fill=upper_fill,
            upper_per_op_coll_factor=upper_coll,
            measurements=measurements,
        )
        if scope in MULTI_LAYER_FUSED_SCOPES and is_microbatched:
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


@dataclass(frozen=True, slots=True)
class LaunchGapResolution:
    """Resolved launch-gap prior, applied scalar override, and provenance."""

    nominal_us: float
    lo_us: float
    upper_gap_us: float
    tag: ProvenanceTag
    source: str
    apply_override: bool


def resolve_launch_gap_spec(
    workload: WorkloadSpec,
    meas: MeasurementsData | None,
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> LaunchGapResolution:
    """Resolve launch-gap bounds, override flag, and provenance in one place."""
    ovh, regime = workload.op_overhead_us, workload.dispatch_regime
    res: LaunchGapResolution | None = None
    if regime == "zero_floor":
        src = "zero_floor compiler-proof physics regime (0.0 us/boundary)"
        res = LaunchGapResolution(0.0, 0.0, 0.0, "DERIVED", src, apply_override=True)
    elif regime == "unfused_eager":
        v = priors.unfused_eager_gap_us if ovh is None else ovh
        hi = max(v, priors.default_launch_gap_upper_us)
        src = "unfused_eager exposed dispatch sensitivity regime"
        res = LaunchGapResolution(v, v, hi, "ASSUMED", src, apply_override=True)
    elif regime == "compiled_xla" and ovh is not None:
        res = LaunchGapResolution(
            ovh,
            ovh,
            max(ovh, priors.compiled_xla_gap_p90_us),
            "ASSUMED",
            "caller WorkloadSpec.op_overhead_us override",
            apply_override=True,
        )
    elif ovh is not None:
        res = LaunchGapResolution(
            ovh,
            ovh,
            max(ovh, priors.default_launch_gap_upper_us),
            "ASSUMED",
            "caller WorkloadSpec.op_overhead_us override",
            apply_override=(meas is not None and is_calibrated_trace(meas)),
        )
    elif (
        meas is not None
        and meas.launch_gap_p50_us is not None
        and is_calibrated_trace(meas)
    ):
        lo = meas.launch_gap_p50_us
        hi = max(lo, meas.launch_gap_p90_us or lo)
        src = f"{meas.source_desc} (n={meas.launch_gap_n})"
        res = LaunchGapResolution(lo, lo, hi, "MEASURED", src, apply_override=True)
    elif regime == "compiled_xla":
        v = priors.compiled_xla_gap_p50_us
        src = (
            "compiled-XLA sublayer boundary prior "
            "(uncalibrated; supply trace measurements)"
        )
        res = LaunchGapResolution(
            v,
            v,
            max(v, priors.compiled_xla_gap_p90_us),
            "ASSUMED",
            src,
            apply_override=True,
        )
    elif meas is not None and meas.launch_gap_p50_us is not None:
        lo = meas.launch_gap_p50_us
        res = LaunchGapResolution(
            lo,
            lo,
            max(lo, meas.launch_gap_p90_us or lo),
            "ASSUMED",
            meas.source_desc,
            apply_override=False,
        )
    if res is not None:
        return res
    return LaunchGapResolution(
        priors.default_launch_gap_val_us,
        0.0,
        priors.default_launch_gap_upper_us,
        "ASSUMED",
        f"uncalibrated TPU host/device launch gap prior "
        f"[0.0, {priors.default_launch_gap_upper_us:.1f}] us "
        f"(0.0 us applied to floor; "
        f"{priors.default_launch_gap_val_us:.1f} us nominal dispatch prior)",
        apply_override=False,
    )


class _PreparedScopeEval(NamedTuple):
    """Prepared `ScopeContext`, resolved `WorkloadSpec`, and gap/coverage bounds."""

    eval_ctx: ScopeContext
    eval_workload: WorkloadSpec
    gap_lo_us: float
    gap_upper_us: float
    step_coverage: float | None


def _prepare_scope_evaluation(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
    *,
    plan_error: str = "",
    measurements: MeasurementsData | None = None,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> _PreparedScopeEval:
    """Build context and apply calibrated dispatch/gap bounds without duplication."""
    scope_context = _build_scope_context(
        profile,
        workload,
        chip_spec,
        plan_error=plan_error,
        meas=measurements,
        priors=priors,
    )
    gap_spec = resolve_launch_gap_spec(workload, measurements, priors=priors)
    concrete_gap = (
        gap_spec.lo_us
        if gap_spec.apply_override
        else (0.0 if workload.op_overhead_us is None else workload.op_overhead_us)
    )
    eval_workload = (
        workload
        if workload.op_overhead_us == concrete_gap
        else replace(workload, op_overhead_us=concrete_gap)
    )
    eval_ctx = (
        scope_context
        if scope_context.launch_gap_upper_us == gap_spec.upper_gap_us
        else replace(scope_context, launch_gap_upper_us=gap_spec.upper_gap_us)
    )
    step_coverage = (
        round(workload.step_coverage, 4)
        if workload.step_coverage is not None
        else (
            round(measurements.step_coverage, 4)
            if measurements is not None and measurements.step_coverage is not None
            else None
        )
    )
    return _PreparedScopeEval(
        eval_ctx=eval_ctx,
        eval_workload=eval_workload,
        gap_lo_us=gap_spec.lo_us,
        gap_upper_us=eval_ctx.launch_gap_upper_us,
        step_coverage=step_coverage,
    )


@dataclass(frozen=True)
class PipelineScopeTotals:
    """Exact StagePlan E2E latency, achievable time, and op totals per scope."""

    e2e_bound_us: float
    e2e_upper_us: float
    e2e_achievable_us: float
    e2e_ops: int
    host_head_us: float


def _accum_stage_row(row: list[float], est: ScopeEstimate, mult: int = 1) -> None:
    """Accumulate `mult` copies of one stage's no-head timings and ops into `row`."""
    row[0] += mult * (est.step_bound_us - est.host_head_us)
    row[1] += mult * (max(est.step_bound_us, est.step_upper_us) - est.host_head_us)
    row[2] += mult * (est.step_achievable_us - est.host_head_us)
    row[3] += mult * est.ops_per_step


def evaluate_pipeline_stage_totals(
    profile: ModelProfile,
    eval_workload: WorkloadSpec,
    chip_spec: ChipSpec,
    stage0_estimates: tuple[ScopeEstimate, ...],
    stage_opts: tuple[float | None, MeasurementsData | None] = (None, None),
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> dict[FusionScope, PipelineScopeTotals]:
    """Sum exact per-stage `ScopeEstimate` timings across `StagePlan` for `pp > 1`."""
    launch_gap_upper_us, measurements = stage_opts
    stage_plan = build_stage_plan(profile, eval_workload)
    concrete_gap = (
        0.0 if eval_workload.op_overhead_us is None else eval_workload.op_overhead_us
    )
    gap_hi = (
        max(concrete_gap, priors.default_launch_gap_upper_us)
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
    cache: dict[tuple[object, ...], tuple[ScopeEstimate, ...]] = {}
    for idx, stage in enumerate(stage_plan.stages):
        inc = idx < stage_plan.pp - 1
        key = (
            stage.num_layers,
            stage.attn_layers,
            stage.linear_layers,
            stage.moe_layers,
            stage.indexer_layers,
            stage_layer_groups(eval_workload.layer_groups, stage),
            inc,
            stage.end_layer >= profile.num_layers,
        )
        if key not in cache:
            if stage == stage_plan.slowest_stage and inc:
                cache[key] = stage0_estimates
            else:
                sub_ctx = replace(
                    _ScopeContextBuilder(
                        profile,
                        eval_workload,
                        chip_spec,
                        stage_slice=stage,
                        include_pp_handoff=inc,
                        priors=priors,
                    ).build("", measurements),
                    launch_gap_upper_us=gap_hi,
                )
                cache[key] = tuple(
                    evaluate_scopes_for_context(
                        sub_ctx, profile, eval_workload, measurements=measurements
                    )[0]
                )
        for i, est in enumerate(cache[key]):
            _accum_stage_row(acc[i], est)
            cand_key = (est.step_bound_us - est.host_head_us, -idx)
            prev_slow = slowest_by_scope[i]
            if prev_slow is None or cand_key > prev_slow[0]:
                slowest_by_scope[i] = (cand_key, est)
    if mb_extra > 0:
        for i, slow_entry in enumerate(slowest_by_scope):
            if slow_entry is not None:
                _accum_stage_row(acc[i], slow_entry[1], mb_extra)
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


def evaluate_scopes_with_context(
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
    *,
    options: ScopeEvalOptions | None = None,
) -> EvaluatedScopes:
    """Validate inputs, prepare context, and evaluate all four fusion scopes."""
    resolved_opts = options or ScopeEvalOptions()
    measurements = resolved_opts.measurements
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
    prepared = _prepare_scope_evaluation(
        profile,
        effective_workload,
        chip_spec,
        plan_error=resolved_opts.plan_error,
        measurements=measurements,
        priors=resolved_opts.priors,
    )
    estimates_list, raw_step_map = evaluate_scopes_for_context(
        prepared.eval_ctx,
        profile,
        prepared.eval_workload,
        measurements=measurements,
    )
    return EvaluatedScopes(
        estimates=tuple(estimates_list),
        raw_step_map=raw_step_map,
        scope_context=prepared.eval_ctx,
        effective_workload=effective_workload,
        eval_workload=prepared.eval_workload,
        launch_gap_upper_us=prepared.gap_upper_us,
        measured_ar_xla_s=prepared.eval_ctx.measured_ar_xla_s,
        measured_ar_in_kernel_s=prepared.eval_ctx.measured_ar_in_kernel_s,
        step_coverage=prepared.step_coverage,
        collective_latency_s=prepared.eval_ctx.lat_coll,
    )


def evaluate_scopes(
    profile: ModelProfile | str | Mapping[str, object],
    workload: WorkloadSpec,
    chip_spec: ChipSpec | str,
    measurements: MeasurementsData | str | Path | Mapping[str, object] | None = None,
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> tuple[ScopeEstimate, ...]:
    """Evaluate all four fusion scopes ordered from `per_op` to `whole_step`."""
    resolved_profile, resolved_chip = (
        resolve_model_profile(profile),
        resolve_chip_spec(chip_spec),
    )
    scoped_measurements = resolve_scoped_measurements(
        measurements,
        workload,
        MeasurementScopeTarget(
            resolved_chip.name,
            resolved_profile.name,
            resolved_profile,
            canonicalize_model_name,
        ),
    )
    return evaluate_scopes_with_context(
        resolved_profile,
        workload,
        resolved_chip,
        options=ScopeEvalOptions(measurements=scoped_measurements, priors=priors),
    ).estimates

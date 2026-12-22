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
from functools import lru_cache
from itertools import accumulate
from math import ceil, gcd
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

from vllm_torchtpu.megakernel.core import errors

from .chips import ChipSpec, resolve_chip_spec
from .constants import (
    A2A_COLLECTIVES_PER_LAYER,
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
    DEFAULT_CHIP,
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
    KV_ONLY_DTYPES,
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
    VECTOR_MAX_ELEMENTS_PER_WORD,
    VECTOR_SUB_BYTE_ELEMENTS_PER_WORD,
    canonical_kv_dtype,
)
from .models import (
    HC_POLICIES,
    SPARSE_ATTN_POLICIES,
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
    equal_layer_partition,
    fit_vmem_budget_bytes,
    local_sparse_index_heads,
    local_sparse_index_scoring_heads,
    resolve_effective_mesh,
    scope_vmem_and_ops,
    synthesize_homogeneous_owners,
    validate_advise_inputs,
    wide_dcp_kv_heads_per_rank,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from .constants import SparseCacheReplication
    from .specs import (
        CollectiveCall,
        HostTableBreakSpec,
        SparseAttnSpec,
        SparseCacheOwner,
    )


HOST_TABLE_SHARD_DIVISORS: Mapping[str, Callable[[int, int, int], int]] = (
    MappingProxyType(
        {
            "tp": lambda tp, _dp, _host: tp,
            # Per-host replica sharding across logical devices left after TP.
            "dp_local": lambda tp, dp, host: max(1, min(dp, max(1, host // tp))),
            "tp_dp_local": lambda tp, dp, host: max(1, min(tp * dp, host)),
        }
    )
)


@dataclass(frozen=True, slots=True)
class _BandSpec:
    """Declarative band properties replacing repeated band-name conditionals."""

    coll_kind: str
    is_strict: bool = False
    apply_eff: bool = False
    is_upper: bool = False
    subtract_ar_strict: bool = False
    include_host_head: bool = True


BAND_SPECS: Mapping[str, _BandSpec] = MappingProxyType(
    {
        "strict": _BandSpec(
            "floor", is_strict=True, subtract_ar_strict=True, include_host_head=False
        ),
        "floor": _BandSpec("floor"),
        "upper": _BandSpec("upper", is_upper=True),
        "achievable": _BandSpec("ach", apply_eff=True),
        "ach_upper": _BandSpec("ach", apply_eff=True, is_upper=True),
    }
)


@dataclass(frozen=True, slots=True)
class _CollectiveSchedule:
    """Single-source collective flags and hop counts shared by pricing & verdict."""

    has_any_collectives: bool
    has_dcp_collectives: bool
    non_dsa_dcp_gather: bool
    total_hops: int
    factor_hops: int


@dataclass(frozen=True, slots=True)
class _StageEvalTarget:
    """Bundled pipeline stage slice, handoff toggle, and stage plan."""

    stage_slice: StageSlice | None = None
    include_pp_handoff: bool | None = None
    stage_plan: StagePlan | None = None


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
    pcie_h2d_us: float = 0.0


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
    peak_hbm_bytes: float | None = None


def _stage_slice_owners(
    owners: tuple[SparseCacheOwner, ...], start: int, end: int
) -> tuple[SparseCacheOwner, ...]:
    """Return sparse cache owners active or resident on `[start, end)`."""
    return tuple(
        o
        for o in owners
        if start <= o.layer < end
        or not o.users
        or any(start <= u < end for u in o.users)
    )


def _stage_csa_owner_work(stage: StageSlice) -> float:
    """Return stage sparse KV and indexer read work weighted by compression."""
    s, e = stage.start_layer, stage.end_layer
    return sum(
        float(sum(1 for u in o.users if s <= u < e) if o.users else 1)
        / max(1.0, o.record_tokens)
        for o in (*stage.kv_owners, *stage.index_owners)
        if not o.users or any(s <= u < e for u in o.users)
    )


def _microbatch_split_requests(
    batch_local: int, active_tokens: int, row_cap: int
) -> tuple[int, int, int] | None:
    """Return `(per_call, full_calls, rest_reqs)` when request splitting applies."""
    if row_cap <= 0 or active_tokens <= row_cap or batch_local <= 0:
        return None
    tokens_per_req = max(1, active_tokens // batch_local)
    per_call = row_cap // tokens_per_req
    if not (0 < per_call < batch_local):
        return None
    full_calls, rest_reqs = divmod(batch_local, per_call)
    return per_call, full_calls, rest_reqs


def _stage_per_op_io_rank(
    target: _StageEvalTarget,
    profile: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> tuple[float, float, float]:
    """Return `(floor_step_us, max_io_s, hbm_used)` for per-stage PP ranking."""

    def _eval(wl: WorkloadSpec) -> tuple[ScopeContext, tuple[float, float, float]]:
        """Build context and `(floor_step_us, max_io_s, hbm_used)` for `wl`."""
        ctx = _ScopeContextBuilder(profile, wl, chip_spec, target, priors=priors).build(
            "", None
        )
        return ctx, _ScopePricer("per_op", ctx, profile, wl).floor_io_rank()

    c, full_rank = _eval(workload)
    if (
        workload.max_rows_per_call <= 0
        or (
            split := _microbatch_split_requests(
                c.batch_local, c.active_tokens, c.single_call_rows
            )
        )
        is None
    ):
        return full_rank
    per_call, full_calls, rest_reqs = split
    unsplit = replace(workload, max_rows_per_call=0, host_head_fused_us=0.0)
    r_full = _eval(replace(unsplit, batch=per_call * workload.dp))[1]
    r_rest = (
        _eval(replace(unsplit, batch=rest_reqs * workload.dp))[1]
        if rest_reqs > 0
        else (0.0, 0.0, 0.0)
    )
    return (
        full_calls * r_full[0] + r_rest[0],
        full_calls * r_full[1] + r_rest[1],
        full_rank[2],
    )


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
            len(stage.window_layers),
            -stage.stage_index,
        )
    return (stage.num_layers, len(stage.window_layers), -stage.stage_index)


def _build_stage_slice(
    stage_idx: int,
    cur: int,
    layer_count: int,
    counts: tuple[int, int, int, int],
    profile: ModelProfile,
) -> StageSlice:
    """Build one `StageSlice` covering `[cur, cur + layer_count)`."""
    end = cur + layer_count
    enc = (
        max(0, min(end, profile.ced_boundary) - cur) if profile.ced_boundary > 0 else 0
    )
    sp = profile.sparse_attn
    return StageSlice(
        stage_idx,
        cur,
        end,
        layer_count,
        *counts,
        ced_encoder_layers=enc,
        ced_decoder_layers=layer_count - enc,
        kv_owners=_stage_slice_owners(sp.kv_owners, cur, end) if sp else (),
        index_owners=_stage_slice_owners(sp.index_owners, cur, end) if sp else (),
        window_layers=tuple(lyr for lyr in sp.window_layers if cur <= lyr < end)
        if sp and sp.window_layers
        else (),
    )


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
    chip_spec: ChipSpec | None = None,
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> StagePlan:
    """Partition layers across `pp` stages and identify the bottleneck stage."""
    pp, total = max(1, workload.pp), profile.num_layers
    idx_tot = profile.num_indexer_layers if has_dsa_profile(profile) else 0
    caps = list(equal_layer_partition(total, pp))
    n0, rest = caps[0], caps[1:]
    s0_a = min(n0, ceil(profile.num_attention_layers * n0 / total))
    s0_l = min(n0 - s0_a, ceil(profile.num_linear_layers * n0 / total))
    s0_x = min(s0_a, ceil(idx_tot * n0 / total))
    a_r = _split_residual(profile.num_attention_layers - s0_a, rest)
    l_r = _split_residual(
        profile.num_linear_layers - s0_l,
        [c - a for c, a in zip(rest, a_r, strict=True)],
    )
    x_r = _split_residual(idx_tot - s0_x, a_r)
    if "dense_prefix_moe" in profile.layer_families and profile.num_moe_layers < total:
        dense_n = total - profile.num_moe_layers
        moes = [
            n - max(0, min(end, dense_n) - (end - n))
            for n, end in zip(caps, accumulate(caps), strict=True)
        ]
    else:
        s0_m = min(n0, ceil(profile.num_moe_layers * n0 / total))
        moes = [s0_m, *_split_residual(profile.num_moe_layers - s0_m, rest)]
    attns, lins, idxs = [s0_a, *a_r], [s0_l, *l_r], [s0_x, *x_r]
    st_tuple = tuple(
        _build_stage_slice(
            i, end - n, n, (attns[i], lins[i], moes[i], idxs[i]), profile
        )
        for i, (n, end) in enumerate(zip(caps, accumulate(caps), strict=True))
    )
    sa, hc = profile.sparse_attn, profile.hyper_connection
    has_owners = sa is not None and bool(sa.kv_owners or sa.index_owners)
    hetero = (
        len(
            {
                (
                    s.num_layers,
                    s.attn_layers,
                    s.linear_layers,
                    s.moe_layers,
                    s.indexer_layers,
                    s.window_layers,
                )
                for s in st_tuple
            }
        )
        > 1
    )
    need_io = pp > 1 and (
        hetero
        or bool(profile.host_tables)
        or profile.ced_boundary > 0
        or has_owners
        or (hc is not None and hc.has_final_mixer)
    )
    peak_hbm_bytes: float | None = None
    if need_io:
        chip, raw_plan = (
            chip_spec or resolve_chip_spec(DEFAULT_CHIP),
            StagePlan(pp, st_tuple, st_tuple[0]),
        )
        ranks = [
            (
                s,
                _stage_per_op_io_rank(
                    _StageEvalTarget(s, s.stage_index < pp - 1, raw_plan),
                    profile,
                    workload,
                    chip,
                    priors,
                ),
            )
            for s in st_tuple
        ]
        slowest = max(ranks, key=lambda item: _stage_slowest_key(item[0], item[1]))[0]
        peak_hbm_bytes = max(r[2] for _, r in ranks)
    else:
        slowest = max(st_tuple, key=_stage_slowest_key)
    return StagePlan(
        pp=pp, stages=st_tuple, slowest_stage=slowest, peak_hbm_bytes=peak_hbm_bytes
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


def _stage_group_spans(
    clipped_groups: tuple[int, ...], layers_local: int, segment_layers: int
) -> tuple[tuple[int, int], ...]:
    """Return stage-local `[start, end)` layer spans matching `layer_group`."""
    if clipped_groups:
        spans: list[tuple[int, int]] = []
        cur = 0
        for size in clipped_groups:
            spans.append((cur, cur + size))
            cur += size
        return tuple(spans)
    if 0 < segment_layers < layers_local:
        return tuple(
            (i, min(i + segment_layers, layers_local))
            for i in range(0, layers_local, segment_layers)
        )
    return ((0, layers_local),) if layers_local > 0 else ()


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


@dataclass(frozen=True, slots=True)
class _WeightParamTotals:
    """Static parameter counts, weight bytes, and host-table totals for one context."""

    base_dense_params: float
    w_static: float
    exp_bytes: float
    experts_local: int
    hc_matmul_flops: float
    hc_sinkhorn_vector_ops: float
    layer_dense_weight_bytes: int
    host_table_cost: _OpCost
    local_table_proj_params: int
    host_table_ar_calls: int


@dataclass(frozen=True, slots=True)
class _KvAndStateBytes:
    """KV cache resident/read bytes and recurrent state traffic."""

    kv_dtype: str
    kv_bytes_per_tok: float
    token_split_divisor: int
    resident_kv_bytes: float
    kv_cache_read_bytes: float
    recurrent_state_rw_bytes: float


@dataclass(frozen=True, slots=True)
class _StepFlops:
    """Scaled dense, KV, and routed-MoE FLOPs with CED scale factors."""

    flops_dense: float
    flops_kv: float
    flops_moe: float
    ced_scale: float
    weight_dense_flops_per_tok: float
    weight_moe_flops_per_tok: float
    ced_moe_scale: float = 1.0
    ced_non_moe_scale: float = 1.0


@dataclass(frozen=True, slots=True)
class _SparseAttnTerms:
    """Typed sparse-attention and legacy-DSA traffic, resident, and FLOP terms."""

    attn_ctx: float = 0.0
    indexer_ctx_local: float = 0.0
    indexer_k_read_bytes: float = 0.0
    indexer_k_resident_bytes: float = 0.0
    dsa_kv_gather_bytes: float = 0.0
    dsa_kv_strict_bytes: float = 0.0
    dsa_kv_gather_roundtrip_bytes: float = 0.0
    flops_indexer_score: float = 0.0
    indexer_query_proj_params: float | None = None
    indexer_key_weight_proj_params: float | None = None
    indexer_key_weight_layer_params: float | None = None
    swa_read_bytes: float = 0.0
    vec_ops_pre_dsa_extra: float = 0.0
    vec_ops_dsa: float = 0.0
    vec_ops_indexer_radix: float = 0.0
    sparse_kv_ring_bytes_per_tok: float = 0.0
    window_ring_bytes_per_token: float = 0.0
    has_sparse_or_dsa: bool = False
    has_legacy_dsa: bool = False
    is_sparse_gather: bool = False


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
    layer_group_spans: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class ScopeContext:
    """Per-core weight, state, FLOP, collective, and VMEM terms for one workload."""

    weights: _WeightParamTotals
    kv_state: _KvAndStateBytes
    step_flops: _StepFlops
    sparse: _SparseAttnTerms
    dcp_terms: _DsaDcpTerms
    vmem_layout: _VmemAndFusionLayout
    collective_schedule: _CollectiveSchedule
    first_slot_bytes: float
    layers_local: int
    local_moe_layers: int
    local_attn_layers: int
    local_linear_layers: int
    local_indexer_layers: int
    active_tokens: int
    vmem_active_tokens: int
    eff_ctx: int
    batch_local: int
    verify_tokens: int
    decode_tokens: int
    real_step_tokens: float
    nh_local: int
    q_dim: int
    token_residual_bytes: float
    eff_tp: int
    ep_dp: int
    eff_pcp: int
    eff_dcp: int
    max_ici_cores: int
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
    peak_w: float
    peak_e: float
    peak_attn: float
    bf16_peak: float
    bw_hbm: float
    hbm_used: float
    no_whole_step: bool
    attn_is_bf16: bool
    plan_error: str
    chip_spec: ChipSpec
    measured_ar_xla_s: float | None = None
    measured_ar_in_kernel_s: float | None = None
    stage_plan: StagePlan | None = None
    stage_slice: StageSlice | None = None
    include_pp_handoff: bool = True
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS
    ced_layer_scales: tuple[float, ...] = ()
    pcie_bw_nominal: float = DEFAULT_PCIE_H2D_BW_BYTES_PER_S
    pcie_bw_upper_lo: float = DEFAULT_PCIE_H2D_BW_BRACKET[0]
    host_table_ar_hops: int = 0
    host_table_ar_transfer_s: float = 0.0
    host_table_ar_strict_s: float = 0.0

    @property
    def base_dense_params(self) -> float:
        """Static local dense parameter count."""
        return self.weights.base_dense_params

    @property
    def has_fusion_break(self) -> bool:
        """Whether an active host-table or CED fusion break splits this step."""
        return self.vmem_layout.has_fusion_break

    @property
    def host_h2d_bytes(self) -> float:
        """Per-step PCIe H2D lookup traffic in bytes."""
        return self.weights.host_table_cost.h2d_bytes

    @property
    def w_static(self) -> float:
        """Static local dense, router, indexer, and HC weight bytes."""
        return self.weights.w_static

    @property
    def exp_bytes(self) -> float:
        """Bytes per local routed expert."""
        return self.weights.exp_bytes

    @property
    def experts_local(self) -> int:
        """Local routed expert count per rank."""
        return self.weights.experts_local

    @property
    def kv_cache_read_bytes(self) -> float:
        """KV cache bytes read per step."""
        return (
            self.kv_state.kv_cache_read_bytes
            + self.weights.host_table_cost.read_strict_bytes
        )

    @property
    def recurrent_state_rw_bytes(self) -> float:
        """Recurrent state read/write bytes per step."""
        return self.kv_state.recurrent_state_rw_bytes

    @property
    def flops_dense(self) -> float:
        """Total dense step FLOPs."""
        return self.step_flops.flops_dense

    @property
    def flops_kv(self) -> float:
        """Total KV attention FLOPs."""
        return self.step_flops.flops_kv

    @property
    def flops_moe(self) -> float:
        """Total routed MoE step FLOPs."""
        return self.step_flops.flops_moe

    @property
    def ced_token_scale(self) -> float:
        """Layer-averaged CED active-token scale factor."""
        return self.step_flops.ced_scale

    @property
    def ced_moe_scale(self) -> float:
        """MoE-layer CED active-token scale factor."""
        return self.step_flops.ced_moe_scale

    @property
    def ced_non_moe_scale(self) -> float:
        """Non-MoE-layer CED active-token scale factor."""
        return self.step_flops.ced_non_moe_scale

    @property
    def layer_group_spans(self) -> tuple[tuple[int, int], ...]:
        """Stage-local `[start, end)` layer spans for `layer_group` boundaries."""
        return self.vmem_layout.layer_group_spans

    @property
    def has_dsa(self) -> bool:
        """Whether sparse attention or legacy DSA is active."""
        return self.sparse.has_sparse_or_dsa

    @property
    def dsa_kv_gather_bytes(self) -> float:
        """Sparse KV gather bytes read per step."""
        return self.sparse.dsa_kv_gather_bytes

    @property
    def vec_ops_pre_dsa_extra(self) -> float:
        """Extra vector ops in pre-DSA indexer scoring."""
        return self.sparse.vec_ops_pre_dsa_extra

    @property
    def vec_ops_dsa(self) -> float:
        """Scattered DSA vector ops per step."""
        return self.sparse.vec_ops_dsa

    @property
    def dcp_hops(self) -> int:
        """Base DCP hop count."""
        return self.dcp_terms.dcp_hops

    @property
    def dcp_query_all_gather_transfer_s(self) -> float:
        """Query all-gather DCP transfer seconds."""
        return self.dcp_terms.query_s

    @property
    def dcp_post_attn_transfer_s(self) -> float:
        """Post-attention DCP transfer seconds."""
        return self.dcp_terms.post_s

    @property
    def vmem_budget(self) -> int:
        """Usable VMEM byte budget per core."""
        return self.vmem_layout.vmem_budget

    @property
    def single_layer_dense_staging_bytes(self) -> int:
        """Single-layer dense weight staging buffer bytes."""
        return self.vmem_layout.single_layer_dense_staging_bytes

    @property
    def single_layer_expert_staging_bytes(self) -> int:
        """Single-layer expert weight staging buffer bytes."""
        return self.vmem_layout.single_layer_expert_staging_bytes

    @property
    def gqa_scratch(self) -> int:
        """Attention scratchpad bytes per token or core."""
        return self.vmem_layout.gqa_scratch

    @property
    def gdn_scratch(self) -> int:
        """Linear attention scratchpad bytes."""
        return self.vmem_layout.gdn_scratch

    @property
    def ffn_scratch(self) -> int:
        """FFN/MoE scratchpad bytes."""
        return self.vmem_layout.ffn_scratch

    @property
    def num_segments(self) -> int:
        """Segment count when segmenting fused steps."""
        return self.vmem_layout.num_segments

    @property
    def num_layer_groups(self) -> int:
        """Explicit layer group partition count."""
        return self.vmem_layout.num_layer_groups

    @property
    def single_call_rows(self) -> int:
        """Max batch rows allowed per fused call."""
        return self.vmem_layout.single_call_rows

    @property
    def per_token_fused_bytes(self) -> int:
        """Active per-token VMEM bytes."""
        return self.vmem_layout.per_token_fused_bytes

    @property
    def per_token_fused_bytes_grouped(self) -> int:
        """Grouped-mode per-token VMEM bytes."""
        return self.vmem_layout.per_token_fused_bytes_grouped

    @property
    def per_token_fused_bytes_masked(self) -> int:
        """Masked-mode per-token VMEM bytes."""
        return self.vmem_layout.per_token_fused_bytes_masked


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
    tokens_ep: float, top_k: int, num_experts: int, experts_local: int
) -> float:
    """Return expected active experts on one rank under uniform routing."""
    miss = (1.0 - min(1.0, top_k / num_experts)) ** tokens_ep
    return max(1.0, experts_local * (1.0 - miss))


def experts_hit_busiest(
    tokens_ep: float,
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
    head_dim: int,
    kv_page_size: int = TURBOQUANT_DEFAULT_PAGE_SIZE,
    *,
    shared_kv_mqa: bool = False,
) -> float:
    """Return packed 4-bit TurboQuant KV bytes per token per KV head or shared slot."""
    if kv_page_size not in TURBOQUANT_SUPPORTED_PAGE_SIZES:
        msg = (
            "turboquant_4bit_nc requires kv_page_size in "
            f"{TURBOQUANT_SUPPORTED_PAGE_SIZES}, got {kv_page_size}"
        )
        raise errors.MegakernelConfigError(msg)
    # Packed 4-bit KV slot plus 6B metadata header, padded to 8-word sublanes.
    num_vectors = 1 if shared_kv_mqa else 2
    slot_size = (
        round(num_vectors * head_dim * DTYPE_BYTES["turboquant_4bit_nc"])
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
    owner_record_bytes_fn: Callable[
        [
            SparseCacheOwner,
            ModelProfile,
            WorkloadSpec,
            tuple[float, float, int, float, bool],
        ],
        float,
    ]


def _int4_scale_bytes(local_kv_heads: int) -> int:
    """Return per-token FP32 scale tile bytes for INT4 KV heads on one rank."""
    return max(1, ceil(local_kv_heads / INT4_SCALE_PAGE_MAX_KV_HEADS)) * (
        INT4_SCALE_PAGE_BYTES_PER_TOK
    )


def _turboquant_kv_bytes_per_token(
    profile: ModelProfile, workload: WorkloadSpec, local_kv_heads: int, _kv_bytes: float
) -> float:
    """Return unsplit TurboQuant 4-bit KV bytes per token for `local_kv_heads`."""
    shared_mqa = profile.sparse_attn is not None and profile.sparse_attn.shared_kv_mqa
    return local_kv_heads * turboquant_slot_bytes(
        profile.head_dim, workload.kv_page_size, shared_kv_mqa=shared_mqa
    )


def _turboquant_owner_record_bytes(
    owner: SparseCacheOwner,
    profile: ModelProfile,
    workload: WorkloadSpec,
    layout: tuple[float, float, int, float, bool],
) -> float:
    """Return per-record TurboQuant bytes for a KV or FP8 sparse index owner."""
    _, rep_mult, _, _, is_index = layout
    if is_index:
        return (
            owner.record_elems * DTYPE_BYTES["fp8"] + owner.record_overhead_bytes
        ) * rep_mult
    shared_mqa = profile.sparse_attn is not None and profile.sparse_attn.shared_kv_mqa
    slot_width = profile.head_dim if shared_mqa else (2 * profile.head_dim)
    slot_bytes = turboquant_slot_bytes(
        profile.head_dim, workload.kv_page_size, shared_kv_mqa=shared_mqa
    )
    return (
        (owner.record_elems / max(1, slot_width)) * slot_bytes
        + owner.record_overhead_bytes
    ) * rep_mult


def _int4_kv_bytes_per_token(
    profile: ModelProfile, _workload: WorkloadSpec, local_kv_heads: int, kv_bytes: float
) -> float:
    """Return unsplit packed int4 + scale page bytes per token for `local_kv_heads`."""
    shared_mqa = profile.sparse_attn is not None and profile.sparse_attn.shared_kv_mqa
    kv_factor = 1.0 if shared_mqa else 2.0
    return kv_factor * local_kv_heads * profile.head_dim * kv_bytes + _int4_scale_bytes(
        local_kv_heads
    )


def _int4_owner_record_bytes(
    owner: SparseCacheOwner,
    _profile: ModelProfile,
    _workload: WorkloadSpec,
    layout: tuple[float, float, int, float, bool],
) -> float:
    """Return per-record INT4 bytes including per-token FP32 scale overhead."""
    kv_bytes, rep_mult, stored_kvh, stored_tokens, is_index = layout
    if is_index:
        return (
            owner.record_elems * kv_bytes
            + INT4_INDEX_SCALE_OVERHEAD_BYTES * stored_tokens
            + owner.record_overhead_bytes
        ) * rep_mult
    return (
        owner.record_elems * kv_bytes + owner.record_overhead_bytes
    ) * rep_mult + _int4_scale_bytes(stored_kvh) * stored_tokens


KV_DTYPE_SPECS: MappingProxyType[str, KvDtypeSpec] = MappingProxyType(
    {
        "turboquant_4bit_nc": KvDtypeSpec(
            canon_dtype="turboquant_4bit_nc",
            hadamard_q_mult=1,
            hadamard_kv_mult=1,
            bytes_per_token_fn=_turboquant_kv_bytes_per_token,
            owner_record_bytes_fn=_turboquant_owner_record_bytes,
        ),
        "int4_per_token_head": KvDtypeSpec(
            canon_dtype="int4_per_token_head",
            hadamard_q_mult=2,
            hadamard_kv_mult=2,
            bytes_per_token_fn=_int4_kv_bytes_per_token,
            owner_record_bytes_fn=_int4_owner_record_bytes,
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
    shared_mqa = profile.sparse_attn is not None and profile.sparse_attn.shared_kv_mqa
    kv_mult = 1 if shared_mqa else 2
    if profile.o_lora_rank > 0 and kv_lora == 0:
        q_projection_params = (
            profile.q_lora_rank * hidden + q_dim * profile.q_lora_rank
            if profile.q_lora_rank > 0
            else q_dim * hidden
        )
        kv_projection_params = kv_mult * local_kv_weight_heads * head_dim * hidden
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
        else hidden * (2 * q_dim + kv_mult * local_kv_weight_heads * head_dim)
        + attn_gate_params
    )
    return local_attn_heads, local_kv_heads, q_dim, float(attention_params)


def _sparse_indexer_proj_params(
    sp: SparseAttnSpec,
    profile: ModelProfile,
    eff_tp: int,
    index_layers: int,
    owner_count: int | None = None,
) -> tuple[float, float, float]:
    """Return `(query_per_layer, key_weight_total, key_weight_layer)` params."""
    if sp.index_heads <= 0 or sp.index_dim <= 0:
        return 0.0, 0.0, 0.0
    pol = SPARSE_ATTN_POLICIES[sp.kind]
    if not pol.requires_explicit_kv_source:
        if index_layers <= 0:
            return 0.0, 0.0, 0.0
        if pol.replicates_index_heads:
            per_l = float(
                (sp.index_heads + sp.index_kv_heads)
                * sp.index_dim
                * profile.hidden_size
            )
            return 0.0, float(index_layers) * per_l, per_l
        q_h = local_sparse_index_heads(sp, eff_tp)
        return (
            float((q_h + sp.index_kv_heads) * sp.index_dim * profile.hidden_size),
            0.0,
            0.0,
        )
    n_own = len(sp.index_owners) if owner_count is None else owner_count
    q_p = (
        float(
            ceil(sp.index_heads * sp.index_dim / eff_tp)
            * (profile.q_lora_rank or profile.hidden_size)
        )
        if index_layers > 0
        else 0.0
    )
    if n_own <= 0:
        return q_p, 0.0, 0.0
    per_o = float(
        profile.hidden_size
        * (sp.index_kv_heads * sp.index_dim + local_sparse_index_heads(sp, eff_tp))
    )
    return q_p, float(n_own) * per_o, per_o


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


@dataclass(frozen=True, slots=True)
class _ReplicationStrategy:
    """Rank replication multiplier and stored KV head policy per cache owner."""

    scales_single_head: bool
    use_kv_group: bool
    shard_by_tp: bool


@lru_cache(maxsize=1)
def _replication_strategies() -> Mapping[SparseCacheReplication, _ReplicationStrategy]:
    """Return immutable replication layout policies by `SparseCacheReplication` key."""
    return MappingProxyType(
        {
            "kv_head_group": _ReplicationStrategy(
                scales_single_head=True, use_kv_group=True, shard_by_tp=False
            ),
            "tp_sharded": _ReplicationStrategy(
                scales_single_head=False, use_kv_group=False, shard_by_tp=True
            ),
            "per_rank": _ReplicationStrategy(
                scales_single_head=False, use_kv_group=False, shard_by_tp=False
            ),
        }
    )


def _owner_rank_layout(
    owner: SparseCacheOwner,
    profile: ModelProfile,
    effective_tp_ranks: int,
    kv_group_heads: int,
) -> tuple[float, int]:
    """Return `(replication_multiplier, stored_kv_heads_per_rank)` for `owner`."""
    strat = _replication_strategies()[owner.replication]
    if strat.use_kv_group:
        return float(kv_group_heads), kv_group_heads
    if strat.shard_by_tp:
        tp = max(1, effective_tp_ranks)
        return 1.0 / tp, max(1, ceil(profile.num_kv_heads / tp))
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
    single_head = _replication_strategies()[owner.replication].scales_single_head
    per_rank_elems = float(owner.record_elems) * (
        1.0 if single_head else replication_multiplier
    )
    if is_index:
        sparse = profile.sparse_attn
        if sparse is not None and sparse.index_dim > 0:
            heads_in_record = (
                1
                if single_head or sparse.index_kv_heads <= 0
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
        heads_in_record = 1 if single_head else max(1, stored_kv_heads)
        elems_per_vec = float(max(1, heads_in_record * tok_width))
    return min(record_tokens, max(1.0, per_rank_elems / max(1.0, elems_per_vec)))


def sparse_window_layer_count(
    sparse_attn: SparseAttnSpec,
    fallback_attn_layers: int,
    stage: StageSlice | None = None,
) -> int:
    """Return active sliding-window layer count for a stage or full model."""
    if sparse_attn.window_layers:
        return (
            len(stage.window_layers)
            if stage is not None
            else len(sparse_attn.window_layers)
        )
    return fallback_attn_layers if sparse_attn.has_separate_window else 0


def owner_record_bytes(
    owner: SparseCacheOwner,
    profile: ModelProfile,
    workload: WorkloadSpec,
    kv_cfg: tuple[str, float, int, int, bool],
) -> float:
    """Return per-record bytes on one rank for a KV or index `SparseCacheOwner`."""
    kv_dt, kv_b, eff_tp, kv_grp, is_idx = kv_cfg
    rep_m, s_kvh = _owner_rank_layout(owner, profile, eff_tp, kv_grp)
    if owner.elem_bytes is not None:
        return (
            owner.record_elems * owner.elem_bytes + owner.record_overhead_bytes
        ) * rep_m
    tok = _owner_stored_tokens_per_record(owner, profile, rep_m, s_kvh, is_index=is_idx)
    if (spec := KV_DTYPE_SPECS.get(kv_dt)) is not None:
        return spec.owner_record_bytes_fn(
            owner, profile, workload, (kv_b, rep_m, s_kvh, tok, is_idx)
        )
    return (owner.record_elems * kv_b + owner.record_overhead_bytes) * rep_m


def _count_local_indexer_layers(
    sparse: SparseAttnSpec, profile: ModelProfile, local_attn: int, stage: StageSlice
) -> int:
    """Return active local indexer layer count for sparse attention models."""
    if sparse.index_heads <= 0 or sparse.index_dim <= 0 or local_attn <= 0:
        return 0
    _, idx_owners = synthesize_homogeneous_owners(sparse, profile, local_attn)
    if sparse.index_owners and any(o.users for o in idx_owners):
        s, e = stage.start_layer, stage.end_layer
        return min(
            local_attn, len({u for o in idx_owners for u in o.users if s <= u < e})
        )
    return local_attn if idx_owners else 0


def _ced_decoder_token_fractions(
    profile: ModelProfile,
    workload: WorkloadSpec,
    layers_local: int,
    token_counts: tuple[int, int, int],
    stage: StageSlice,
) -> tuple[float, float, int]:
    """Return `(ced_scale, dec_prefill_rows, vmem_active_tokens)`."""
    batch_l, pf_chunk, dec_tok = token_counts
    act = pf_chunk + dec_tok
    if (
        workload.effective_execution != "ced"
        or workload.phase not in ("prefill", "mixed")
        or act <= 0
        or layers_local <= 0
        or not ced_has_potential_row_reduction(profile)
    ):
        return 1.0, float(pf_chunk), act
    enc_l, dec_l = stage.ced_encoder_layers, stage.ced_decoder_layers
    d_start, d_end = max(stage.start_layer, profile.ced_boundary), stage.end_layer
    if dec_l <= 0 or d_end <= d_start:
        return 1.0, float(pf_chunk), act
    uncached = max(1, round(workload.isl * (1.0 - workload.prefix_hit_rate)))
    dec_rows = [
        ced_decoder_rows_for_layer(profile, lyr, uncached)
        for lyr in range(d_start, d_end)
    ]
    dec_pf = float(pf_chunk) * min(
        1.0, (float(sum(dec_rows)) / len(dec_rows)) / float(uncached)
    )
    scale = (float(enc_l) * act + float(dec_l) * (dec_tok + dec_pf)) / float(
        layers_local * act
    )
    if enc_l > 0:
        return scale, dec_pf, act
    req_cap = (
        min(batch_l, max(1, ceil(pf_chunk / uncached)))
        if workload.phase == "mixed" or workload.chunk_size > 0
        else max(1, ceil(batch_l / max(1, workload.microbatches or 1)))
    )
    return scale, dec_pf, dec_tok + min(pf_chunk, req_cap * max(dec_rows))


def kv_bytes_per_token(
    profile: ModelProfile, workload: WorkloadSpec, local_kvh: int, kv_b: float, div: int
) -> tuple[str, float]:
    """Return normalized `kv_dtype` and per-token KV cache bytes per layer."""
    kv_dt = canonical_kv_dtype(profile.kv_dtype)
    if profile.kv_lora_rank == 0 and (spec := KV_DTYPE_SPECS.get(kv_dt)) is not None:
        return kv_dt, spec.bytes_per_token_fn(
            profile, workload, local_kvh, kv_b
        ) * profile.kv_compress_factor / div
    shared_mqa = profile.sparse_attn is not None and profile.sparse_attn.shared_kv_mqa
    kv_factor = 1.0 if shared_mqa else 2.0
    elems = (
        (profile.kv_lora_rank + profile.qk_rope_head_dim)
        if profile.kv_lora_rank
        else kv_factor * local_kvh * profile.head_dim
    )
    return kv_dt, elems * kv_b * profile.kv_compress_factor / div


def _sparse_wire_payload_bytes(
    profile: ModelProfile, workload: WorkloadSpec, isl: int, kv_dt: str, kv_b: float
) -> tuple[bool, float]:
    """Compute `(replaces_dense_kv, sparse_kv_wire_bytes)` for `SparseAttnSpec`."""
    if (sp := profile.sparse_attn) is None:
        return False, 0.0
    kv_o, idx_o = synthesize_homogeneous_owners(
        sp, profile, profile.num_attention_layers
    )
    kv_cfg = (kv_dt, kv_b, 1, profile.num_kv_heads, False)
    idx_cfg = (kv_dt, kv_b, 1, profile.num_kv_heads, True)
    sp_kv = sum(
        (isl / max(1.0, o.record_tokens))
        * owner_record_bytes(o, profile, workload, kv_cfg)
        for o in kv_o
    ) + sum(
        (isl / max(1.0, o.record_tokens))
        * owner_record_bytes(o, profile, workload, idx_cfg)
        for o in idx_o
    )
    win_l = sparse_window_layer_count(sp, profile.num_attention_layers)
    sp_kv += win_l * min(isl, sp.window_tokens) * sp.window_bytes_per_token + float(
        sp.kv_owner_ring_bytes_per_req
    )
    return bool(kv_o or sp.has_separate_window), sp_kv


def compute_disagg_wire_payload_bytes(
    profile: ModelProfile,
    isl: int,
    *,
    kv_page_size: int = TURBOQUANT_DEFAULT_PAGE_SIZE,
) -> tuple[float, float]:
    """Return `(kv_wire_bytes, state_wire_bytes)` per request for P/D handoff."""
    kv_dtype = canonical_kv_dtype(profile.kv_dtype)
    kv_bytes, state_bytes = (
        DTYPE_BYTES[kv_dtype],
        DTYPE_BYTES[profile.state_dtype.lower()],
    )
    workload = WorkloadSpec(kv_page_size=kv_page_size)
    _, kv_per_tok = kv_bytes_per_token(
        profile, workload, profile.num_kv_heads, kv_bytes, 1
    )
    kv_wire = profile.num_attention_layers * isl * kv_per_tok
    if has_dsa_profile(profile):
        kv_wire += (
            profile.num_indexer_layers
            * isl
            * indexer_record_bytes(profile.index_head_dim)
        )
    replaces_dense, sparse_wire = _sparse_wire_payload_bytes(
        profile, workload, isl, kv_dtype, kv_bytes
    )
    kv_wire = sparse_wire if replaces_dense else (kv_wire + sparse_wire)
    state_wire = profile.num_linear_layers * recurrent_state_bytes_per_layer_req(
        profile, profile.linear_value_heads, profile.linear_key_heads, state_bytes
    ) + sum(table.state_bytes_per_request for table in profile.host_tables)
    return kv_wire, state_wire


def compute_dcn_transfer_ms(total_bytes: float, bw_gbps: float) -> float:
    """Compute DCN link transfer latency in milliseconds for `total_bytes`."""
    return round((total_bytes / max(1.0, (bw_gbps / 8.0) * 1e9)) * 1e3, 2)


@dataclass(frozen=True, slots=True)
class _OpCost:
    """Additive cache-traffic, H2D/ICI comm, FLOP, and vector-op accumulator."""

    resident_bytes: float = 0.0
    read_strict_bytes: float = 0.0
    read_gather_bytes: float = 0.0
    flops: float = 0.0
    vec_ops_pre_dsa_extra: float = 0.0
    vec_ops_dsa: float = 0.0
    vec_ops_indexer_radix: float = 0.0
    h2d_bytes: float = 0.0
    comm_bytes: float = 0.0

    def __add__(self, other: _OpCost) -> _OpCost:
        """Sum two `_OpCost` contributions componentwise."""
        return _OpCost(
            self.resident_bytes + other.resident_bytes,
            self.read_strict_bytes + other.read_strict_bytes,
            self.read_gather_bytes + other.read_gather_bytes,
            self.flops + other.flops,
            self.vec_ops_pre_dsa_extra + other.vec_ops_pre_dsa_extra,
            self.vec_ops_dsa + other.vec_ops_dsa,
            self.vec_ops_indexer_radix + other.vec_ops_indexer_radix,
            self.h2d_bytes + other.h2d_bytes,
            self.comm_bytes + other.comm_bytes,
        )


@dataclass(frozen=True, slots=True)
class _CedScaleFactors:
    """Stage-resolved active-token scale factors under CED execution."""

    attn: float = 1.0
    moe: float = 1.0
    non_moe: float = 1.0
    indexer_user: float = 1.0
    indexer_owner: float = 1.0
    hc_layer: float = 1.0
    hc_final: float = 1.0


def _host_table_stage_fractions(
    layers: tuple[int, ...],
    stage_slice: StageSlice,
    pp_stages: int,
    ced_scale: float,
    layer_ced_scale_fn: Callable[[int], float],
) -> tuple[float, float, int]:
    """Return `(stage_frac, stage_ced_frac, stage_layer_count)` for one table."""
    if not layers:
        f = 1.0 / float(max(1, pp_stages))
        return f, f * ced_scale, 1
    in_st = [i for i in layers if stage_slice.start_layer <= i < stage_slice.end_layer]
    if not in_st:
        return 0.0, 0.0, 0
    n = float(len(layers))
    return len(in_st) / n, sum(layer_ced_scale_fn(i) for i in in_st) / n, len(in_st)


def _host_table_stage_bytes(
    tbl: HostTableBreakSpec,
    stage_slice: StageSlice,
    active_tokens: float,
    stage_fracs: tuple[float, float],
    layer_ced_scale_fn: Callable[[int], float],
) -> tuple[float, float, float]:
    """Return `(table_bytes, lookup_bytes, ar_bytes)` for `tbl` on `stage_slice`."""
    s_frac, s_ced_frac = stage_fracs
    if not tbl.layer_table_bytes and not tbl.layer_elem_bytes:
        lookup_b = active_tokens * tbl.h2d_bytes_per_token * s_ced_frac
        return (
            float(tbl.table_bytes_total) * s_frac,
            lookup_b,
            lookup_b * (float(BF16_BYTES) / tbl.lookup_elem_bytes),
        )
    in_pos = [
        (pos, lyr)
        for pos, lyr in enumerate(tbl.layers)
        if stage_slice.start_layer <= lyr < stage_slice.end_layer
    ]
    table_b = (
        float(sum(tbl.layer_table_bytes[pos] for pos, _ in in_pos))
        if tbl.layer_table_bytes
        else float(tbl.table_bytes_total) * s_frac
    )
    if not tbl.layer_elem_bytes:
        lookup_b = active_tokens * tbl.h2d_bytes_per_token * s_ced_frac
        return table_b, lookup_b, lookup_b * (float(BF16_BYTES) / tbl.lookup_elem_bytes)
    total_eb = sum(tbl.layer_elem_bytes)
    lookup_b = ar_b = 0.0
    for pos, lyr in in_pos:
        eb_i = tbl.layer_elem_bytes[pos]
        h2d_i = tbl.h2d_bytes_per_token * (eb_i / total_eb)
        layer_lookup = active_tokens * h2d_i * layer_ced_scale_fn(lyr)
        lookup_b += layer_lookup
        ar_b += layer_lookup * (float(BF16_BYTES) / eb_i)
    return table_b, lookup_b, ar_b


class _ScopeContextBuilder:
    """Assembles per-core weights, FLOPs, VMEM scratches, and collectives."""

    def __init__(
        self,
        profile: ModelProfile,
        workload: WorkloadSpec,
        chip_spec: ChipSpec,
        stage_target: _StageEvalTarget | None = None,
        *,
        priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
    ) -> None:
        """Initialize workload geometry, sharding counts, and layer parts."""
        self.profile, self.workload, self.chip_spec = profile, workload, chip_spec
        self.priors = priors
        resolved = _StageEvalTarget() if stage_target is None else stage_target
        mesh = resolve_effective_mesh(workload, chip_spec)
        self.eff_tp, self.kv_split, self.eff_pcp, self.eff_dcp, self.max_ici_cores = (
            mesh.eff_tp,
            mesh.eff_kv_split,
            mesh.eff_pcp,
            mesh.eff_dcp,
            mesh.max_ici_cores,
        )
        self.kv_seq_split = max(1, self.kv_split, self.eff_pcp)
        self.stage_slice_explicit = resolved.stage_slice is not None
        self.stage_plan = resolved.stage_plan or build_stage_plan(
            profile, workload, chip_spec, priors=priors
        )
        st = self.active_stage = resolved.stage_slice or self.stage_plan.slowest_stage
        self.include_pp_handoff = (
            st.stage_index < self.stage_plan.pp - 1
            if resolved.include_pp_handoff is None
            else resolved.include_pp_handoff
        )
        self.uncached_isl = max(
            1, round(workload.isl * (1.0 - workload.prefix_hit_rate))
        )
        self.batch_local = ceil(workload.batch / workload.dp)
        chunk_isl = workload.chunk_size or self.uncached_isl
        self.prefill_tokens_per_req = (
            chunk_isl if workload.phase in ("prefill", "mixed") else 0
        )
        self.chunk_tokens = ceil(chunk_isl / self.eff_pcp)
        self.layers_local = st.num_layers
        self.eff_ctx = workload.context or (
            workload.isl + (0 if workload.phase == "prefill" else workload.osl // 2)
        )
        s_tok = workload.spec_tokens
        self.verify_tokens = (
            max(1, s_tok) + 1
            if workload.phase == "verify"
            else (s_tok + 1 if s_tok > 0 else 1)
        )
        pf_tok = (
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
            pf_tok
            if workload.phase == "prefill"
            else (self.chunk_tokens if workload.phase == "mixed" else 0)
        )
        self.active_tokens = self.decode_tokens + self.prefill_rows
        self.real_step_tokens = float(
            (
                workload.chunk_size
                or (self.batch_local * self.uncached_isl)
                / max(1, workload.microbatches or 1)
            )
            if workload.phase == "prefill"
            else (self.decode_tokens + (chunk_isl if workload.phase == "mixed" else 0))
        )
        self.kv_read_batches = (
            min(
                float(self.batch_local),
                max(1.0, (pf_tok * self.eff_pcp) / max(1, self.uncached_isl)),
            )
            if workload.phase == "prefill"
            else float(self.batch_local)
        )
        self.local_attn, self.local_moe, self.local_lin = (
            st.attn_layers,
            st.moe_layers,
            st.linear_layers,
        )
        self.local_indexer = (
            _count_local_indexer_layers(
                profile.sparse_attn, profile, self.local_attn, st
            )
            if profile.sparse_attn is not None
            else st.indexer_layers
        )
        self.ced_scale, self.dec_prefill_rows, self.vmem_active_tokens = (
            _ced_decoder_token_fractions(
                profile,
                workload,
                self.layers_local,
                (self.batch_local, self.prefill_rows, self.decode_tokens),
                st,
            )
        )
        c_chip = chip_spec.cores_per_device * chip_spec.devices_per_chip
        lat_tp = workload.latent_proj_tp or (
            MEGACORE_CORES
            if c_chip >= MEGACORE_CORES and self.eff_tp >= MEGACORE_CORES
            else 1
        )
        self.parts = _compute_layer_parts(
            profile,
            (self.eff_tp, self.kv_split, workload.ep, lat_tp, effective_dcp(workload)),
        )
        self.proj_kvh = (
            max(1, ceil(profile.num_kv_heads / self.eff_tp))
            if profile.num_kv_heads > 0
            else self.parts.kvh_local
        )
        self.token_residual_bytes = (
            self.active_tokens * profile.hidden_size * float(BF16_BYTES)
        )

    def _chunked_active_frac(self, rows_per_req: float, chunk_local: float) -> float:
        """Return active-chunk fraction for a CED layer needing `rows_per_req`."""
        return min(
            1.0,
            float(ceil(rows_per_req / chunk_local))
            * chunk_local
            / float(self.uncached_isl),
        )

    def _is_chunked_prefill_read(self) -> bool:
        """Return whether prefill reads a sub-prompt chunk or microbatch per step."""
        return self.workload.chunk_size > 0 or (
            self.kv_read_batches * float(self.uncached_isl)
            > float(self.prefill_rows) * float(self.eff_pcp)
        )

    def _prefill_gather_blocks(self, rows_per_req: float | None = None) -> float:
        """Return prefill gather block count, optionally for a CED layer row cap."""
        if self.prefill_rows <= 0 or (rows_per_req is not None and rows_per_req <= 0.0):
            return 0.0
        if self.workload.phase != "prefill":
            if rows_per_req is None:
                return float(ceil(self.prefill_rows / ATTN_TILE_TOKENS))
            return float(ceil(rows_per_req / ATTN_TILE_TOKENS)) * (
                float(self.prefill_rows) / float(self.uncached_isl)
            )
        if not self._is_chunked_prefill_read():
            eff = float(self.uncached_isl if rows_per_req is None else rows_per_req)
            return float(self.kv_read_batches) * float(
                ceil(ceil(eff / self.eff_pcp) / ATTN_TILE_TOKENS)
            )
        if rows_per_req is None:
            return max(
                self.kv_read_batches, float(ceil(self.prefill_rows / ATTN_TILE_TOKENS))
            )
        chunk_loc = max(1.0, float(self.prefill_rows) / max(1.0, self.kv_read_batches))
        return (
            self.kv_read_batches
            * float(ceil(min(rows_per_req, chunk_loc) / ATTN_TILE_TOKENS))
            * self._chunked_active_frac(rows_per_req, chunk_loc)
        )

    def _build_sparse_swa_terms(
        self,
        sp: SparseAttnSpec,
        kv_owners: tuple[SparseCacheOwner, ...],
        proj_kvh: int,
        pp_frac: float,
    ) -> tuple[float, float, float, float]:
        """Return `(swa_res, swa_read, win_ring_per_tok, ring_res)` bytes."""
        prof, st = self.profile, self.active_stage
        kv_ss = float(self.kv_seq_split)
        has_exp = bool(sp.kv_owners or sp.index_owners)
        win_l = sparse_window_layer_count(sp, self.local_attn, st)
        kvh_den = max(1, prof.num_kv_heads)
        swa_s = 1.0 if sp.shared_kv_mqa else (self.parts.kvh_local / kvh_den)
        w_ring_s = 1.0 if sp.shared_kv_mqa else (proj_kvh / kvh_den)
        swa_unit = (
            win_l
            * (min(self.eff_ctx, sp.window_tokens) / kv_ss)
            * sp.window_bytes_per_token
            * swa_s
        )
        w_ring_t = (
            win_l * sp.window_bytes_per_token * w_ring_s
            if sp.has_separate_window
            else 0.0
        )
        comp = [o for o in kv_owners if o.record_tokens > 1.0]
        ring_pp = (
            sum(
                o.record_tokens
                for o in comp
                if st.start_layer <= o.layer < st.end_layer
            )
            / sum(o.record_tokens for o in comp)
            if has_exp and comp
            else pp_frac
        )
        ring_res = (
            float(self.batch_local * sp.kv_owner_ring_bytes_per_req)
            * swa_s
            * ring_pp
            / kv_ss
        )
        return (
            self.batch_local * swa_unit,
            self.kv_read_batches * swa_unit,
            w_ring_t,
            ring_res,
        )

    def _build_sparse_vec_ops(
        self,
        scanned_local: float,
        local_idx_heads: int,
        unpack_ops: float,
        vec_meta: tuple[float, float, bool],
    ) -> tuple[float, float, float]:
        """Return `(vec_ops_pre_dsa_extra, vec_ops_dsa, vec_ops_indexer_radix)`."""
        attended, active_div, is_gather = vec_meta
        prof, parts, dcp = self.profile, self.parts, self.eff_dcp
        has_idx = self.local_indexer > 0
        vec_rad = (
            INDEXER_RADIX_PASSES
            * INDEXER_RADIX_PASS_VEC_OPS
            * float(self.active_tokens)
            * scanned_local
            if is_gather and has_idx
            else 0.0
        )
        vec_pre = (
            (INDEXER_HEAD_REDUCE_VEC_OPS * local_idx_heads + INDEXER_SCALE_VEC_OPS)
            * float(self.active_tokens)
            * scanned_local
            + vec_rad
            if has_idx
            else 0.0
        )
        sel_pad = _align_up(attended / active_div, ATTN_TILE_TOKENS)
        h_dcp = parts.nh_local * dcp
        v_dim = prof.kv_lora_rank if prof.kv_lora_rank > 0 else prof.head_dim
        lse = DCP_LSE_MERGE_VEC_OPS * dcp * parts.nh_local * v_dim if dcp > 1 else 0.0
        vec_dsa = unpack_ops + float(
            self.local_attn * self.active_tokens
        ) * self.ced_scale * (
            DSA_SOFTMAX_VEC_OPS * h_dcp * sel_pad
            + DSA_OUTPUT_RESCALE_VEC_OPS * h_dcp * v_dim
            + lse
        )
        return vec_pre, vec_dsa, vec_rad

    def _owner_gather_weights(
        self,
        owner: SparseCacheOwner,
        blocks: tuple[float, float, float],
        avg_dec_rows: float,
        *,
        has_explicit: bool,
    ) -> tuple[float, float]:
        """Return `(eff_strict_users, eff_gather_blocks)` for one KV cache owner."""
        g_blk, d_blk, avg_d_blk = blocks
        st = self.active_stage
        chunked_ced = (
            self.workload.phase == "prefill" and self._is_chunked_prefill_read()
        )
        chunk_loc = max(1.0, float(self.prefill_rows) / max(1.0, self.kv_read_batches))
        if owner.users:
            users = (
                tuple(u for u in owner.users if st.start_layer <= u < st.end_layer)
                if has_explicit
                else owner.users
            )
            if self.ced_scale >= 1.0:
                n = float(len(users))
                return n, n * g_blk
            eff_s, eff_g = 0.0, 0.0
            for u in users:
                if u < self.profile.ced_boundary:
                    eff_s += 1.0
                    eff_g += g_blk
                    continue
                rows = float(
                    ced_decoder_rows_for_layer(self.profile, u, self.uncached_isl)
                )
                eff_s += (
                    self._chunked_active_frac(rows, chunk_loc) if chunked_ced else 1.0
                )
                eff_g += d_blk + self._prefill_gather_blocks(rows)
            return eff_s, eff_g
        wt = (
            float(self.layers_local) / max(1, self.profile.num_layers)
            if has_explicit
            else 1.0
        )
        if self.ced_scale >= 1.0:
            return wt, wt * g_blk
        enc_f = min(1.0, float(st.ced_encoder_layers) / max(1, self.layers_local))
        dec_f = (
            self._chunked_active_frac(avg_dec_rows, chunk_loc) if chunked_ced else 1.0
        )
        return wt * (enc_f + (1.0 - enc_f) * dec_f), wt * (
            enc_f * g_blk + (1.0 - enc_f) * avg_d_blk
        )

    def _owner_resident_term(
        self,
        owner: SparseCacheOwner,
        cfg: tuple[str, float, int, int, bool],
        *,
        has_explicit: bool,
    ) -> tuple[float, float, float, float]:
        """Return `(residency_weight, record_bytes, record_tokens, resident_bytes)`."""
        st = self.active_stage
        wt = (
            1.0
            if not has_explicit or st.start_layer <= owner.layer < st.end_layer
            else 0.0
        )
        rec_b = owner_record_bytes(owner, self.profile, self.workload, cfg)
        rec_t = max(1.0, owner.record_tokens)
        res_b = (
            self.batch_local
            * ((self.eff_ctx / rec_t) / float(self.kv_seq_split))
            * rec_b
            * wt
        )
        return wt, rec_b, rec_t, res_b

    def _owner_kv_unpack_ops(
        self, owner: SparseCacheOwner, eff_g_blk: float, gather_sel: float
    ) -> float:
        """Return gather KV unpack and mask vector ops for one sparse KV owner."""
        if eff_g_blk <= 0.0:
            return 0.0
        rep_m, s_kvh = _owner_rank_layout(
            owner, self.profile, self.eff_tp, self.parts.kvh_local
        )
        vecs = _owner_stored_tokens_per_record(
            owner, self.profile, rep_m, s_kvh, is_index=False
        )
        return (
            eff_g_blk
            * DSA_UNPACK_MASK_VEC_OPS
            * _align_up(gather_sel * vecs, ATTN_TILE_TOKENS)
            * _align_up((owner.record_elems / vecs) * rep_m, ATTN_TILE_TOKENS)
        )

    def _accumulate_sparse_kv_owners(
        self,
        kv_owners: tuple[SparseCacheOwner, ...],
        kv_cfg: tuple[str, float, int, int, bool],
        kv_scales: tuple[float, float, int],
        *,
        is_gather: bool,
    ) -> tuple[_OpCost, float]:
        """Accumulate KV owner `_OpCost` and per-token ring bytes."""
        attended, dec_blk, proj_kvh = kv_scales
        avg_dec_rows = (
            self.dec_prefill_rows * float(self.uncached_isl) / float(self.prefill_rows)
            if self.prefill_rows > 0
            else float(self.uncached_isl)
        )
        ring_cfg = (kv_cfg[0], kv_cfg[1], kv_cfg[2], proj_kvh, kv_cfg[4])
        sp = self.profile.sparse_attn
        has_exp = bool(sp is not None and (sp.kv_owners or sp.index_owners))
        kv_ss, act_div = float(self.kv_seq_split), float(self.kv_split)
        blocks = (
            dec_blk + self._prefill_gather_blocks(),
            dec_blk,
            dec_blk + self._prefill_gather_blocks(avg_dec_rows),
        )
        kv_cost, kv_ring_tok = _OpCost(), 0.0
        for owner in kv_owners:
            wt, rec_b, rec_t, res_b = self._owner_resident_term(
                owner, kv_cfg, has_explicit=has_exp
            )
            kv_ring_tok += (
                owner_record_bytes(owner, self.profile, self.workload, ring_cfg) / rec_t
            ) * wt
            eff_s, eff_g = self._owner_gather_weights(
                owner, blocks, avg_dec_rows, has_explicit=has_exp
            )
            s_read = eff_s * self.kv_read_batches * ((attended / rec_t) / kv_ss) * rec_b
            g_sel = (attended / rec_t) / act_div
            g_read = (
                eff_g * g_sel * _align_up(rec_b, HBM_CACHELINE_BYTES)
                if is_gather
                else s_read
            )
            unpack = (
                self._owner_kv_unpack_ops(owner, eff_g, g_sel) if is_gather else 0.0
            )
            kv_cost = kv_cost + _OpCost(res_b, s_read, g_read, vec_ops_dsa=unpack)
        return kv_cost, kv_ring_tok

    def _accumulate_sparse_index_owners(
        self,
        sp: SparseAttnSpec,
        idx_owners: tuple[SparseCacheOwner, ...],
        idx_cfg: tuple[str, float, int, int, bool],
        scale_pair: tuple[float, float],
    ) -> tuple[_OpCost, float]:
        """Accumulate index owner `_OpCost` and scanned local record count."""
        unbounded_tok, pp_frac = scale_pair
        has_exp = bool(sp.kv_owners or sp.index_owners)
        kv_ss, act_div, st = (
            float(self.kv_seq_split),
            float(self.kv_split),
            self.active_stage,
        )
        loc_idx_h = local_sparse_index_scoring_heads(sp, self.eff_tp, self.kv_split)
        idx_cost, scanned_local = _OpCost(), 0.0
        for owner in idx_owners:
            _, rec_b, rec_t, res_b = self._owner_resident_term(
                owner, idx_cfg, has_explicit=has_exp
            )
            scanned = (
                min(unbounded_tok / rec_t, float(owner.max_scan_records))
                if owner.max_scan_records is not None
                else (unbounded_tok / rec_t)
            )
            if not owner.users:
                eff_u = pp_frac if has_exp else 1.0
                eff_user = eff_u * self.ced_scale
            else:
                users = (
                    tuple(u for u in owner.users if st.start_layer <= u < st.end_layer)
                    if has_exp
                    else owner.users
                )
                eff_u = float(len(users))
                eff_user = (
                    eff_u
                    if self.ced_scale >= 1.0 or self.active_tokens <= 0
                    else sum(self._layer_ced_scale(u) for u in users)
                )
            read_b = eff_u * self.kv_read_batches * (scanned / kv_ss) * rec_b
            scan_loc = eff_user * (scanned / act_div)
            scanned_local += scan_loc
            idx_cost = idx_cost + _OpCost(
                res_b,
                read_b,
                flops=2.0 * self.active_tokens * loc_idx_h * sp.index_dim * scan_loc,
            )
        return idx_cost, scanned_local

    def _build_sparse_attn_terms(
        self, sp: SparseAttnSpec, kv_bytes_per_elem: float, unbounded_tok: float
    ) -> _SparseAttnTerms:
        """Price QSA, CSA2+SWA, and MSA sparse caches, scans, and attended tokens."""
        prof, wl, parts, st = self.profile, self.workload, self.parts, self.active_stage
        kv_dt = canonical_kv_dtype(prof.kv_dtype)
        cap_tok = sp.window_tokens + sp.select_tokens
        attended = min(unbounded_tok, float(cap_tok)) if cap_tok > 0 else unbounded_tok
        has_exp = bool(sp.kv_owners or sp.index_owners)
        pp_frac = float(self.layers_local) / max(1, prof.num_layers) if has_exp else 1.0
        kv_owners, idx_owners = synthesize_homogeneous_owners(sp, prof, self.local_attn)
        kv_att = (
            min(max(0.0, unbounded_tok - sp.window_tokens), float(sp.select_tokens))
            if sp.has_separate_window
            else attended
        )
        is_gather = (
            sp.select_tokens > 0 and bool(kv_owners) and unbounded_tok > float(cap_tok)
        )
        ring_kvh = self.proj_kvh if prof.dcp_span == "tp_group" else parts.kvh_local
        swa_res, swa_read, win_ring, ring_res = self._build_sparse_swa_terms(
            sp, kv_owners, ring_kvh, pp_frac
        )
        dec_blk = (
            float(self.batch_local * ceil(self.verify_tokens / MSA_VERIFY_BLOCK_TOKENS))
            if sp.kind == "msa" and wl.phase in ("verify", "mixed")
            else float(self.decode_tokens)
        )
        kv_cost, kv_ring = self._accumulate_sparse_kv_owners(
            kv_owners,
            (kv_dt, kv_bytes_per_elem, self.eff_tp, parts.kvh_local, False),
            (kv_att, dec_blk, ring_kvh),
            is_gather=is_gather,
        )
        idx_cost, scan_loc = self._accumulate_sparse_index_owners(
            sp,
            idx_owners,
            (kv_dt, kv_bytes_per_elem, self.eff_tp, parts.kvh_local, True),
            (unbounded_tok, pp_frac),
        )
        total = (
            kv_cost + idx_cost + _OpCost(swa_res + ring_res, read_gather_bytes=swa_read)
        )
        owner_cnt = sum(
            1 for o in sp.index_owners if st.start_layer <= o.layer < st.end_layer
        )
        idx_q_p, idx_k_tot, idx_k_lay = _sparse_indexer_proj_params(
            sp, prof, self.eff_tp, self.local_indexer, owner_cnt
        )
        idx_ctx = scan_loc / self.local_indexer if self.local_indexer > 0 else 0.0
        vec_pre, vec_dsa, vec_rad = self._build_sparse_vec_ops(
            scan_loc,
            local_sparse_index_scoring_heads(sp, self.eff_tp, self.kv_split),
            total.vec_ops_dsa,
            (attended, float(self.kv_split), is_gather),
        )
        return _SparseAttnTerms(
            attended,
            idx_ctx,
            idx_cost.read_strict_bytes,
            total.resident_bytes,
            kv_cost.read_gather_bytes,
            kv_cost.read_strict_bytes,
            kv_cost.read_gather_bytes if is_gather else 0.0,
            total.flops,
            idx_q_p,
            idx_k_tot,
            idx_k_lay,
            swa_read,
            vec_pre,
            vec_dsa,
            vec_rad,
            kv_ring,
            win_ring,
            has_sparse_or_dsa=True,
            is_sparse_gather=is_gather,
        )

    def _build_legacy_dsa_terms(
        self, kv_b: float, raw_ctx: float
    ) -> tuple[_SparseAttnTerms, _DsaDcpTerms]:
        """Compute legacy DSA sparse traffic, indexer FLOP/vector ops, and DCP."""
        prof, parts, dcp = self.profile, self.parts, self.eff_dcp
        li, la, act = self.local_indexer, self.local_attn, self.active_tokens
        kv_l, qk_r = prof.kv_lora_rank, prof.qk_rope_head_dim
        is_g, kv_ss, act_s = raw_ctx > prof.index_topk, self.kv_seq_split, self.kv_split
        idx_ctx, sel_topk = raw_ctx / act_s, min(raw_ctx, float(prof.index_topk))
        act_sel = sel_topk / act_s
        idx_rb = float(indexer_record_bytes(prof.index_head_dim))
        idx_res = li * self.batch_local * (self.eff_ctx / kv_ss) * idx_rb
        idx_read = li * self.kv_read_batches * (raw_ctx / kv_ss) * idx_rb
        idx_fl = 2.0 * li * act * prof.index_n_heads * prof.index_head_dim * idx_ctx
        raw_kv = (
            float(kv_l + qk_r) if kv_l > 0 else 2.0 * parts.kvh_local * prof.head_dim
        )
        entry_b = (
            _align_up(kv_l * kv_b, HBM_CACHELINE_BYTES)
            + _align_up(qk_r * kv_b, HBM_CACHELINE_BYTES)
            if kv_l > 0
            else _align_up(raw_kv * kv_b, HBM_CACHELINE_BYTES)
        )
        dsa_str = (
            la
            * self.kv_read_batches
            * (sel_topk / kv_ss)
            * raw_kv
            * kv_b
            * prof.kv_compress_factor
        )
        g_blk = float(la) * (float(self.decode_tokens) + self._prefill_gather_blocks())
        dsa_g = g_blk * act_sel * entry_b if is_g else dsa_str
        unpack = (
            g_blk
            * DSA_UNPACK_MASK_VEC_OPS
            * _align_up(act_sel, ATTN_TILE_TOKENS)
            * _align_up(raw_kv, ATTN_TILE_TOKENS)
            if is_g
            else 0.0
        )
        vec_pre, vec_dsa, vec_rad = self._build_sparse_vec_ops(
            float(li) * idx_ctx,
            prof.index_n_heads,
            unpack,
            (sel_topk, float(act_s), is_g),
        )
        idx_k_tot = li * parts.indexer_key_weight_proj_params
        idx_k_lay = parts.indexer_key_weight_proj_params if li > 0 else 0.0
        sp_f = _SparseAttnTerms(
            sel_topk * prof.kv_compress_factor,
            idx_ctx,
            idx_read,
            idx_res,
            dsa_g,
            dsa_str,
            dsa_g if is_g else 0.0,
            idx_fl,
            parts.indexer_query_proj_params,
            idx_k_tot,
            idx_k_lay,
            0.0,
            vec_pre,
            vec_dsa,
            vec_rad,
            has_sparse_or_dsa=True,
            has_legacy_dsa=True,
            is_sparse_gather=is_g,
        )
        if dcp <= 1:
            return sp_f, _DsaDcpTerms()
        hops, egress = round(math.log2(dcp)), self.chip_spec.ici_egress_bw_bytes_per_s
        m_dim = kv_l if kv_l > 0 else prof.head_dim
        g_tok = self.decode_tokens if self.eff_pcp > 1 else act
        nh_tok = (dcp - 1) * g_tok * parts.nh_local
        q_b = la * nh_tok * dsa_query_gather_dim(prof) * float(BF16_BYTES)
        idx_cap = min(prof.index_topk, INDEXER_RADIX_PASSES * INDEXER_RADIX_BUCKETS)
        idx_g = li * (dcp - 1) * g_tok * idx_cap * float(FP32_BYTES) if is_g else 0.0
        post_b = la * nh_tok * (m_dim * float(BF16_BYTES) + float(FP32_BYTES)) + idx_g
        return sp_f, _DsaDcpTerms(
            q_b / egress,
            la * hops,
            post_b / egress,
            (la + (li if is_g else 0)) * hops,
            hops,
        )

    def _build_dsa_terms(
        self, kv_bytes_per_elem: float
    ) -> tuple[_SparseAttnTerms, _DsaDcpTerms]:
        """Compute sparse-attention or legacy-DSA terms and DCP exchanges."""
        prof, wl, parts = self.profile, self.workload, self.parts
        raw_ctx = (
            max(0, self.eff_ctx - self.prefill_tokens_per_req)
            + (self.prefill_tokens_per_req + 1) / 2.0
            if wl.phase == "prefill" and self.prefill_tokens_per_req > 1
            else float(self.eff_ctx)
        )
        if prof.sparse_attn is not None:
            sp_t = self._build_sparse_attn_terms(
                prof.sparse_attn, kv_bytes_per_elem, raw_ctx
            )
            dcp = self.eff_dcp
            hops = (
                round(math.log2(dcp))
                if sp_t.is_sparse_gather
                and self.local_indexer > 0
                and dcp > 1
                and (dcp & (dcp - 1)) == 0
                and wl.phase in DCP_ELIGIBLE_PHASES
                else 0
            )
            return sp_t, _DsaDcpTerms(dcp_hops=hops)
        if not has_dsa_profile(prof):
            idx_k_tot = self.local_indexer * parts.indexer_key_weight_proj_params
            idx_k_lay = (
                parts.indexer_key_weight_proj_params if self.local_indexer > 0 else 0.0
            )
            return _SparseAttnTerms(
                attn_ctx=raw_ctx * prof.kv_compress_factor,
                indexer_query_proj_params=parts.indexer_query_proj_params,
                indexer_key_weight_proj_params=idx_k_tot,
                indexer_key_weight_layer_params=idx_k_lay,
            ), _DsaDcpTerms()
        return self._build_legacy_dsa_terms(kv_bytes_per_elem, raw_ctx)

    def _build_vmem_and_fusion_layout(
        self, layer_dense_weight_bytes: int, expert_bytes: float
    ) -> tuple[_VmemAndFusionLayout, float]:
        """Compute VMEM budget, scratches, staging caps, fusion groups, and slot 0."""
        prof, wl, chip, parts = self.profile, self.workload, self.chip_spec, self.parts
        kv_lora = prof.kv_lora_rank
        gqa_scr = (
            2 * ATTN_TILE_TOKENS * (FP32_BYTES * max(prof.head_dim, kv_lora))
            + 2 * ATTN_TILE_TOKENS * ATTN_TILE_TOKENS * FP32_BYTES
            if self.local_attn > 0
            else 0
        )
        gdn_scr = (
            FP32_BYTES
            * min(parts.vh_local, GDN_STREAMED_HEADS_CAP)
            * prof.linear_key_dim
            * prof.linear_value_dim
            if self.local_lin > 0
            else 0
        )
        ffn_scr = (
            2
            * ATTN_TILE_TOKENS
            * (parts.i_exp_local if self.local_moe > 0 else DENSE_FFN_TILE_CAP)
            * FP32_BYTES
        )
        ring_plan = wl.ring_plan or default_double_buffer_ring_plan(wl.dma_buffers)
        vmem_budget = fit_vmem_budget_bytes(
            tiles=wl.tiles,
            ring_plan=ring_plan,
            chip_spec=chip,
            vmem_budget_mib=wl.vmem_budget_mib,
            apply_ring_reserve=bool(wl.vmem_fit_headroom),
        )
        d_bank = wl.tiles.bank if wl.tiles is not None else ring_plan.dense_slot_bytes
        e_bank = wl.tiles.ebank if wl.tiles is not None else ring_plan.expert_slot_bytes
        first_slot = float(
            min(
                d_bank,
                max(
                    MIN_FIRST_DMA_SLOT_BYTES,
                    layer_dense_weight_bytes // FIRST_SLOT_LAYER_WEIGHT_DIVISOR,
                ),
            )
        )
        num_seg = (
            ceil(self.layers_local / wl.segment_layers)
            if 0 < wl.segment_layers < self.layers_local
            else 1
        )
        row_lim = wl.max_rows_per_call if wl.phase in ("decode", "verify") else 0
        tok_req = max(1, wl.spec_tokens) + 1 if wl.phase == "verify" else 1
        eff_exp_dt = (
            (prof.expert_dtype or prof.weight_dtype)
            if self.local_moe > 0
            else prof.weight_dtype
        )
        bufs = wl.dma_buffers
        pt_m = compute_per_token_vmem_bytes(
            prof, wl, moe_mode_override="masked_on_chip"
        )["total_per_token_bytes"]
        pt_g = compute_per_token_vmem_bytes(
            prof, wl, moe_mode_override="grouped_on_chip"
        )["total_per_token_bytes"]
        pt_fused = pt_g if wl.moe_mode in GROUPED_MOE_MODES else pt_m
        breaks = active_fusion_break_layers(prof, wl)
        effective_layer_groups, is_explicit_or_break = active_layer_groups(
            prof, wl, breaks
        )
        clipped_groups = (
            stage_layer_groups(effective_layer_groups, self.active_stage)
            if is_explicit_or_break
            else ()
        )
        layout = _VmemAndFusionLayout(
            vmem_budget,
            min(bufs * d_bank, bufs * layer_dense_weight_bytes),
            min(bufs * e_bank, int(bufs * expert_bytes)),
            gqa_scr,
            gdn_scr,
            ffn_scr,
            num_seg,
            len(clipped_groups),
            (row_lim // tok_req) * tok_req,
            pt_fused,
            chip.matmul_row_tile(eff_exp_dt),
            bool(breaks),
            pt_m,
            pt_g,
            _stage_group_spans(clipped_groups, self.layers_local, wl.segment_layers),
        )
        return layout, first_slot

    def _layer_ced_scale(self, layer_idx: int) -> float:
        """Return active-token CED fraction for single layer `layer_idx`."""
        if (
            self.ced_scale >= 1.0
            or self.active_tokens <= 0
            or layer_idx < self.profile.ced_boundary
        ):
            return 1.0
        rows = float(
            ced_decoder_rows_for_layer(self.profile, layer_idx, self.uncached_isl)
        )
        user_pf = float(self.prefill_rows) * min(1.0, rows / float(self.uncached_isl))
        return (float(self.decode_tokens) + user_pf) / float(self.active_tokens)

    def _build_ced_scale_factors(self) -> _CedScaleFactors:
        """Resolve all stage CED scale factors in one pass."""
        if self.ced_scale >= 1.0:
            return _CedScaleFactors()
        st, prof, sp = self.active_stage, self.profile, self.profile.sparse_attn
        s, e = st.start_layer, st.end_layer

        def _mean(idxs: Sequence[int]) -> float:
            """Return mean `_layer_ced_scale` over `idxs`, or `self.ced_scale`."""
            return (
                sum(self._layer_ced_scale(i) for i in idxs) / len(idxs)
                if idxs
                else self.ced_scale
            )

        enc_l, dec_l, lm, lay = (
            st.ced_encoder_layers,
            st.ced_decoder_layers,
            self.local_moe,
            self.layers_local,
        )
        moe_s = self.ced_scale
        if 0 < lm < lay and enc_l > 0 and dec_l > 0:
            if "dense_prefix_moe" in prof.layer_families:
                moe_start = max(s, prof.num_layers - prof.num_moe_layers)
                enc_moe = max(lm - dec_l, min(lm, max(0, (s + enc_l) - moe_start)))
                dec_moe_layers: Sequence[int] = range(max(s + enc_l, moe_start), e)
            else:
                enc_moe = max(lm - dec_l, min(enc_l, ceil(lm * enc_l / lay)))
                dec_moe_layers = range(s + enc_l, e)
            moe_s = (enc_moe + (lm - enc_moe) * _mean(dec_moe_layers)) / lm
        non_moe_s = (
            (lay * self.ced_scale - lm * moe_s) / (lay - lm)
            if 0 < lm < lay
            else self.ced_scale
        )
        idx_u = idx_o = self.ced_scale
        if sp is not None and sp.index_owners:
            idx_u = _mean(
                sorted({u for o in sp.index_owners for u in o.users if s <= u < e})
            )
            if sp.kind == "csa":
                idx_o = _mean([o.layer for o in sp.index_owners if s <= o.layer < e])
        hc_fin = (
            self._layer_ced_scale(prof.num_layers - 1)
            if e >= prof.num_layers > 0
            else 1.0
        )
        return _CedScaleFactors(
            self.ced_scale, moe_s, non_moe_s, idx_u, idx_o, self.ced_scale, hc_fin
        )

    def _compute_host_table_context_terms(self) -> tuple[_OpCost, int, int]:
        """Compute host-table `_OpCost`, local proj params, and TP AR call count."""
        prof, wl = self.profile, self.workload
        if not prof.host_tables:
            return _OpCost(), 0, 0
        pp, tp = max(1, wl.pp), max(1, self.eff_tp)
        host_devices = max(
            1, self.chip_spec.cores_per_host // self.chip_spec.cores_per_device
        )
        cost, stage_proj, ar_calls = _OpCost(), 0, 0
        for tbl in prof.host_tables:
            is_hbm = effective_host_table_hbm_resident(tbl, wl)
            if not tbl.layers and not is_hbm:
                msg = f"Host-table offload requires non-empty layers for {tbl.name!r}"
                raise errors.MegakernelConfigError(msg)
            s_frac, s_ced_frac, s_layers = _host_table_stage_fractions(
                tbl.layers, self.active_stage, pp, self.ced_scale, self._layer_ced_scale
            )
            if s_frac <= 0.0:
                continue
            div = HOST_TABLE_SHARD_DIVISORS[tbl.shard_axis](tp, wl.dp, host_devices)
            raw_p = tbl.dense_proj_params * s_frac
            proj = ceil(raw_p if tbl.replicated_projection else raw_p / tp)
            stage_proj += proj
            stage_table_b, lookup_b, raw_ar_b = _host_table_stage_bytes(
                tbl,
                self.active_stage,
                float(self.active_tokens),
                (s_frac, s_ced_frac),
                self._layer_ced_scale,
            )
            res_b = float(
                tbl.state_bytes_per_request * self.batch_local
            ) * s_frac + proj * float(BF16_BYTES)
            read_b = h2d_b = ar_b = 0.0
            if is_hbm:
                res_b += stage_table_b / div
                read_b = lookup_b / float(div) if tbl.shard_axis == "tp" else lookup_b
                if tbl.shard_axis == "tp" and tp > 1 and lookup_b > 0.0:
                    # Looked-up rows are dequantized to BF16 before TP all-reduce.
                    ar_b, ar_calls = raw_ar_b, ar_calls + s_layers
            else:
                h2d_b = lookup_b
            cost = cost + _OpCost(
                resident_bytes=res_b,
                read_strict_bytes=read_b,
                flops=2.0 * float(self.active_tokens * proj) * (s_ced_frac / s_frac),
                h2d_bytes=h2d_b,
                comm_bytes=ar_b,
            )
        return cost, stage_proj, ar_calls

    def _build_weight_and_param_totals(
        self,
        dtype_bytes: tuple[float, float],
        index_query_params: float,
        index_key_weight_params: tuple[float, float],
    ) -> _WeightParamTotals:
        """Compute parameter counts and static weight byte totals."""
        prof, parts = self.profile, self.parts
        w_b, e_b = dtype_bytes
        idx_k_tot, idx_k_lay = index_key_weight_params
        hc_loc_p, hc_mm, hc_vec = compute_hyper_connection_terms(
            prof,
            self.layers_local,
            self.eff_tp,
            self.active_tokens,
            include_final_mixer=self.active_stage.end_layer >= prof.num_layers,
        )
        base_dense = (
            self.local_attn * parts.attn_params
            + self.local_indexer * index_query_params
            + self.local_lin * parts.linear_attn_params
            + (self.layers_local - self.local_moe) * parts.dense_ffn_params
            + self.local_moe * (parts.shared_expert_params + parts.latent_proj_params)
        )
        non_table_static = (
            base_dense * w_b
            + self.local_moe * prof.hidden_size * prof.num_experts * float(BF16_BYTES)
            + (idx_k_tot + hc_loc_p) * float(BF16_BYTES)
        )
        host_cost, table_proj_params, host_ar_calls = (
            self._compute_host_table_context_terms()
        )
        w_static = non_table_static + table_proj_params * float(BF16_BYTES)
        hc_lay_b = (
            ceil(hc_loc_p / max(1, self.layers_local)) * float(BF16_BYTES)
            if hc_loc_p > 0
            else 0.0
        )
        ffn_lay = (
            (parts.shared_expert_params + parts.latent_proj_params)
            if self.local_moe > 0
            else parts.dense_ffn_params
        )
        attn_lay = max(
            parts.attn_params + (index_query_params if self.local_indexer > 0 else 0.0),
            parts.linear_attn_params,
        )
        lay_dense_b = int(
            (attn_lay + ffn_lay) * w_b + idx_k_lay * float(BF16_BYTES) + hc_lay_b
        )
        return _WeightParamTotals(
            base_dense,
            w_static,
            parts.routed_expert_params * e_b,
            parts.experts_local,
            hc_mm,
            hc_vec,
            lay_dense_b,
            host_cost,
            table_proj_params,
            host_ar_calls,
        )

    def _build_kv_and_state_bytes(
        self, kv_b: float, state_b: float, sparse: _SparseAttnTerms
    ) -> _KvAndStateBytes:
        """Compute KV cache resident/read bytes and recurrent state traffic."""
        prof, wl, parts, div = (
            self.profile,
            self.workload,
            self.parts,
            self.kv_seq_split,
        )
        kv_dt, kv_tok = kv_bytes_per_token(prof, wl, parts.kvh_local, kv_b, div)
        full_res = self.local_attn * self.batch_local * self.eff_ctx * kv_tok
        full_read = self.local_attn * self.kv_read_batches * self.eff_ctx * kv_tok
        res_kv = (
            sparse.indexer_k_resident_bytes
            if prof.sparse_attn is not None
            else (
                full_res + sparse.indexer_k_resident_bytes
                if sparse.has_legacy_dsa
                else full_res
            )
        )
        kv_read = (
            sparse.indexer_k_read_bytes
            + sparse.dsa_kv_gather_bytes
            + sparse.swa_read_bytes
            if sparse.has_sparse_or_dsa
            else full_read
        )
        state_rw = (
            RECURRENT_STATE_RW_PASSES
            * self.local_lin
            * self.batch_local
            * recurrent_state_bytes_per_layer_req(
                prof, parts.vh_local, parts.kh_local, state_b
            )
        )
        return _KvAndStateBytes(kv_dt, kv_tok, div, res_kv, kv_read, state_rw)

    def _build_step_flops(
        self,
        kv_dt: str,
        sparse: _SparseAttnTerms,
        idx_p: tuple[float, float],
        wt: _WeightParamTotals,
    ) -> _StepFlops:
        """Compute dense, KV-attention, and MoE FLOPs with single-path CED scaling."""
        prof, parts = self.profile, self.parts
        idx_q_p, idx_k_tot = idx_p
        kv_l, qk_nope = prof.kv_lora_rank, (prof.qk_nope_head_dim or prof.head_dim)
        mla_d = self.decode_tokens * (
            2 * kv_l + prof.qk_rope_head_dim
        ) + self.prefill_rows * (qk_nope + prof.qk_rope_head_dim + prof.head_dim)
        kvh_tp = (
            max(1, ceil(prof.num_kv_heads / self.eff_tp))
            if prof.num_kv_heads > 0
            else 0
        )
        loc_kv = kvh_tp if prof.dcp_span == "tp_group" else parts.kvh_local
        sc = self._build_ced_scale_factors()
        attn_op = (
            parts.nh_local * mla_d if kv_l else 2.0 * self.active_tokens * parts.q_dim
        )
        had_fl = compute_hadamard_kv_bf16_flops(
            kv_dt,
            (parts.nh_local, loc_kv, prof.head_dim),
            self.active_tokens,
            self.local_attn,
        )
        flops_kv = (
            2.0 * self.local_attn * sparse.attn_ctx * attn_op + had_fl
        ) * sc.attn
        hc_tok = (
            wt.hc_matmul_flops / float(self.active_tokens)
            if self.active_tokens > 0
            else 0.0
        )
        moe_r_p = prof.hidden_size * prof.num_experts
        w_dense_tok = (
            2.0
            * (
                wt.base_dense_params
                + self.local_moe * moe_r_p
                + idx_k_tot
                + wt.local_table_proj_params
            )
            + hc_tok
        )
        w_moe_tok = (
            2.0
            * parts.ep_dp
            * self.local_moe
            * prof.top_k
            * parts.routed_expert_params
            * parts.experts_local
            / prof.num_experts
            if parts.experts_local > 0
            else 0.0
        )
        eff_dense = (
            (
                self.local_attn * parts.attn_params
                + self.local_lin * parts.linear_attn_params
            )
            * sc.attn
            + max(0, self.layers_local - self.local_moe)
            * parts.dense_ffn_params
            * sc.non_moe
            + self.local_moe
            * (parts.shared_expert_params + parts.latent_proj_params + moe_r_p)
            * sc.moe
            + (self.local_indexer * idx_q_p) * sc.indexer_user
            + idx_k_tot * sc.indexer_owner
        )
        hc = prof.hyper_connection
        hc_fin = (
            4.0
            * hc.num_streams
            * ceil(prof.hidden_size / max(1, self.eff_tp))
            * hc.lowrank_dim
            * self.active_tokens
            if self.active_stage.end_layer >= prof.num_layers
            and hc
            and hc.num_streams > 1
            and hc.kind == "lowrank"
            and hc.has_final_mixer
            else 0.0
        )
        flops_dense = (
            2.0 * eff_dense * self.active_tokens
            + max(0.0, wt.hc_matmul_flops - hc_fin) * sc.hc_layer
            + hc_fin * sc.hc_final
            + wt.host_table_cost.flops
            + flops_kv
            + sparse.flops_indexer_score
        )
        return _StepFlops(
            flops_dense,
            flops_kv,
            w_moe_tok * self.active_tokens * sc.moe,
            sc.attn,
            w_dense_tok,
            w_moe_tok,
            sc.moe,
            sc.non_moe,
        )

    def _compute_pcp_ring_time(
        self, sparse: _SparseAttnTerms, kv_state: _KvAndStateBytes
    ) -> float:
        """Compute PCP ring-attention ICI transfer seconds."""
        if self.eff_pcp <= 1 or self.local_attn <= 0:
            return 0.0
        prof, wl = self.profile, self.workload
        ring_tok = (self.eff_pcp - 1) * (
            self.active_tokens if wl.phase == "prefill" else self.chunk_tokens
        )
        if prof.sparse_attn is not None:
            per_tok = sparse.sparse_kv_ring_bytes_per_tok
        else:
            # Wide-DCP (`tp_group`) projects `proj_kvh = ceil(num_kv_heads / tp)` heads
            # per rank before cache writeback, whereas `kv_heads` holds `kvh_local`.
            kvh_ring = (
                self.proj_kvh if prof.dcp_span == "tp_group" else self.parts.kvh_local
            )
            _, ring_kv_b = kv_bytes_per_token(
                prof,
                wl,
                kvh_ring,
                DTYPE_BYTES[kv_state.kv_dtype],
                kv_state.token_split_divisor,
            )
            per_tok = self.local_attn * ring_kv_b * kv_state.token_split_divisor
        ring_bytes = ring_tok * per_tok
        if prof.sparse_attn is not None and prof.sparse_attn.has_separate_window:
            reqs = (
                self.kv_read_batches
                if wl.phase == "prefill"
                else min(
                    float(self.batch_local),
                    max(
                        1.0,
                        (self.chunk_tokens * self.eff_pcp) / max(1, self.uncached_isl),
                    ),
                )
            )
            ring_bytes += (
                min(reqs * prof.sparse_attn.window_tokens, float(ring_tok))
                * sparse.window_ring_bytes_per_token
            )
        return ring_bytes / self.chip_spec.ici_link_bw_bytes_per_s

    def _build_collective_schedule(
        self,
        weights: _WeightParamTotals,
        sparse: _SparseAttnTerms,
        dsa_dcp: _DsaDcpTerms,
        hop_counts: tuple[int, int, int, int],
        stage_times: tuple[float, float, float],
    ) -> _CollectiveSchedule:
        """Compute single-source collective flags and hop totals for scope/verdict."""
        num_ar, ar_hops, ar_intra_hops, host_ar_hops = hop_counts
        pp_t, pcp_t, a2a_t = stage_times
        wl, dcp = self.workload, effective_dcp(self.workload)
        pow2_dcp = (
            self.local_attn > 0
            and dcp > 1
            and (dcp & (dcp - 1)) == 0
            and wl.phase in DCP_ELIGIBLE_PHASES
        )
        non_dsa_dcp = not sparse.has_legacy_dsa and pow2_dcp
        has_dcp = non_dsa_dcp or (sparse.has_sparse_or_dsa and dsa_dcp.post_hops > 0)
        has_any = (
            (num_ar > 0 and self.eff_tp > 1)
            or weights.host_table_ar_calls > 0
            or a2a_t > 0
            or pcp_t > 0
            or pp_t > 0
            or dsa_dcp.dcp_hops > 0
            or has_dcp
        )
        a2a_h = (
            A2A_COLLECTIVES_PER_LAYER * self.local_moe
            if self.local_moe > 0 and self.parts.ep_dp > 1
            else 0
        )
        dcp_h = dcp_f = 0
        if sparse.has_sparse_or_dsa and (dsa_dcp.post_hops or dsa_dcp.query_hops):
            dcp_h = dsa_dcp.post_hops + dsa_dcp.query_hops
            dcp_f = dcp_h if self.eff_tp > 1 else 0
        elif pow2_dcp:
            dcp_h = dcp_f = (
                self.local_attn * DCP_COLLECTIVES_PER_ATTN_LAYER * round(math.log2(dcp))
            )
        pcp_h = (
            (self.eff_pcp - 1) * self.local_attn
            if self.eff_pcp > 1 and self.local_attn > 0
            else 0
        )
        host_h = weights.host_table_ar_calls * host_ar_hops
        total_hops = num_ar * ar_hops + host_h + a2a_h + dcp_h + pcp_h + (wl.pp > 1)
        factor_hops = (
            num_ar * ar_intra_hops
            + host_h
            + (a2a_h + pcp_h if self.eff_tp > 1 else 0)
            + dcp_f
        )
        return _CollectiveSchedule(
            has_any, has_dcp, non_dsa_dcp, total_hops, factor_hops
        )

    def build(
        self, plan_error: str = "", meas: MeasurementsData | None = None
    ) -> ScopeContext:
        """Build immutable `ScopeContext` across physics, VMEM, and collectives."""
        prof, wl, chip, parts = self.profile, self.workload, self.chip_spec, self.parts
        wb, eb = (
            DTYPE_BYTES[prof.weight_dtype.lower()],
            DTYPE_BYTES[(prof.expert_dtype or prof.weight_dtype).lower()],
        )
        kvb, stb = (
            DTYPE_BYTES[canonical_kv_dtype(prof.kv_dtype)],
            DTYPE_BYTES[prof.state_dtype.lower()],
        )
        sparse, dsa_dcp = self._build_dsa_terms(kvb)
        idx_q = sparse.indexer_query_proj_params or 0.0
        idx_k_tot = sparse.indexer_key_weight_proj_params or 0.0
        idx_k_lay = sparse.indexer_key_weight_layer_params or 0.0
        weights = self._build_weight_and_param_totals(
            (wb, eb), idx_q, (idx_k_tot, idx_k_lay)
        )
        kv_state = self._build_kv_and_state_bytes(kvb, stb, sparse)
        host_ar = compute_all_reduce_transfer_cost(
            weights.host_table_cost.comm_bytes, self.eff_tp, chip
        )
        step_flops = self._build_step_flops(
            kv_state.kv_dtype, sparse, (idx_q, idx_k_tot), weights
        )
        vmem_layout, first_slot = self._build_vmem_and_fusion_layout(
            weights.layer_dense_weight_bytes, weights.exp_bytes
        )
        trb = self.token_residual_bytes
        ar = compute_all_reduce_transfer_cost(trb, self.eff_tp, chip)
        cs = step_flops.ced_scale
        gap_hi = max(
            0.0 if wl.op_overhead_us is None else wl.op_overhead_us,
            self.priors.default_launch_gap_upper_us,
        )
        pp_t = (
            (trb / chip.ici_link_bw_bytes_per_s + chip.collective_latency_s)
            if wl.pp > 1 and self.include_pp_handoff
            else 0.0
        )
        pcp_t = self._compute_pcp_ring_time(sparse, kv_state)
        a2a_t = (
            2.0
            * (parts.ep_dp - 1)
            / parts.ep_dp
            * min(max(1, prof.top_k), parts.ep_dp)
            * trb
            / chip.ici_egress_bw_bytes_per_s
            * step_flops.ced_moe_scale
            if parts.ep_dp > 1
            else 0.0
        )
        num_ar = prof.ar_slots_per_layer * self.layers_local if self.eff_tp > 1 else 0
        ar_intra = round(math.log2(self.eff_tp)) if self.eff_tp > 1 else 0
        coll_sched = self._build_collective_schedule(
            weights,
            sparse,
            dsa_dcp,
            (num_ar, ar.hop_count, ar_intra, host_ar.hop_count),
            (pp_t, pcp_t, a2a_t),
        )
        stage_hbm_used = (
            weights.w_static
            - weights.local_table_proj_params * float(BF16_BYTES)
            + self.local_moe * parts.experts_local * weights.exp_bytes
            + kv_state.resident_kv_bytes
            + kv_state.recurrent_state_rw_bytes / RECURRENT_STATE_RW_PASSES
            + weights.host_table_cost.resident_bytes
        )
        hbm_used = (
            stage_hbm_used
            if self.stage_slice_explicit or self.stage_plan.peak_hbm_bytes is None
            else max(stage_hbm_used, self.stage_plan.peak_hbm_bytes)
        )
        no_whole = (
            wl.pp > 1
            or vmem_layout.num_segments > 1
            or len(wl.layer_groups) > 1
            or vmem_layout.has_fusion_break
            or prof.num_layers == 1
            or bool(plan_error)
        )
        return ScopeContext(
            weights,
            kv_state,
            step_flops,
            sparse,
            dsa_dcp,
            vmem_layout,
            coll_sched,
            first_slot,
            self.layers_local,
            self.local_moe,
            self.local_attn,
            self.local_lin,
            self.local_indexer,
            self.active_tokens,
            self.vmem_active_tokens,
            self.eff_ctx,
            self.batch_local,
            self.verify_tokens,
            self.decode_tokens,
            self.real_step_tokens,
            parts.nh_local,
            parts.q_dim,
            trb,
            self.eff_tp,
            parts.ep_dp,
            self.eff_pcp,
            self.eff_dcp,
            self.max_ici_cores,
            num_ar,
            ar.hop_count,
            ar_intra,
            ar.transfer_time_s * cs,
            (ar.nominal_volume_bytes / chip.ici_egress_bw_bytes_per_s) * cs,
            ar.base_latency_s,
            chip.ici_egress_bw_bytes_per_s,
            chip.collective_latency_s,
            max(
                chip.collective_latency_s,
                (
                    self.priors.collective_latency_us_bracket[1]
                    if self.priors.collective_latency_us_bracket is not None
                    else chip.collective_latency_us_bracket[1]
                )
                * 1e-6,
            ),
            gap_hi,
            pp_t,
            pcp_t,
            a2a_t,
            chip.peak_flops(prof.weight_dtype, prof.act_dtype),
            chip.peak_flops(
                prof.expert_dtype or prof.weight_dtype,
                prof.expert_act_dtype or prof.act_dtype,
            ),
            chip.peak_flops(
                "bf16" if kv_state.kv_dtype in KV_ONLY_DTYPES else kv_state.kv_dtype,
                prof.act_dtype,
            ),
            chip.bf16_flops_per_s,
            chip.hbm_bw_bytes_per_s,
            hbm_used,
            no_whole,
            prof.act_dtype.lower() not in FP8_DTYPES
            or kv_state.kv_dtype not in FP8_DTYPES,
            plan_error,
            chip,
            _resolve_measured_all_reduce_s(meas, self.eff_tp, COLLECTIVE_PATH_XLA, trb),
            _resolve_measured_all_reduce_s(
                meas, self.eff_tp, COLLECTIVE_PATH_IN_KERNEL, trb
            ),
            self.stage_plan,
            self.active_stage,
            self.include_pp_handoff,
            self.priors,
            tuple(
                self._layer_ced_scale(i)
                for i in range(
                    self.active_stage.start_layer, self.active_stage.end_layer
                )
            )
            if self.ced_scale < 1.0
            else (),
            chip.pcie_h2d_bw_bytes_per_s,
            min(chip.pcie_h2d_bw_bytes_per_s, chip.pcie_h2d_bw_bracket[0]),
            host_ar.hop_count,
            host_ar.transfer_time_s,
            (
                host_ar.nominal_volume_bytes / chip.ici_egress_bw_bytes_per_s
                if weights.host_table_cost.comm_bytes > 0.0
                else 0.0
            ),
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
            * self.ctx.ced_token_scale
            if self.tiled
            else 0.0
        )
        dsa_per_op_act = (
            PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
            * self.ctx.local_indexer_layers
            * self.ctx.active_tokens
            * self.ctx.sparse.indexer_ctx_local
            + PER_OP_DSA_KV_ROUNDTRIP_FACTOR
            * self.ctx.sparse.dsa_kv_gather_roundtrip_bytes
            if scope == "per_op"
            and self.ctx.has_dsa
            and self.ctx.sparse.is_sparse_gather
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
        self.has_any_collectives = self.ctx.collective_schedule.has_any_collectives
        self.indexer_extra_hops = (
            (INDEXER_RADIX_PASSES - 1)
            * self.ctx.local_indexer_layers
            * self.n_splits
            * self.ctx.dcp_hops
            if scope != "per_op"
            and self.ctx.has_dsa
            and self.ctx.sparse.is_sparse_gather
            and self.ctx.dcp_hops > 0
            else 0
        )

    def _strict_moe_weights(self) -> float:
        """Return strict lower-bound step weight bytes under balanced routing."""
        if self.ctx.experts_local == 0:
            return self.ctx.w_static
        t_eff = max(
            0.0,
            self.ctx.active_tokens * self.ctx.ced_moe_scale * self.ctx.ep_dp,
        )
        token_scale = min(1.0, t_eff)
        e_strict = min(
            float(self.ctx.experts_local),
            max(
                token_scale,
                self.profile.top_k
                * token_scale
                * self.ctx.experts_local
                / max(1, self.profile.num_experts),
            ),
        )
        return (
            self.ctx.w_static
            + self.ctx.local_moe_layers * e_strict * self.ctx.exp_bytes
        )

    def _pass_moe_pad_factor(self, pass_tokens: float, *, grouped: bool) -> float:
        """Return MoE matmul padding factor for one pass of `pass_tokens`."""
        experts_local, ep_dp = self.ctx.experts_local, self.ctx.ep_dp
        row_floor = self.ctx.vmem_layout.row_floor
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
            return ceil(avg_m / row_floor) * row_floor / avg_m
        padded_tokens_ep = ceil(tokens_ep / row_floor) * row_floor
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
        row_floor = self.ctx.vmem_layout.row_floor
        if experts_local == 0:
            return self.ctx.w_static, 1.0
        eff_active = self.ctx.active_tokens * self.ctx.ced_moe_scale
        hit = _experts_hit(
            eff_active * ep_dp,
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
                ceil(eff_active * ep_dp / row_floor) * row_floor
                if max_rows_ep >= row_floor
                else n_splits * row_floor
            )
            full_pairs = max(
                1.0,
                eff_active
                * ep_dp
                * self.profile.top_k
                * experts_local
                / self.profile.num_experts,
            )
            moe_pad = max(1.0, (tot_pad_rows * hit) / full_pairs)
        elif n_splits <= 1 or self.ctx.active_tokens % n_splits == 0:
            moe_pad = self._pass_moe_pad_factor(
                tile_tokens * self.ctx.ced_moe_scale, grouped=grouped
            )
        else:
            q, r = divmod(self.ctx.active_tokens, n_splits)
            hi_pad = self._pass_moe_pad_factor(
                (q + 1) * self.ctx.ced_moe_scale, grouped=grouped
            )
            lo_pad = (
                self._pass_moe_pad_factor(q * self.ctx.ced_moe_scale, grouped=grouped)
                if q > 0
                else 0.0
            )
            moe_pad = (
                r * (q + 1) * hi_pad + (n_splits - r) * q * lo_pad
            ) / self.ctx.active_tokens
        return w_step, moe_pad

    def _routed_achievable_ratio(self) -> float:
        """Return busiest-rank to mean routed-expert load imbalance ratio."""
        if self.ctx.experts_local <= 0:
            return 1.0
        tokens_ep = self.ctx.active_tokens * self.ctx.ced_moe_scale * self.ctx.ep_dp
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
            * (ctx.active_tokens * ctx.ced_non_moe_scale)
            * dense_inter
            * (ctx.layers_local - ctx.local_moe_layers)
            + SWIGLU_ACT_VEC_OPS_PER_ELEM
            * (ctx.active_tokens * ctx.ced_moe_scale)
            * shared_inter
            * ctx.local_moe_layers
            + ctx.sparse.vec_ops_pre_dsa_extra
            + ctx.weights.hc_sinkhorn_vector_ops * ctx.ced_token_scale
            + ctx.sparse.vec_ops_dsa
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
        host_ar_calls = ctx.weights.host_table_ar_calls
        host_ar_bytes = ctx.weights.host_table_cost.comm_bytes
        host_ar_hops = host_ar_calls * n_splits * xla_ar_factor * ctx.host_table_ar_hops
        host_ar_xla_hbm_s = (
            (2.0 * host_ar_bytes / ctx.bw_hbm)
            if self.scope == "per_op" and ctx.eff_tp > 1 and host_ar_bytes > 0.0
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
        if ctx.has_dsa and ctx.dcp_terms.post_hops > 0:
            step_hops += n_splits * xla_ar_factor * ctx.dcp_terms.post_hops
            step_transfer_s += ctx.dcp_terms.post_s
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
        ctx, profile = self.ctx, self.profile
        if not ctx.collective_schedule.non_dsa_dcp_gather:
            return 0.0, 0, False
        dcp = effective_dcp(self.workload)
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
        base_ar_hops = (
            0
            if coll.has_measured_ar
            else coll.eff_num_ar
            * self.n_splits
            * coll.xla_ar_factor
            * self.ctx.ar_intra_hops
        )
        ar_hops = base_ar_hops + (
            self.ctx.weights.host_table_ar_calls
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
        spec: _BandSpec,
        eta_triple: tuple[float, float, float],
        xla_ar_factor: int,
        lat_coll_s: float,
    ) -> tuple[float, float, float, float, float]:
        """Return pre-DSA and scattered DSA `(total, matmul, vec, hbm, dcp)` seconds."""
        if not self.ctx.has_dsa:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        eta_dense, eta_hbm, eta_ici = eta_triple
        is_strict = spec.is_strict
        eff_vec_rate = (
            VECTOR_MAX_ELEMENTS_PER_WORD * self.vec_rate if is_strict else self.vec_rate
        )
        vec_pre_dsa = max(0.0, self.vec_ops_dense - self.ctx.sparse.vec_ops_dsa)
        if is_strict:
            vec_pre_dsa = max(0.0, vec_pre_dsa - self.ctx.sparse.vec_ops_indexer_radix)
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
            spec.is_upper and self.workload.phase in ("prefill", "mixed")
        )
        t_matmul_dsa = _dense_attn_matmul_s(
            self.ctx, eta_dense, bf16_attn=bf16_attn, kv_only=True
        )
        vec_dsa_s = (self.ctx.sparse.vec_ops_dsa / eff_vec_rate) / eta_dense
        dcp_gather_s = (
            (
                self.ctx.dcp_terms.query_s
                + self.n_splits
                * xla_ar_factor
                * self.ctx.dcp_terms.query_hops
                * lat_coll_s
            )
            / eta_ici
            if self.ctx.dcp_terms.query_hops > 0
            else 0.0
        )
        dsa_bytes = (
            self.ctx.sparse.dsa_kv_strict_bytes
            if is_strict
            else self.ctx.sparse.dsa_kv_gather_bytes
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
            * self.ctx.ced_moe_scale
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
        elems = self.ctx.weights.base_dense_params
        return _subchannel_dequant_strategies_s(
            SubchannelDequantSpec(
                streamed_elems=elems,
                block_k=self.profile.weight_block_k,
                weight_bytes=DTYPE_BYTES[self.profile.weight_dtype.lower()],
            ),
            SUBCHANNEL_VPU_OPS_PER_BLOCK
            * self.ctx.active_tokens
            * self.ctx.ced_token_scale
            * elems,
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
        """Price one named band across HBM, PCIe H2D, compute chain, collectives."""
        spec = BAND_SPECS[band_name]
        is_strict, apply_eff, is_upper = spec.is_strict, spec.apply_eff, spec.is_upper
        eff = self.workload.efficiency
        eta_dense = eff.eta_dense if apply_eff else 1.0
        eta_hbm = eff.eta_hbm if apply_eff else 1.0
        eta_ici = eff.eta_ici if apply_eff else 1.0
        eta_pcie_prior = (
            eta_hbm if self.ctx.priors.eta_pcie is None else self.ctx.priors.eta_pcie
        )
        eta_pcie = eta_pcie_prior if apply_eff else 1.0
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
            - self.ctx.sparse.dsa_kv_gather_bytes
            + self.ctx.sparse.dsa_kv_strict_bytes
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
        pcie_h2d_s = (
            ((self.ctx.host_h2d_bytes / eff_pcie_bw) / eta_pcie)
            if self.ctx.host_h2d_bytes > 0.0
            else 0.0
        )
        routed_hbm_s = (routed_bytes / self.ctx.bw_hbm) / eta_hbm

        dense_vec_rate = (
            VECTOR_MAX_ELEMENTS_PER_WORD * self.vec_rate if is_strict else self.vec_rate
        )
        vec_ops_eff = (
            max(0.0, self.vec_ops_dense - self.ctx.sparse.vec_ops_indexer_radix)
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
        band_coll = (
            ach_coll
            if spec.coll_kind == "ach"
            else (upper_coll if spec.coll_kind == "upper" else self.floor_coll)
        )
        dsa_total_s, dsa_mxu_s, dsa_vec_s, dsa_hbm_s, dsa_dcp_gather_s = (
            self._dsa_stage_seconds(
                spec, (eta_dense, eta_hbm, eta_ici), band_coll.xla_ar_factor, lat_s
            )
        )
        chain_s = max(dense_stage_s, dsa_total_s) + max(
            routed_hbm_s, moe_mxu_s, moe_vec_s
        )
        comm_s, fill_drain_s, launch_us, host_us = self._band_collectives_and_launch(
            spec, (eta_ici, eta_hbm), scope_cfg, (upper_coll, ach_coll)
        )
        core_s = critical_path_core_time(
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
            dsa_dcp_gather_s=dsa_dcp_gather_s,
            pcie_h2d_s=pcie_h2d_s,
        )

    def _band_collectives_and_launch(
        self,
        spec: _BandSpec,
        eta_pair: tuple[float, float],
        scope_cfg: _ScopeEvalConfig,
        coll_pair: tuple[_CollectiveSummary, _CollectiveSummary],
    ) -> tuple[float, float, float, float]:
        """Resolve `(comm_s, fill_drain_s, launch_us, host_us)` for one band spec."""
        eta_ici, eta_hbm = eta_pair
        upper_coll, ach_coll = coll_pair
        gap_floor = (
            0.0
            if self.workload.op_overhead_us is None
            else self.workload.op_overhead_us
        )
        if spec.coll_kind == "floor":
            floor_fill = self._boundary_fill_drain_s(
                self.floor_coll.sync_stage_s,
                (1.0, 1.0),
                0.0,
                include_first_slot_hbm=False,
            )
            comm = max(
                0.0,
                self.floor_coll.comm_s
                - (
                    self.floor_coll.ar_strict_saving_s
                    if spec.subtract_ar_strict
                    else 0.0
                ),
            )
            host = self.host_head_us if spec.include_host_head else 0.0
            return comm, floor_fill, self.n_ops * gap_floor, host
        if spec.coll_kind == "ach":
            ar_ex, a2a_ex = self._upper_collective_extras(ach_coll)
            unmeas = max(0.0, ach_coll.comm_s - ach_coll.measured_ar_total_s)
            lat_s = self.ctx.lat_coll_upper if spec.is_upper else self.ctx.lat_coll
            extra_hops_s = self.indexer_extra_hops * lat_s
            comm = (
                ach_coll.measured_ar_total_s
                + (unmeas + (ar_ex if spec.is_upper else 0.0) + extra_hops_s) / eta_ici
            )
            fill = self._boundary_fill_drain_s(
                ach_coll.sync_stage_s,
                (eta_hbm, eta_ici),
                BOUNDARY_SYNC_HOP_FACTOR,
                include_first_slot_hbm=True,
            )
            a2a = a2a_ex / eta_ici if spec.is_upper else 0.0
            if self.overlapped_comm:
                fill += ach_coll.sync_stage_s * (1.0 / eta_ici - 1.0) + a2a
            else:
                comm += a2a
            gap = self.ctx.launch_gap_upper_us if spec.is_upper else gap_floor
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
        io_s = max(floor_pt.hbm_s, floor_pt.pcie_h2d_s)
        core_s = critical_path_core_time(
            io_s,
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
            io_s, floor_pt.chain_s
        ):
            return "comm"
        if self.overlapped_comm and (
            floor_pt.fill_drain_s > max(io_s, floor_pt.chain_s + floor_pt.comm_s)
            or (
                floor_pt.chain_s + floor_pt.comm_s > io_s
                and eff_comm_s + floor_pt.fill_drain_s > floor_pt.chain_s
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
            (floor_pt.dsa_dcp_gather_s, "comm"),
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
        strict_pt, floor_pt, upper_pt, ach_pt, ach_upper_pt = (
            self._price_band(b, scope_cfg, upper_coll, ach_coll) for b in BAND_SPECS
        )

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
            floor_pt.pcie_h2d_s * 1e6,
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
        * ctx.ced_token_scale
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
        pcie_h2d_us=round(raw.pcie_h2d_us, 2),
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
    split = _microbatch_split_requests(
        scope_context.batch_local,
        scope_context.active_tokens,
        scope_context.single_call_rows,
    )
    if split is None:
        return _ScopePricer(scope, scope_context, profile, workload).price(scope_cfg)[
            :3
        ]
    per_call, full_calls, rest_reqs = split
    parts: list[tuple[ScopeEstimate, float, float, _RawStepMetrics]] = []
    for requests in (per_call, rest_reqs):
        if requests == 0:
            continue
        sub_wl = replace(workload, batch=requests * workload.dp, host_head_fused_us=0.0)
        built_sub = _ScopeContextBuilder(
            profile,
            sub_wl,
            scope_context.chip_spec,
            _StageEvalTarget(
                stage_slice=scope_context.stage_slice,
                include_pp_handoff=scope_context.include_pp_handoff,
                stage_plan=scope_context.stage_plan,
            ),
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
    slowest_stage_index: int = 0
    slowest_bound_us: float = 0.0
    slowest_upper_us: float = 0.0
    e2e_host_h2d_bytes: float = 0.0


@dataclass(slots=True)
class _StageAcc:
    """Additive per-scope pipeline stage timing, op, and PCIe H2D accumulator."""

    bound_us: float = 0.0
    upper_us: float = 0.0
    achievable_us: float = 0.0
    ops: int = 0
    host_h2d_bytes: float = 0.0

    def add(self, est: ScopeEstimate, h2d_bytes: float, mult: int = 1) -> None:
        """Accumulate `mult` copies of `est` (without host head) and `h2d_bytes`."""
        head = est.host_head_us
        self.bound_us += mult * (est.step_bound_us - head)
        self.upper_us += mult * (max(est.step_bound_us, est.step_upper_us) - head)
        self.achievable_us += mult * (est.step_achievable_us - head)
        self.ops += mult * est.ops_per_step
        self.host_h2d_bytes += mult * h2d_bytes


def _pipeline_scope_total(
    acc_item: _StageAcc,
    est0: ScopeEstimate,
    slow_entry: tuple[tuple[float, int], ScopeEstimate, float] | None,
) -> PipelineScopeTotals:
    """Build one `PipelineScopeTotals` entry with slowest-stage metrics."""
    idx, est = (
        (-slow_entry[0][1], slow_entry[1]) if slow_entry is not None else (0, est0)
    )
    return PipelineScopeTotals(
        acc_item.bound_us + est0.host_head_us,
        acc_item.upper_us + est0.host_head_us,
        acc_item.achievable_us + est0.host_head_us,
        acc_item.ops,
        est0.host_head_us,
        slowest_stage_index=idx,
        slowest_bound_us=est.step_bound_us,
        slowest_upper_us=max(est.step_bound_us, est.step_upper_us),
        e2e_host_h2d_bytes=acc_item.host_h2d_bytes,
    )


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
    stage_plan = build_stage_plan(profile, eval_workload, chip_spec, priors=priors)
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
    acc = [_StageAcc() for _ in stage0_estimates]
    slowest_by_scope: list[tuple[tuple[float, int], ScopeEstimate, float] | None] = [
        None for _ in stage0_estimates
    ]
    eff_groups, _ = active_layer_groups(
        profile, eval_workload, active_fusion_break_layers(profile, eval_workload)
    )
    has_slice_spec = (
        profile.sparse_attn is not None
        or profile.ced_boundary > 0
        or bool(profile.host_tables)
    )
    cache: dict[tuple[object, ...], tuple[tuple[ScopeEstimate, ...], float]] = {}
    for idx, stage in enumerate(stage_plan.stages):
        inc = idx < stage_plan.pp - 1
        key = (
            stage.num_layers,
            stage.attn_layers,
            stage.linear_layers,
            stage.moe_layers,
            stage.indexer_layers,
            (stage.start_layer, stage.end_layer) if has_slice_spec else (),
            stage_layer_groups(eff_groups, stage),
            inc,
            stage.end_layer >= profile.num_layers,
        )
        if key not in cache:
            tgt = _StageEvalTarget(stage, inc, stage_plan)
            b = _ScopeContextBuilder(
                profile, eval_workload, chip_spec, tgt, priors=priors
            )
            sub_ctx = replace(b.build("", measurements), launch_gap_upper_us=gap_hi)
            ests = evaluate_scopes_for_context(
                sub_ctx, profile, eval_workload, measurements=measurements
            )[0]
            cache[key] = (tuple(ests), sub_ctx.host_h2d_bytes)
        stage_ests, stage_h2d_bytes = cache[key]
        for i, est in enumerate(stage_ests):
            acc[i].add(est, stage_h2d_bytes)
            cand_key = (est.step_bound_us - est.host_head_us, -idx)
            prev_slow = slowest_by_scope[i]
            if prev_slow is None or cand_key > prev_slow[0]:
                slowest_by_scope[i] = (cand_key, est, stage_h2d_bytes)
    if mb_extra > 0:
        for i, slow_entry in enumerate(slowest_by_scope):
            if slow_entry is not None:
                acc[i].add(slow_entry[1], slow_entry[2], mb_extra)
    return {
        est0.scope: _pipeline_scope_total(acc[i], est0, slowest_by_scope[i])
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

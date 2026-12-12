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
"""Per-core HBM weight, KV cache, and recurrent state sizing."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, TypedDict, Unpack

from .constants import (
    DEFAULT_CHIPS_PER_HOST,
    DEFAULT_CORES_PER_CHIP,
    STEP_FLOOR_CACHE_MAXSIZE,
)
from .geometry import (
    HOST_TABLE_RESIDENCY_MODES,
    HostTableResidency,
    LayerCounts,
    _slice_host_tables,
    balanced_pp_stage_ranges,
    count_layer_types,
    draft_layer_geometry,
    host_table_hbm_fraction,
    host_table_resident_scale,
    slice_geometry_layers,
)
from .modules import (
    Dtypes,
    Parallel,
    _validate_mla_geom,
    csa2_layer_weight_elems,
    draft_kv_dtypes,
    draft_parallel_for_geometry,
    dsa_indexer_layer_weight_elems,
    ffn_dense_weight_bytes,
    host_table_elem_bytes,
    kv_bytes_per_token_per_layer,
    resolve_mtp_dtypes,
    role_dtype_bytes,
    sparse_gqa_index_layer_weight_elems,
)

if TYPE_CHECKING:
    from .chips import ChipSpec
    from .geometry import ModelGeometry

_HC_LOWRANK_DIRECTIONS: int = 2


@dataclass(frozen=True, slots=True)
class ParamBreakdown:
    """Unsharded model parameter count breakdown matching HBM weight terms."""

    attention: float
    linear_attention: float
    dense_ffn: float
    moe_routed_ffn: float
    moe_shared_ffn: float
    router: float
    embedding: float
    lm_head: float
    mtp: float
    hc: float
    total_params: float
    active_params_per_token: float
    host_tables: float = 0.0


@dataclass(frozen=True, slots=True)
class HbmBreakdown:
    """Per-TensorCore HBM memory breakdown across weights, KV, and state."""

    weights: float
    kv: float
    state: float
    total: float


@dataclass(frozen=True, slots=True)
class SeqKvLayout:
    """Sequence count, context length, and KV packing layout for HBM sizing."""

    seqs_per_dp: int
    context: int = 0
    physical_kv_layout: bool = False
    include_mtp_kv: bool = False
    host_table_residency: HostTableResidency = "auto"

    def __post_init__(self) -> None:
        """Validate host_table_residency against supported residency modes."""
        if self.host_table_residency not in HOST_TABLE_RESIDENCY_MODES:
            msg = (
                "Invalid SeqKvLayout.host_table_residency: "
                f"{self.host_table_residency!r}; expected one of "
                f"{HOST_TABLE_RESIDENCY_MODES}"
            )
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class KvFitInput:
    """Memory capacity constraints used to compute clamped prefix hit rate."""

    working_set_batch: int
    ctx_full: int
    hbm_limit_b: float
    w_base_b: float
    b_kv_phys_core: float
    offload_b_per_core: float
    prefix_hit_rate: float
    kv_working_set_turns: float
    fixed_kv_per_seq_bytes: float = 0.0
    state_per_seq_bytes: float | None = None
    stage_memory_parts: tuple[tuple[float, float, float, float], ...] | None = None
    offload_kv_per_tok_bytes: float | None = None
    offload_fixed_kv_per_seq_bytes: float | None = None
    include_mtp_kv: bool = False
    host_table_residency: HostTableResidency = "auto"
    physical_kv_layout: bool = False


def pp_stage_layer_scale(num_layers: int, pp: int) -> float:
    """Return heaviest pipeline stage layer fraction ceil(L / pp) / L."""
    if pp <= 1 or num_layers <= 0:
        return 1.0
    return float(math.ceil(num_layers / pp)) / float(num_layers)


def _compute_mla_w_attn(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    tp: int,
    pp: int,
    counts: LayerCounts,
) -> float:
    """Compute per-core weight bytes for MLA, DSA, and CSA2 attention layers."""
    _validate_mla_geom("mla", geometry)
    sparse = geometry.sparse_attn
    if sparse is not None and sparse.kind == "csa2":
        scale = pp_stage_layer_scale(geometry.num_layers, pp) * dtypes.w_dense
        w_attn = float(counts.mla) * csa2_layer_weight_elems(geometry, tp) * scale
        n_idx = len(sparse.index_source_layer_ids)
        if (
            n_idx > 0
            and not sparse.swa_only_csa2
            and geometry.index_topk > 0
            and geometry.index_n_heads > 0
            and geometry.index_head_dim > 0
        ):
            w_attn += float(n_idx) * dsa_indexer_layer_weight_elems(geometry) * scale
        return w_attn
    kv_lora = geometry.kv_lora_rank
    nope_d = geometry.qk_nope_head_dim
    rope_d = geometry.qk_rope_head_dim
    v_head_dim = geometry.v_head_dim or nope_d
    stage_scale = pp_stage_layer_scale(geometry.num_layers, pp)
    if geometry.q_lora_rank > 0:
        q_term_hidden = float(geometry.hidden * geometry.q_lora_rank) * stage_scale
        q_term_proj = (
            float(geometry.q_lora_rank * geometry.num_heads * (nope_d + rope_d))
            * stage_scale
            / tp
        )
    else:
        q_term_hidden = 0.0
        q_term_proj = (
            float(geometry.hidden * geometry.num_heads * (nope_d + rope_d))
            * stage_scale
            / tp
        )
    w_attn = (
        float(counts.mla)
        * (
            q_term_hidden
            + float(geometry.hidden * (kv_lora + rope_d)) * stage_scale
            + q_term_proj
            + float(
                kv_lora * geometry.num_heads * (nope_d + v_head_dim)
                + geometry.num_heads * v_head_dim * geometry.hidden
            )
            * stage_scale
            / tp
        )
        * dtypes.w_dense
    )
    if counts.dsa > 0:
        n_full_idx = (
            geometry.indexer_types.count("full")
            if geometry.indexer_types
            else counts.dsa
        )
        w_attn += (
            float(n_full_idx)
            * dsa_indexer_layer_weight_elems(geometry)
            * dtypes.w_dense
            * stage_scale
        )
    return w_attn


def compute_w_attn(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    counts: LayerCounts,
) -> float:
    """Compute per-core attention projection and QKV weight bytes."""
    tp = max(1, parallel.tp)
    pp = max(1, parallel.pp)
    q_mult = 2 if geometry.attn_output_gate else 1
    num_kv_heads = (
        max(1, geometry.num_kv_heads // tp) if geometry.num_kv_heads > 0 else 0
    )
    w_attn = 0.0
    gqa_hd = (
        geometry.global_head_dim if geometry.global_head_dim > 0 else geometry.head_dim
    )
    stage_scale = pp_stage_layer_scale(geometry.num_layers, pp)
    for n_layers, hd in ((counts.gqa, gqa_hd), (counts.swa, geometry.head_dim)):
        if n_layers <= 0:
            continue
        w_q_o = (
            float(n_layers)
            * float(
                geometry.hidden * geometry.num_heads * hd * q_mult
                + geometry.num_heads * hd * geometry.hidden
            )
            * dtypes.w_dense
            * stage_scale
            / tp
        )
        w_kv = (
            float(n_layers)
            * float(2 * geometry.hidden * num_kv_heads * hd)
            * dtypes.w_dense
            * stage_scale
        )
        w_attn += w_q_o + w_kv
    sparse = geometry.sparse_attn
    if counts.gqa > 0 and sparse is not None and sparse.kind in ("msa", "qsa"):
        n_idx = len(sparse.index_source_layer_ids)
        w_attn += (
            float(n_idx)
            * sparse_gqa_index_layer_weight_elems(geometry, tp)
            * dtypes.w_dense
            * stage_scale
        )
    if counts.mla > 0:
        w_attn += _compute_mla_w_attn(geometry, dtypes, tp, pp, counts)
    return w_attn


def compute_w_rec(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    counts: LayerCounts,
) -> float:
    """Compute per-core recurrent weight bytes for linear attention layers."""
    tp = max(1, parallel.tp)
    pp = max(1, parallel.pp)
    w_rec = 0.0
    stage_scale = pp_stage_layer_scale(geometry.num_layers, pp)
    if counts.gdn > 0:
        key_heads = max(1, geometry.linear_k_heads // tp)
        value_heads = max(1, geometry.linear_v_heads // tp)
        qkv_rank_width = (
            2 * key_heads * geometry.linear_k_dim + value_heads * geometry.linear_v_dim
        )
        z_rank_width = value_heads * geometry.linear_v_dim
        w_rec += (
            float(counts.gdn)
            * (
                float(
                    geometry.hidden * (qkv_rank_width + z_rank_width)
                    + z_rank_width * geometry.hidden
                )
                * dtypes.w_dense
                + float(
                    geometry.hidden * 2 * value_heads
                    + qkv_rank_width * geometry.conv_kernel
                )
                * dtypes.w_aux
            )
            * stage_scale
        )
    if counts.kda > 0:
        key_heads = max(1, (geometry.linear_k_heads or geometry.num_heads) // tp)
        value_heads = max(1, (geometry.linear_v_heads or geometry.num_heads) // tp)
        k_head_dim = geometry.linear_k_dim or geometry.head_dim
        v_head_dim = geometry.linear_v_dim or geometry.head_dim
        w_rec += (
            float(counts.kda)
            * float(
                geometry.hidden
                * (2 * key_heads * k_head_dim + 2 * value_heads * v_head_dim)
                + value_heads * v_head_dim * geometry.hidden
            )
            * dtypes.w_dense
            * stage_scale
        )
    return w_rec


def _compute_ffn_component_bytes(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
) -> tuple[float, float, float, float]:
    """Compute per-core (dense_ffn, moe_routed_ffn, moe_shared_ffn, router) bytes."""
    tp = max(1, parallel.tp)
    pp = max(1, parallel.pp)
    is_ep = parallel.moe == "ep" and parallel.ep > 1
    ep_ranks = parallel.ep if is_ep else tp
    w_dense_ffn = 0.0
    w_routed_ffn = 0.0
    w_shared_ffn = 0.0
    w_router = 0.0
    stage_scale = pp_stage_layer_scale(geometry.num_layers, pp)
    n_moe_ffn, n_dense_ffn = geometry.ffn_layer_counts()
    if n_dense_ffn > 0 and geometry.dense_inter > 0:
        w_dense_ffn = (
            float(
                n_dense_ffn
                * geometry.ffn_num_matrices
                * geometry.hidden
                * geometry.dense_inter
            )
            * ffn_dense_weight_bytes(dtypes)
            * stage_scale
            / tp
        )
    if n_moe_ffn > 0:
        expert_div = ep_ranks if is_ep else 1
        tp_shard_div = (
            max(1, tp // ep_ranks)
            if (is_ep and ep_ranks < tp)
            else (1 if is_ep else tp)
        )
        expert_width = (
            float(geometry.moe_inter) / float(tp_shard_div)
            if tp_shard_div > 1
            else float(geometry.moe_inter)
        )
        expert_hidden = (
            geometry.routed_expert_hidden
            if geometry.routed_expert_hidden > 0
            else geometry.hidden
        )
        w_routed_ffn = (
            float(
                n_moe_ffn
                * geometry.num_experts
                * geometry.ffn_num_matrices
                * expert_hidden
                * expert_width
            )
            * dtypes.w_expert
            * stage_scale
            / expert_div
        )
        if geometry.routed_expert_hidden > 0:
            w_routed_ffn += (
                float(n_moe_ffn * 2 * geometry.hidden * geometry.routed_expert_hidden)
                * ffn_dense_weight_bytes(dtypes)
                * stage_scale
                / tp
            )
        if geometry.shared_inter > 0:
            shared_rank_width = (
                float(geometry.shared_inter)
                if parallel.residual == "sp"
                else float(geometry.shared_inter) / float(tp)
            )
            w_shared_ffn = (
                float(n_moe_ffn * geometry.ffn_num_matrices * geometry.hidden)
                * shared_rank_width
                * ffn_dense_weight_bytes(dtypes)
                * stage_scale
            )
        w_router = (
            float(n_moe_ffn * geometry.hidden * geometry.num_experts)
            * dtypes.router
            * stage_scale
        )
    return w_dense_ffn, w_routed_ffn, w_shared_ffn, w_router


def compute_w_ffn(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
) -> tuple[float, float]:
    """Compute per-core dense and routed MoE FFN weight bytes."""
    w_dense_ffn, w_routed_ffn, w_shared_ffn, w_router = _compute_ffn_component_bytes(
        geometry, dtypes, parallel
    )
    return w_dense_ffn + w_routed_ffn + w_shared_ffn + w_router, w_dense_ffn


def _mtp_uses_moe_ffn(geometry: ModelGeometry, n_moe_ffn: int) -> bool:
    """Return whether MTP layers use routed MoE FFNs instead of a dense MLP."""
    return (
        geometry.mtp_layers > 0
        and geometry.mtp_inter <= 0
        and geometry.num_experts > 0
        and (geometry.moe_inter > 0 or n_moe_ffn > 0)
    )


def _legacy_mtp_draft_geom(geometry: ModelGeometry) -> ModelGeometry:
    """Build single-layer draft geometry for legacy inline MTP models."""
    draft_layer_type = (
        "dsa"
        if (geometry.kv_lora_rank > 0 and geometry.index_topk > 0)
        else ("mla" if geometry.kv_lora_rank > 0 else "full_attention")
    )
    return replace(
        geometry,
        num_layers=1,
        layer_types=(draft_layer_type,),
        indexer_types=(
            ("shared",)
            if (draft_layer_type == "dsa" and geometry.index_share_for_mtp_iteration)
            else ()
        ),
        mtp_layers=0,
        ple_layer_ids=(),
        host_tables=(),
        sparse_attn=None,
    )


def _compute_mtp_ffn_bytes(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    mtp_dtypes: Dtypes,
    parallel: Parallel,
    w_ffn_terms: tuple[float, float],
    *,
    draft_parallel: Parallel | None = None,
) -> float:
    """Compute per-core single-layer FFN weight bytes for MTP layers."""
    eff_draft_par = (
        draft_parallel_for_geometry(_legacy_mtp_draft_geom(geometry), parallel)
        if draft_parallel is None
        else draft_parallel
    )
    draft_tp = max(1, eff_draft_par.tp)
    tp_scale = float(max(1, parallel.tp)) / float(draft_tp)
    unscale = 1.0 / pp_stage_layer_scale(geometry.num_layers, max(1, parallel.pp))
    w_ffn, w_dense_ffn = w_ffn_terms
    n_moe_ffn, n_dense_ffn = geometry.ffn_layer_counts()
    if geometry.mtp_inter > 0:
        return (
            float(geometry.ffn_num_matrices * geometry.hidden * geometry.mtp_inter)
            * ffn_dense_weight_bytes(mtp_dtypes)
            / draft_tp
        )
    dense_scale = (
        ffn_dense_weight_bytes(mtp_dtypes) / dtypes.w_dense
        if dtypes.w_dense > 0.0
        else 1.0
    )
    mtp_ffn = 0.0
    if geometry.num_experts > 0:
        if _mtp_uses_moe_ffn(geometry, n_moe_ffn):
            draft_moe_geom = replace(
                geometry,
                num_layers=1,
                first_k_dense_replace=0,
                ffn_kinds=("moe",),
                n_moe_layers=None,
                n_dense_layers=None,
                ple_layer_ids=(),
                host_tables=(),
                sparse_attn=None,
            )
            mtp_ffn, _ = compute_w_ffn(draft_moe_geom, mtp_dtypes, eff_draft_par)
        elif n_dense_ffn > 0:
            mtp_ffn = (
                (w_dense_ffn / float(n_dense_ffn)) * unscale * dense_scale * tp_scale
            )
    elif n_dense_ffn > 0:
        mtp_ffn = (w_dense_ffn / float(n_dense_ffn)) * unscale * dense_scale * tp_scale
    else:
        mtp_ffn = (
            (w_ffn / float(max(1, geometry.num_layers)))
            * unscale
            * dense_scale
            * tp_scale
        )
    return mtp_ffn


def _compute_w_mtp(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    w_ffn_terms: tuple[float, float],
) -> float:
    """Compute per-core weight bytes for MTP or DraftSpec layers."""
    if geometry.draft is not None:
        draft = geometry.draft
        draft_geom = draft_layer_geometry(geometry)
        draft_counts = count_layer_types(draft_geom)
        draft_parallel = draft_parallel_for_geometry(draft_geom, parallel)
        tp = max(1, draft_parallel.tp)
        draft_dtypes = resolve_mtp_dtypes(dtypes)
        w_ffn_draft, _ = compute_w_ffn(draft_geom, draft_dtypes, draft_parallel)
        fc_layers = 1 if draft.kind == "dspark" else draft.num_layers
        fc_div = 1.0 if draft.fc_replicated else float(tp)
        w_fc = (
            float(fc_layers * draft.fc_in_mult * geometry.hidden * geometry.hidden)
            * draft_dtypes.w_aux
            / fc_div
        )
        markov_bytes = (
            draft_dtypes.w_aux
            if dtypes.w_mtp_aux is not None or dtypes.w_mtp is not None
            else dtypes.lm_head
        )
        w_markov = (
            float(2 * geometry.vocab * draft.markov_rank) * markov_bytes / float(tp)
            if draft.markov_rank > 0
            else 0.0
        )
        return (
            compute_w_attn(draft_geom, draft_dtypes, draft_parallel, draft_counts)
            + compute_w_rec(draft_geom, draft_dtypes, draft_parallel, draft_counts)
            + w_ffn_draft
            + _compute_w_hc(draft_geom, draft_dtypes, tp, 1)
            + w_fc
            + w_markov
        )
    if geometry.mtp_layers <= 0:
        return 0.0
    draft_attn_geom = _legacy_mtp_draft_geom(geometry)
    draft_parallel = draft_parallel_for_geometry(draft_attn_geom, parallel)
    tp = max(1, draft_parallel.tp)
    mtp_dtypes = resolve_mtp_dtypes(dtypes)
    mtp_fc = float(2 * geometry.hidden * geometry.hidden) * mtp_dtypes.w_aux / tp
    draft_counts = count_layer_types(draft_attn_geom)
    mtp_att = compute_w_attn(draft_attn_geom, mtp_dtypes, draft_parallel, draft_counts)
    mtp_ffn = _compute_mtp_ffn_bytes(
        geometry,
        dtypes,
        mtp_dtypes,
        parallel,
        w_ffn_terms,
        draft_parallel=draft_parallel,
    )
    mtp_hc_geom = replace(draft_attn_geom, num_layers=geometry.mtp_layers)
    mtp_hc = _compute_w_hc(mtp_hc_geom, mtp_dtypes, tp, 1, include_mixer=False)
    return float(geometry.mtp_layers) * (mtp_fc + mtp_att + mtp_ffn) + mtp_hc


def _effective_dsa_kv_layers(
    geometry: ModelGeometry,
    counts: LayerCounts,
) -> tuple[float, float]:
    """Split effective MLA layers into latent-only and full-indexer DSA counts."""
    plain_eff_mla = max(0.0, counts.eff_mla - counts.eff_dsa)
    if counts.dsa > 0 and geometry.indexer_types:
        full_frac = float(geometry.indexer_types.count("full")) / float(counts.dsa)
        full_dsa = counts.eff_dsa * full_frac
        return plain_eff_mla + (counts.eff_dsa - full_dsa), full_dsa
    return plain_eff_mla, counts.eff_dsa


def _fixed_state_ring_bytes_per_core(geometry: ModelGeometry, tp: int) -> float:
    """Return per-core fixed QSA raw index-key ring bytes with pure TP sharding."""
    sparse = geometry.sparse_attn
    if sparse is None or sparse.fixed_state_page_bytes <= 0.0:
        return 0.0
    idx_h = max(1, sparse.indexer_kv_heads)
    head_scale = float(max(1, idx_h // max(1, tp))) / float(idx_h)
    return sparse.fixed_state_page_bytes * head_scale


def _compute_w_host_tables(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    residency: HostTableResidency,
    chip: ChipSpec | None = None,
) -> float:
    """Compute per-core HBM weight bytes for host-table storage and projections."""
    if not geometry.host_tables:
        return 0.0
    tp, pp = max(1, parallel.tp), max(1, parallel.pp)
    if pp > 1 and geometry.num_layers > 0:
        par1 = replace(parallel, pp=1)
        peak = 0.0
        for start_layer, end_layer in balanced_pp_stage_ranges(geometry.num_layers, pp):
            stage_tables = _slice_host_tables(
                geometry.host_tables, start_layer, end_layer, geometry.num_layers
            )
            if not stage_tables:
                continue
            stage_geom = replace(
                geometry, num_layers=end_layer - start_layer, host_tables=stage_tables
            )
            peak = max(
                peak,
                _compute_w_host_tables(stage_geom, dtypes, par1, residency, chip),
            )
        return peak
    cores_per_host = (
        chip.chips_per_host * chip.cores_per_chip
        if chip is not None
        else DEFAULT_CHIPS_PER_HOST * DEFAULT_CORES_PER_CHIP
    )
    pool_cores = max(1, tp * max(1, parallel.dp) * max(1, parallel.pcp), parallel.ep)
    dp_divisor = float(min(pool_cores, max(1, cores_per_host)))
    base_stage_scale = pp_stage_layer_scale(geometry.num_layers, pp)
    total = 0.0
    for idx, spec in enumerate(geometry.host_tables):
        stage_scale = base_stage_scale
        shard_divisor = dp_divisor if spec.shard_axis == "dp_local" else float(tp)
        hbm_fraction = host_table_hbm_fraction(
            spec, idx, residency, num_layers=geometry.num_layers
        )
        table_bytes = (
            float(spec.elem_count)
            * host_table_elem_bytes(spec, dtypes)
            * hbm_fraction
            / shard_divisor
        )
        proj_bytes = (
            float(spec.dense_proj_params)
            * role_dtype_bytes(dtypes, spec.dense_proj_dtype_role)
            / float(tp)
        )
        table_scale = host_table_resident_scale(spec, idx, residency, stage_scale)
        total += table_bytes * table_scale + proj_bytes * stage_scale
    return total


def _compute_kv_and_state(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    layout: SeqKvLayout,
    chip: ChipSpec | None = None,
) -> tuple[float, float]:
    """Compute (kv_bytes, state_bytes) active on one core."""
    counts = count_layer_types(geometry)
    tp = max(1, parallel.tp)
    pp = max(1, parallel.pp)
    stage_scale = pp_stage_layer_scale(geometry.num_layers, pp)
    sparse = geometry.sparse_attn
    if counts.mla > 0 and not (sparse is not None and sparse.kind == "csa2"):
        if geometry.kv_lora_rank <= 0:
            msg = "MLA layer requires config field 'kv_lora_rank'"
            raise ValueError(msg)
        if geometry.qk_rope_head_dim < 0:
            msg = "MLA layer requires config field 'qk_rope_head_dim'"
            raise ValueError(msg)
    full_kv_per_tok, fixed_kv_per_seq = _kv_bytes_per_core_parts_cached(
        geometry,
        dtypes,
        parallel,
        (layout.context, layout.physical_kv_layout, layout.include_mtp_kv, False),
        chip,
    )
    kv_bytes = (full_kv_per_tok * float(layout.context) + fixed_kv_per_seq) * float(
        layout.seqs_per_dp
    )

    st_bytes = 0.0
    if counts.gdn > 0:
        key_heads = max(1, geometry.linear_k_heads // tp)
        value_heads = max(1, geometry.linear_v_heads // tp)
        qkv_rank_width = (
            2 * key_heads * geometry.linear_k_dim + value_heads * geometry.linear_v_dim
        )
        st_bytes += (
            float(layout.seqs_per_dp * counts.gdn)
            * (
                float(value_heads * geometry.linear_k_dim * geometry.linear_v_dim)
                * dtypes.state
                + float(qkv_rank_width * max(0, geometry.conv_kernel - 1)) * dtypes.conv
            )
            * stage_scale
        )
    if counts.kda > 0:
        value_heads = max(1, (geometry.linear_v_heads or geometry.num_heads) // tp)
        k_head_dim = geometry.linear_k_dim or geometry.head_dim
        v_head_dim = geometry.linear_v_dim or geometry.head_dim
        st_bytes += (
            float(
                layout.seqs_per_dp * counts.kda * value_heads * k_head_dim * v_head_dim
            )
            * dtypes.state
            * stage_scale
        )
    if sparse is not None and sparse.fixed_state_page_bytes > 0.0 and counts.gqa > 0:
        st_bytes += (
            float(layout.seqs_per_dp * len(sparse.kv_source_layer_ids))
            * _fixed_state_ring_bytes_per_core(geometry, tp)
            * stage_scale
        )
    if layout.include_mtp_kv and geometry.draft is not None:
        draft_geom = draft_layer_geometry(geometry)
        draft_sparse = draft_geom.sparse_attn
        if (
            draft_sparse is not None
            and draft_sparse.fixed_state_page_bytes > 0.0
            and count_layer_types(draft_geom).gqa > 0
        ):
            draft_par = draft_parallel_for_geometry(draft_geom, parallel)
            st_bytes += (
                float(layout.seqs_per_dp)
                * float(len(draft_sparse.kv_source_layer_ids))
                * _fixed_state_ring_bytes_per_core(draft_geom, draft_par.tp)
            )
    if geometry.host_tables:
        if pp > 1 and geometry.num_layers > 0:
            peak_table_state = 0.0
            for start_layer, end_layer in balanced_pp_stage_ranges(
                geometry.num_layers, pp
            ):
                stage_tables = _slice_host_tables(
                    geometry.host_tables, start_layer, end_layer, geometry.num_layers
                )
                stage_state = sum(
                    float(layout.seqs_per_dp) * spec.state_bytes_per_req
                    for spec in stage_tables
                    if spec.state_bytes_per_req > 0.0
                )
                peak_table_state = max(peak_table_state, stage_state)
            st_bytes += peak_table_state
        else:
            for spec in geometry.host_tables:
                if spec.state_bytes_per_req > 0.0:
                    table_scale = stage_scale
                    st_bytes += (
                        float(layout.seqs_per_dp)
                        * spec.state_bytes_per_req
                        * table_scale
                    )
    return kv_bytes, st_bytes


def _compute_w_head(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    tp: int,
) -> tuple[float, float]:
    """Compute single-stage per-core (embedding, lm_head) weight bytes."""
    emb = float(geometry.vocab * geometry.hidden) * dtypes.lm_head / tp
    lm_head = 0.0 if geometry.tie_word_embeddings else emb
    return emb, lm_head


def _compute_w_hc_mixer(geometry: ModelGeometry, dtypes: Dtypes, tp: int) -> float:
    """Compute per-core final hyper-connection mixer weight bytes."""
    if geometry.hc_mult <= 1 or geometry.hc_lowrank <= 0:
        return 0.0
    return (
        float(
            _HC_LOWRANK_DIRECTIONS
            * geometry.hidden
            * geometry.hc_lowrank
            * geometry.hc_mult
        )
        * dtypes.w_dense
        / float(tp)
    )


def _compute_w_hc(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    tp: int,
    pp: int,
    *,
    include_mixer: bool = True,
) -> float:
    """Compute per-core hyper-connection weight bytes."""
    if geometry.hc_mult <= 1 or geometry.num_layers <= 0:
        return 0.0
    stage_scale = pp_stage_layer_scale(geometry.num_layers, pp)
    if geometry.hc_lowrank > 0:
        hc_sublayers_per_layer = 2
        layer_bytes = (
            float(
                geometry.num_layers
                * (
                    _HC_LOWRANK_DIRECTIONS
                    * hc_sublayers_per_layer
                    * geometry.hidden
                    * geometry.hc_lowrank
                    * geometry.hc_mult
                    + hc_sublayers_per_layer * (geometry.hc_mult**2) * geometry.hidden
                )
            )
            * dtypes.w_dense
            * stage_scale
            / float(tp)
        )
        mixer_bytes = (
            _compute_w_hc_mixer(geometry, dtypes, tp) if include_mixer else 0.0
        )
        return layer_bytes + mixer_bytes
    return (
        float(geometry.num_layers * (geometry.hc_mult**2) * geometry.hidden)
        * dtypes.w_dense
        * stage_scale
        / float(tp)
    )


_UNIT_DTYPES = Dtypes(
    w_dense=1.0,
    w_expert=1.0,
    w_aux=1.0,
    kv=1.0,
    state=1.0,
    conv=1.0,
    router=1.0,
    lm_head=1.0,
)
_UNIT_PARALLEL = Parallel(tp=1, pp=1, ep=1, moe="tp_slice")


def param_counts(geometry: ModelGeometry) -> ParamBreakdown:
    """Return unsharded model parameter counts aligned 1:1 with HBM weight bytes.

    Shares the exact per-component element calculations with
    :func:`hbm_breakdown_per_core_bytes`, intentionally omitting normalization
    weights, linear biases, PLE parameters, and KDA auxiliary parameters that
    HBM weight sizing does not model.
    """
    counts = count_layer_types(geometry)
    attention = compute_w_attn(geometry, _UNIT_DTYPES, _UNIT_PARALLEL, counts)
    linear_attention = compute_w_rec(geometry, _UNIT_DTYPES, _UNIT_PARALLEL, counts)
    dense_ffn, moe_routed_ffn, moe_shared_ffn, router = _compute_ffn_component_bytes(
        geometry, _UNIT_DTYPES, _UNIT_PARALLEL
    )
    w_ffn = dense_ffn + moe_routed_ffn + moe_shared_ffn + router
    mtp = _compute_w_mtp(
        geometry,
        _UNIT_DTYPES,
        _UNIT_PARALLEL,
        (w_ffn, dense_ffn),
    )
    embedding, lm_head = _compute_w_head(geometry, _UNIT_DTYPES, tp=1)
    hc = _compute_w_hc(geometry, _UNIT_DTYPES, tp=1, pp=1)
    host_tables = _compute_w_host_tables(geometry, _UNIT_DTYPES, _UNIT_PARALLEL, "hbm")
    total_params = (
        attention
        + linear_attention
        + dense_ffn
        + moe_routed_ffn
        + moe_shared_ffn
        + router
        + embedding
        + lm_head
        + mtp
        + hc
        + host_tables
    )
    inactive_routed = sum(float(spec.elem_count) for spec in geometry.host_tables)
    if geometry.num_experts > 0:
        expert_hidden = (
            geometry.routed_expert_hidden
            if geometry.routed_expert_hidden > 0
            else geometry.hidden
        )
        n_moe_ffn, _ = geometry.ffn_layer_counts()
        mtp_moe_layers = (
            geometry.mtp_layers
            if geometry.draft is None and _mtp_uses_moe_ffn(geometry, n_moe_ffn)
            else 0
        )
        inactive_experts = max(0, geometry.num_experts - geometry.top_k)
        inactive_routed += float(
            (n_moe_ffn + mtp_moe_layers)
            * inactive_experts
            * geometry.ffn_num_matrices
            * expert_hidden
            * geometry.moe_inter
        )
    if geometry.draft is not None:
        draft_geom = draft_layer_geometry(geometry)
        if draft_geom.num_experts > 0:
            draft_moe_layers, _ = draft_geom.ffn_layer_counts()
            draft_expert_hidden = (
                draft_geom.routed_expert_hidden
                if draft_geom.routed_expert_hidden > 0
                else draft_geom.hidden
            )
            inactive_routed += float(
                draft_moe_layers
                * max(0, draft_geom.num_experts - draft_geom.top_k)
                * draft_geom.ffn_num_matrices
                * draft_expert_hidden
                * draft_geom.moe_inter
            )
    return ParamBreakdown(
        attention=attention,
        linear_attention=linear_attention,
        dense_ffn=dense_ffn,
        moe_routed_ffn=moe_routed_ffn,
        moe_shared_ffn=moe_shared_ffn,
        router=router,
        embedding=embedding,
        lm_head=lm_head,
        mtp=mtp,
        hc=hc,
        total_params=total_params,
        active_params_per_token=max(0.0, total_params - inactive_routed),
        host_tables=host_tables,
    )


@lru_cache(maxsize=STEP_FLOOR_CACHE_MAXSIZE)
def hbm_breakdown_per_core_bytes(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    layout: SeqKvLayout,
    chip: ChipSpec | None = None,
) -> HbmBreakdown:
    """Compute per-core static weight, active KV cache, and state byte totals."""
    counts = count_layer_types(geometry)
    tp = max(1, parallel.tp)
    pp = max(1, parallel.pp)
    w_attn = compute_w_attn(geometry, dtypes, parallel, counts)
    w_rec = compute_w_rec(geometry, dtypes, parallel, counts)
    w_ffn, w_dense_ffn = compute_w_ffn(geometry, dtypes, parallel)
    w_emb, w_lm_head = _compute_w_head(geometry, dtypes, tp)
    w_mtp = _compute_w_mtp(
        geometry,
        dtypes,
        parallel,
        (w_ffn, w_dense_ffn),
    )
    # Stage 0 holds embeddings whole; last stage holds lm_head + MTP + HC mixer.
    last_stage_head = w_emb if geometry.tie_word_embeddings else w_lm_head
    w_hc_mixer = _compute_w_hc_mixer(geometry, dtypes, tp)
    w_head_mtp = (
        w_emb + w_lm_head + w_mtp + w_hc_mixer
        if pp == 1
        else max(w_emb, last_stage_head + w_mtp + w_hc_mixer)
    )
    w_hc = _compute_w_hc(geometry, dtypes, tp, pp, include_mixer=False)
    w_host_tables = _compute_w_host_tables(
        geometry, dtypes, parallel, layout.host_table_residency, chip=chip
    )
    weights = w_attn + w_rec + w_ffn + w_head_mtp + w_hc + w_host_tables
    kv, state = _compute_kv_and_state(geometry, dtypes, parallel, layout, chip=chip)
    return HbmBreakdown(
        weights=weights,
        kv=kv,
        state=state,
        total=weights + kv + state,
    )


def hbm_footprint_per_core_bytes(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    layout: SeqKvLayout,
    chip: ChipSpec | None = None,
) -> float:
    """Compute total HBM footprint (weights + KV + state) in bytes on one core."""
    return hbm_breakdown_per_core_bytes(
        geometry, dtypes, parallel, layout, chip=chip
    ).total


class _KvPartsOptions(TypedDict, total=False):
    """Optional keyword arguments for :func:`kv_bytes_per_core_parts`."""

    physical: bool
    include_mtp_kv: bool
    chip: ChipSpec | None
    kv_offload_enabled: bool


def _legacy_mtp_kv_per_tok(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    *,
    physical: bool,
    chip: ChipSpec | None,
) -> float:
    """Return per-core per-token KV bytes for legacy inline MTP layers."""
    sparse = geometry.sparse_attn
    is_csa2 = sparse is not None and sparse.kind == "csa2"
    is_sparse_gqa = sparse is not None and sparse.kind in ("msa", "qsa")
    draft_par = draft_parallel_for_geometry(_legacy_mtp_draft_geom(geometry), parallel)
    if geometry.kv_lora_rank > 0 and geometry.index_topk > 0:
        mtp_kind = "mla" if geometry.index_share_for_mtp_iteration else "dsa"
    elif geometry.kv_lora_rank > 0 or is_csa2:
        mtp_kind = "mla"
    else:
        mtp_kind = "gqa"
    mtp_geom = (
        replace(geometry, sparse_attn=replace(sparse, index_source_layer_ids=()))
        if (mtp_kind == "gqa" and is_sparse_gqa and sparse is not None)
        else geometry
    )
    mtp_layer_kv_b = kv_bytes_per_token_per_layer(
        mtp_geom, dtypes, draft_par, mtp_kind, physical=physical, chip=chip
    )
    return (float(geometry.mtp_layers) * mtp_layer_kv_b) / float(
        max(1, draft_par.kv_split) * max(1, draft_par.pcp)
    )


@lru_cache(maxsize=STEP_FLOOR_CACHE_MAXSIZE)
def _kv_bytes_per_core_parts_cached(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    ctx_spec: tuple[int, bool, bool, bool],
    chip: ChipSpec | None,
) -> tuple[float, float]:
    """Cached implementation of kv_bytes_per_core_parts over frozen value keys."""
    ctx_tokens, physical, include_mtp_kv, kv_offload_enabled = ctx_spec
    counts = count_layer_types(geometry)
    sparse = geometry.sparse_attn
    is_csa2 = sparse is not None and sparse.kind == "csa2"
    if counts.mla > 0 and not is_csa2:
        if geometry.kv_lora_rank <= 0:
            msg = "MLA layer requires config field 'kv_lora_rank'"
            raise ValueError(msg)
        if geometry.qk_rope_head_dim < 0:
            msg = "MLA layer requires config field 'qk_rope_head_dim'"
            raise ValueError(msg)
    pp = max(1, parallel.pp)
    stage_scale = pp_stage_layer_scale(geometry.num_layers, pp)
    kv_div = float(parallel.kv_split * parallel.pcp) / stage_scale
    is_sparse_gqa = sparse is not None and sparse.kind in ("msa", "qsa")
    gqa_kv_b = kv_bytes_per_token_per_layer(
        geometry, dtypes, parallel, "gqa", physical=physical, chip=chip
    )
    swa_kv_b = kv_bytes_per_token_per_layer(
        geometry, dtypes, parallel, "swa", physical=physical, chip=chip
    )
    mla_kv_b = kv_bytes_per_token_per_layer(
        geometry, dtypes, parallel, "mla", physical=physical, chip=chip
    )
    dsa_kv_b = kv_bytes_per_token_per_layer(
        geometry, dtypes, parallel, "dsa", physical=physical, chip=chip
    )
    main_only_bytes = (
        kv_bytes_per_token_per_layer(
            replace(geometry, sparse_attn=replace(sparse, index_source_layer_ids=())),
            dtypes,
            parallel,
            "gqa",
            physical=physical,
            chip=chip,
        )
        if is_sparse_gqa and sparse is not None
        else gqa_kv_b
    )
    mtp_kv_per_tok = (
        _legacy_mtp_kv_per_tok(geometry, dtypes, parallel, physical=physical, chip=chip)
        if (include_mtp_kv and geometry.draft is None and geometry.mtp_layers > 0)
        else 0.0
    )
    eff_swa_ctx = (
        min(max(0, ctx_tokens), geometry.sliding_window)
        if geometry.sliding_window > 0
        else max(0, ctx_tokens)
    )
    if is_csa2 and sparse is not None:
        num_kv_sources = float(len(sparse.kv_source_layer_ids))
        num_index_sources = (
            0.0 if sparse.swa_only_csa2 else float(len(sparse.index_source_layer_ids))
        )
        index_bytes = sparse.index_record_bytes or max(0.0, dsa_kv_b - mla_kv_b)
        linear_part = (
            counts.eff_gqa * gqa_kv_b
            + num_kv_sources * mla_kv_b
            + num_index_sources * index_bytes
        )
        extra_fixed = (
            float(eff_swa_ctx * counts.mla) * sparse.swa_bytes_per_tok
            if (sparse.swa_bytes_per_tok > 0.0 and geometry.sliding_window > 0)
            else 0.0
        )
    elif is_sparse_gqa and sparse is not None:
        mla_only_layers, full_dsa_layers = _effective_dsa_kv_layers(geometry, counts)
        index_bytes = max(0.0, gqa_kv_b - main_only_bytes)
        num_index_sources = float(len(sparse.index_source_layer_ids))
        linear_part = (
            counts.eff_gqa * main_only_bytes
            + num_index_sources * index_bytes
            + mla_only_layers * mla_kv_b
            + full_dsa_layers * dsa_kv_b
        )
        extra_fixed = 0.0
    else:
        mla_only_layers, full_dsa_layers = _effective_dsa_kv_layers(geometry, counts)
        linear_part = (
            counts.eff_gqa * gqa_kv_b
            + mla_only_layers * mla_kv_b
            + full_dsa_layers * dsa_kv_b
        )
        extra_fixed = 0.0
    if geometry.sliding_window > 0:
        full_kv_per_tok = linear_part / kv_div + mtp_kv_per_tok
        fixed_kv_per_seq = (
            float(eff_swa_ctx) * counts.eff_swa * swa_kv_b + extra_fixed
        ) / kv_div
    else:
        full_kv_per_tok = (linear_part + counts.eff_swa * swa_kv_b) / kv_div + (
            mtp_kv_per_tok
        )
        fixed_kv_per_seq = 0.0
    draft = geometry.draft
    if include_mtp_kv and draft is not None:
        draft_geom = draft_layer_geometry(geometry)
        draft_linear_bytes, draft_fixed_bytes = _kv_bytes_per_core_parts_cached(
            draft_geom,
            draft_kv_dtypes(geometry, dtypes),
            draft_parallel_for_geometry(draft_geom, parallel),
            (ctx_tokens, physical, False, False),
            chip,
        )
        if not (draft.skip_draft_kv_on_offload and kv_offload_enabled):
            full_kv_per_tok += draft_linear_bytes
            fixed_kv_per_seq += draft_fixed_bytes
    return full_kv_per_tok, fixed_kv_per_seq


def kv_bytes_per_core_parts(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    ctx_tokens: int,
    **options: Unpack[_KvPartsOptions],
) -> tuple[float, float]:
    """Return (full_context_kv_per_token_bytes, fixed_window_kv_per_seq_bytes)."""
    physical = options.get("physical", False)
    include_mtp_kv = options.get("include_mtp_kv", False)
    chip = options.get("chip")
    kv_offload_enabled = options.get("kv_offload_enabled", False)
    return _kv_bytes_per_core_parts_cached(
        geometry,
        dtypes,
        parallel,
        (ctx_tokens, physical, include_mtp_kv, kv_offload_enabled),
        chip,
    )


class _KvCapacityOptions(TypedDict, total=False):
    """Optional keyword arguments for :func:`kv_capacity_and_hit_rate`."""

    fixed_kv_per_seq_bytes: float | None
    chip: ChipSpec | None


def _stage_kv_capacity_and_hit_rate(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    resident_batch: int,
    kv_fit: KvFitInput,
    stage_parts: tuple[tuple[float, float, float, float], ...],
    chip: ChipSpec | None = None,
) -> tuple[float, float]:
    """Compute exact per-stage minimum KV capacity and clamped hit rate for PP > 1."""
    seq_count = float(max(0, resident_batch))
    capacity_tokens = math.inf
    capacity_seqs = math.inf
    has_linear_kv = False
    has_fixed_kv = False
    draft = geometry.draft
    skip_draft_on_offload = (
        kv_fit.include_mtp_kv
        and kv_fit.offload_b_per_core > 0.0
        and draft is not None
        and draft.skip_draft_kv_on_offload
    )
    draft_lin_b = 0.0
    draft_fix_b = 0.0
    if skip_draft_on_offload and draft is not None:
        draft_geom = draft_layer_geometry(geometry)
        draft_lin_b, draft_fix_b = _kv_bytes_per_core_parts_cached(
            draft_geom,
            draft_kv_dtypes(geometry, dtypes),
            draft_parallel_for_geometry(draft_geom, parallel),
            (kv_fit.ctx_full, kv_fit.physical_kv_layout, False, False),
            chip,
        )
    last_stage_idx = len(stage_parts) - 1
    for stage_idx, (
        w_stage_b,
        state_stage_b,
        kv_tok_stage_b,
        fixed_stage_b,
    ) in enumerate(stage_parts):
        stage_state = seq_count * max(0.0, state_stage_b)
        stage_fixed = seq_count * max(0.0, fixed_stage_b)
        avail_hbm_stage = max(
            0.0, kv_fit.hbm_limit_b - w_stage_b - stage_state - stage_fixed
        )
        if skip_draft_on_offload and stage_idx == last_stage_idx:
            off_tok_stage_b = max(0.0, kv_tok_stage_b - draft_lin_b)
            off_fix_stage_b = max(0.0, fixed_stage_b - draft_fix_b)
        else:
            off_tok_stage_b = kv_tok_stage_b
            off_fix_stage_b = fixed_stage_b
        if kv_tok_stage_b > 0.0:
            has_linear_kv = True
            hbm_tok = avail_hbm_stage / kv_tok_stage_b
            off_tok = (
                (
                    kv_fit.offload_b_per_core / off_tok_stage_b
                    if off_tok_stage_b > 0.0
                    else math.inf
                )
                if kv_fit.offload_b_per_core > 0.0
                else 0.0
            )
            capacity_tokens = min(capacity_tokens, hbm_tok + off_tok)
        elif fixed_stage_b > 0.0:
            has_fixed_kv = True
            avail_no_fixed = max(0.0, kv_fit.hbm_limit_b - w_stage_b - stage_state)
            hbm_seqs = avail_no_fixed / fixed_stage_b
            off_seqs = (
                (
                    kv_fit.offload_b_per_core / off_fix_stage_b
                    if off_fix_stage_b > 0.0
                    else math.inf
                )
                if kv_fit.offload_b_per_core > 0.0
                else 0.0
            )
            capacity_seqs = min(capacity_seqs, hbm_seqs + off_seqs)
    working_set_tokens = max(0.0, kv_fit.kv_working_set_turns) * float(
        kv_fit.working_set_batch * kv_fit.ctx_full
    )
    if kv_fit.prefix_hit_rate > 0.0 and working_set_tokens > 0.0 and has_linear_kv:
        eff_hit_rate = kv_fit.prefix_hit_rate * min(
            1.0, capacity_tokens / max(1.0, working_set_tokens)
        )
    elif kv_fit.prefix_hit_rate > 0.0 and not has_linear_kv and has_fixed_kv:
        working_set_seqs = max(0.0, kv_fit.kv_working_set_turns) * float(
            max(0, kv_fit.working_set_batch)
        )
        eff_hit_rate = (
            kv_fit.prefix_hit_rate
            * min(1.0, capacity_seqs / max(1.0, working_set_seqs))
            if working_set_seqs > 0.0
            else kv_fit.prefix_hit_rate
        )
    else:
        eff_hit_rate = kv_fit.prefix_hit_rate
    return capacity_tokens, eff_hit_rate


def kv_capacity_and_hit_rate(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    resident_batch: int,
    kv_fit: KvFitInput,
    **options: Unpack[_KvCapacityOptions],
) -> tuple[float, float]:
    """Compute KV token capacity and clamped prefix cache hit rate."""
    chip = options.get("chip")
    if kv_fit.stage_memory_parts:
        return _stage_kv_capacity_and_hit_rate(
            geometry,
            dtypes,
            parallel,
            resident_batch,
            kv_fit,
            kv_fit.stage_memory_parts,
            chip=chip,
        )
    fixed_kv_per_seq_bytes = options.get("fixed_kv_per_seq_bytes")
    if kv_fit.state_per_seq_bytes is not None:
        state_bytes = float(max(0, resident_batch)) * max(
            0.0, kv_fit.state_per_seq_bytes
        )
    else:
        state_bytes = hbm_breakdown_per_core_bytes(
            geometry,
            dtypes,
            parallel,
            SeqKvLayout(
                resident_batch,
                0,
                physical_kv_layout=kv_fit.physical_kv_layout,
                include_mtp_kv=kv_fit.include_mtp_kv,
                host_table_residency=kv_fit.host_table_residency,
            ),
            chip=chip,
        ).state
    fixed_seq_bytes = max(
        0.0,
        kv_fit.fixed_kv_per_seq_bytes
        if fixed_kv_per_seq_bytes is None
        else fixed_kv_per_seq_bytes,
    )
    fixed_resident_bytes = float(max(0, resident_batch)) * fixed_seq_bytes
    available_hbm_bytes = max(
        0.0,
        kv_fit.hbm_limit_b - kv_fit.w_base_b - state_bytes - fixed_resident_bytes,
    )
    kv_bytes_per_tok = kv_fit.b_kv_phys_core
    draft = geometry.draft
    skip_draft_on_offload = (
        kv_fit.include_mtp_kv
        and kv_fit.offload_b_per_core > 0.0
        and draft is not None
        and draft.skip_draft_kv_on_offload
    )
    offload_tok_explicit = kv_fit.offload_kv_per_tok_bytes
    offload_fix_explicit = kv_fit.offload_fixed_kv_per_seq_bytes
    if (
        skip_draft_on_offload
        and draft is not None
        and (offload_tok_explicit is None or offload_fix_explicit is None)
    ):
        if parallel.pp > 1 and geometry.num_layers > 0:
            par1 = replace(parallel, pp=1)
            best_lin = 0.0
            best_fix = 0.0
            best_tot = -1.0
            ctx_scale = float(max(1, kv_fit.ctx_full))
            for start_layer, end_layer in balanced_pp_stage_ranges(
                geometry.num_layers, parallel.pp
            ):
                stage_geom = slice_geometry_layers(geometry, start_layer, end_layer)
                stage_lin, stage_fix = kv_bytes_per_core_parts(
                    stage_geom,
                    dtypes,
                    par1,
                    kv_fit.ctx_full,
                    physical=kv_fit.physical_kv_layout,
                    chip=chip,
                    include_mtp_kv=kv_fit.include_mtp_kv,
                    kv_offload_enabled=True,
                )
                stage_tot = stage_lin * ctx_scale + stage_fix
                if stage_tot > best_tot:
                    best_tot = stage_tot
                    best_lin = stage_lin
                    best_fix = stage_fix
            offload_tok_b = (
                max(0.0, offload_tok_explicit)
                if offload_tok_explicit is not None
                else best_lin
            )
            offload_seq_b = (
                max(0.0, offload_fix_explicit)
                if offload_fix_explicit is not None
                else best_fix
            )
        else:
            draft_geom = draft_layer_geometry(geometry)
            draft_lin_b, draft_fix_b = _kv_bytes_per_core_parts_cached(
                draft_geom,
                draft_kv_dtypes(geometry, dtypes),
                draft_parallel_for_geometry(draft_geom, parallel),
                (kv_fit.ctx_full, kv_fit.physical_kv_layout, False, False),
                chip,
            )
            offload_tok_b = (
                max(0.0, offload_tok_explicit)
                if offload_tok_explicit is not None
                else max(0.0, kv_bytes_per_tok - draft_lin_b)
            )
            offload_seq_b = (
                max(0.0, offload_fix_explicit)
                if offload_fix_explicit is not None
                else max(0.0, fixed_seq_bytes - draft_fix_b)
            )
    else:
        offload_tok_b = (
            max(0.0, offload_tok_explicit)
            if offload_tok_explicit is not None
            else kv_bytes_per_tok
        )
        offload_seq_b = (
            max(0.0, offload_fix_explicit)
            if offload_fix_explicit is not None
            else fixed_seq_bytes
        )
    if kv_bytes_per_tok > 0.0:
        offload_tokens = (
            kv_fit.offload_b_per_core / offload_tok_b
            if offload_tok_b > 0.0
            else (math.inf if kv_fit.offload_b_per_core > 0.0 else 0.0)
        )
        capacity_tokens = available_hbm_bytes / kv_bytes_per_tok + offload_tokens
    else:
        capacity_tokens = math.inf
    working_set_tokens = max(0.0, kv_fit.kv_working_set_turns) * float(
        kv_fit.working_set_batch * kv_fit.ctx_full
    )
    if (
        kv_fit.prefix_hit_rate > 0.0
        and working_set_tokens > 0.0
        and kv_bytes_per_tok > 0.0
    ):
        eff_hit_rate = kv_fit.prefix_hit_rate * min(
            1.0, capacity_tokens / max(1.0, working_set_tokens)
        )
    elif (
        kv_fit.prefix_hit_rate > 0.0
        and kv_bytes_per_tok <= 0.0
        and fixed_seq_bytes > 0.0
    ):
        working_set_seqs = max(0.0, kv_fit.kv_working_set_turns) * float(
            max(0, kv_fit.working_set_batch)
        )
        available_no_fixed_hbm = max(
            0.0, kv_fit.hbm_limit_b - kv_fit.w_base_b - state_bytes
        )
        offload_seqs = (
            kv_fit.offload_b_per_core / offload_seq_b
            if offload_seq_b > 0.0
            else (math.inf if kv_fit.offload_b_per_core > 0.0 else 0.0)
        )
        capacity_seqs = available_no_fixed_hbm / fixed_seq_bytes + offload_seqs
        eff_hit_rate = (
            kv_fit.prefix_hit_rate
            * min(1.0, capacity_seqs / max(1.0, working_set_seqs))
            if working_set_seqs > 0.0
            else kv_fit.prefix_hit_rate
        )
    else:
        eff_hit_rate = kv_fit.prefix_hit_rate
    return capacity_tokens, eff_hit_rate

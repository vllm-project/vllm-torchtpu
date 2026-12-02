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
"""Pipeline-parallel layer partitioning, stage KV sizing, and stage step floors."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Final, Literal, TypedDict, Unpack

from .collectives import CollectiveConfig, make
from .constants import ACTIVATION_BYTES_BF16, CAUSAL_MIDPOINT_HALF
from .geometry import HostTableResidency, layer_ffn_kinds, slice_geometry_layers
from .memory import (
    HbmBreakdown,
    SeqKvLayout,
    _compute_w_head,
    hbm_breakdown_per_core_bytes,
    kv_bytes_per_core_parts,
)
from .modules import ModuleCost, _ced_replay_shape, pass_costs
from .step import (
    FloorOptions,
    StepFloor,
    StepShape,
    combine_modules,
    prefill_draft_modules,
    step_floor,
)

if TYPE_CHECKING:
    from .chips import ChipSpec
    from .geometry import ModelGeometry
    from .modules import Dtypes, Parallel

_UNIFORM_TIE_TOL: Final[float] = 1e-6
_PP_PREFIX_CACHE_MAXSIZE: Final[int] = 4096
_PP_STAGE_FLOOR_CACHE_MAXSIZE: Final[int] = 8192


def _pp_handoff_mods(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    shape: StepShape,
) -> list[ModuleCost]:
    """Construct pipeline P2P handoff collective module directly from step shape."""
    if parallel.pp <= 1:
        return []
    decode_rows = shape.batch * shape.rows_per_seq
    raw_uncached = (
        shape.prefill_tokens
        * max(0.0, 1.0 - shape.prefix_hit_rate)
        / max(1, parallel.pcp)
    )
    eff_prefill = max(1, math.ceil(raw_uncached)) if shape.prefill_tokens > 0 else 0
    rows = decode_rows + eff_prefill
    eff_ranks = (
        parallel.ranks_per_chip
        if parallel.ranks_per_chip is not None
        else chip.cores_per_chip
    )
    p2p = make(
        "pp_p2p",
        "p2p",
        float(rows * geometry.hidden * geometry.hc_mult) * ACTIVATION_BYTES_BF16,
        parallel.pp,
        CollectiveConfig(algo=parallel.ar_algo, ranks_per_chip=eff_ranks),
    )
    return [
        ModuleCost(
            name="pp_p2p",
            hbm_bytes=0.0,
            fp8_flops=0.0,
            bf16_flops=0.0,
            collectives=(p2p,),
            unique_collectives=((p2p, 1),),
        )
    ]


def pp_microbatch_step_shape(
    base_shape: StepShape,
    pp: int,
    local_batch: int | None = None,
) -> tuple[StepShape, int, int]:
    """Build one pipeline-parallel microbatch StepShape.

    Returns ``(mb_shape, num_microbatches, micro_batch)`` with prefill tokens
    and effective prefix hit rate split across microbatches when
    ``base_shape.prefill_tokens > 0`` and ``num_microbatches > 1``.
    """
    batch = max(1, base_shape.batch if local_batch is None else local_batch)
    num_microbatches = min(max(1, pp), batch)
    micro_batch = math.ceil(batch / num_microbatches)
    if base_shape.prefill_tokens > 0 and num_microbatches > 1:
        cached_prior = float(base_shape.prefill_tokens) * base_shape.prefix_hit_rate
        total_new = float(base_shape.prefill_tokens) * max(
            0.0, 1.0 - base_shape.prefix_hit_rate
        )
        mb_new = total_new / float(num_microbatches)
        avg_prior_mb = cached_prior + CAUSAL_MIDPOINT_HALF * (total_new - mb_new)
        mb_span = avg_prior_mb + mb_new
        mb_shape = replace(
            base_shape,
            batch=micro_batch,
            prefill_tokens=max(1, round(mb_span)),
            prefix_hit_rate=(avg_prior_mb / mb_span if mb_span > 0.0 else 0.0),
        )
    else:
        mb_shape = replace(base_shape, batch=micro_batch)
    return (mb_shape, num_microbatches, micro_batch)


@dataclass(frozen=True, slots=True)
class PpStageOptions:
    """Options controlling stage feasibility and max layer count."""

    max_stage_layers: int | None = None
    include_mtp_kv: bool = False
    host_table_residency: HostTableResidency = "auto"
    kv_offload_enabled: bool = False


@dataclass(frozen=True, slots=True)
class _PpLayerPrefixes:
    """Prefix sums of per-layer memory footprints."""

    weights: list[float]
    kv: list[float]
    state: list[float]
    embed_b: float
    lm_b: float
    mtp_kv_b: float = 0.0
    mtp_state_b: float = 0.0


@dataclass(frozen=True, slots=True)
class _PpDpProblem:
    """DP state bounds and prefix sums for contiguous pipeline partitioning."""

    pp: int
    num_layers: int
    max_stage_layers: int | None
    prefixes: _PpLayerPrefixes


@dataclass(frozen=True, slots=True)
class _DpTables:
    """Dynamic programming cost and backpointer tables."""

    cost: list[list[float]]
    prev: list[list[int]]


type _LayerExtraKey = tuple[bool, bool, bool, tuple[tuple[bool, bool], ...], bool]
type _LayerAttrKey = tuple[
    str, str, tuple[bool, float], tuple[bool, str], bool, _LayerExtraKey
]


def stage_slice_geometry(
    geometry: ModelGeometry,
    start: int,
    end: int,
) -> ModelGeometry:
    """Build a contiguous stage sub-geometry covering layers ``[start, end)``."""
    return slice_geometry_layers(geometry, start, end)


def _layer_has_ple(
    geometry: ModelGeometry,
    ple_set: frozenset[int],
    layer_idx: int,
) -> bool:
    """Return True when layer ``layer_idx`` includes per-layer embedding."""
    if geometry.ple_dim <= 0:
        return False
    if not ple_set:
        return True
    return layer_idx in ple_set


def _layer_extra_key(
    geometry: ModelGeometry,
    layer_idx: int,
) -> _LayerExtraKey:
    """Return per-layer sparse, CED, host-table, and draft membership signature."""
    sparse = geometry.sparse_attn
    if sparse is not None:
        is_kv_source = layer_idx in sparse.kv_source_layer_ids
        is_index_source = layer_idx in sparse.index_source_layer_ids
        is_ced_post = sparse.ced_post_only or (0 < sparse.ced_boundary <= layer_idx)
    else:
        is_kv_source, is_index_source, is_ced_post = False, False, False
    host_table_mask = tuple(
        (
            (not spec.layer_ids) or (layer_idx in spec.layer_ids),
            bool(spec.layer_ids) and layer_idx == spec.layer_ids[0],
        )
        for spec in geometry.host_tables
    )
    is_last_draft = geometry.draft is not None and layer_idx == geometry.num_layers - 1
    return (is_kv_source, is_index_source, is_ced_post, host_table_mask, is_last_draft)


def _layer_attr_key(
    geometry: ModelGeometry,
    ffn_all: tuple[str, ...],
    ple_set: frozenset[int],
    layer_idx: int,
) -> _LayerAttrKey:
    """Extract orderable 6-field structural key for one model layer index."""
    layer_type = (
        geometry.layer_types[layer_idx]
        if layer_idx < len(geometry.layer_types)
        else "full_attention"
    )
    ffn_kind = ffn_all[layer_idx] if layer_idx < len(ffn_all) else "dense"
    compress_ratio = (
        geometry.compress_ratios[layer_idx]
        if layer_idx < len(geometry.compress_ratios)
        else None
    )
    indexer_type = (
        geometry.indexer_types[layer_idx]
        if layer_idx < len(geometry.indexer_types)
        else None
    )
    has_ple = _layer_has_ple(geometry, ple_set, layer_idx)
    return (
        layer_type,
        ffn_kind,
        (
            compress_ratio is not None,
            compress_ratio if compress_ratio is not None else 0.0,
        ),
        (indexer_type is not None, indexer_type if indexer_type is not None else ""),
        has_ple,
        _layer_extra_key(geometry, layer_idx),
    )


@lru_cache(maxsize=_PP_PREFIX_CACHE_MAXSIZE)
def _pp_layer_prefixes(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    par1: Parallel,
    layout: SeqKvLayout,
    *,
    chip: ChipSpec | None = None,
) -> _PpLayerPrefixes:
    """Compute prefix sums of weights, KV, state, and full-attention counts."""
    num_layers = geometry.num_layers
    tp = max(1, par1.tp)
    emb_single, lm_single = _compute_w_head(geometry, dtypes, tp)
    w_head_single = emb_single + lm_single
    last_stage_lm = emb_single if geometry.tie_word_embeddings else lm_single
    if geometry.mtp_layers > 0 and geometry.draft is None:
        bd_with_mtp = hbm_breakdown_per_core_bytes(
            geometry, dtypes, par1, layout, chip=chip
        )
        bd_no_mtp = hbm_breakdown_per_core_bytes(
            replace(geometry, mtp_layers=0), dtypes, par1, layout, chip=chip
        )
        w_mtp_total = max(0.0, bd_with_mtp.weights - bd_no_mtp.weights)
        kv_mtp_total = max(0.0, bd_with_mtp.kv - bd_no_mtp.kv)
        st_mtp_total = max(0.0, bd_with_mtp.state - bd_no_mtp.state)
    else:
        w_mtp_total = 0.0
        kv_mtp_total = 0.0
        st_mtp_total = 0.0

    ffn_all = layer_ffn_kinds(geometry)
    ple_set = frozenset(geometry.ple_layer_ids)
    layer_cache: dict[_LayerAttrKey, tuple[float, float, float]] = {}
    pref_w = [0.0] * (num_layers + 1)
    pref_kv = [0.0] * (num_layers + 1)
    pref_st = [0.0] * (num_layers + 1)
    for idx in range(num_layers):
        layer_key = _layer_attr_key(geometry, ffn_all, ple_set, idx)
        entry = layer_cache.get(layer_key)
        if entry is None:
            layer_geom = stage_slice_geometry(geometry, idx, idx + 1)
            layer_bd = hbm_breakdown_per_core_bytes(
                layer_geom, dtypes, par1, layout, chip=chip
            )
            entry = (
                max(0.0, layer_bd.weights - w_head_single),
                layer_bd.kv,
                layer_bd.state,
            )
            layer_cache[layer_key] = entry
        pref_w[idx + 1] = pref_w[idx] + entry[0]
        pref_kv[idx + 1] = pref_kv[idx] + entry[1]
        pref_st[idx + 1] = pref_st[idx] + entry[2]
    return _PpLayerPrefixes(
        weights=pref_w,
        kv=pref_kv,
        state=pref_st,
        embed_b=emb_single,
        lm_b=last_stage_lm + w_mtp_total,
        mtp_kv_b=kv_mtp_total,
        mtp_state_b=st_mtp_total,
    )


def _check_uniform_pp(
    uniform_part: tuple[int, ...],
    problem: _PpDpProblem,
    target_cost: float,
) -> bool:
    """Check if uniform layer partition is legal and cost-competitive."""
    pp = len(uniform_part)
    prefixes = problem.prefixes
    uniform_max = 0.0
    pos = 0
    for stage_idx, layer_count in enumerate(uniform_part):
        if (
            problem.max_stage_layers is not None
            and layer_count > problem.max_stage_layers
        ):
            return False
        end_idx = pos + layer_count
        extra_stage_bytes = (prefixes.embed_b if stage_idx == 0 else 0.0) + (
            (prefixes.lm_b + prefixes.mtp_kv_b + prefixes.mtp_state_b)
            if stage_idx == pp - 1
            else 0.0
        )
        uniform_max = max(
            uniform_max,
            (prefixes.weights[end_idx] - prefixes.weights[pos])
            + (prefixes.kv[end_idx] - prefixes.kv[pos])
            + (prefixes.state[end_idx] - prefixes.state[pos])
            + extra_stage_bytes,
        )
        pos = end_idx
    return uniform_max <= target_cost * (1.0 + _UNIFORM_TIE_TOL)


def _relax_stage_dp(
    stage_idx: int,
    extra: float,
    problem: _PpDpProblem,
    tables: _DpTables,
) -> None:
    """Relax DP transitions for one pipeline stage index."""
    inf = math.inf
    prefixes = problem.prefixes
    rem_stages = problem.pp - stage_idx
    for end_idx in range(stage_idx, problem.num_layers - rem_stages + 1):
        best_cost = inf
        best_start = -1
        min_start = (
            max(stage_idx - 1, end_idx - problem.max_stage_layers)
            if problem.max_stage_layers is not None
            else (stage_idx - 1)
        )
        for start_idx in range(min_start, end_idx):
            prev_cost = tables.cost[stage_idx - 1][start_idx]
            if prev_cost == inf:
                continue
            stage_cost = (
                (prefixes.weights[end_idx] - prefixes.weights[start_idx])
                + (prefixes.kv[end_idx] - prefixes.kv[start_idx])
                + (prefixes.state[end_idx] - prefixes.state[start_idx])
                + extra
            )
            cand_cost = max(prev_cost, stage_cost)
            if cand_cost < best_cost:
                best_cost = cand_cost
                best_start = start_idx
        tables.cost[stage_idx][end_idx] = best_cost
        tables.prev[stage_idx][end_idx] = best_start


def _dp_solve_pp(problem: _PpDpProblem) -> tuple[tuple[int, ...], bool]:
    """Solve DP partitioning for contiguous pipeline stages."""
    if problem.pp > problem.num_layers:
        return ((), False)
    inf = math.inf
    tables = _DpTables(
        cost=[[inf] * (problem.num_layers + 1) for _ in range(problem.pp + 1)],
        prev=[[-1] * (problem.num_layers + 1) for _ in range(problem.pp + 1)],
    )
    tables.cost[0][0] = 0.0

    for stage_idx in range(1, problem.pp + 1):
        extra = (problem.prefixes.embed_b if stage_idx == 1 else 0.0) + (
            (
                problem.prefixes.lm_b
                + problem.prefixes.mtp_kv_b
                + problem.prefixes.mtp_state_b
            )
            if stage_idx == problem.pp
            else 0.0
        )
        _relax_stage_dp(stage_idx, extra, problem, tables)

    if tables.prev[problem.pp][problem.num_layers] < 0:
        return ((), False)

    reversed_counts: list[int] = []
    curr_layer = problem.num_layers
    for stage_idx in range(problem.pp, 0, -1):
        prev_layer = tables.prev[stage_idx][curr_layer]
        reversed_counts.append(curr_layer - prev_layer)
        curr_layer = prev_layer
    partition = tuple(reversed(reversed_counts))

    if problem.num_layers % problem.pp == 0:
        uniform_part = (problem.num_layers // problem.pp,) * problem.pp
        if _check_uniform_pp(
            uniform_part, problem, tables.cost[problem.pp][problem.num_layers]
        ):
            partition = uniform_part
    return (partition, True)


def _pp_part_stage_breakdowns(
    partition: tuple[int, ...],
    prefixes: _PpLayerPrefixes,
    pp: int,
) -> tuple[HbmBreakdown, ...]:
    """Calculate per-stage HBM breakdowns along a contiguous PP partition."""
    stages: list[HbmBreakdown] = []
    pos = 0
    for stage_idx, layer_count in enumerate(partition):
        end_idx = pos + layer_count
        extra_weight_b = (prefixes.embed_b if stage_idx == 0 else 0.0) + (
            prefixes.lm_b if stage_idx == pp - 1 else 0.0
        )
        stage_weights_b = (
            prefixes.weights[end_idx] - prefixes.weights[pos]
        ) + extra_weight_b
        stage_kv_b = (prefixes.kv[end_idx] - prefixes.kv[pos]) + (
            prefixes.mtp_kv_b if stage_idx == pp - 1 else 0.0
        )
        stage_state_b = (prefixes.state[end_idx] - prefixes.state[pos]) + (
            prefixes.mtp_state_b if stage_idx == pp - 1 else 0.0
        )
        stages.append(
            HbmBreakdown(
                weights=stage_weights_b,
                kv=stage_kv_b,
                state=stage_state_b,
                total=stage_weights_b + stage_kv_b + stage_state_b,
            )
        )
        pos = end_idx
    return tuple(stages)


def _pp_part_breakdown(
    partition: tuple[int, ...],
    prefixes: _PpLayerPrefixes,
    pp: int,
) -> tuple[HbmBreakdown, float]:
    """Calculate the peak stage HBM breakdown and last-stage footprint."""
    stages = _pp_part_stage_breakdowns(partition, prefixes, pp)
    best_bd = max(stages, key=lambda bd: bd.total)
    return (best_bd, stages[-1].total)


class _PpBreakdownsKwargs(TypedDict, total=False):
    """Optional keyword arguments for ``pp_stage_breakdowns``."""

    options: PpStageOptions | None
    chip: ChipSpec | None


def pp_stage_breakdowns(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    workload: tuple[int, int] = (0, 1),
    **kwargs: Unpack[_PpBreakdownsKwargs],
) -> tuple[tuple[int, ...], HbmBreakdown, float, bool]:
    """Dynamic-programming contiguous PP layer partition and HBM breakdown."""
    context, seqs_per_dp = workload
    opts = kwargs.get("options") or PpStageOptions()
    chip = kwargs.get("chip")
    pp = max(1, parallel.pp)
    num_layers = geometry.num_layers
    layout = SeqKvLayout(
        seqs_per_dp=seqs_per_dp,
        context=context,
        include_mtp_kv=opts.include_mtp_kv,
        host_table_residency=opts.host_table_residency,
        kv_offload_enabled=opts.kv_offload_enabled,
    )
    if pp <= 1 or num_layers <= 0:
        breakdown = hbm_breakdown_per_core_bytes(
            geometry, dtypes, parallel, layout, chip=chip
        )
        return ((num_layers,), breakdown, breakdown.total, True)
    if pp > num_layers:
        return ((), HbmBreakdown(0.0, 0.0, 0.0, 0.0), 0.0, False)
    par1 = replace(parallel, pp=1)
    prefixes = _pp_layer_prefixes(geometry, dtypes, par1, layout, chip=chip)
    problem = _PpDpProblem(
        pp=pp,
        num_layers=num_layers,
        max_stage_layers=opts.max_stage_layers,
        prefixes=prefixes,
    )
    partition, feasible = _dp_solve_pp(problem)
    if not feasible or not partition:
        return ((), HbmBreakdown(0.0, 0.0, 0.0, 0.0), 0.0, False)
    best_bd, last_stage_total_b = _pp_part_breakdown(partition, prefixes, pp)
    return (partition, best_bd, last_stage_total_b, True)


def pp_stage_per_stage_breakdowns(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    workload: tuple[int, int],
    pp_part: tuple[int, ...] | None,
    **kwargs: Unpack[_PpBreakdownsKwargs],
) -> tuple[HbmBreakdown, ...]:
    """Return per-stage HBM breakdowns for a contiguous PP layer partition."""
    context, seqs_per_dp = workload
    opts = kwargs.get("options") or PpStageOptions()
    chip = kwargs.get("chip")
    pp = max(1, parallel.pp)
    layout = SeqKvLayout(
        seqs_per_dp=seqs_per_dp,
        context=context,
        include_mtp_kv=opts.include_mtp_kv,
        host_table_residency=opts.host_table_residency,
        kv_offload_enabled=opts.kv_offload_enabled,
    )
    if pp <= 1 or pp_part is None or len(pp_part) <= 1:
        return (
            hbm_breakdown_per_core_bytes(geometry, dtypes, parallel, layout, chip=chip),
        )
    par1 = replace(parallel, pp=1)
    prefixes = _pp_layer_prefixes(geometry, dtypes, par1, layout, chip=chip)
    return _pp_part_stage_breakdowns(pp_part, prefixes, pp)


def pp_stage_breakdown_for_partition(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    workload: tuple[int, int],
    pp_part: tuple[int, ...] | None,
    **kwargs: Unpack[_PpBreakdownsKwargs],
) -> HbmBreakdown:
    """Return peak per-stage HBM breakdown for a fixed contiguous PP partition."""
    stages = pp_stage_per_stage_breakdowns(
        geometry, dtypes, parallel, workload, pp_part, **kwargs
    )
    return max(stages, key=lambda bd: bd.total)


class _PpStageKvKwargs(TypedDict, total=False):
    """Optional keyword arguments for ``pp_stage_kv_parts``."""

    chip: ChipSpec | None
    include_mtp_kv: bool
    kv_offload_enabled: bool


def pp_stage_kv_parts(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    stage_workload: tuple[tuple[int, ...], int],
    **kwargs: Unpack[_PpStageKvKwargs],
) -> tuple[float, float]:
    """Return max-KV-stage (linear_kv_per_token_bytes, fixed_window_kv_bytes)."""
    chip = kwargs.get("chip")
    include_mtp_kv = kwargs.get("include_mtp_kv", False)
    kv_offload_enabled = kwargs.get("kv_offload_enabled", False)
    pp_part, ctx_tokens = stage_workload
    par1 = replace(parallel, pp=1)
    ctx_scale = float(max(1, ctx_tokens))
    n_stages = len(pp_part)
    best_pair = (0.0, 0.0)
    best_total = -1.0
    pos = 0
    for stage_idx, layer_count in enumerate(pp_part):
        end_idx = pos + layer_count
        stage_geom = stage_slice_geometry(geometry, pos, end_idx)
        if (
            include_mtp_kv
            and stage_idx == n_stages - 1
            and geometry.draft is None
            and geometry.mtp_layers > 0
        ):
            stage_geom = replace(stage_geom, mtp_layers=geometry.mtp_layers)
        lin_b, fix_b = kv_bytes_per_core_parts(
            stage_geom,
            dtypes,
            par1,
            ctx_tokens,
            include_mtp_kv=include_mtp_kv,
            chip=chip,
            kv_offload_enabled=kv_offload_enabled,
        )
        stage_tot = lin_b * ctx_scale + fix_b
        if stage_tot > best_total:
            best_total = stage_tot
            best_pair = (lin_b, fix_b)
        pos = end_idx
    return best_pair


def _stage_layer_signature(
    geometry: ModelGeometry,
    ffn_all: tuple[str, ...],
    ple_set: frozenset[int],
    pos: int,
    end_idx: int,
) -> tuple[object, ...]:
    """Build order-independent per-layer 6-tuple multiset key for stage caching."""
    layer_count = end_idx - pos
    per_layer = [
        _layer_attr_key(geometry, ffn_all, ple_set, idx) for idx in range(pos, end_idx)
    ]
    return (layer_count, tuple(sorted(Counter(per_layer).items())))


def _merge_stage_floors(
    stage_floors: list[StepFloor],
    *,
    reduce: Literal["max", "sum"] = "max",
) -> StepFloor:
    """Reduce per-stage StepFloor list to bottleneck (max) or serial (sum) metrics."""
    peak_floor = max(
        stage_floors,
        key=lambda floor_result: (
            floor_result.hard_floor_s,
            floor_result.serial_estimate_s,
        ),
    )
    peak = max(
        stage_floors,
        key=lambda floor_result: (
            floor_result.serial_estimate_s,
            floor_result.hard_floor_s,
        ),
    )
    agg = sum if reduce == "sum" else max
    return replace(
        peak,
        binding=peak_floor.binding,
        hbm_s=agg(floor_result.hbm_s for floor_result in stage_floors),
        matmul_s=agg(floor_result.matmul_s for floor_result in stage_floors),
        vector_s=agg(floor_result.vector_s for floor_result in stage_floors),
        ici_s=agg(floor_result.ici_s for floor_result in stage_floors),
        chain_s=agg(floor_result.chain_s for floor_result in stage_floors),
        latency_assumed_s=agg(
            floor_result.latency_assumed_s for floor_result in stage_floors
        ),
        hbm_bound_s=agg(floor_result.hbm_bound_s for floor_result in stage_floors),
        matmul_bound_s=agg(
            floor_result.matmul_bound_s for floor_result in stage_floors
        ),
        vector_bound_s=agg(
            floor_result.vector_bound_s for floor_result in stage_floors
        ),
        coll_bound_s=agg(floor_result.coll_bound_s for floor_result in stage_floors),
        hard_floor_s=agg(floor_result.hard_floor_s for floor_result in stage_floors),
        envelope_floor_s=agg(
            floor_result.envelope_floor_s for floor_result in stage_floors
        ),
        serial_estimate_s=agg(
            floor_result.serial_estimate_s for floor_result in stage_floors
        ),
        pcie_s=agg(floor_result.pcie_s for floor_result in stage_floors),
    )


def _stage_handoff_shape(
    stage_geom: ModelGeometry,
    shape: StepShape,
) -> StepShape:
    """Return the post-stage step shape used to size inter-stage P2P transfers."""
    sparse = stage_geom.sparse_attn
    if (
        shape.execution == "ced"
        and sparse is not None
        and shape.prefill_tokens > 0
        and stage_geom.sliding_window > 0
        and (
            sparse.ced_post_only or sparse.ced_handoff_at_end or sparse.ced_boundary > 0
        )
    ):
        return _ced_replay_shape(stage_geom, shape)
    return shape


class _ScalePpFloorKwargs(TypedDict, total=False):
    """Optional keyword arguments for ``scale_pp_stage_floor``."""

    reduce: Literal["max", "sum"]


@lru_cache(maxsize=_PP_STAGE_FLOOR_CACHE_MAXSIZE)
def scale_pp_stage_floor(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    workload: tuple[StepShape, FloorOptions],
    pp_part: tuple[int, ...] | None,
    **kwargs: Unpack[_ScalePpFloorKwargs],
) -> StepFloor:
    """Evaluate exact per-stage step floors across a contiguous PP layer partition."""
    reduce = kwargs.get("reduce", "max")
    shape, options = workload
    if pp_part is None:
        return step_floor(geometry, chip, parallel, shape, options)
    if (
        len(pp_part) != parallel.pp
        or sum(pp_part) != geometry.num_layers
        or any(layer_count <= 0 for layer_count in pp_part)
    ):
        msg = (
            f"Invalid pp_part {pp_part} for num_layers={geometry.num_layers}, "
            f"pp={parallel.pp}"
        )
        raise ValueError(msg)
    if parallel.pp <= 1:
        return step_floor(geometry, chip, parallel, shape, options)
    return _scale_pp_stage_floor_cached(
        (geometry, chip, parallel), (shape, options), pp_part, reduce
    )


@lru_cache(maxsize=_PP_STAGE_FLOOR_CACHE_MAXSIZE)
def _scale_pp_stage_floor_cached(
    arch: tuple[ModelGeometry, ChipSpec, Parallel],
    workload: tuple[StepShape, FloorOptions],
    pp_part: tuple[int, ...],
    reduce: Literal["max", "sum"],
) -> StepFloor:
    """Memoized contiguous PP stage-floor reduction keyed by frozen workload."""
    geometry, chip, parallel = arch
    shape, options = workload
    fp8_ratio = chip.fp8_flops / chip.bf16_flops if chip.fp8_flops > 0.0 else 0.0
    par_stage = replace(parallel, pp=1)
    n_stages = len(pp_part)
    ffn_all = layer_ffn_kinds(geometry)
    ple_set = frozenset(geometry.ple_layer_ids)
    stage_floors: list[StepFloor] = []
    seen_stages: dict[tuple[bool, bool, tuple[object, ...]], StepFloor] = {}
    seen_mods: dict[
        tuple[object, ...], tuple[ModelGeometry, tuple[ModuleCost, ...]]
    ] = {}
    pos = 0
    for stage_idx, layer_count in enumerate(pp_part):
        end_idx = pos + layer_count
        is_first = stage_idx == 0
        is_last = stage_idx == n_stages - 1
        layer_sig = _stage_layer_signature(geometry, ffn_all, ple_set, pos, end_idx)
        stage_sig = (is_first, is_last, layer_sig)
        stage_sf = seen_stages.get(stage_sig)
        if stage_sf is None:
            cached = seen_mods.get(layer_sig)
            if cached is None:
                stage_geom = stage_slice_geometry(geometry, pos, end_idx)
                mods = pass_costs(
                    stage_geom,
                    par_stage,
                    shape,
                    options.dtypes,
                    mxu_m_tile=chip.mxu_m_tile,
                    mxu_lhs_rows_bf16=chip.mxu_lhs_rows_bf16,
                    mxu_lhs_rows_fp8=chip.mxu_lhs_rows_fp8,
                    activation_model=options.activation_model,
                    fp8_to_bf16_ratio=fp8_ratio,
                    chip=chip,
                )
                seen_mods[layer_sig] = (stage_geom, mods)
            else:
                stage_geom, mods = cached
            filtered = [
                module
                for module in mods
                if (module.name != "embed" or is_first)
                and (module.name != "lm_head" or is_last)
            ]
            if is_last:
                filtered.extend(
                    prefill_draft_modules(geometry, chip, parallel, shape, options)
                )
            else:
                handoff_shape = _stage_handoff_shape(stage_geom, shape)
                filtered.extend(
                    _pp_handoff_mods(stage_geom, chip, parallel, handoff_shape)
                )
            stage_sf = combine_modules(
                tuple(filtered),
                chip,
                options.collective_latency_s,
                topology=options.topology,
                parallel=parallel,
            )
            seen_stages[stage_sig] = stage_sf
        stage_floors.append(stage_sf)
        pos = end_idx
    return _merge_stage_floors(stage_floors, reduce=reduce)

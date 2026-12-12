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

from .collectives import CollectiveConfig, LinkCutLoad, make
from .constants import ACTIVATION_BYTES_BF16, CAUSAL_MIDPOINT_HALF
from .geometry import (
    HostTableResidency,
    balanced_pp_stage_ranges,
    layer_ffn_kinds,
    slice_geometry_layers,
)
from .memory import (
    HbmBreakdown,
    SeqKvLayout,
    _compute_w_hc_mixer,
    _compute_w_head,
    hbm_breakdown_per_core_bytes,
    kv_bytes_per_core_parts,
)
from .modules import ModuleCost, _ced_replay_shape, pass_costs
from .step import (
    FloorOptions,
    SpecShape,
    StepFloor,
    StepShape,
    build_spec_draft_modules,
    combine_modules,
    prefill_draft_modules,
    spec_cycle_floor,
    step_floor,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from .chips import ChipSpec
    from .geometry import ModelGeometry
    from .modules import Dtypes, Parallel

_UNIFORM_TIE_TOL: Final[float] = 1e-6
_PP_PREFIX_CACHE_MAXSIZE: Final[int] = 4096
_PP_STAGE_FLOOR_CACHE_MAXSIZE: Final[int] = 131072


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


def binding_of_largest(*terms: tuple[float, str]) -> str:
    """Return the binding label of the largest timed term (first on ties).

    Args:
        *terms: ``(seconds, binding)`` pairs that are summed or compared.

    Returns:
        The binding of the term with the largest time.
    """
    return max(terms, key=lambda term: term[0])[1]


def split_rows_evenly(rows: int, bins: int) -> tuple[tuple[int, int], ...]:
    """Split rows across bins as evenly as possible.

    Args:
        rows: Number of rows to place (non-negative).
        bins: Number of bins (at least 1).

    Returns:
        ``(rows_per_bin, bin_count)`` buckets with non-zero counts, ascending rows.
    """
    base_rows, extra_bins = divmod(max(0, rows), max(1, bins))
    buckets = ((base_rows, max(1, bins) - extra_bins), (base_rows + 1, extra_bins))
    return tuple(bucket for bucket in buckets if bucket[1] > 0)


def pp_microbatch_plan(
    batch: int,
    pp: int,
    *,
    fill_all_stages: bool = False,
) -> tuple[tuple[int, int], ...]:
    """Split one step's decode rows into pipeline-parallel microbatches.

    A decode-only step uses ``min(pp, batch)`` microbatches. A step that also
    carries prefill tokens uses ``pp`` microbatches (``fill_all_stages``): the
    prefill chunk is cut into ``pp`` sequential sub-chunks that pipeline through
    the stages regardless of how many decode rows ride along, so some
    microbatches may carry zero decode rows.

    Args:
        batch: Decode rows in the step.
        pp: Pipeline stages.
        fill_all_stages: Whether to use ``pp`` microbatches even when
            ``batch < pp``.

    Returns:
        ``(rows_per_microbatch, microbatch_count)`` buckets, ascending rows.
    """
    stages = max(1, pp)
    microbatches = stages if fill_all_stages else min(stages, max(1, batch))
    return split_rows_evenly(batch, microbatches)


def pp_microbatch_shape(
    base_shape: StepShape,
    rows: int,
    microbatches: int,
) -> StepShape:
    """Build one PP microbatch shape carrying ``rows`` decode rows.

    Prefill tokens are split evenly across ``microbatches`` sequential
    sub-chunks; each sub-chunk attends to the cached prefix plus, on average,
    half of the earlier sub-chunks.

    Args:
        base_shape: Whole-step shape.
        rows: Decode rows in this microbatch.
        microbatches: Number of microbatches in the step.

    Returns:
        The microbatch step shape.
    """
    if base_shape.prefill_tokens <= 0 or microbatches <= 1:
        return replace(base_shape, batch=rows)
    cached_prior = float(base_shape.prefill_tokens) * base_shape.prefix_hit_rate
    total_new = float(base_shape.prefill_tokens) * max(
        0.0, 1.0 - base_shape.prefix_hit_rate
    )
    mb_new = total_new / float(microbatches)
    avg_prior_mb = cached_prior + CAUSAL_MIDPOINT_HALF * (total_new - mb_new)
    mb_span = avg_prior_mb + mb_new
    return replace(
        base_shape,
        batch=rows,
        prefill_tokens=max(1, round(mb_span)),
        prefix_hit_rate=(avg_prior_mb / mb_span if mb_span > 0.0 else 0.0),
    )


def pp_cycle_serial(
    plan: tuple[tuple[int, int], ...],
    pp: int,
    stage_floor: Callable[[int], StepFloor],
    full_floor: Callable[[int], StepFloor],
) -> tuple[float, str]:
    """Price one PP cycle from a microbatch plan.

    Every stage processes every microbatch once per cycle. With fewer
    microbatches than stages, one microbatch's traversal of the whole model
    bounds the cycle.

    Args:
        plan: ``(rows, count)`` buckets from ``pp_microbatch_plan``.
        pp: Pipeline stages.
        stage_floor: Floor of one stage for a microbatch with the given rows.
        full_floor: Floor of the whole model (PP 1) for one such microbatch.

    Returns:
        ``(serial_cycle_s, binding)`` where the binding belongs to the term
        that sets the returned time.
    """
    bucket_floors = tuple((count, stage_floor(rows)) for rows, count in plan)
    terms = tuple(
        (float(count) * floor.serial_estimate_s, floor.binding)
        for count, floor in bucket_floors
    )
    cycle_s = sum(term_s for term_s, _ in terms)
    if sum(count for _, count in plan) < pp:
        traversal = full_floor(max(rows for rows, _ in plan))
        if traversal.serial_estimate_s > cycle_s:
            return traversal.serial_estimate_s, traversal.binding
    return cycle_s, binding_of_largest(*terms)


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


@lru_cache(maxsize=8192)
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
            (layer_idx == min(spec.layer_ids)) if spec.layer_ids else (layer_idx == 0),
        )
        for spec in geometry.host_tables
    )
    is_last_draft = (
        geometry.draft is not None or geometry.mtp_layers > 0
    ) and layer_idx == geometry.num_layers - 1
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
    w_hc_mixer = _compute_w_hc_mixer(geometry, dtypes, tp)
    w_head_single = emb_single + lm_single + w_hc_mixer
    last_stage_lm = emb_single if geometry.tie_word_embeddings else lm_single
    # Final-layer slice_geometry_layers carries both draft and mtp_layers directly.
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
        lm_b=last_stage_lm + w_mtp_total + w_hc_mixer,
        mtp_kv_b=kv_mtp_total,
        mtp_state_b=st_mtp_total,
    )


def _stage_prefix_bytes(
    prefixes: _PpLayerPrefixes,
    start_idx: int,
    end_idx: int,
    extra_bytes: float = 0.0,
) -> float:
    """Return total weight, KV, and state bytes for layer range [start_idx, end_idx)."""
    return (
        (prefixes.weights[end_idx] - prefixes.weights[start_idx])
        + (prefixes.kv[end_idx] - prefixes.kv[start_idx])
        + (prefixes.state[end_idx] - prefixes.state[start_idx])
        + extra_bytes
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
            _stage_prefix_bytes(prefixes, pos, end_idx, extra_stage_bytes),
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
            cand_cost = max(
                prev_cost,
                _stage_prefix_bytes(prefixes, start_idx, end_idx, extra),
            )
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
    host_table_residency: HostTableResidency


def _stage_slice_kv_parts(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    par1: Parallel,
    pp_part: tuple[int, ...],
    stage_ctx: tuple[int, bool, ChipSpec | None, bool],
) -> list[tuple[float, float]]:
    """Compute per-stage (linear_kv_per_token_bytes, fixed_window_kv_bytes)."""
    ctx_tokens, include_mtp_kv, chip, kv_offload_enabled = stage_ctx
    rows: list[tuple[float, float]] = []
    pos = 0
    for layer_count in pp_part:
        end_idx = pos + layer_count
        stage_geom = stage_slice_geometry(geometry, pos, end_idx)
        rows.append(
            kv_bytes_per_core_parts(
                stage_geom,
                dtypes,
                par1,
                ctx_tokens,
                include_mtp_kv=include_mtp_kv,
                chip=chip,
                kv_offload_enabled=kv_offload_enabled,
            )
        )
        pos = end_idx
    return rows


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
    ctx_scale = float(max(1, ctx_tokens))
    stage_pairs = _stage_slice_kv_parts(
        geometry,
        dtypes,
        replace(parallel, pp=1),
        pp_part,
        (ctx_tokens, include_mtp_kv, chip, kv_offload_enabled),
    )
    if not stage_pairs:
        return (0.0, 0.0)
    return max(stage_pairs, key=lambda pair: pair[0] * ctx_scale + pair[1])


@lru_cache(maxsize=_PP_PREFIX_CACHE_MAXSIZE)
def _pp_stage_memory_parts_cached(
    arch_spec: tuple[ModelGeometry, Dtypes, Parallel, ChipSpec | None],
    stage_spec: tuple[tuple[int, ...], int, bool, HostTableResidency],
) -> tuple[tuple[float, float, float, float], ...]:
    """Return cached per-stage (weights_b, state_per_seq_b, kv_tok_b, fixed_seq_b)."""
    geometry, dtypes, parallel, chip = arch_spec
    pp_part, ctx_tokens, include_mtp_kv, host_table_residency = stage_spec
    per_stage = pp_stage_per_stage_breakdowns(
        geometry,
        dtypes,
        parallel,
        (ctx_tokens, 1),
        pp_part,
        options=PpStageOptions(
            include_mtp_kv=include_mtp_kv,
            host_table_residency=host_table_residency,
        ),
        chip=chip,
    )
    stage_pairs = _stage_slice_kv_parts(
        geometry,
        dtypes,
        replace(parallel, pp=1),
        pp_part,
        (ctx_tokens, include_mtp_kv, chip, False),
    )
    return tuple(
        (stage_bd.weights, stage_bd.state, lin_b, fix_b)
        for stage_bd, (lin_b, fix_b) in zip(per_stage, stage_pairs, strict=True)
    )


def pp_stage_memory_parts(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    stage_workload: tuple[tuple[int, ...], int],
    **kwargs: Unpack[_PpStageKvKwargs],
) -> tuple[tuple[float, float, float, float], ...]:
    """Return per-stage (weights_b, state_per_seq_b, kv_per_tok_b, fixed_kv_b)."""
    pp_part, ctx_tokens = stage_workload
    return _pp_stage_memory_parts_cached(
        (geometry, dtypes, parallel, kwargs.get("chip")),
        (
            pp_part,
            ctx_tokens,
            kwargs.get("include_mtp_kv", False),
            kwargs.get("host_table_residency", "auto"),
        ),
    )


@lru_cache(maxsize=256)
def _geom_layer_attr_keys(geometry: ModelGeometry) -> tuple[_LayerAttrKey, ...]:
    """Precompute structural per-layer 6-tuple keys once per ModelGeometry."""
    ffn_all = layer_ffn_kinds(geometry)
    ple_set = frozenset(geometry.ple_layer_ids)
    return tuple(
        _layer_attr_key(geometry, ffn_all, ple_set, idx)
        for idx in range(geometry.num_layers)
    )


def _stage_layer_signature(
    geometry: ModelGeometry,
    pos: int,
    end_idx: int,
) -> tuple[object, ...]:
    """Build order-independent per-layer 6-tuple multiset key for stage caching."""
    layer_count = end_idx - pos
    per_layer = _geom_layer_attr_keys(geometry)[pos:end_idx]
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
    if reduce == "max":
        peak_coll = max(
            stage_floors,
            key=lambda floor_result: (floor_result.coll_bound_s, floor_result.ici_s),
        )
        return replace(
            peak,
            binding=peak_floor.binding,
            hbm_s=max(peak.hbm_s, peak_floor.hbm_s),
            matmul_s=max(peak.matmul_s, peak_floor.matmul_s),
            vector_s=max(peak.vector_s, peak_floor.vector_s),
            ici_s=max(floor_result.ici_s for floor_result in stage_floors),
            chain_s=max(floor_result.chain_s for floor_result in stage_floors),
            latency_assumed_s=max(
                floor_result.latency_assumed_s for floor_result in stage_floors
            ),
            hbm_bound_s=peak_floor.hbm_bound_s,
            matmul_bound_s=peak_floor.matmul_bound_s,
            vector_bound_s=peak_floor.vector_bound_s,
            coll_bound_s=peak_coll.coll_bound_s,
            hard_floor_s=peak_floor.hard_floor_s,
            envelope_floor_s=max(
                floor_result.envelope_floor_s for floor_result in stage_floors
            ),
            link_load=peak_coll.link_load,
            pcie_s=max(floor_result.pcie_s for floor_result in stage_floors),
        )
    sum_hbm_b = sum(floor_result.hbm_bound_s for floor_result in stage_floors)
    sum_mm_b = sum(floor_result.matmul_bound_s for floor_result in stage_floors)
    sum_vec_b = sum(floor_result.vector_bound_s for floor_result in stage_floors)
    sum_coll_b = sum(floor_result.coll_bound_s for floor_result in stage_floors)
    # Sequential PP stages execute across data-dependency barriers, so
    # hard_floor_s = sum(stage.hard_floor_s) >= resource_bound_s and
    # coll_bound_s = sum(stage.coll_bound_s) >= eval_link_subset_bound_s(link_load).
    # Attribute binding to the resource carrying the largest sum of stage floors.
    binding_order = ("hbm", "matmul", "vector", "pcie", "chain", "ici")
    by_binding: dict[str, float] = {}
    for floor_result in stage_floors:
        by_binding[floor_result.binding] = (
            by_binding.get(floor_result.binding, 0.0) + floor_result.hard_floor_s
        )
    sum_binding = max(
        by_binding,
        key=lambda label: (
            by_binding[label],
            -(
                binding_order.index(label)
                if label in binding_order
                else len(binding_order)
            ),
        ),
    )
    total_link_load = LinkCutLoad()
    for floor_result in stage_floors:
        total_link_load = total_link_load.add(floor_result.link_load)
    return replace(
        peak,
        modules=tuple(
            mod for floor_result in stage_floors for mod in floor_result.modules
        ),
        binding=sum_binding,
        hbm_s=sum(floor_result.hbm_s for floor_result in stage_floors),
        matmul_s=sum(floor_result.matmul_s for floor_result in stage_floors),
        vector_s=sum(floor_result.vector_s for floor_result in stage_floors),
        ici_s=sum(floor_result.ici_s for floor_result in stage_floors),
        chain_s=sum(floor_result.chain_s for floor_result in stage_floors),
        latency_assumed_s=sum(
            floor_result.latency_assumed_s for floor_result in stage_floors
        ),
        hbm_bound_s=sum_hbm_b,
        matmul_bound_s=sum_mm_b,
        vector_bound_s=sum_vec_b,
        coll_bound_s=sum_coll_b,
        hard_floor_s=sum(floor_result.hard_floor_s for floor_result in stage_floors),
        envelope_floor_s=sum(
            floor_result.envelope_floor_s for floor_result in stage_floors
        ),
        serial_estimate_s=sum(
            floor_result.serial_estimate_s for floor_result in stage_floors
        ),
        link_load=total_link_load,
        pcie_s=sum(floor_result.pcie_s for floor_result in stage_floors),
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


def balanced_pp_partition(num_layers: int, pp: int) -> tuple[int, ...]:
    """Return balanced layer counts across ``min(pp, num_layers)`` pipeline stages."""
    return tuple(end - start for start, end in balanced_pp_stage_ranges(num_layers, pp))


class _ScalePpFloorKwargs(TypedDict, total=False):
    """Optional keyword arguments for :func:`scale_pp_stage_floor`.

    ``reduce="max"`` yields steady-state pipeline bottleneck metrics, while
    ``reduce="sum"`` concatenates stage modules and sums bounds sequentially.
    """

    reduce: Literal["max", "sum"]
    spec_k: int


def scale_pp_stage_floor(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    workload: tuple[StepShape, FloorOptions],
    pp_part: tuple[int, ...] | None,
    **kwargs: Unpack[_ScalePpFloorKwargs],
) -> StepFloor:
    """Evaluate exact per-stage step floors across a contiguous PP layer partition.

    Uses ``reduce="max"`` for steady-state bottleneck metrics or ``reduce="sum"``
    to sum per-stage bounds sequentially across stages.
    """
    reduce = kwargs.get("reduce", "max")
    spec_k = max(0, kwargs.get("spec_k", 0))
    shape, options = workload
    if pp_part is None:
        if spec_k > 0:
            return spec_cycle_floor(
                geometry,
                chip,
                parallel,
                SpecShape(
                    batch=shape.batch,
                    context=shape.context,
                    spec_k=spec_k,
                    shared_prefix_tokens=shape.shared_prefix_tokens,
                    execution=shape.execution,
                    host_table_residency=shape.host_table_residency,
                ),
                options,
            )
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
        if spec_k > 0:
            return spec_cycle_floor(
                geometry,
                chip,
                parallel,
                SpecShape(
                    batch=shape.batch,
                    context=shape.context,
                    spec_k=spec_k,
                    shared_prefix_tokens=shape.shared_prefix_tokens,
                    execution=shape.execution,
                    host_table_residency=shape.host_table_residency,
                ),
                options,
            )
        return step_floor(geometry, chip, parallel, shape, options)
    eff_shape = (
        replace(shape, rows_per_seq=spec_k + 1, state_writes=1) if spec_k > 0 else shape
    )
    return _scale_pp_stage_floor_cached(
        (geometry, chip, parallel), (eff_shape, options), pp_part, reduce, spec_k
    )


@lru_cache(maxsize=_PP_STAGE_FLOOR_CACHE_MAXSIZE)
def _cached_single_stage(
    stage_arch: tuple[ModelGeometry, ChipSpec, Parallel, Parallel],
    workload: tuple[StepShape, FloorOptions],
    stage_flags: tuple[bool, bool, float],
    draft_mods_if_last: tuple[ModuleCost, ...],
) -> StepFloor:
    """Memoized single PP stage step floor keyed by stage geometry and flags."""
    stage_geom, chip, par_stage, parallel_for_handoff = stage_arch
    shape, options = workload
    is_first, is_last, fp8_ratio = stage_flags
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
        include_embed=is_first,
        include_lm_head=is_last,
        chip=chip,
    )
    filtered = [
        module
        for module in mods
        if (module.name != "embed" or is_first)
        and (module.name != "lm_head" or is_last)
    ]
    if not is_last:
        handoff_shape = _stage_handoff_shape(stage_geom, shape)
        filtered.extend(
            _pp_handoff_mods(stage_geom, chip, parallel_for_handoff, handoff_shape)
        )
    elif draft_mods_if_last:
        filtered.extend(draft_mods_if_last)
    return combine_modules(
        tuple(filtered),
        chip,
        options.collective_latency_s,
        topology=options.topology,
        parallel=parallel_for_handoff,
    )


@lru_cache(maxsize=_PP_STAGE_FLOOR_CACHE_MAXSIZE)
def _scale_pp_stage_floor_cached(
    arch: tuple[ModelGeometry, ChipSpec, Parallel],
    workload: tuple[StepShape, FloorOptions],
    pp_part: tuple[int, ...],
    reduce: Literal["max", "sum"],
    spec_k: int = 0,
) -> StepFloor:
    """Memoized contiguous PP stage-floor reduction keyed by frozen workload."""
    geometry, chip, parallel = arch
    shape, options = workload
    fp8_ratio = chip.fp8_flops / chip.bf16_flops if chip.fp8_flops > 0.0 else 0.0
    par_stage = replace(parallel, pp=1)
    n_stages = len(pp_part)
    draft_mods: tuple[ModuleCost, ...] = (
        build_spec_draft_modules(
            geometry,
            chip,
            parallel,
            SpecShape(
                batch=shape.batch,
                context=shape.context,
                spec_k=spec_k,
                shared_prefix_tokens=shape.shared_prefix_tokens,
                execution=shape.execution,
                host_table_residency=shape.host_table_residency,
            ),
            options,
        )
        if spec_k > 0
        else ()
    )
    prefill_draft_mods: tuple[ModuleCost, ...] = (
        tuple(prefill_draft_modules(geometry, chip, parallel, shape, options))
        if shape.prefill_draft and shape.prefill_tokens > 0
        else ()
    )
    last_stage_extra = (*prefill_draft_mods, *draft_mods)
    stage_floors: list[StepFloor] = []
    seen_stages: dict[tuple[bool, bool, bool, tuple[object, ...]], StepFloor] = {}
    pos = 0
    sparse = geometry.sparse_attn
    for stage_idx, layer_count in enumerate(pp_part):
        end_idx = pos + layer_count
        is_first = stage_idx == 0
        is_last = stage_idx == n_stages - 1
        ced_handoff_at_end = (
            sparse is not None
            and not sparse.ced_post_only
            and pos < sparse.ced_boundary <= end_idx
        )
        layer_sig = _stage_layer_signature(geometry, pos, end_idx)
        stage_sig = (is_first, is_last, ced_handoff_at_end, layer_sig)
        stage_sf = seen_stages.get(stage_sig)
        if stage_sf is None:
            stage_geom = stage_slice_geometry(geometry, pos, end_idx)
            stage_sf = _cached_single_stage(
                (stage_geom, chip, par_stage, parallel),
                workload,
                (is_first, is_last, fp8_ratio),
                last_stage_extra if is_last else (),
            )
            seen_stages[stage_sig] = stage_sf
        stage_floors.append(stage_sf)
        pos = end_idx
    return _merge_stage_floors(stage_floors, reduce=reduce)

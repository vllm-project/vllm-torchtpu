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
"""Physics-only roofline solver and per-pool layout ordering."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from ..kernels.gdn.head_geometry import derive_gdn_head_geometry
from .chips import TOPOLOGIES, ChipSpec, SliceTopology, topologies_for_chip
from .collectives import submesh_for_group
from .constants import (
    CAUSAL_MIDPOINT_HALF,
    DEFAULT_HBM_RESERVE_GB,
    DEFAULT_MAX_INSTANCES,
    EP_PAIR_RANKS,
    EXAMPLE_CONCURRENCIES,
    EXAMPLE_SLO_TIERS,
    LINEAR_ATTENTION_LAYER_TOKENS,
    MIN_DISAGG_INSTANCES,
    NO_FEASIBLE_LAYOUT_WARNING,
    SLO_VERDICT_ESTIMATE_MEETS,
    SLO_VERDICT_RANK,
    SLO_VERDICT_RULED_OUT,
    UNIT_GIGA,
    UNIT_MILLIS_PER_SECOND,
    UNKNOWN_THINK_TIME_WARNING,
)
from .memory import (
    HbmBreakdown,
    KvFitInput,
    SeqKvLayout,
    hbm_breakdown_per_core_bytes,
    hbm_footprint_per_core_bytes,
    kv_bytes_per_core_parts,
    kv_capacity_and_hit_rate,
)
from .modules import Dtypes, Parallel, StepShape
from .schema import (
    FloorTimes,
    ParetoPoint,
    PoolFloorRecord,
    PoolMeshPlan,
    ScenarioOverrides,
    SearchStats,
    ServingPlan,
    SortBy,
    TrafficScenario,
    candidate_sort_key,
    effective_slo_verdict,
    pool_structural_key,
)
from .step import FloorOptions, SpecShape, StepFloor, spec_cycle_floor, step_floor

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from .geometry import ModelGeometry

_THINK_FIXED_POINT_MAX_ITERS = 6
_MIN_MIXED_RESIDENT_BATCH = 2
# Coarse operating-batch probes per mixed point before the local refinement.
_OPERATING_BATCH_COARSE_PROBES = 16
# Warning code prefixes shared with CLI recommendation formatting.
DISAGG_PAIRS_NOT_EVALUATED_CODE = "DISAGG_PAIRS_NOT_EVALUATED"
NO_DISAGG_PAIR_FITS_BUDGET_CODE = "NO_DISAGG_PAIR_FITS_BUDGET"
# Leaf width and tolerances for PP > 1 chunk-count search and exact right-tail BnB.
_PP_CHUNK_EXACT_LEAF_SPAN = 3
_PP_CHUNK_REFINE_LEAF_SPAN = 4
_PP_CHUNK_GEOM_SPLIT_FACTOR = 2
_PP_CHUNK_LADDER_STOP_RATIO = 1.15
_PP_CHUNK_CROSS_LEFT_PAD = 4
_PP_CHUNK_BNB_PRUNE_EPS = 1e-12
_PP_CHUNK_LB_HIT_EPS = 1e-12
_RESIDUAL_TIE_TOL = 1e-12

EXAMPLE_SCENARIOS: dict[str, TrafficScenario] = {
    "chat-8k1k": TrafficScenario(
        name="example:chat-8k1k",
        isl=8192,
        osl=1024,
        concurrencies=EXAMPLE_CONCURRENCIES,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        kv_working_set_turns=1.0,
        prefill_chunk=2048,
    ),
    "reasoning-1k8k": TrafficScenario(
        name="example:reasoning-1k8k",
        isl=1024,
        osl=8192,
        concurrencies=EXAMPLE_CONCURRENCIES,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        kv_working_set_turns=1.0,
        prefill_chunk=2048,
    ),
    "coding-agent": TrafficScenario(
        name="example:coding-agent",
        isl=16384,
        osl=1024,
        concurrencies=(1, 4, 8, 16, 32, 64, 128),
        prefix_hit_rate=0.92,
        accept_len=3.0,
        think_time_s=0.0,
        kv_working_set_turns=1.0,
        prefill_chunk=2048,
        spec_tokens=3,
    ),
    "custom": TrafficScenario(
        name="example:custom",
        isl=4096,
        osl=1024,
        concurrencies=(1, 4, 16, 64),
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        kv_working_set_turns=1.0,
        prefill_chunk=2048,
    ),
}


def build_example_scenario(
    preset: str = "chat-8k1k",
    *,
    slo_tier: str = "none",
    overrides: ScenarioOverrides | None = None,
) -> TrafficScenario:
    """Resolve a TrafficScenario from a labeled preset and typed overrides."""
    if preset not in EXAMPLE_SCENARIOS:
        msg = (
            f"Unknown example scenario preset {preset!r}; "
            f"known: {sorted(EXAMPLE_SCENARIOS)}"
        )
        raise ValueError(msg)
    if slo_tier not in EXAMPLE_SLO_TIERS:
        msg = f"Unknown SLO tier {slo_tier!r}; known: {sorted(EXAMPLE_SLO_TIERS)}"
        raise ValueError(msg)
    base = EXAMPLE_SCENARIOS[preset]
    overrides_val = overrides or ScenarioOverrides()
    tier_ttft, tier_tpot = EXAMPLE_SLO_TIERS[slo_tier]
    return replace(
        base,
        isl=base.isl if overrides_val.isl is None else overrides_val.isl,
        osl=base.osl if overrides_val.osl is None else overrides_val.osl,
        concurrencies=(
            base.concurrencies
            if overrides_val.concurrencies is None
            else overrides_val.concurrencies
        ),
        prefix_hit_rate=(
            base.prefix_hit_rate
            if overrides_val.prefix_hit_rate is None
            else overrides_val.prefix_hit_rate
        ),
        accept_len=base.accept_len
        if overrides_val.accept_len is None
        else overrides_val.accept_len,
        think_time_s=(
            base.think_time_s
            if overrides_val.think_time_s is None
            else overrides_val.think_time_s
        ),
        prefill_chunk=(
            base.prefill_chunk
            if overrides_val.prefill_chunk is None
            else overrides_val.prefill_chunk
        ),
        ttft_slo_ms=(
            overrides_val.ttft_slo_ms
            if overrides_val.ttft_slo_ms is not None
            else (tier_ttft if tier_ttft is not None else base.ttft_slo_ms)
        ),
        tpot_slo_ms=(
            overrides_val.tpot_slo_ms
            if overrides_val.tpot_slo_ms is not None
            else (tier_tpot if tier_tpot is not None else base.tpot_slo_ms)
        ),
        kv_working_set_turns=(
            base.kv_working_set_turns
            if overrides_val.kv_working_set_turns is None
            else overrides_val.kv_working_set_turns
        ),
    )


@dataclass(frozen=True, slots=True)
class SolveOptions:
    """Search mode, slice budget, HBM reserve, pin, and ordering options."""

    mode: Literal["auto", "mixed", "disagg"] = "auto"
    max_chips: int | None = None
    max_instances: int | None = None
    hbm_reserve_gb: float = DEFAULT_HBM_RESERVE_GB
    topologies: tuple[SliceTopology, ...] | None = None
    collective_latency_s: float = 0.0
    sort_by: SortBy = "throughput"
    include_pairs: bool = False
    prefill_topology: str | None = None
    decode_topology: str | None = None
    pd_ratio: tuple[int, int] | None = None
    hbm_utilization: float = 1.0


def _divisors(n: int) -> tuple[int, ...]:
    """Return all integer divisors of n in ascending order."""
    return tuple(d for d in range(1, n + 1) if n % d == 0)


def _decode_tokens(osl: int) -> int:
    """Return decode-phase output tokens excluding the first prefill token."""
    return max(0, osl - 1)


def _decode_steps_per_req(osl: int, effective_accept_len: float) -> float:
    """Return expected decode steps per request."""
    return float(_decode_tokens(osl)) / max(1.0, effective_accept_len)


def _tpot_slo_applies(scenario: TrafficScenario) -> bool:
    """Return whether TPOT SLO applies (requires at least one decode token)."""
    return scenario.tpot_slo_ms is not None and _decode_tokens(scenario.osl) > 0


def _tpot_slo_satisfied(scenario: TrafficScenario, tpot_ms: float) -> bool:
    """Return whether tpot_ms satisfies scenario.tpot_slo_ms when applicable."""
    if not _tpot_slo_applies(scenario):
        return True
    tpot_slo_ms = scenario.tpot_slo_ms
    return tpot_slo_ms is None or tpot_ms <= tpot_slo_ms


def _is_sp_residual_legal(geometry: ModelGeometry, parallel: Parallel) -> bool:
    """Return whether sequence-parallel residual sharding is legal for this pool."""
    return (
        parallel.tp > 1
        and parallel.pp == 1
        and (geometry.num_experts == 0 or parallel.moe == "ep")
    )


def _candidate_residual_parallels(
    geometry: ModelGeometry,
    parallel: Parallel,
) -> tuple[Parallel, ...]:
    """Return candidate residual modes (replicated, optional sp) for one base pool."""
    if _is_sp_residual_legal(geometry, parallel):
        return (parallel, replace(parallel, residual="sp"))
    return (parallel,)


def is_valid_head_tp(geometry: ModelGeometry, tp: int) -> bool:
    """Check physical attention head and KV head divisibility for TP degree."""
    if tp < 1:
        return False
    if geometry.num_heads > 0 and (
        tp > geometry.num_heads or geometry.num_heads % tp != 0
    ):
        return False
    if geometry.num_kv_heads <= 0 or geometry.kv_lora_rank > 0:
        return True
    return geometry.num_kv_heads % tp == 0 or tp % geometry.num_kv_heads == 0


def _has_recurrent_layers(geometry: ModelGeometry) -> bool:
    """Check whether any layer type in geometry uses recurrent linear attention."""
    return any(tok in LINEAR_ATTENTION_LAYER_TOKENS for tok in geometry.layer_types)


def is_valid_gdn_degree(geometry: ModelGeometry, deg: int) -> bool:
    """Check physical recurrent head divisibility along parallel degree."""
    if deg < 1:
        return False
    if deg == 1 or not _has_recurrent_layers(geometry):
        return True
    if geometry.linear_v_heads <= 0 or geometry.linear_k_heads <= 0:
        return True
    try:
        derive_gdn_head_geometry(geometry.linear_k_heads, geometry.linear_v_heads, deg)
    except ValueError:
        return False
    return True


def valid_kv_splits_for_tp(geometry: ModelGeometry, tp: int) -> tuple[int, ...]:
    """Return all physical intra-KV-head-group context split degrees."""
    has_kv = geometry.num_kv_heads > 0 or geometry.kv_lora_rank > 0
    if not has_kv:
        return (1,)
    kv_group = (
        max(1, tp // geometry.num_kv_heads)
        if geometry.num_kv_heads > 0 and geometry.kv_lora_rank == 0
        else tp
    )
    return _divisors(kv_group) if kv_group > 1 else (1,)


def is_valid_tp_slice_moe(geometry: ModelGeometry, tp: int) -> bool:
    """Check whether tp_slice MoE sharding divides moe_inter cleanly."""
    if tp < 1:
        return False
    return (
        tp == 1
        or geometry.num_experts == 0
        or geometry.moe_inter <= 0
        or geometry.moe_inter % tp == 0
    )


def is_valid_expert_parallel(geometry: ModelGeometry, tp: int, ep: int) -> bool:
    """Check whether (tp, ep) satisfies physical MoE expert-sharding rules."""
    if geometry.num_experts == 0:
        return ep == 1
    if (
        ep < EP_PAIR_RANKS
        or ep > geometry.num_experts
        or geometry.num_experts % ep != 0
    ):
        return False
    if ep < tp:
        if tp % ep != 0:
            return False
        tp_sub = tp // ep
        return geometry.moe_inter <= 0 or geometry.moe_inter % tp_sub == 0
    return ep % tp == 0


def _candidate_pool_moe_modes(
    geometry: ModelGeometry,
    tp: int,
    ep_domain: int,
) -> list[tuple[Literal["tp_slice", "ep"], int]]:
    """Enumerate all physically legal (moe_mode, ep_degree) pairs for a pool."""
    if geometry.num_experts == 0:
        return [("tp_slice", 1)]
    modes: list[tuple[Literal["tp_slice", "ep"], int]] = []
    if is_valid_tp_slice_moe(geometry, tp):
        modes.append(("tp_slice", 1))
    modes.extend(
        ("ep", ep)
        for ep in _divisors(ep_domain)
        if is_valid_expert_parallel(geometry, tp, ep)
    )
    return modes


def _append_axis_parallels(
    geometry: ModelGeometry,
    topology: SliceTopology,
    tp: int,
    kv_splits: tuple[int, ...],
    out: list[Parallel],
) -> None:
    """Append all physically legal (dp, pp, pcp, kv_split, moe) layouts for one TP."""
    mesh_ax = submesh_for_group(tp, topology, topology.cores_per_chip)
    rem_tp = topology.num_cores // tp
    for dp in _divisors(rem_tp):
        rem_dp = rem_tp // dp
        for pp in _divisors(rem_dp):
            if pp > geometry.num_layers:
                continue
            pcp = rem_dp // pp
            moe_opts = _candidate_pool_moe_modes(geometry, tp, tp * dp * pcp)
            out.extend(
                Parallel(
                    tp=tp,
                    kv_split=kvs,
                    moe=moe_mode,
                    moe_dispatch=(
                        "a2a_push"
                        if (moe_mode == "ep" and ep_val > tp)
                        else "allreduce"
                    ),
                    ranks_per_chip=topology.cores_per_chip,
                    dp=dp,
                    ep=ep_val,
                    pp=pp,
                    pcp=pcp,
                    mesh_axes=mesh_ax,
                )
                for kvs in kv_splits
                for moe_mode, ep_val in moe_opts
            )


def _candidate_pool_parallels(
    geometry: ModelGeometry,
    topology: SliceTopology,
) -> list[Parallel]:
    """Enumerate all physically legal single-pool parallelisms on a slice topology."""
    out: list[Parallel] = []
    for tp in _divisors(topology.num_cores):
        if not is_valid_head_tp(geometry, tp) or not is_valid_gdn_degree(geometry, tp):
            continue
        kv_splits = valid_kv_splits_for_tp(geometry, tp)
        _append_axis_parallels(geometry, topology, tp, kv_splits, out)
    return out


def _candidate_decode_parallels(
    geometry: ModelGeometry,
    topology: SliceTopology,
) -> list[Parallel]:
    """Enumerate all physically legal decode parallelism layouts (pcp == 1)."""
    return [
        parallel
        for parallel in _candidate_pool_parallels(geometry, topology)
        if parallel.pcp == 1
    ]


def _candidate_prefill_parallels(
    geometry: ModelGeometry,
    topology: SliceTopology,
) -> list[Parallel]:
    """Enumerate all physically legal prefill parallelism layouts for a topology."""
    return _candidate_pool_parallels(geometry, topology)


def _pareto_flags_2d(xs: Sequence[float], ys: Sequence[float]) -> list[bool]:
    """Return non-dominated flags for maximizing (x, y) in O(N log N)."""
    n = len(xs)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: (-xs[i], -ys[i]))
    flags = [False] * n
    best_y_strict = -math.inf
    group_max_y = -math.inf
    prev_x: float | None = None
    for idx in order:
        x = xs[idx]
        y = ys[idx]
        if prev_x is None or x != prev_x:
            if prev_x is not None:
                best_y_strict = max(best_y_strict, group_max_y)
            prev_x = x
            group_max_y = y
        if y > best_y_strict and y == group_max_y:
            flags[idx] = True
    return flags


def _pool_tie_key(pool: PoolMeshPlan | None) -> tuple[object, ...]:
    """Build deterministic structural tie-break key for one PoolMeshPlan."""
    key = pool_structural_key(pool, include_residual=True)
    return ("", 0, 0, 0, 0, 0, 0, 0, "") if key is None else key


def _order_and_mark_candidates(
    points: Sequence[ParetoPoint],
    sort_by: SortBy,
) -> tuple[tuple[ParetoPoint, ...], tuple[ParetoPoint, ...]]:
    """Mark Pareto members among SLO-met layouts and order all legal candidates."""
    if not points:
        return (), ()
    by_conc: dict[int, list[ParetoPoint]] = {}
    for point in points:
        by_conc.setdefault(point.concurrency, []).append(point)
    ordered: list[ParetoPoint] = []
    for concurrency in sorted(by_conc):
        group = by_conc[concurrency]
        eligible_idx = [
            idx for idx, point_item in enumerate(group) if point_item.slo_met
        ]
        flags = [False] * len(group)
        if eligible_idx:
            eligible_flags = _pareto_flags_2d(
                [group[idx].output_throughput_per_chip for idx in eligible_idx],
                [group[idx].est_interactivity_tok_s for idx in eligible_idx],
            )
            for idx, flag in zip(eligible_idx, eligible_flags, strict=True):
                flags[idx] = flag
        marked = [
            replace(point_item, is_pareto=flag)
            if flag != point_item.is_pareto
            else point_item
            for point_item, flag in zip(group, flags, strict=True)
        ]
        marked.sort(key=lambda point_item: candidate_sort_key(point_item, sort_by))
        ordered.extend(marked)
    frontier = tuple(point_item for point_item in ordered if point_item.is_pareto)
    return tuple(ordered), frontier


def _pool_verdict_rank(
    record: PoolFloorRecord, scenario: TrafficScenario | None
) -> int:
    """Return 3-valued pool rank: 0 meets SLO, 1 undecided, 2 ruled out."""
    if record.slo_met:
        return 0
    if scenario is None:
        return 1
    if record.role == "prefill":
        ttft_slo = scenario.ttft_slo_ms
        if ttft_slo is None or record.ttft_floor_ms is None:
            return 1
        return 1 if record.ttft_floor_ms <= ttft_slo else 2
    tpot_slo = scenario.tpot_slo_ms
    if (
        tpot_slo is None
        or scenario.osl <= 1
        or record.concurrency > 1
        or record.tpot_floor_ms is None
    ):
        return 1
    return 1 if record.tpot_floor_ms <= tpot_slo else 2


def _pool_record_sort_key(
    record: PoolFloorRecord,
    sort_by: SortBy,
    scenario: TrafficScenario | None = None,
) -> tuple[object, ...]:
    """Build deterministic per-concurrency sort key for one PoolFloorRecord."""
    speed_metric = (
        record.interactivity_tok_s
        if record.interactivity_tok_s is not None
        else (UNIT_MILLIS_PER_SECOND / max(1e-6, record.ttft_ms or 1e-6))
    )
    primary, secondary = (
        (speed_metric, record.output_throughput_per_chip)
        if sort_by == "interactivity"
        else (record.output_throughput_per_chip, speed_metric)
    )
    return (
        _pool_verdict_rank(record, scenario),
        -primary,
        -secondary,
        record.pool.chips_per_instance * record.pool.instances,
        _pool_tie_key(record.pool),
    )


def _order_and_mark_pool_records(
    records: Sequence[PoolFloorRecord],
    sort_by: SortBy,
    *,
    scenario: TrafficScenario | None = None,
) -> tuple[PoolFloorRecord, ...]:
    """Mark Pareto members and order all legal per-pool records per concurrency."""
    if not records:
        return ()
    by_conc: dict[int, list[PoolFloorRecord]] = {}
    for record in records:
        by_conc.setdefault(record.concurrency, []).append(record)
    ordered: list[PoolFloorRecord] = []
    for concurrency in sorted(by_conc):
        group = by_conc[concurrency]
        eligible_idx = [
            idx for idx, record_item in enumerate(group) if record_item.slo_met
        ]
        flags = [False] * len(group)
        if eligible_idx:
            ys: list[float] = [
                (
                    inter
                    if (inter := group[idx].interactivity_tok_s) is not None
                    else UNIT_MILLIS_PER_SECOND / max(1e-6, group[idx].ttft_ms or 1e-6)
                )
                for idx in eligible_idx
            ]
            eligible_flags = _pareto_flags_2d(
                [group[idx].output_throughput_per_chip for idx in eligible_idx], ys
            )
            for idx, flag in zip(eligible_idx, eligible_flags, strict=True):
                flags[idx] = flag
        marked = [
            replace(record_item, is_pareto=flag)
            if flag != record_item.is_pareto
            else record_item
            for record_item, flag in zip(group, flags, strict=True)
        ]
        marked.sort(
            key=lambda record_item: _pool_record_sort_key(
                record_item, sort_by, scenario
            )
        )
        ordered.extend(marked)
    return tuple(ordered)


@dataclass(slots=True)
class _PpChunkSearchState:
    """Cached chunk evaluations, cap-independent ladder, and solved optima."""

    table: dict[int, tuple[StepFloor, float, float]] = field(default_factory=dict)
    optima: dict[int, tuple[int, int]] = field(default_factory=dict)
    ladder: tuple[int, ...] = ()
    seed_t_n: int = 1
    t_lo: int = 1
    t_hi: int = 1
    seed_h_n: int = 1
    hbm_lo: int = 1
    hbm_hi: int = 1
    found_hbm: bool = False
    certified_t_n: int | None = None
    certified_h_n: int | None = None


_ATTN_CORE_PARTITION_AXES = 4


def _count_core_valid_layouts(
    cores: int,
    *,
    has_moe: bool,
    include_residual: bool = True,
) -> int:
    """Count core-partitioned (PP, TP, DP, PCP, DCP, EP, residual) tuples."""
    divisors = _divisors(cores)
    total = 0
    for pp_deg, tp_deg, dp_deg, pcp_deg in itertools.product(
        divisors, repeat=_ATTN_CORE_PARTITION_AXES
    ):
        if pp_deg * tp_deg * dp_deg * pcp_deg == cores:
            sp_legal = include_residual and pp_deg == 1 and tp_deg > 1
            if has_moe:
                ep_mult = len(_divisors(tp_deg * dp_deg * pcp_deg))
                moe_res_mult = 1 + (2 if sp_legal else 1) * (ep_mult - 1)
            else:
                moe_res_mult = 2 if sp_legal else 1
            total += len(_divisors(tp_deg)) * moe_res_mult
    return total


def _pinned_disagg_ratio_pairs(
    eval_context: _SolveContext,
    prefill_topology: SliceTopology,
    decode_topology: SliceTopology,
    pd_ratio: tuple[int, int],
) -> list[tuple[int, int, int]]:
    """Return pinned (xp, yd, total_chips) tuple if within chip/instance budgets."""
    xp_pin, yd_pin = pd_ratio
    total_chips = (
        xp_pin * prefill_topology.num_chips + yd_pin * decode_topology.num_chips
    )
    if eval_context.max_chips is not None and total_chips > eval_context.max_chips:
        return []
    if (
        eval_context.max_instances is not None
        and (xp_pin + yd_pin) > eval_context.max_instances
    ):
        return []
    return [(xp_pin, yd_pin, total_chips)]


def _iter_disagg_ratio_pairs(
    eval_context: _SolveContext,
    prefill_topology: SliceTopology,
    decode_topology: SliceTopology,
    *,
    max_xp_override: int | None = None,
    max_yd_override: int | None = None,
) -> list[tuple[int, int, int]]:
    """Return valid (prefill_instances, decode_instances, total_chips) tuples."""
    if eval_context.pd_ratio is not None:
        return _pinned_disagg_ratio_pairs(
            eval_context, prefill_topology, decode_topology, eval_context.pd_ratio
        )
    effective_max = (
        eval_context.max_instances
        if eval_context.max_instances is not None
        else DEFAULT_MAX_INSTANCES
    )
    if effective_max < MIN_DISAGG_INSTANCES:
        return []
    max_single = effective_max - 1
    max_p = min(
        max_single,
        eval_context.max_chips // prefill_topology.num_chips
        if eval_context.max_chips is not None
        else max_single,
    )
    max_d = min(
        max_single,
        eval_context.max_chips // decode_topology.num_chips
        if eval_context.max_chips is not None
        else max_single,
    )
    if max_xp_override is not None:
        max_p = min(max_p, max_xp_override)
    if max_yd_override is not None:
        max_d = min(max_d, max_yd_override)
    pairs: list[tuple[int, int, int]] = []
    for prefill_instances in range(1, max_p + 1):
        for decode_instances in range(
            1, min(max_d, effective_max - prefill_instances) + 1
        ):
            total_chips = (
                prefill_instances * prefill_topology.num_chips
                + decode_instances * decode_topology.num_chips
            )
            if (
                eval_context.max_chips is not None
                and total_chips > eval_context.max_chips
            ):
                continue
            pairs.append((prefill_instances, decode_instances, total_chips))
    return pairs


def _count_disagg_ratio_slots(
    eval_context: _SolveContext,
    prefill_topology: SliceTopology,
    decode_topology: SliceTopology,
) -> int:
    """Count valid (prefill, decode) instance ratio slots for one slice pair."""
    return len(
        _iter_disagg_ratio_pairs(eval_context, prefill_topology, decode_topology)
    )


def _count_core_grid(
    eval_context: _SolveContext,
    topologies: Sequence[SliceTopology],
    *,
    include_pairs: bool,
) -> int:
    """Count core-partitioned (layout, concurrency) tuples across searched pools."""
    has_moe = eval_context.geometry.num_experts > 0
    conc_count = len(eval_context.scenario.concurrencies)
    total = 0
    if eval_context.mode in ("auto", "mixed") and (
        eval_context.max_instances is None or eval_context.max_instances >= 1
    ):
        for topology in topologies:
            if (
                eval_context.decode_topology is not None
                and topology.name != eval_context.decode_topology
            ):
                continue
            if (
                eval_context.max_chips is not None
                and topology.num_chips > eval_context.max_chips
            ):
                continue
            total += (
                _count_core_valid_layouts(
                    topology.num_cores, has_moe=has_moe, include_residual=True
                )
                * conc_count
            )
    if eval_context.mode in ("auto", "disagg") and include_pairs:
        for d_topo in topologies:
            if (
                eval_context.decode_topology is not None
                and d_topo.name != eval_context.decode_topology
            ):
                continue
            d_cnt = _count_core_valid_layouts(
                d_topo.num_cores, has_moe=has_moe, include_residual=True
            )
            for p_topo in topologies:
                if (
                    eval_context.prefill_topology is not None
                    and p_topo.name != eval_context.prefill_topology
                ):
                    continue
                p_cnt = _count_core_valid_layouts(
                    p_topo.num_cores, has_moe=has_moe, include_residual=False
                )
                slots = _count_disagg_ratio_slots(eval_context, p_topo, d_topo)
                total += p_cnt * d_cnt * slots * conc_count
    return total


def _floor_times(floor_result: StepFloor) -> FloorTimes:
    """Convert StepFloor resource durations (s) into millisecond FloorTimes."""
    return FloorTimes(
        hbm_ms=floor_result.hbm_s * UNIT_MILLIS_PER_SECOND,
        matmul_ms=floor_result.matmul_s * UNIT_MILLIS_PER_SECOND,
        ici_ms=floor_result.ici_s * UNIT_MILLIS_PER_SECOND,
        chain_ms=floor_result.chain_s * UNIT_MILLIS_PER_SECOND,
        hop_latency_ms=floor_result.latency_assumed_s * UNIT_MILLIS_PER_SECOND,
        hard_floor_ms=floor_result.hard_floor_s * UNIT_MILLIS_PER_SECOND,
        binding=floor_result.binding,
        hbm_bound_ms=floor_result.hbm_bound_s * UNIT_MILLIS_PER_SECOND,
        matmul_bound_ms=floor_result.matmul_bound_s * UNIT_MILLIS_PER_SECOND,
        vector_bound_ms=floor_result.vector_bound_s * UNIT_MILLIS_PER_SECOND,
        coll_bound_ms=floor_result.coll_bound_s * UNIT_MILLIS_PER_SECOND,
    )


def _merge_floor_times_min(
    preferred: FloorTimes | None,
    other: FloorTimes | None,
) -> FloorTimes | None:
    """Return the realizable FloorTimes with the lower hard floor across modes."""
    if preferred is None:
        return other
    if other is None:
        return preferred
    return other if other.hard_floor_ms < preferred.hard_floor_ms else preferred


@dataclass
class _SolveContext:
    """Internal solver context capturing model, hardware, and scenario constants."""

    geometry: ModelGeometry
    dtypes: Dtypes
    chip: ChipSpec
    scenario: TrafficScenario
    mode: str
    max_chips: int | None
    max_instances: int | None
    hbm_reserve_gb: float
    hbm_limit_b: float
    hbm_limit_gb: float
    effective_accept_len: float
    spec_k: int
    ctx_full: int
    ctx_mid: int
    eff_isl: int
    n_chunks: int
    c_max: int
    shared_prefix_tokens: int = 0
    collective_latency_s: float = 0.0
    sort_by: SortBy = "throughput"
    prefill_topology: str | None = None
    decode_topology: str | None = None
    pd_ratio: tuple[int, int] | None = None
    enumerated: int = 0
    hbm_fit: int = 0
    decode_cache: dict[tuple[object, ...], StepFloor] = field(
        default_factory=dict, compare=False, hash=False
    )
    step_cache: dict[tuple[object, ...], StepFloor] = field(
        default_factory=dict, compare=False, hash=False
    )
    prefill_chunk_states: dict[
        tuple[str, Parallel, float, int], _PpChunkSearchState
    ] = field(default_factory=dict, compare=False, hash=False)


@dataclass(frozen=True)
class _PrefillOption:
    """Feasible prefill configuration for disaggregated serving."""

    topology: SliceTopology
    parallel: Parallel
    ttft_ms: float
    floor_ttft_ms: float
    rate_p: float
    hbm_bd: HbmBreakdown
    binding: str
    w_base_b: float = 0.0
    kv_bytes_per_tok: float = 0.0
    fixed_kv_per_seq_b: float = 0.0
    offload_b_per_core: float = 0.0
    floor_parallels: tuple[Parallel, ...] = ()


@dataclass(frozen=True)
class _DisaggDecodeState:
    """Decode configuration and memory bounds for disaggregated serving."""

    topology: SliceTopology
    parallel: Parallel
    w_base_b: float
    b_hbm_max: int
    kv_bytes_per_tok: float
    offload_b_per_core: float
    fixed_kv_per_seq_b: float = 0.0
    alt_sp: _DisaggDecodeState | None = None


@dataclass(frozen=True)
class _MixedPointBounds:
    """Precomputed base weights and capacity limits for mixed search."""

    w_base_b: float
    kv_bytes_per_tok: float
    b_hbm_max: int
    fixed_kv_per_seq_b: float = 0.0


@dataclass(frozen=True)
class _DisaggRatioTarget:
    """Concurrency and instance counts (xP, yD) for a disaggregated point."""

    concurrency: int
    prefill_instances: int
    decode_instances: int
    total_chips: int


@dataclass(frozen=True)
class _DisaggBatchStats:
    """Resolved decode batch size and effective prefill rate for a ratio target."""

    resident_batch: int
    ttft_eff_ms: float
    rate_p_eff: float


@dataclass(slots=True)
class _DisaggPairCaches:
    """Lossless per-solve lookup caches for disaggregated pair evaluation."""

    clamp: dict[tuple[int, int], tuple[int, HbmBreakdown] | None] = field(
        default_factory=dict
    )
    dec_kv: dict[tuple[int, int, int], tuple[int | None, float]] = field(
        default_factory=dict
    )
    pref_kv: dict[tuple[int, int], tuple[float, float, float]] = field(
        default_factory=dict
    )
    dec_cycle: dict[tuple[int, int, int | None], tuple[float, str]] = field(
        default_factory=dict
    )
    dec_floor_cycle: dict[
        tuple[int, int, int | None], tuple[float, float, str, FloorTimes]
    ] = field(default_factory=dict)
    pref_pool: dict[tuple[int, int], PoolMeshPlan] = field(default_factory=dict)
    dec_pool: dict[tuple[int, int, int], PoolMeshPlan] = field(default_factory=dict)
    prefill_ttft: dict[tuple[str, Parallel, float], tuple[float, float, float, str]] = (
        field(default_factory=dict)
    )


@dataclass(frozen=True)
class _PoolPlanInput:
    """Inputs needed to materialize one PoolMeshPlan instance pool."""

    role: Literal["mixed", "prefill", "decode"]
    instances: int
    topology: SliceTopology
    parallel: Parallel
    hbm_bd: HbmBreakdown
    hbm_limit_gb: float
    resident_batch_cap: int | None


def _build_pool_mesh_plan(spec: _PoolPlanInput) -> PoolMeshPlan:
    """Construct a PoolMeshPlan from topology, Parallel, and HBM usage."""
    axes = (
        spec.parallel.mesh_axes
        if spec.parallel.mesh_axes is not None
        else submesh_for_group(
            spec.parallel.tp, spec.topology, spec.topology.cores_per_chip
        )
    )
    return PoolMeshPlan(
        role=spec.role,
        instances=spec.instances,
        topology=spec.topology.name,
        chips_per_instance=spec.topology.num_chips,
        tp=spec.parallel.tp,
        dp=spec.parallel.dp,
        ep=spec.parallel.ep,
        pp=spec.parallel.pp,
        pcp=spec.parallel.pcp,
        kv_split=spec.parallel.kv_split,
        mesh_axes=axes,
        hbm_used_gb=spec.hbm_bd.total / UNIT_GIGA,
        hbm_limit_gb=spec.hbm_limit_gb,
        moe_dispatch=spec.parallel.moe_dispatch,
        hbm_weights_gb=spec.hbm_bd.weights / UNIT_GIGA,
        hbm_kv_gb=spec.hbm_bd.kv / UNIT_GIGA,
        hbm_state_gb=spec.hbm_bd.state / UNIT_GIGA,
        resident_batch_cap=spec.resident_batch_cap,
        residual=spec.parallel.residual,
    )


def _residual_dominates(candidate: ParetoPoint, other: ParetoPoint) -> bool:
    """Return True when candidate 2D-dominates or deterministically ties other.

    Args:
        candidate: Residual variant tested as dominator.
        other: Residual variant tested for pruning.

    Returns:
        True when ``candidate`` strictly beats or ties ``other`` (with
        ``replicated`` winning ties) on ``(verdict_rank,
        output_throughput_per_chip, est_interactivity_tok_s)``.
    """
    cand_verdict = effective_slo_verdict(candidate)
    other_verdict = effective_slo_verdict(other)
    if other_verdict != SLO_VERDICT_RULED_OUT and cand_verdict == SLO_VERDICT_RULED_OUT:
        return False
    cand_rank = SLO_VERDICT_RANK[cand_verdict]
    other_rank = SLO_VERDICT_RANK[other_verdict]
    if cand_rank < other_rank:
        return False
    bound_better = False
    if candidate.decode_floor is not None and other.decode_floor is not None:
        cand_hard = candidate.decode_floor.hard_floor_ms
        other_hard = other.decode_floor.hard_floor_ms
        hard_tol = _RESIDUAL_TIE_TOL * max(1.0, abs(cand_hard), abs(other_hard))
        if other_hard < cand_hard - hard_tol:
            return False
        if cand_hard < other_hard - hard_tol:
            bound_better = True
    cand_tput = candidate.output_throughput_per_chip
    other_tput = other.output_throughput_per_chip
    cand_inter = candidate.est_interactivity_tok_s
    other_inter = other.est_interactivity_tok_s
    tput_tol = _RESIDUAL_TIE_TOL * max(1.0, abs(cand_tput), abs(other_tput))
    inter_tol = _RESIDUAL_TIE_TOL * max(1.0, abs(cand_inter), abs(other_inter))
    if cand_tput < other_tput - tput_tol or cand_inter < other_inter - inter_tol:
        return False
    strictly_better = (
        cand_rank > other_rank
        or bound_better
        or cand_tput > other_tput + tput_tol
        or cand_inter > other_inter + inter_tol
    )
    if strictly_better:
        return True
    return (
        candidate.decode_pool.residual == "replicated"
        and other.decode_pool.residual != "replicated"
    )


def _select_non_dominated_residual_points(
    points: Sequence[ParetoPoint],
) -> list[ParetoPoint]:
    """Keep non-dominated residual variants independently of sort_by.

    Args:
        points: Evaluated residual variants for one base layout and concurrency.

    Returns:
        Non-dominated variants ordered with ``replicated`` before ``sp``.
    """
    if len(points) <= 1:
        return list(points)
    ordered = sorted(
        points,
        key=lambda point: (
            point.decode_pool.residual != "replicated",
            point.decode_pool.residual,
        ),
    )
    return [
        candidate
        for candidate in ordered
        if not any(
            _residual_dominates(other, candidate)
            for other in ordered
            if other is not candidate
        )
    ]


def _decode_record_dominates(
    candidate: PoolFloorRecord,
    other: PoolFloorRecord,
) -> bool:
    """Return True when candidate dominates other on bounds, estimates, and SLO."""
    if not candidate.slo_met and other.slo_met:
        return False
    cand_floor = candidate.tpot_floor_ms
    other_floor = other.tpot_floor_ms
    if cand_floor is not None and other_floor is not None:
        floor_tol = _RESIDUAL_TIE_TOL * max(1.0, abs(cand_floor), abs(other_floor))
        if other_floor < cand_floor - floor_tol:
            return False
    cand_tput = candidate.output_throughput_per_chip
    other_tput = other.output_throughput_per_chip
    cand_inter = candidate.interactivity_tok_s or 0.0
    other_inter = other.interactivity_tok_s or 0.0
    tput_tol = _RESIDUAL_TIE_TOL * max(1.0, abs(cand_tput), abs(other_tput))
    inter_tol = _RESIDUAL_TIE_TOL * max(1.0, abs(cand_inter), abs(other_inter))
    if cand_tput < other_tput - tput_tol or cand_inter < other_inter - inter_tol:
        return False
    floor_better = (
        cand_floor is not None
        and other_floor is not None
        and cand_floor
        < other_floor - _RESIDUAL_TIE_TOL * max(1.0, abs(cand_floor), abs(other_floor))
    )
    strictly_better = (
        (candidate.slo_met and not other.slo_met)
        or floor_better
        or cand_tput > other_tput + tput_tol
        or cand_inter > other_inter + inter_tol
    )
    if strictly_better:
        return True
    return (
        candidate.pool.residual == "replicated" and other.pool.residual != "replicated"
    )


def _select_non_dominated_decode_records(
    records: Sequence[PoolFloorRecord],
) -> list[PoolFloorRecord]:
    """Keep non-dominated single-state decode records independent of sort_by."""
    if len(records) <= 1:
        return list(records)
    ordered = sorted(
        records,
        key=lambda rec: (rec.pool.residual != "replicated", rec.pool.residual),
    )
    return [
        candidate
        for candidate in ordered
        if not any(
            _decode_record_dominates(other, candidate)
            for other in ordered
            if other is not candidate
        )
    ]


def _eval_decode_floor(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    batch: int,
    shared_prefix_tokens: int | None = None,
) -> StepFloor:
    """Evaluate single-step or speculative-cycle floor at midpoint context."""
    shared_tok = (
        eval_context.shared_prefix_tokens
        if shared_prefix_tokens is None
        else shared_prefix_tokens
    )
    cache_key = (topology.name, parallel, batch, shared_tok)
    cached = eval_context.decode_cache.get(cache_key)
    if cached is not None:
        return cached
    opts = FloorOptions(
        dtypes=eval_context.dtypes,
        collective_latency_s=eval_context.collective_latency_s,
        topology=topology,
    )
    if eval_context.spec_k > 0:
        result = spec_cycle_floor(
            eval_context.geometry,
            eval_context.chip,
            parallel,
            SpecShape(
                batch=batch,
                context=eval_context.ctx_mid,
                spec_k=eval_context.spec_k,
                shared_prefix_tokens=shared_tok,
            ),
            opts,
        )
    else:
        result = step_floor(
            eval_context.geometry,
            eval_context.chip,
            parallel,
            StepShape(
                batch=batch,
                context=eval_context.ctx_mid,
                shared_prefix_tokens=shared_tok,
            ),
            opts,
        )
    eval_context.decode_cache[cache_key] = result
    return result


def _binding_of_largest(*terms: tuple[float, str]) -> str:
    """Return the binding label of the largest timed term (first on ties).

    Args:
        *terms: ``(seconds, binding)`` pairs that are summed or compared.

    Returns:
        The binding of the term with the largest time.
    """
    return max(terms, key=lambda term: term[0])[1]


def _split_rows_evenly(rows: int, bins: int) -> tuple[tuple[int, int], ...]:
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
    return _split_rows_evenly(batch, microbatches)


def _pp_cycle_serial(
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
    return cycle_s, _binding_of_largest(*terms)


@dataclass(frozen=True, slots=True)
class _PpDecodeQuery:
    """Target topology, parallelism, batch size, and prefix count for decode cycle."""

    topology: SliceTopology
    parallel: Parallel
    batch: int
    shared_prefix_tokens: int | None = None


def _eval_pp_decode_stages(
    eval_context: _SolveContext,
    query: _PpDecodeQuery,
    *,
    need_hard_floor: bool,
) -> tuple[float, StepFloor, StepFloor | None, StepFloor | None]:
    """Compute PP decode serial cycle and optional pp=1 lower-bound floor stages."""
    batch = max(1, query.batch)
    pp = query.parallel.pp
    par_pp1 = replace(query.parallel, pp=1)
    plan = pp_microbatch_plan(batch, pp)
    bucket_floors = tuple(
        (
            count,
            _eval_decode_floor(
                eval_context,
                query.topology,
                query.parallel,
                rows,
                query.shared_prefix_tokens,
            ),
        )
        for rows, count in plan
    )
    serial_cycle_s = sum(
        float(count) * floor.serial_estimate_s for count, floor in bucket_floors
    )
    stage_floor = max(
        bucket_floors, key=lambda item: float(item[0]) * item[1].serial_estimate_s
    )[1]
    if sum(count for _, count in plan) < pp:
        traversal = _eval_decode_floor(
            eval_context,
            query.topology,
            par_pp1,
            max(rows for rows, _ in plan),
            query.shared_prefix_tokens,
        )
        if traversal.serial_estimate_s > serial_cycle_s:
            serial_cycle_s = traversal.serial_estimate_s
            stage_floor = traversal
    if not need_hard_floor:
        return serial_cycle_s, stage_floor, None, None
    floor_mb = plan[0][0]
    full_floor_mb = _eval_decode_floor(
        eval_context,
        query.topology,
        par_pp1,
        floor_mb,
        query.shared_prefix_tokens,
    )
    full_batch_floor = (
        full_floor_mb
        if floor_mb == batch
        else _eval_decode_floor(
            eval_context,
            query.topology,
            par_pp1,
            batch,
            query.shared_prefix_tokens,
        )
    )
    return serial_cycle_s, stage_floor, full_floor_mb, full_batch_floor


def _eval_pp_decode_cycle(
    eval_context: _SolveContext,
    query: _PpDecodeQuery,
    *,
    need_hard_floor: bool = False,
) -> tuple[float, float, str]:
    """Return (serial_cycle_s, hard_cycle_s, binding) accounting for PP stages."""
    batch = max(1, query.batch)
    pp = query.parallel.pp
    if pp <= 1:
        floor = _eval_decode_floor(
            eval_context,
            query.topology,
            query.parallel,
            batch,
            query.shared_prefix_tokens,
        )
        return floor.serial_estimate_s, floor.hard_floor_s, floor.binding
    norm_query = query if batch == query.batch else replace(query, batch=batch)
    serial_cycle_s, stage_floor, full_floor_mb, full_batch_floor = (
        _eval_pp_decode_stages(
            eval_context,
            norm_query,
            need_hard_floor=need_hard_floor,
        )
    )
    if full_floor_mb is None or full_batch_floor is None:
        return serial_cycle_s, 0.0, stage_floor.binding
    hard_cycle_s = max(
        full_floor_mb.hard_floor_s,
        full_batch_floor.hard_floor_s / float(pp),
    )
    return serial_cycle_s, hard_cycle_s, stage_floor.binding


def _eval_pp_decode_floor_times(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    local_batch: int,
    shared_prefix_tokens: int | None = None,
) -> tuple[float, float, str, FloorTimes]:
    """Return (serial_cycle_s, hard_cycle_s, binding, FloorTimes) for decode."""
    batch = max(1, local_batch)
    pp = parallel.pp
    if pp <= 1:
        floor = _eval_decode_floor(
            eval_context, topology, parallel, batch, shared_prefix_tokens
        )
        return (
            floor.serial_estimate_s,
            floor.hard_floor_s,
            floor.binding,
            _floor_times(floor),
        )
    serial_cycle_s, stage_floor, full_floor_mb, full_batch_floor = (
        _eval_pp_decode_stages(
            eval_context,
            _PpDecodeQuery(topology, parallel, batch, shared_prefix_tokens),
            need_hard_floor=True,
        )
    )
    if full_floor_mb is None or full_batch_floor is None:
        return (
            serial_cycle_s,
            stage_floor.hard_floor_s,
            stage_floor.binding,
            _floor_times(stage_floor),
        )
    pp_f = float(pp)
    hbm_b_s = max(full_floor_mb.hbm_bound_s, full_batch_floor.hbm_bound_s / pp_f)
    matmul_b_s = max(
        full_floor_mb.matmul_bound_s, full_batch_floor.matmul_bound_s / pp_f
    )
    vector_b_s = max(
        full_floor_mb.vector_bound_s, full_batch_floor.vector_bound_s / pp_f
    )
    coll_b_s = max(full_floor_mb.coll_bound_s, full_batch_floor.coll_bound_s / pp_f)
    hard_cycle_s = max(hbm_b_s, matmul_b_s, vector_b_s, coll_b_s)
    floor_times = FloorTimes(
        hbm_ms=stage_floor.hbm_s * UNIT_MILLIS_PER_SECOND,
        matmul_ms=stage_floor.matmul_s * UNIT_MILLIS_PER_SECOND,
        ici_ms=stage_floor.ici_s * UNIT_MILLIS_PER_SECOND,
        chain_ms=stage_floor.chain_s * UNIT_MILLIS_PER_SECOND,
        hop_latency_ms=stage_floor.latency_assumed_s * UNIT_MILLIS_PER_SECOND,
        hard_floor_ms=hard_cycle_s * UNIT_MILLIS_PER_SECOND,
        binding=stage_floor.binding,
        hbm_bound_ms=hbm_b_s * UNIT_MILLIS_PER_SECOND,
        matmul_bound_ms=matmul_b_s * UNIT_MILLIS_PER_SECOND,
        vector_bound_ms=vector_b_s * UNIT_MILLIS_PER_SECOND,
        coll_bound_ms=coll_b_s * UNIT_MILLIS_PER_SECOND,
    )
    return serial_cycle_s, hard_cycle_s, stage_floor.binding, floor_times


def _eval_cached_step_floor(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    shape: StepShape,
) -> StepFloor:
    """Evaluate step_floor backed by per-solve memoization."""
    cache_key = (topology.name, parallel, shape)
    cached = eval_context.step_cache.get(cache_key)
    if cached is not None:
        return cached
    result = step_floor(
        eval_context.geometry,
        eval_context.chip,
        parallel,
        shape,
        FloorOptions(
            dtypes=eval_context.dtypes,
            collective_latency_s=eval_context.collective_latency_s,
            topology=topology,
        ),
    )
    eval_context.step_cache[cache_key] = result
    return result


def _pp_microbatch_shape(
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


def _eval_pp_step_serial(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    base_shape: StepShape,
    local_batch: int,
) -> tuple[float, str]:
    """Return PP-serialized (serial_cycle_s, binding) for a batched step shape."""
    batch = max(1, local_batch)
    pp = parallel.pp
    if pp <= 1:
        floor = _eval_cached_step_floor(
            eval_context, topology, parallel, replace(base_shape, batch=batch)
        )
        return floor.serial_estimate_s, floor.binding
    plan = pp_microbatch_plan(batch, pp, fill_all_stages=base_shape.prefill_tokens > 0)
    microbatches = sum(count for _, count in plan)
    full_parallel = replace(parallel, pp=1)
    return _pp_cycle_serial(
        plan,
        pp,
        lambda rows: _eval_cached_step_floor(
            eval_context,
            topology,
            parallel,
            _pp_microbatch_shape(base_shape, rows, microbatches),
        ),
        lambda rows: _eval_cached_step_floor(
            eval_context,
            topology,
            full_parallel,
            _pp_microbatch_shape(base_shape, rows, microbatches),
        ),
    )


def _clamp_resident_batch(
    eval_context: _SolveContext,
    parallel: Parallel,
    b_start: int,
) -> tuple[int, HbmBreakdown] | None:
    """Decrease resident batch until HBM usage fits within hbm_limit_b."""
    resident_batch = b_start
    include_mtp_kv = eval_context.spec_k > 0
    hbm_bd = hbm_breakdown_per_core_bytes(
        eval_context.geometry,
        eval_context.dtypes,
        parallel,
        SeqKvLayout(
            resident_batch,
            eval_context.ctx_full,
            include_mtp_kv=include_mtp_kv,
        ),
        chip=eval_context.chip,
    )
    while resident_batch > 1 and hbm_bd.total > eval_context.hbm_limit_b:
        resident_batch -= 1
        hbm_bd = hbm_breakdown_per_core_bytes(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            SeqKvLayout(
                resident_batch,
                eval_context.ctx_full,
                include_mtp_kv=include_mtp_kv,
            ),
            chip=eval_context.chip,
        )
    if hbm_bd.total > eval_context.hbm_limit_b:
        return None
    return resident_batch, hbm_bd


def _find_prefill_options(
    eval_context: _SolveContext,
    topos: list[SliceTopology],
) -> tuple[list[_PrefillOption], float]:
    """Enumerate all legal, HBM-feasible prefill configurations, collapsing residual."""
    prefill_options: list[_PrefillOption] = []
    min_req_ttft_ms = math.inf
    include_mtp_kv = eval_context.spec_k > 0
    for topology in topos:
        if (
            eval_context.prefill_topology is not None
            and topology.name != eval_context.prefill_topology
        ):
            continue
        offload_b_per_core = (
            float(eval_context.scenario.kv_offload_gb)
            * UNIT_GIGA
            / float(max(1, topology.num_cores))
        )
        for base_parallel in _candidate_prefill_parallels(
            eval_context.geometry, topology
        ):
            best_opt: _PrefillOption | None = None
            min_mode_floor_ttft_ms = math.inf
            feasible_parallels: list[Parallel] = []
            for parallel in _candidate_residual_parallels(
                eval_context.geometry, base_parallel
            ):
                hbm_bd = hbm_breakdown_per_core_bytes(
                    eval_context.geometry,
                    eval_context.dtypes,
                    parallel,
                    SeqKvLayout(
                        1,
                        eval_context.scenario.isl,
                        include_mtp_kv=include_mtp_kv,
                    ),
                    chip=eval_context.chip,
                )
                if hbm_bd.total > eval_context.hbm_limit_b:
                    continue
                feasible_parallels.append(parallel)
                prefill_timing = _prefill_chunk_timing(
                    eval_context,
                    topology,
                    parallel,
                    eval_context.scenario.prefix_hit_rate,
                )
                ttft_ms = prefill_timing.ttft_s * UNIT_MILLIS_PER_SECOND
                floor_ttft_ms = prefill_timing.hard_ttft_s * UNIT_MILLIS_PER_SECOND
                min_mode_floor_ttft_ms = min(min_mode_floor_ttft_ms, floor_ttft_ms)
                rate_p = prefill_timing.rate_per_s
                w_base_p = hbm_footprint_per_core_bytes(
                    eval_context.geometry,
                    eval_context.dtypes,
                    parallel,
                    SeqKvLayout(0, 0),
                    chip=eval_context.chip,
                )
                kv_b_p, fixed_kv_p = kv_bytes_per_core_parts(
                    eval_context.geometry,
                    eval_context.dtypes,
                    parallel,
                    eval_context.scenario.isl,
                    physical=False,
                    include_mtp_kv=include_mtp_kv,
                    chip=eval_context.chip,
                )
                cand_opt = _PrefillOption(
                    topology=topology,
                    parallel=parallel,
                    ttft_ms=ttft_ms,
                    floor_ttft_ms=floor_ttft_ms,
                    rate_p=rate_p,
                    hbm_bd=hbm_bd,
                    binding=prefill_timing.binding,
                    w_base_b=w_base_p,
                    kv_bytes_per_tok=kv_b_p,
                    fixed_kv_per_seq_b=fixed_kv_p,
                    offload_b_per_core=offload_b_per_core,
                )
                if best_opt is None or cand_opt.ttft_ms < best_opt.ttft_ms - 1e-12:
                    best_opt = cand_opt
            if best_opt is None:
                continue
            min_req_ttft_ms = min(min_req_ttft_ms, min_mode_floor_ttft_ms)
            prefill_options.append(
                replace(
                    best_opt,
                    floor_ttft_ms=min_mode_floor_ttft_ms,
                    floor_parallels=tuple(feasible_parallels),
                )
            )
    return prefill_options, min_req_ttft_ms


@dataclass(frozen=True, slots=True)
class _MixedStepFloors:
    """PP-aware decode, mixed-chunk, and pure-chunk step floors at one batch."""

    n_chunks_c: int
    decode_serial_s: float
    decode_binding: str
    mix_serial_s: float
    mix_binding: str
    pure_chunk_serial_s: float
    decode_floor: FloorTimes


@dataclass(frozen=True, slots=True)
class _MixedCycleTimings:
    """Self-consistent per-request mixed-mode timings on one DP replica."""

    n_chunks_c: int
    replica_req_time_s: float
    ttft_own_s: float
    decode_req_s: float
    eff_decode_step_s: float
    p_mix: float
    binding: str
    decode_floor: FloorTimes


@dataclass(frozen=True, slots=True)
class _MixedBucketAggregate:
    """Rate-weighted mixed-mode cycle aggregates across DP replica buckets."""

    n_chunks_c: int
    server_cap_rate: float
    ttft_own_s: float
    decode_req_s: float
    eff_decode_step_s: float
    p_mix: float
    binding: str
    decode_floor: FloorTimes


@dataclass(frozen=True, slots=True)
class _ClampedMixedState:
    """Clamped resident batch, KV hit rate, and mixed-cycle timings at one state."""

    resident_batch: int
    hbm_bd: HbmBreakdown
    cap_tok_int: int | None
    eff_hit_rate: float
    agg: _MixedBucketAggregate
    ttft_in_server_s: float
    service_time_s: float


def _chunk_span(
    isl: int, prefill_chunk: int, hit_rate: float
) -> tuple[int, float, float]:
    """Split one request's new prompt tokens into equal chunk steps.

    The n chunk steps together charge exactly the uncached prompt tokens, so
    one token past a chunk multiple adds one more step of about the same total
    work rather than one more full chunk.

    Args:
        isl: Prompt length in tokens.
        prefill_chunk: Scheduler chunk size in tokens.
        hit_rate: Prefix-cache hit rate applied to the prompt.

    Returns:
        (n_chunks, avg_chunk_tokens, avg_prior_tokens): the chunk-step count,
        the new tokens per step, and the mean prior context per step.
    """
    eff_isl = max(1, math.ceil((1.0 - hit_rate) * isl))
    n_chunks = max(1, math.ceil(eff_isl / max(1, prefill_chunk)))
    avg_chunk_tokens, avg_prior_tokens = _chunk_span_for_count(isl, n_chunks, hit_rate)
    return n_chunks, avg_chunk_tokens, avg_prior_tokens


def _chunk_span_for_count(
    isl: int, n_chunks: int, hit_rate: float
) -> tuple[float, float]:
    """Split one request's new prompt tokens into ``n_chunks`` equal steps.

    Args:
        isl: Prompt length in tokens.
        n_chunks: Number of equal chunk steps.
        hit_rate: Prefix-cache hit rate applied to the prompt.

    Returns:
        (avg_chunk_tokens, avg_prior_tokens): the new tokens per step and the
        mean prior context per step.
    """
    eff_isl = max(1, math.ceil((1.0 - hit_rate) * isl))
    cached_prefix = max(0, isl - eff_isl)
    avg_chunk_tokens = float(eff_isl) / float(max(1, n_chunks))
    # Chunk k starts after k * avg tokens; the mean over k = 0..n-1 is
    # (n - 1) / 2 chunks, i.e. half of the tokens outside one chunk.
    avg_prior_tokens = cached_prefix + CAUSAL_MIDPOINT_HALF * (
        float(eff_isl) - avg_chunk_tokens
    )
    return avg_chunk_tokens, avg_prior_tokens


def _eval_pure_chunk_step_floor(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    hit_rate: float,
) -> StepFloor:
    """Evaluate one pure-prefill chunk floor at the scenario chunk size.

    Args:
        eval_context: Solve context with the prompt and chunk size.
        topology: Slice topology.
        parallel: Parallel layout.
        hit_rate: Prefix-cache hit rate applied to the prompt.

    Returns:
        Floor of one chunk step.
    """
    n_chunks, _, _ = _chunk_span(
        eval_context.scenario.isl, eval_context.scenario.prefill_chunk, hit_rate
    )
    return _eval_chunk_step_floor_for_count(
        eval_context, topology, parallel, (hit_rate, n_chunks)
    )


def _eval_chunk_step_floor_for_count(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    hit_and_count: tuple[float, int],
) -> StepFloor:
    """Evaluate one prefill step that carries 1 / n of the uncached prompt.

    Args:
        eval_context: Solve context with the prompt length.
        topology: Slice topology.
        parallel: Parallel layout.
        hit_and_count: (prefix-cache hit rate, number of equal chunk steps).

    Returns:
        Floor of one chunk step.
    """
    hit_rate, n_chunks = hit_and_count
    chunk_tokens, avg_prior = _chunk_span_for_count(
        eval_context.scenario.isl, n_chunks, hit_rate
    )
    mix_span = avg_prior + chunk_tokens
    return _eval_cached_step_floor(
        eval_context,
        topology,
        parallel,
        StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            state_writes=0,
            prefill_tokens=round(mix_span),
            prefix_hit_rate=avg_prior / mix_span if mix_span > 0.0 else 0.0,
        ),
    )


@dataclass(frozen=True, slots=True)
class _PrefillTiming:
    """Chunked prefill timing for one request on one layout."""

    ttft_s: float
    hard_ttft_s: float
    rate_per_s: float
    binding: str


def _pp_chunk_interval_lower_bound(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    hit_rate: float,
    interval: tuple[int, int],
) -> tuple[float, float]:
    """Return provable ``(ttft_s, hard_ttft_s)`` lower bounds on ``[lo, hi]``.

    For every ``n`` in ``[lo, hi]``, uncached chunk tokens are at least
    ``chunk_tokens(hi)``, cached prior tokens are at least ``avg_prior(lo)``,
    and the pipeline step multiplier is at least ``lo + pp - 1``.

    Args:
        eval_context: Solve context holding prompt length and step cache.
        topology: Slice topology.
        parallel: Parallel layout with ``pp >= 2``.
        hit_rate: Prefix-cache hit rate applied to the prompt.
        interval: Inclusive ``(lo, hi)`` chunk-count interval.

    Returns:
        Lower bounds ``(lb_ttft_s, lb_hard_ttft_s)`` valid for all ``n`` in
        ``[lo, hi]``.
    """
    lo, hi = interval
    isl = eval_context.scenario.isl
    min_chunk, _ = _chunk_span_for_count(isl, hi, hit_rate)
    _, min_prior = _chunk_span_for_count(isl, lo, hit_rate)
    lb_uncached = max(1, math.floor(min_chunk))
    lb_cached = max(0, math.floor(min_prior))
    lb_total = lb_uncached + lb_cached
    lb_hit = (
        min(1.0, (lb_cached / float(lb_total)) + _PP_CHUNK_LB_HIT_EPS)
        if lb_cached > 0
        else 0.0
    )
    floor = _eval_cached_step_floor(
        eval_context,
        topology,
        parallel,
        StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            state_writes=0,
            prefill_tokens=lb_total,
            prefix_hit_rate=lb_hit,
        ),
    )
    scale = float(lo + parallel.pp - 1)
    return (scale * floor.serial_estimate_s, scale * floor.hard_floor_s)


def _chunk_metric(entry: tuple[StepFloor, float, float], *, use_hard: bool) -> float:
    """Return the selected TTFT or hard-floor metric from a cached chunk tuple."""
    return entry[2] if use_hard else entry[1]


def _pp_chunk_ladder_intervals(
    start: int, end: int, ladder: tuple[int, ...]
) -> list[tuple[int, int]]:
    """Partition ``[start, end]`` at already-evaluated ladder counts."""
    intervals: list[tuple[int, int]] = []
    cursor = start
    for cut in ladder:
        if start <= cut < end:
            intervals.append((cursor, cut))
            cursor = cut + 1
    intervals.append((cursor, end))
    return intervals


def _pp_chunk_can_prune(
    eval_lb: Callable[[int, int], tuple[float, float]],
    state: _PpChunkSearchState,
    interval_pp: tuple[int, int, int],
    best_val: float,
    *,
    use_hard: bool,
) -> bool:
    """Return whether sound lower bounds prove ``[lo, hi]`` cannot beat ``best_val``."""
    lo, hi, pp = interval_pp
    cached_hi = state.table.get(hi)
    if cached_hi is not None:
        hi_step = (
            cached_hi[0].hard_floor_s if use_hard else cached_hi[0].serial_estimate_s
        )
        if float(lo + pp - 1) * hi_step < best_val - _PP_CHUNK_BNB_PRUNE_EPS:
            return False
    lb_t, lb_h = eval_lb(lo, hi)
    lb_val = lb_h if use_hard else lb_t
    return lb_val >= best_val - _PP_CHUNK_BNB_PRUNE_EPS


def _pp_chunk_exact_search_metric(
    eval_n: Callable[[int], tuple[StepFloor, float, float]],
    eval_lb: Callable[[int, int], tuple[float, float]],
    state: _PpChunkSearchState,
    params: tuple[int, int, int, int],
    *,
    use_hard: bool,
) -> int:
    """Find the exact minimizing count over ``[start, end]`` for one metric.

    Partitions ``[start, end]`` at already-evaluated ladder counts and skips
    ``eval_lb`` whenever ``(lo + pp - 1) * floor(hi)`` already lies below the
    incumbent (since the true interval lower bound can never exceed it).

    Args:
        eval_n: Cached evaluator returning ``(floor, ttft_s, hard_ttft_s)``.
        eval_lb: Sound interval lower-bound evaluator for ``(lo, hi)``.
        state: Shared per-layout chunk search cache holding ``table`` and ``ladder``.
        params: ``(pp, start, end, incumbent_n)`` bounds and starting incumbent.
        use_hard: False for TTFT (``serial_estimate_s``), True for hard floor.

    Returns:
        Exact minimizing count across ``incumbent_n`` and ``[start, end]``.
    """
    pp, start, end, best_n = params
    if start > end:
        return best_n
    best_val = _chunk_metric(eval_n(best_n), use_hard=use_hard)
    stack = list(reversed(_pp_chunk_ladder_intervals(start, end, state.ladder)))
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= _PP_CHUNK_EXACT_LEAF_SPAN:
            for count in range(lo, hi + 1):
                val = _chunk_metric(eval_n(count), use_hard=use_hard)
                if (val, count) < (best_val, best_n):
                    best_n, best_val = count, val
            continue
        if _pp_chunk_can_prune(
            eval_lb, state, (lo, hi, pp), best_val, use_hard=use_hard
        ):
            continue
        raw_mid = (
            math.isqrt(lo * hi)
            if hi > _PP_CHUNK_GEOM_SPLIT_FACTOR * lo
            else (lo + hi) // 2
        )
        mid = max(lo + 1, raw_mid)
        stack.append((mid + 1, hi))
        stack.append((lo, mid))
    return best_n


def _pp_chunk_refine_unimodal(
    eval_n: Callable[[int], tuple[StepFloor, float, float]],
    bracket: tuple[int, int],
    best_n: int,
    *,
    use_hard: bool,
) -> int:
    """Refine a candidate bracket ``[lo, hi]`` with ternary steps and leaf scan.

    Args:
        eval_n: Cached evaluator returning ``(floor, ttft_s, hard_ttft_s)``.
        bracket: Inclusive ``(lo, hi)`` search bracket.
        best_n: Starting incumbent count.
        use_hard: False for TTFT (``serial_estimate_s``), True for hard floor.

    Returns:
        Best count found across ``best_n`` and the refined bracket.
    """
    lo, hi = bracket
    best_val = _chunk_metric(eval_n(best_n), use_hard=use_hard)
    while hi - lo > _PP_CHUNK_REFINE_LEAF_SPAN:
        m1 = lo + (hi - lo) // 3
        m2 = hi - (hi - lo) // 3
        v1 = _chunk_metric(eval_n(m1), use_hard=use_hard)
        v2 = _chunk_metric(eval_n(m2), use_hard=use_hard)
        if v1 < best_val or (v1 == best_val and m1 < best_n):
            best_n, best_val = m1, v1
        if v2 < best_val or (v2 == best_val and m2 < best_n):
            best_n, best_val = m2, v2
        if v1 <= v2:
            hi = m2
        else:
            lo = m1
    for count in range(lo, hi + 1):
        val = _chunk_metric(eval_n(count), use_hard=use_hard)
        if val < best_val or (val == best_val and count < best_n):
            best_n, best_val = count, val
    return best_n


def _init_pp_chunk_ladder(
    eval_n: Callable[[int], tuple[StepFloor, float, float]],
    state: _PpChunkSearchState,
    eff_isl: int,
) -> None:
    """Populate the cap-independent power-of-two ladder and HBM-crossing bracket.

    Args:
        eval_n: Cached evaluator returning ``(floor, ttft_s, hard_ttft_s)``.
        state: Per-layout chunk search state populated in place.
        eff_isl: Uncached prompt tokens.
    """
    ladder: list[int] = []
    probe = 1
    best_t_n = 1
    best_h_n = 1
    _, best_t_v, best_h_v = eval_n(1)
    hbm_lo = 1
    hbm_hi = eff_isl
    found_hbm = False
    while True:
        floor, ttft_v, hard_v = eval_n(probe)
        ladder.append(probe)
        if ttft_v < best_t_v or (ttft_v == best_t_v and probe < best_t_n):
            best_t_n, best_t_v = probe, ttft_v
        if hard_v < best_h_v or (hard_v == best_h_v and probe < best_h_n):
            best_h_n, best_h_v = probe, hard_v
        if not found_hbm:
            if floor.hbm_bound_s >= floor.hard_floor_s - _PP_CHUNK_BNB_PRUNE_EPS:
                hbm_hi = probe
                found_hbm = True
            else:
                hbm_lo = probe
        if probe >= eff_isl:
            break
        if (
            found_hbm
            and ttft_v > best_t_v * _PP_CHUNK_LADDER_STOP_RATIO
            and hard_v > best_h_v * _PP_CHUNK_LADDER_STOP_RATIO
        ):
            break
        probe = min(eff_isl, max(probe + 1, probe * 2))
    t_idx = ladder.index(best_t_n)
    state.ladder = tuple(ladder)
    state.seed_t_n = best_t_n
    state.t_lo = ladder[max(0, t_idx - 1)]
    state.t_hi = ladder[min(len(ladder) - 1, t_idx + 1)]
    state.seed_h_n = best_h_n
    state.hbm_lo = hbm_lo
    state.hbm_hi = hbm_hi
    state.found_hbm = found_hbm


def _certify_pp_chunk_unconstrained_hard(
    eval_n: Callable[[int], tuple[StepFloor, float, float]],
    eval_lb: Callable[[int, int], tuple[float, float]],
    state: _PpChunkSearchState,
    pp: int,
    eff_isl: int,
) -> int:
    """Locate and right-tail-certify the unconstrained hard-floor optimum.

    Uses binary search on the compute-to-HBM crossing bracket ``[hbm_lo, hbm_hi]``
    and certifies ``[n + 1, eff_isl]`` with exact branch-and-bound so cap
    monotonicity holds for every tighter ``min_chunks`` without scanning
    hundreds of compute-bound interior integers.

    Args:
        eval_n: Cached evaluator returning ``(floor, ttft_s, hard_ttft_s)``.
        eval_lb: Sound interval lower-bound evaluator for ``(lo, hi)``.
        state: Shared per-layout chunk search state.
        pp: Pipeline parallel stage count (``>= 2``).
        eff_isl: Uncached prompt tokens.

    Returns:
        Right-tail-certified unconstrained hard-floor chunk count.
    """
    if state.found_hbm and state.hbm_hi > state.hbm_lo:
        lo_c, hi_c = state.hbm_lo, state.hbm_hi
        while hi_c - lo_c > _PP_CHUNK_REFINE_LEAF_SPAN:
            mid_c = (lo_c + hi_c) // 2
            floor_m = eval_n(mid_c)[0]
            if floor_m.hbm_bound_s >= floor_m.hard_floor_s - _PP_CHUNK_BNB_PRUNE_EPS:
                hi_c = mid_c
            else:
                lo_c = mid_c
        win_lo = max(1, lo_c - _PP_CHUNK_CROSS_LEFT_PAD)
        win_hi = min(eff_isl, hi_c + 1)
        cross_n = min(range(win_lo, win_hi + 1), key=lambda c: (eval_n(c)[2], c))
        right_n = _pp_chunk_exact_search_metric(
            eval_n, eval_lb, state, (pp, cross_n + 1, eff_isl, cross_n), use_hard=True
        )
        if eval_n(right_n)[2] <= eval_n(state.seed_h_n)[2]:
            return right_n
    h_idx = state.ladder.index(state.seed_h_n)
    h_bracket = (
        state.ladder[max(0, h_idx - 1)],
        state.ladder[min(len(state.ladder) - 1, h_idx + 1)],
    )
    cand_h = _pp_chunk_refine_unimodal(eval_n, h_bracket, state.seed_h_n, use_hard=True)
    return _pp_chunk_exact_search_metric(
        eval_n, eval_lb, state, (pp, cand_h + 1, eff_isl, cand_h), use_hard=True
    )


def _solve_pp_chunk_ttft_n(
    eval_n: Callable[[int], tuple[StepFloor, float, float]],
    eval_lb: Callable[[int, int], tuple[float, float]],
    state: _PpChunkSearchState,
    bounds_pp: tuple[int, int, int],
) -> int:
    """Return cap-monotone TTFT-minimizing chunk count for ``min_chunks``."""
    min_chunks, eff_isl, pp = bounds_pp
    if min_chunks > state.t_hi:
        eval_n(min_chunks)
        return _pp_chunk_exact_search_metric(
            eval_n,
            eval_lb,
            state,
            (pp, min_chunks + 1, eff_isl, min_chunks),
            use_hard=False,
        )
    if state.certified_t_n is None:
        cand_t = _pp_chunk_refine_unimodal(
            eval_n, (state.t_lo, state.t_hi), state.seed_t_n, use_hard=False
        )
        state.certified_t_n = _pp_chunk_exact_search_metric(
            eval_n, eval_lb, state, (pp, cand_t + 1, eff_isl, cand_t), use_hard=False
        )
    if min_chunks <= state.certified_t_n:
        return state.certified_t_n
    return _pp_chunk_exact_search_metric(
        eval_n,
        eval_lb,
        state,
        (pp, min_chunks + 1, eff_isl, min_chunks),
        use_hard=False,
    )


def _solve_pp_chunk_hard_n(
    eval_n: Callable[[int], tuple[StepFloor, float, float]],
    eval_lb: Callable[[int, int], tuple[float, float]],
    state: _PpChunkSearchState,
    bounds_pp: tuple[int, int, int],
) -> int:
    """Return cap-monotone hard-floor-minimizing chunk count for ``min_chunks``."""
    min_chunks, eff_isl, pp = bounds_pp
    if state.found_hbm and min_chunks > state.hbm_hi:
        eval_n(min_chunks)
        return _pp_chunk_exact_search_metric(
            eval_n,
            eval_lb,
            state,
            (pp, min_chunks + 1, eff_isl, min_chunks),
            use_hard=True,
        )
    if state.certified_h_n is None:
        state.certified_h_n = _certify_pp_chunk_unconstrained_hard(
            eval_n, eval_lb, state, pp, eff_isl
        )
    if min_chunks <= state.certified_h_n:
        return state.certified_h_n
    return _pp_chunk_exact_search_metric(
        eval_n,
        eval_lb,
        state,
        (pp, min_chunks + 1, eff_isl, min_chunks),
        use_hard=True,
    )


def _solve_pp_chunk_optima(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    hit_rate: float,
    bounds: tuple[int, int],
) -> tuple[int, StepFloor, float, float]:
    """Solve cap-monotone PP > 1 TTFT and hard optima over ``[min_chunks, eff_isl]``.

    Args:
        eval_context: Solve context holding chunk evaluation and search caches.
        topology: Slice topology.
        parallel: Parallel layout with ``pp >= 2``.
        hit_rate: Prefix-cache hit rate applied to the prompt.
        bounds: ``(min_chunks, eff_isl)`` search range bounds.

    Returns:
        ``(best_chunks, best_floor, best_ttft_s, best_hard_ttft_s)``.
    """
    raw_min_chunks, eff_isl = bounds
    min_chunks = min(raw_min_chunks, eff_isl)
    key = (topology.name, parallel, hit_rate, eff_isl)
    state = eval_context.prefill_chunk_states.get(key)
    if state is None:
        state = _PpChunkSearchState()
        eval_context.prefill_chunk_states[key] = state
    pp = parallel.pp

    def _eval_n(n_chunks: int) -> tuple[StepFloor, float, float]:
        """Evaluate and cache ``(floor, ttft_s, hard_ttft_s)`` for ``n_chunks``."""
        cached = state.table.get(n_chunks)
        if cached is not None:
            return cached
        floor = _eval_chunk_step_floor_for_count(
            eval_context, topology, parallel, (hit_rate, n_chunks)
        )
        scale = float(n_chunks + pp - 1)
        result = (floor, scale * floor.serial_estimate_s, scale * floor.hard_floor_s)
        state.table[n_chunks] = result
        return result

    def _eval_lb(lo: int, hi: int) -> tuple[float, float]:
        """Evaluate sound interval lower bounds on ``[lo, hi]``."""
        return _pp_chunk_interval_lower_bound(
            eval_context, topology, parallel, hit_rate, (lo, hi)
        )

    cached_opt = state.optima.get(min_chunks)
    if cached_opt is None:
        if not state.ladder:
            _init_pp_chunk_ladder(_eval_n, state, eff_isl)
        bounds_pp = (min_chunks, eff_isl, pp)
        cached_opt = (
            _solve_pp_chunk_ttft_n(_eval_n, _eval_lb, state, bounds_pp),
            _solve_pp_chunk_hard_n(_eval_n, _eval_lb, state, bounds_pp),
        )
        state.optima[min_chunks] = cached_opt
    best_t_n, best_h_n = cached_opt
    best_floor, best_ttft_s, _ = _eval_n(best_t_n)
    best_hard_ttft_s = _eval_n(best_h_n)[2]
    return (best_t_n, best_floor, best_ttft_s, best_hard_ttft_s)


def _prefill_chunk_timing(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    hit_rate: float,
    *,
    chunk_cap: int | None = None,
) -> _PrefillTiming:
    """Price one request's prefill as equal chunk steps through the PP pipeline.

    The n chunks enter the pipeline one step apart, so the first token leaves
    after ``n + pp - 1`` chunk steps and the pipeline finishes one request
    every ``n`` steps per DP replica. With PP 1 there is no fill to hide, so
    the prompt runs as the fewest chunks the cap allows. With PP > 1 a
    cap-independent ladder plus HBM-crossing refinement and exact right-tail
    branch-and-bound minimizes TTFT and the hard floor over ``[min_chunks, eff_isl]``,
    so tightening ``chunk_cap`` never lowers TTFT or the hard floor.

    Args:
        eval_context: Solve context with the scenario prompt.
        topology: Slice topology.
        parallel: Parallel layout.
        hit_rate: Prefix-cache hit rate applied to the prompt.
        chunk_cap: Largest chunk in tokens, or None when prefill picks its own
            chunk size (disagg prefill).

    Returns:
        TTFT, hard-floor TTFT, request rate, and binding at the chosen count.
        The hard-floor TTFT never exceeds the TTFT.
    """
    eff_isl = max(1, math.ceil((1.0 - hit_rate) * eval_context.scenario.isl))
    min_chunks = (
        1 if chunk_cap is None else max(1, math.ceil(eff_isl / max(1, chunk_cap)))
    )
    pp = max(1, parallel.pp)
    if pp <= 1:
        best_floor = _eval_chunk_step_floor_for_count(
            eval_context, topology, parallel, (hit_rate, min_chunks)
        )
        best_chunks = min_chunks
        best_ttft_s = float(min_chunks) * best_floor.serial_estimate_s
        best_hard_ttft_s = float(min_chunks) * best_floor.hard_floor_s
    else:
        best_chunks, best_floor, best_ttft_s, best_hard_ttft_s = _solve_pp_chunk_optima(
            eval_context, topology, parallel, hit_rate, (min_chunks, eff_isl)
        )
    return _PrefillTiming(
        ttft_s=best_ttft_s,
        hard_ttft_s=best_hard_ttft_s,
        rate_per_s=float(max(1, parallel.dp))
        / max(1e-9, float(best_chunks) * best_floor.serial_estimate_s),
        binding=best_floor.binding,
    )


def _eval_mixed_step_floors(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    resident_batch: int,
    eff_hit_rate: float,
) -> _MixedStepFloors:
    """Evaluate PP-aware decode, mixed-chunk, and pure-chunk serial step floors."""
    n_chunks_c, chunk_tokens, avg_prior = _chunk_span(
        eval_context.scenario.isl, eval_context.scenario.prefill_chunk, eff_hit_rate
    )
    mix_span = avg_prior + chunk_tokens
    mix_pre_total = round(mix_span)
    mix_hit_rate = avg_prior / mix_span if mix_span > 0.0 else 0.0
    shared_tok = round(eff_hit_rate * eval_context.scenario.isl)
    pure_chunk_floor = _eval_pure_chunk_step_floor(
        eval_context, topology, parallel, eff_hit_rate
    )
    pure_chunk_serial_s = pure_chunk_floor.serial_estimate_s
    decode_serial_s, _, decode_binding, decode_floor_times = (
        _eval_pp_decode_floor_times(
            eval_context, topology, parallel, resident_batch, shared_tok
        )
    )
    if resident_batch < _MIN_MIXED_RESIDENT_BATCH:
        return _MixedStepFloors(
            n_chunks_c=n_chunks_c,
            decode_serial_s=decode_serial_s,
            decode_binding=decode_binding,
            mix_serial_s=pure_chunk_serial_s,
            mix_binding=pure_chunk_floor.binding,
            pure_chunk_serial_s=pure_chunk_serial_s,
            decode_floor=decode_floor_times,
        )
    decode_rows = resident_batch - 1
    prev_decode_serial_s, _, prev_decode_binding = _eval_pp_decode_cycle(
        eval_context,
        _PpDecodeQuery(topology, parallel, decode_rows, shared_tok),
        need_hard_floor=False,
    )
    if eval_context.spec_k > 0:
        ver_only_serial_s, _ = _eval_pp_step_serial(
            eval_context,
            topology,
            parallel,
            StepShape(
                batch=decode_rows,
                rows_per_seq=eval_context.spec_k + 1,
                context=eval_context.ctx_mid,
                state_writes=1,
                shared_prefix_tokens=shared_tok,
            ),
            decode_rows,
        )
    else:
        ver_only_serial_s = prev_decode_serial_s
    # Both cycles share one microbatch plan and the spec cycle adds the draft
    # modules to the same verify shape, so this difference is the draft share.
    draft_serial_s = prev_decode_serial_s - ver_only_serial_s
    mix_verify_full_s, mix_verify_binding = _eval_pp_step_serial(
        eval_context,
        topology,
        parallel,
        StepShape(
            batch=decode_rows,
            rows_per_seq=eval_context.spec_k + 1,
            context=eval_context.ctx_mid,
            state_writes=1,
            prefill_tokens=mix_pre_total,
            prefix_hit_rate=mix_hit_rate,
            shared_prefix_tokens=shared_tok,
        ),
        decode_rows,
    )
    mix_full_serial_s = mix_verify_full_s + draft_serial_s
    mix_serial_s = mix_full_serial_s
    mix_binding = _binding_of_largest(
        (mix_verify_full_s, mix_verify_binding),
        (draft_serial_s, prev_decode_binding),
    )
    pipelined_serial_s = prev_decode_serial_s + pure_chunk_serial_s
    if parallel.pp > 1 and pipelined_serial_s < mix_full_serial_s:
        mix_serial_s = pipelined_serial_s
        mix_binding = _binding_of_largest(
            (prev_decode_serial_s, prev_decode_binding),
            (pure_chunk_serial_s, pure_chunk_floor.binding),
        )
    return _MixedStepFloors(
        n_chunks_c=n_chunks_c,
        decode_serial_s=decode_serial_s,
        decode_binding=decode_binding,
        mix_serial_s=mix_serial_s,
        mix_binding=mix_binding,
        pure_chunk_serial_s=pure_chunk_serial_s,
        decode_floor=decode_floor_times,
    )


def _solve_mixed_cycle_timings(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    resident_batch: int,
    eff_hit_rate: float,
) -> _MixedCycleTimings:
    """Compute self-consistent chunked prefill and decode timings per request."""
    dec_steps = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    floors = _eval_mixed_step_floors(
        eval_context, topology, parallel, resident_batch, eff_hit_rate
    )
    n_chunks = float(floors.n_chunks_c)
    batch_f = float(max(1, resident_batch))
    t_decode = floors.decode_serial_s
    t_mix = floors.mix_serial_s
    t_pure = floors.pure_chunk_serial_s
    pp_bubble_s = float(parallel.pp - 1) * t_pure
    if dec_steps <= 0.0:
        replica_req_time_s = n_chunks * t_pure
        decode_req_s = 0.0
        ttft_own_s = batch_f * replica_req_time_s + pp_bubble_s
        eff_decode_step_s = t_decode
        p_mix = 0.0
    elif float(resident_batch - 1) * n_chunks <= dec_steps:
        other_chunks = float(resident_batch - 1) * n_chunks
        decode_req_s = (dec_steps - other_chunks) * t_decode + other_chunks * t_mix
        if resident_batch < _MIN_MIXED_RESIDENT_BATCH:
            ttft_own_s = n_chunks * t_pure + pp_bubble_s
            replica_req_time_s = ttft_own_s + decode_req_s
        else:
            # The first token still drains the pipeline after the last chunk,
            # at every resident batch.
            ttft_own_s = n_chunks * t_mix + pp_bubble_s
            replica_req_time_s = (
                n_chunks * t_mix
                + ((n_chunks + dec_steps) / batch_f - n_chunks) * t_decode
            )
        eff_decode_step_s = decode_req_s / dec_steps
        p_mix = (
            0.0
            if resident_batch < _MIN_MIXED_RESIDENT_BATCH
            else (batch_f * n_chunks) / (n_chunks + dec_steps)
        )
    else:
        mixed_chunks_per_req = dec_steps / float(resident_batch - 1)
        replica_req_time_s = (
            mixed_chunks_per_req * t_mix + (n_chunks - mixed_chunks_per_req) * t_pure
        )
        decode_req_s = dec_steps * t_mix
        ttft_own_s = batch_f * replica_req_time_s - decode_req_s + pp_bubble_s
        eff_decode_step_s = t_mix
        p_mix = 1.0
    binding = (
        f"dec:{floors.decode_binding},mix:{floors.mix_binding}"
        if p_mix > 0.0
        else floors.decode_binding
    )
    return _MixedCycleTimings(
        n_chunks_c=floors.n_chunks_c,
        replica_req_time_s=replica_req_time_s,
        ttft_own_s=ttft_own_s,
        decode_req_s=decode_req_s,
        eff_decode_step_s=eff_decode_step_s,
        p_mix=p_mix,
        binding=binding,
        decode_floor=floors.decode_floor,
    )


def _split_dp_replica_buckets(
    active_concurrency: int,
    resident_batch: int,
    dp: int,
) -> tuple[int, int, int, int]:
    """Split served requests across active DP replicas as (b_lo, n_lo, b_hi, n_hi)."""
    eff_dp = max(1, dp)
    c_served_int = max(1, min(active_concurrency, resident_batch * eff_dp))
    buckets = _split_rows_evenly(c_served_int, min(eff_dp, c_served_int))
    b_lo, n_lo = buckets[0]
    b_hi, n_hi = buckets[1] if len(buckets) > 1 else (b_lo, 0)
    return b_lo, n_lo, b_hi, n_hi


def _solve_mixed_dp_buckets(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    active_concurrency: int,
    bounds_and_hit: tuple[int, float],
) -> _MixedBucketAggregate:
    """Split active requests across DP replicas and rate-weight mixed timings."""
    resident_batch, eff_hit_rate = bounds_and_hit
    b_lo, n_lo, b_hi, n_hi = _split_dp_replica_buckets(
        active_concurrency, resident_batch, parallel.dp
    )
    lo = _solve_mixed_cycle_timings(
        eval_context, topology, parallel, b_lo, eff_hit_rate
    )
    rate_lo = float(n_lo) / max(1e-9, lo.replica_req_time_s)
    if n_hi <= 0:
        return _MixedBucketAggregate(
            n_chunks_c=lo.n_chunks_c,
            server_cap_rate=rate_lo,
            ttft_own_s=lo.ttft_own_s,
            decode_req_s=lo.decode_req_s,
            eff_decode_step_s=lo.eff_decode_step_s,
            p_mix=lo.p_mix,
            binding=lo.binding,
            decode_floor=lo.decode_floor,
        )
    hi = _solve_mixed_cycle_timings(
        eval_context, topology, parallel, b_hi, eff_hit_rate
    )
    rate_hi = float(n_hi) / max(1e-9, hi.replica_req_time_s)
    server_cap_rate = rate_lo + rate_hi
    weight_lo = rate_lo / max(1e-9, server_cap_rate)
    weight_hi = rate_hi / max(1e-9, server_cap_rate)
    return _MixedBucketAggregate(
        n_chunks_c=lo.n_chunks_c,
        server_cap_rate=server_cap_rate,
        ttft_own_s=weight_lo * lo.ttft_own_s + weight_hi * hi.ttft_own_s,
        decode_req_s=weight_lo * lo.decode_req_s + weight_hi * hi.decode_req_s,
        eff_decode_step_s=(
            weight_lo * lo.eff_decode_step_s + weight_hi * hi.eff_decode_step_s
        ),
        p_mix=weight_lo * lo.p_mix + weight_hi * hi.p_mix,
        binding=lo.binding if weight_lo >= weight_hi else hi.binding,
        decode_floor=lo.decode_floor if weight_lo >= weight_hi else hi.decode_floor,
    )


def _eval_clamped_mixed_state(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    concurrency_pair: tuple[int, int, int],
    bounds: _MixedPointBounds,
) -> _ClampedMixedState | None:
    """Clamp resident batch, compute effective KV hit rate, and solve mixed buckets."""
    concurrency, active_c_int, probe_batch = concurrency_pair
    clamped = _clamp_resident_batch(eval_context, parallel, probe_batch)
    if clamped is None:
        return None
    resident_batch, hbm_bd = clamped
    working_set_batch = max(1, math.ceil(concurrency / max(1, parallel.dp)))
    offload_b_per_core = (
        float(eval_context.scenario.kv_offload_gb)
        * UNIT_GIGA
        / float(max(1, topology.num_cores))
    )
    cap_tok, eff_hit_rate = kv_capacity_and_hit_rate(
        eval_context.geometry,
        eval_context.dtypes,
        parallel,
        resident_batch,
        KvFitInput(
            working_set_batch=working_set_batch,
            ctx_full=eval_context.ctx_full,
            hbm_limit_b=eval_context.hbm_limit_b,
            w_base_b=bounds.w_base_b,
            b_kv_phys_core=bounds.kv_bytes_per_tok,
            offload_b_per_core=offload_b_per_core,
            prefix_hit_rate=eval_context.scenario.prefix_hit_rate,
            kv_working_set_turns=eval_context.scenario.kv_working_set_turns,
            fixed_kv_per_seq_bytes=bounds.fixed_kv_per_seq_b,
        ),
        chip=eval_context.chip,
    )
    cap_tok_int = None if math.isinf(cap_tok) else int(cap_tok)
    agg = _solve_mixed_dp_buckets(
        eval_context, topology, parallel, active_c_int, (resident_batch, eff_hit_rate)
    )
    # The chunk cycle owns in-server TTFT at every resident batch, including
    # the lone request and its pipeline fill.
    ttft_in_server_s = agg.ttft_own_s
    service_time_s = ttft_in_server_s + agg.decode_req_s
    return _ClampedMixedState(
        resident_batch=resident_batch,
        hbm_bd=hbm_bd,
        cap_tok_int=cap_tok_int,
        eff_hit_rate=eff_hit_rate,
        agg=agg,
        ttft_in_server_s=ttft_in_server_s,
        service_time_s=service_time_s,
    )


def _solve_mixed_think_batch(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    concurrency: int,
    bounds: _MixedPointBounds,
) -> tuple[int, int]:
    """Resolve Little's-law active local batch and concurrency under clamped KV hit."""
    dp = max(1, parallel.dp)
    local_batch = max(1, math.ceil(concurrency / dp))
    think_s = eval_context.scenario.think_time_s
    if think_s is None or think_s <= 0.0:
        return local_batch, concurrency
    active_c_int = concurrency
    seen = {active_c_int}
    for _ in range(_THINK_FIXED_POINT_MAX_ITERS):
        probe_batch = min(bounds.b_hbm_max, max(1, math.ceil(active_c_int / dp)))
        state = _eval_clamped_mixed_state(
            eval_context,
            topology,
            parallel,
            (concurrency, active_c_int, probe_batch),
            bounds,
        )
        if state is None:
            break
        active_concurrency = (
            float(concurrency)
            * state.service_time_s
            / max(1e-9, state.service_time_s + think_s)
        )
        next_c_int = max(1, min(concurrency, math.ceil(active_concurrency)))
        if next_c_int == active_c_int:
            break
        if next_c_int in seen:
            active_c_int = max(active_c_int, next_c_int)
            break
        seen.add(next_c_int)
        active_c_int = next_c_int
    local_batch = max(1, math.ceil(active_c_int / dp))
    return local_batch, active_c_int


def _achieved_mixed_rate(
    eval_context: _SolveContext, concurrency: int, state: _ClampedMixedState
) -> float:
    """Return the request rate a mixed state serves: server cap or client loop.

    Args:
        eval_context: Solve context with the think time.
        concurrency: Client count.
        state: Clamped mixed state at one operating batch.

    Returns:
        The lower of the server cap rate and the closed-loop client rate.
    """
    think_s = eval_context.scenario.think_time_s
    if think_s is None:
        return state.agg.server_cap_rate
    client_rate = float(concurrency) / max(1e-9, state.service_time_s + think_s)
    return min(state.agg.server_cap_rate, client_rate)


def _rate_maximizing_mixed_state(
    eval_context: _SolveContext,
    layout: tuple[SliceTopology, Parallel],
    concurrency_pair: tuple[int, int],
    bounds: _MixedPointBounds,
    hbm_state: _ClampedMixedState,
) -> tuple[_ClampedMixedState, float]:
    """Pick the operating batch, at most the HBM cap, with the highest served rate.

    Below the knee batch, where the other residents' chunks fit inside one
    request's decode steps, a larger batch only adds decode rows. Past it,
    every decode step carries a chunk, so more residents can lower the rate.
    A scheduler then holds the extra clients in the queue, so the served rate
    stays at its maximum past the knee; the queue wait shows up in the
    Little's-law TTFT.

    Args:
        eval_context: Solve context.
        layout: (slice topology, parallel layout) of the mixed pool.
        concurrency_pair: (clients, active clients).
        bounds: Weight and KV bounds of the layout.
        hbm_state: State at the HBM-clamped resident batch.

    Returns:
        The state with the highest served rate over operating batches from the
        knee to the HBM-clamped batch, and that rate. Ties keep the smaller
        batch. The search scores a coarse grid of at most
        ``_OPERATING_BATCH_COARSE_PROBES`` batches, then every batch within one
        grid stride of the best coarse batch.
    """
    topology, parallel = layout
    concurrency, active_c_int = concurrency_pair
    dec_steps = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    knee_batch = max(
        1, math.floor(dec_steps / float(max(1, hbm_state.agg.n_chunks_c))) + 1
    )
    scored: dict[int, tuple[_ClampedMixedState, float]] = {
        hbm_state.resident_batch: (
            hbm_state,
            _achieved_mixed_rate(eval_context, concurrency, hbm_state),
        )
    }
    if dec_steps <= 0.0 or knee_batch >= hbm_state.resident_batch:
        return scored[hbm_state.resident_batch]

    def score(probe_batch: int) -> None:
        """Evaluate one operating batch once and record its served rate.

        Args:
            probe_batch: Operating batch per DP replica.
        """
        if probe_batch in scored:
            return
        probe = _eval_clamped_mixed_state(
            eval_context,
            topology,
            parallel,
            (concurrency, active_c_int, probe_batch),
            bounds,
        )
        if probe is not None:
            scored[probe_batch] = (
                probe,
                _achieved_mixed_rate(eval_context, concurrency, probe),
            )

    # Coarse pass over the knee-to-cap range, then every batch within one
    # stride of the best coarse batch.
    stride = max(
        1,
        math.ceil(
            (hbm_state.resident_batch - knee_batch) / _OPERATING_BATCH_COARSE_PROBES
        ),
    )
    for probe_batch in range(knee_batch, hbm_state.resident_batch, stride):
        score(probe_batch)
    coarse_best = max(scored, key=lambda batch: (scored[batch][1], -batch))
    for probe_batch in range(
        max(knee_batch, coarse_best - stride + 1),
        min(hbm_state.resident_batch, coarse_best + stride),
    ):
        score(probe_batch)
    best_batch = max(scored, key=lambda batch: (scored[batch][1], -batch))
    return scored[best_batch]


def _evaluate_mixed_point(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    concurrency: int,
    bounds: _MixedPointBounds,
) -> ParetoPoint | None:
    """Evaluate one concurrency target for a single-pool mixed serving configuration."""
    if bounds.b_hbm_max < 1:
        return None
    local_batch, active_c_int = _solve_mixed_think_batch(
        eval_context, topology, parallel, concurrency, bounds
    )
    b_start = min(local_batch, bounds.b_hbm_max)
    state = _eval_clamped_mixed_state(
        eval_context,
        topology,
        parallel,
        (concurrency, active_c_int, b_start),
        bounds,
    )
    if state is None:
        return None
    # The pool keeps the HBM-clamped resident capacity; the operating batch
    # may be smaller when that serves more requests per second.
    resident_batch = state.resident_batch
    hbm_bd = state.hbm_bd
    state, rate_req_s = _rate_maximizing_mixed_state(
        eval_context, (topology, parallel), (concurrency, active_c_int), bounds, state
    )
    cap_tok_int = state.cap_tok_int
    eff_hit_rate = state.eff_hit_rate
    agg = state.agg
    ttft_in_server_s = state.ttft_in_server_s
    think_s = eval_context.scenario.think_time_s
    ll_ttft_s = max(
        0.0,
        float(concurrency) / max(1e-9, rate_req_s)
        - agg.decode_req_s
        - (think_s or 0.0),
    )
    est_ttft_ms = max(ttft_in_server_s, ll_ttft_s) * UNIT_MILLIS_PER_SECOND
    est_tpot_ms = (
        agg.eff_decode_step_s
        * UNIT_MILLIS_PER_SECOND
        / eval_context.effective_accept_len
    )
    interactivity = UNIT_MILLIS_PER_SECOND / max(1e-6, est_tpot_ms)
    out_slice = rate_req_s * float(eval_context.scenario.osl)
    out_tput = out_slice / float(topology.num_chips)
    tot_tput = (
        rate_req_s
        * float(eval_context.scenario.isl + eval_context.scenario.osl)
        / float(topology.num_chips)
    )
    slo_ok = (
        eval_context.scenario.ttft_slo_ms is None
        or est_ttft_ms <= eval_context.scenario.ttft_slo_ms
    ) and _tpot_slo_satisfied(eval_context.scenario, est_tpot_ms)
    pool = _build_pool_mesh_plan(
        _PoolPlanInput(
            role="mixed",
            instances=1,
            topology=topology,
            parallel=parallel,
            hbm_bd=hbm_bd,
            hbm_limit_gb=eval_context.hbm_limit_gb,
            resident_batch_cap=resident_batch,
        )
    )
    return ParetoPoint(
        mode="mixed",
        concurrency=concurrency,
        total_chips=topology.num_chips,
        prefill_pool=None,
        decode_pool=pool,
        est_ttft_ms=est_ttft_ms,
        est_tpot_ms=est_tpot_ms,
        est_interactivity_tok_s=interactivity,
        output_throughput_per_chip=out_tput,
        token_throughput_per_chip=tot_tput,
        p_mixed=agg.p_mix,
        binding=agg.binding,
        slo_met=slo_ok,
        slo_verdict=(SLO_VERDICT_ESTIMATE_MEETS if slo_ok else SLO_VERDICT_RULED_OUT),
        decode_floor=agg.decode_floor,
        kv_cache_capacity_tokens=cap_tok_int,
        effective_prefix_hit_rate=eff_hit_rate,
        decode_effective_prefix_hit_rate=eff_hit_rate,
        output_throughput_per_slice=out_slice,
        request_rate_qps=rate_req_s,
        operating_batch=state.resident_batch,
    )


def _decode_capacity_profile(
    eval_context: _SolveContext,
    parallel: Parallel,
) -> tuple[float, int, float, float, float]:
    """Compute base weights, HBM batch limit, and logical KV byte components."""
    include_mtp_kv = eval_context.spec_k > 0
    w_base_b = hbm_footprint_per_core_bytes(
        eval_context.geometry,
        eval_context.dtypes,
        parallel,
        SeqKvLayout(0, 0),
        chip=eval_context.chip,
    )
    hbm_c1 = hbm_footprint_per_core_bytes(
        eval_context.geometry,
        eval_context.dtypes,
        parallel,
        SeqKvLayout(1, eval_context.ctx_full, include_mtp_kv=include_mtp_kv),
        chip=eval_context.chip,
    )
    per_seq_b = hbm_c1 - w_base_b
    b_hbm_max = (
        int((eval_context.hbm_limit_b - w_base_b) // per_seq_b)
        if (hbm_c1 <= eval_context.hbm_limit_b and per_seq_b > 0.0)
        else (eval_context.c_max if hbm_c1 <= eval_context.hbm_limit_b else 0)
    )
    kv_bytes_core, fixed_kv_per_seq_b = kv_bytes_per_core_parts(
        eval_context.geometry,
        eval_context.dtypes,
        parallel,
        eval_context.ctx_full,
        physical=False,
        include_mtp_kv=include_mtp_kv,
        chip=eval_context.chip,
    )
    return w_base_b, b_hbm_max, kv_bytes_core, fixed_kv_per_seq_b, hbm_c1


def _evaluate_mixed_base_parallel(
    eval_context: _SolveContext,
    topology: SliceTopology,
    base_parallel: Parallel,
) -> tuple[list[ParetoPoint], float, float]:
    """Evaluate residual modes for one base parallelism and return best per c."""
    fitting_modes: list[tuple[Parallel, _MixedPointBounds]] = []
    min_c1_tpot_ms = math.inf
    min_req_ttft_ms = math.inf
    for parallel in _candidate_residual_parallels(eval_context.geometry, base_parallel):
        (
            w_base_b,
            b_hbm_max,
            kv_bytes_core,
            fixed_kv_per_seq_b,
            hbm_c1,
        ) = _decode_capacity_profile(eval_context, parallel)
        if hbm_c1 <= eval_context.hbm_limit_b:
            _, c1_hard_s, _ = _eval_pp_decode_cycle(
                eval_context,
                _PpDecodeQuery(topology, parallel, 1),
                need_hard_floor=True,
            )
            min_c1_tpot_ms = min(
                min_c1_tpot_ms,
                c1_hard_s * UNIT_MILLIS_PER_SECOND / eval_context.effective_accept_len,
            )
        if eval_context.mode not in ("auto", "mixed") or b_hbm_max < 1:
            continue
        min_req_ttft_ms = min(
            min_req_ttft_ms,
            _prefill_chunk_timing(
                eval_context,
                topology,
                parallel,
                eval_context.scenario.prefix_hit_rate,
                chunk_cap=eval_context.scenario.prefill_chunk,
            ).hard_ttft_s
            * UNIT_MILLIS_PER_SECOND,
        )
        fitting_modes.append(
            (
                parallel,
                _MixedPointBounds(
                    w_base_b=w_base_b,
                    kv_bytes_per_tok=kv_bytes_core,
                    b_hbm_max=b_hbm_max,
                    fixed_kv_per_seq_b=fixed_kv_per_seq_b,
                ),
            )
        )
    if not fitting_modes:
        return [], min_c1_tpot_ms, min_req_ttft_ms
    best_by_c: list[ParetoPoint] = []
    for concurrency in eval_context.scenario.concurrencies:
        mode_points: list[ParetoPoint] = []
        for parallel, bounds in fitting_modes:
            point = _evaluate_mixed_point(
                eval_context, topology, parallel, concurrency, bounds
            )
            if point is not None:
                mode_points.append(point)
        kept = _select_non_dominated_residual_points(mode_points)
        eval_context.hbm_fit += len(kept)
        best_by_c.extend(kept)
    return best_by_c, min_c1_tpot_ms, min_req_ttft_ms


def _evaluate_mixed_candidates(
    eval_context: _SolveContext,
    topos: list[SliceTopology],
) -> tuple[list[ParetoPoint], float, float]:
    """Evaluate all single-pool mixed candidate parallelisms, preserving trade-offs."""
    candidates: list[ParetoPoint] = []
    min_c1_tpot_ms = math.inf
    min_req_ttft_ms = math.inf
    for topology in topos:
        if (
            eval_context.decode_topology is not None
            and topology.name != eval_context.decode_topology
        ):
            continue
        for base_parallel in _candidate_decode_parallels(
            eval_context.geometry, topology
        ):
            if eval_context.mode in ("auto", "mixed"):
                res_count = len(
                    _candidate_residual_parallels(eval_context.geometry, base_parallel)
                )
                eval_context.enumerated += res_count * len(
                    eval_context.scenario.concurrencies
                )
            best_by_c, local_tpot_ms, local_ttft_ms = _evaluate_mixed_base_parallel(
                eval_context, topology, base_parallel
            )
            candidates.extend(best_by_c)
            min_c1_tpot_ms = min(min_c1_tpot_ms, local_tpot_ms)
            min_req_ttft_ms = min(min_req_ttft_ms, local_ttft_ms)
    return candidates, min_c1_tpot_ms, min_req_ttft_ms


def _resolve_prefill_pool_record(
    eval_context: _SolveContext,
    opt: _PrefillOption,
    pool: PoolMeshPlan,
    concurrency: int,
    cache: dict[tuple[str, Parallel, float], tuple[float, float, float, str]],
) -> PoolFloorRecord:
    """Evaluate one prefill pool record with per-concurrency KV capacity clamp."""
    working_set_batch = max(1, math.ceil(concurrency / max(1, opt.parallel.dp)))
    cap_tok, eff_hit_rate = kv_capacity_and_hit_rate(
        eval_context.geometry,
        eval_context.dtypes,
        opt.parallel,
        1,
        KvFitInput(
            working_set_batch=working_set_batch,
            ctx_full=eval_context.scenario.isl,
            hbm_limit_b=eval_context.hbm_limit_b,
            w_base_b=opt.w_base_b,
            b_kv_phys_core=opt.kv_bytes_per_tok,
            offload_b_per_core=opt.offload_b_per_core,
            prefix_hit_rate=eval_context.scenario.prefix_hit_rate,
            kv_working_set_turns=eval_context.scenario.kv_working_set_turns,
            fixed_kv_per_seq_bytes=opt.fixed_kv_per_seq_b,
        ),
        chip=eval_context.chip,
    )
    cap_tok_int = None if math.isinf(cap_tok) else int(cap_tok)
    ttft_eff_ms, _ttft_floor_eff_ms, rate_p_eff, binding_eff = (
        _resolve_effective_prefill(eval_context, opt, eff_hit_rate, cache)
    )
    slo_ok = (
        eval_context.scenario.ttft_slo_ms is None
        or ttft_eff_ms <= eval_context.scenario.ttft_slo_ms
    )
    tot_tokens = float(eval_context.scenario.isl + eval_context.scenario.osl)
    out_slice = rate_p_eff * float(eval_context.scenario.osl)
    out_tput = out_slice / float(opt.topology.num_chips)
    tok_tput = rate_p_eff * tot_tokens / float(opt.topology.num_chips)
    return PoolFloorRecord(
        role="prefill",
        concurrency=concurrency,
        pool=pool,
        ttft_ms=ttft_eff_ms,
        ttft_floor_ms=opt.floor_ttft_ms,
        tpot_ms=None,
        tpot_floor_ms=None,
        interactivity_tok_s=None,
        token_throughput_per_chip=tok_tput,
        request_rate_per_instance=rate_p_eff,
        binding=binding_eff,
        slo_met=slo_ok,
        kv_cache_capacity_tokens=cap_tok_int,
        effective_prefix_hit_rate=eff_hit_rate,
        output_throughput_per_chip=out_tput,
        output_throughput_per_slice=out_slice,
    )


def _build_prefill_pool_records(
    eval_context: _SolveContext,
    prefill_options: list[_PrefillOption],
) -> list[PoolFloorRecord]:
    """Materialize per-concurrency PoolFloorRecord entries for prefill pools."""
    if eval_context.mode not in ("auto", "disagg"):
        return []
    cache: dict[tuple[str, Parallel, float], tuple[float, float, float, str]] = {}
    records: list[PoolFloorRecord] = []
    for opt in prefill_options:
        pool = _build_pool_mesh_plan(
            _PoolPlanInput(
                role="prefill",
                instances=1,
                topology=opt.topology,
                parallel=opt.parallel,
                hbm_bd=opt.hbm_bd,
                hbm_limit_gb=eval_context.hbm_limit_gb,
                resident_batch_cap=None,
            )
        )
        records.extend(
            _resolve_prefill_pool_record(eval_context, opt, pool, concurrency, cache)
            for concurrency in eval_context.scenario.concurrencies
        )
    return records


@dataclass(frozen=True, slots=True)
class _DecodeBucketAggregate:
    """Rate-weighted decode capacity and step timings across DP replica buckets."""

    rate_d_cap: float
    decode_serial_s: float
    decode_hard_s: float
    binding: str
    c_served_int: int
    decode_floor: FloorTimes | None = None


def _eval_decode_bucket_aggregate(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    bucket_spec: tuple[int, int, int, int | None],
    *,
    caches: _DisaggPairCaches | None = None,
    with_hard: bool = False,
    with_floor: bool = False,
) -> _DecodeBucketAggregate:
    """Split active decode concurrency across total replicas and rate-weight timings."""
    active_concurrency, resident_batch, total_replicas, shared_tok = bucket_spec
    eff_replicas = max(1, total_replicas)
    c_served_int = max(1, min(active_concurrency, resident_batch * eff_replicas))
    b_lo, n_lo, b_hi, n_hi = _split_dp_replica_buckets(
        active_concurrency, resident_batch, eff_replicas
    )
    need_floor = with_hard or with_floor
    if need_floor:
        if caches is not None:
            serial_lo, hard_lo, binding_lo, floor_lo = (
                _cached_eval_pp_decode_floor_times(
                    eval_context, dec, b_lo, shared_tok, caches
                )
            )
        else:
            serial_lo, hard_lo, binding_lo, floor_lo = _eval_pp_decode_floor_times(
                eval_context, dec.topology, dec.parallel, b_lo, shared_tok
            )
    else:
        serial_lo, binding_lo = _cached_eval_pp_decode_cycle(
            eval_context, dec, b_lo, shared_tok, caches
        )
        hard_lo = 0.0
        floor_lo = None
    dec_steps = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    if n_hi <= 0:
        rate_d = (
            math.inf
            if dec_steps <= 0.0
            else float(n_lo * b_lo) / (dec_steps * max(1e-9, serial_lo))
        )
        return _DecodeBucketAggregate(
            rate_d_cap=rate_d,
            decode_serial_s=serial_lo,
            decode_hard_s=hard_lo,
            binding=binding_lo,
            c_served_int=c_served_int,
            decode_floor=floor_lo,
        )
    if need_floor:
        if caches is not None:
            serial_hi, hard_hi, binding_hi, floor_hi = (
                _cached_eval_pp_decode_floor_times(
                    eval_context, dec, b_hi, shared_tok, caches
                )
            )
        else:
            serial_hi, hard_hi, binding_hi, floor_hi = _eval_pp_decode_floor_times(
                eval_context, dec.topology, dec.parallel, b_hi, shared_tok
            )
    else:
        serial_hi, binding_hi = _cached_eval_pp_decode_cycle(
            eval_context, dec, b_hi, shared_tok, caches
        )
        hard_hi = 0.0
        floor_hi = None
    if dec_steps <= 0.0:
        weight_lo = float(n_lo * b_lo) / float(c_served_int)
        weight_hi = float(n_hi * b_hi) / float(c_served_int)
        rate_d = math.inf
    else:
        rate_lo = float(n_lo * b_lo) / (dec_steps * max(1e-9, serial_lo))
        rate_hi = float(n_hi * b_hi) / (dec_steps * max(1e-9, serial_hi))
        rate_d = rate_lo + rate_hi
        weight_lo = rate_lo / max(1e-9, rate_d)
        weight_hi = rate_hi / max(1e-9, rate_d)
    return _DecodeBucketAggregate(
        rate_d_cap=rate_d,
        decode_serial_s=weight_lo * serial_lo + weight_hi * serial_hi,
        decode_hard_s=weight_lo * hard_lo + weight_hi * hard_hi,
        binding=binding_lo if weight_lo >= weight_hi else binding_hi,
        c_served_int=c_served_int,
        decode_floor=floor_lo if weight_lo >= weight_hi else floor_hi,
    )


def _eval_single_decode_pool_record(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    concurrency: int,
) -> PoolFloorRecord | None:
    """Evaluate one standalone decode pool state (single residual mode) at c.

    The decode pool table keeps, per layout, the residual mode with the higher
    standalone decode rate. A disagg pair ranks the same modes by its coupled
    request rate, which also includes prefill TTFT and the client loop, so a
    pair can keep a different residual mode than the pool table for one
    decode state.

    Args:
        eval_context: Solve context.
        dec: Decode state for one residual mode.
        concurrency: Client count.

    Returns:
        The decode pool record, or None when decode has no steps or the
        state does not fit in HBM.
    """
    dec_steps = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    if dec_steps <= 0.0:
        return None
    dp = max(1, dec.parallel.dp)
    working_set_batch = max(1, math.ceil(concurrency / dp))
    # A standalone decode pool has no prefill stage, so its clients spend
    # only decode time between think periods.
    active_c_int = _solve_decode_think_concurrency(
        eval_context,
        dec,
        (concurrency, dp, working_set_batch),
        0.0,
        _DisaggPairCaches(),
    )
    local_batch = max(1, math.ceil(active_c_int / dp))
    b_start = min(local_batch, dec.b_hbm_max)
    clamped = _clamp_resident_batch(eval_context, dec.parallel, b_start)
    if clamped is None:
        return None
    resident_batch, hbm_bd = clamped
    cap_tok, eff_hit_rate = kv_capacity_and_hit_rate(
        eval_context.geometry,
        eval_context.dtypes,
        dec.parallel,
        resident_batch,
        KvFitInput(
            working_set_batch=working_set_batch,
            ctx_full=eval_context.ctx_full,
            hbm_limit_b=eval_context.hbm_limit_b,
            w_base_b=dec.w_base_b,
            b_kv_phys_core=dec.kv_bytes_per_tok,
            offload_b_per_core=dec.offload_b_per_core,
            prefix_hit_rate=eval_context.scenario.prefix_hit_rate,
            kv_working_set_turns=eval_context.scenario.kv_working_set_turns,
            fixed_kv_per_seq_bytes=dec.fixed_kv_per_seq_b,
        ),
        chip=eval_context.chip,
    )
    cap_tok_int = None if math.isinf(cap_tok) else int(cap_tok)
    shared_tok = round(eff_hit_rate * eval_context.scenario.isl)
    decode_agg = _eval_decode_bucket_aggregate(
        eval_context,
        dec,
        (active_c_int, resident_batch, dp, shared_tok),
        with_hard=True,
    )
    rate_d = decode_agg.rate_d_cap
    decode_binding = decode_agg.binding
    tpot_ms = (
        decode_agg.decode_serial_s
        * UNIT_MILLIS_PER_SECOND
        / eval_context.effective_accept_len
    )
    tpot_floor_ms = (
        decode_agg.decode_hard_s
        * UNIT_MILLIS_PER_SECOND
        / eval_context.effective_accept_len
    )
    interactivity = UNIT_MILLIS_PER_SECOND / max(1e-6, tpot_ms)
    tot_tokens = float(eval_context.scenario.isl + eval_context.scenario.osl)
    out_slice = rate_d * float(eval_context.scenario.osl)
    out_tput = out_slice / float(dec.topology.num_chips)
    tok_tput = rate_d * tot_tokens / float(dec.topology.num_chips)
    slo_ok = _tpot_slo_satisfied(eval_context.scenario, tpot_ms)
    pool = _build_pool_mesh_plan(
        _PoolPlanInput(
            role="decode",
            instances=1,
            topology=dec.topology,
            parallel=dec.parallel,
            hbm_bd=hbm_bd,
            hbm_limit_gb=eval_context.hbm_limit_gb,
            resident_batch_cap=resident_batch,
        )
    )
    return PoolFloorRecord(
        role="decode",
        concurrency=concurrency,
        pool=pool,
        ttft_ms=None,
        ttft_floor_ms=None,
        tpot_ms=tpot_ms,
        tpot_floor_ms=tpot_floor_ms,
        interactivity_tok_s=interactivity,
        token_throughput_per_chip=tok_tput,
        request_rate_per_instance=rate_d,
        binding=decode_binding,
        slo_met=slo_ok,
        kv_cache_capacity_tokens=cap_tok_int,
        effective_prefix_hit_rate=eff_hit_rate,
        output_throughput_per_chip=out_tput,
        output_throughput_per_slice=out_slice,
    )


def _eval_decode_pool_records(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    concurrency: int,
) -> list[PoolFloorRecord]:
    """Evaluate standalone decode pool at c, keeping non-dominated residual records."""
    candidates: list[PoolFloorRecord] = []
    rep_record = _eval_single_decode_pool_record(eval_context, dec, concurrency)
    if rep_record is not None:
        candidates.append(rep_record)
    if dec.alt_sp is not None:
        sp_record = _eval_single_decode_pool_record(
            eval_context, dec.alt_sp, concurrency
        )
        if sp_record is not None:
            candidates.append(sp_record)
    return _select_non_dominated_decode_records(candidates)


def _build_decode_pool_states(
    eval_context: _SolveContext,
    topos: list[SliceTopology],
) -> list[_DisaggDecodeState]:
    """Collect all HBM-feasible decode pool states, bundling legal SP alternative."""
    states: list[_DisaggDecodeState] = []
    for topo_d in topos:
        if (
            eval_context.decode_topology is not None
            and topo_d.name != eval_context.decode_topology
        ):
            continue
        offload_b = (
            float(eval_context.scenario.kv_offload_gb)
            * UNIT_GIGA
            / float(max(1, topo_d.num_cores))
        )
        for base_par_d in _candidate_decode_parallels(eval_context.geometry, topo_d):
            fitting: list[_DisaggDecodeState] = []
            for par_d in _candidate_residual_parallels(
                eval_context.geometry, base_par_d
            ):
                w_base_d, b_hbm_max_d, kv_b_d, fixed_kv_d, _ = _decode_capacity_profile(
                    eval_context, par_d
                )
                if b_hbm_max_d < 1:
                    continue
                fitting.append(
                    _DisaggDecodeState(
                        topology=topo_d,
                        parallel=par_d,
                        w_base_b=w_base_d,
                        b_hbm_max=b_hbm_max_d,
                        kv_bytes_per_tok=kv_b_d,
                        offload_b_per_core=offload_b,
                        fixed_kv_per_seq_b=fixed_kv_d,
                    )
                )
            if not fitting:
                continue
            primary = fitting[0]
            if len(fitting) > 1:
                primary = replace(primary, alt_sp=fitting[1])
            states.append(primary)
    return states


def _build_decode_pool_records(
    eval_context: _SolveContext,
    decode_states: list[_DisaggDecodeState],
) -> list[PoolFloorRecord]:
    """Materialize per-concurrency PoolFloorRecord entries for decode pools."""
    if eval_context.mode not in ("auto", "disagg"):
        return []
    records: list[PoolFloorRecord] = []
    for dec in decode_states:
        for concurrency in eval_context.scenario.concurrencies:
            records.extend(_eval_decode_pool_records(eval_context, dec, concurrency))
    return records


def _compute_disagg_metrics(
    eval_context: _SolveContext,
    target: _DisaggRatioTarget,
    batch_stats: _DisaggBatchStats,
    decode_agg: _DecodeBucketAggregate,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute latencies, throughputs, coupled rate, and decode cap for disagg."""
    dec_steps_per_req = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    decode_serial_s = decode_agg.decode_serial_s
    rate_d_cap = decode_agg.rate_d_cap
    est_tpot_ms = (
        decode_serial_s * UNIT_MILLIS_PER_SECOND / eval_context.effective_accept_len
    )
    interactivity = UNIT_MILLIS_PER_SECOND / max(1e-6, est_tpot_ms)
    prefill_rate = float(target.prefill_instances) * batch_stats.rate_p_eff
    think_s = eval_context.scenario.think_time_s
    if think_s is not None:
        client_rate = float(target.concurrency) / max(
            1e-9,
            batch_stats.ttft_eff_ms / UNIT_MILLIS_PER_SECOND
            + dec_steps_per_req * decode_serial_s
            + think_s,
        )
        coupled_rate = min(prefill_rate, rate_d_cap, client_rate)
    else:
        coupled_rate = min(prefill_rate, rate_d_cap)
    ll_ttft_s = max(
        0.0,
        float(target.concurrency) / max(1e-9, coupled_rate)
        - dec_steps_per_req * decode_serial_s
        - (think_s or 0.0),
    )
    est_ttft_d_ms = max(
        batch_stats.ttft_eff_ms,
        ll_ttft_s * UNIT_MILLIS_PER_SECOND,
    )
    out_tput = (
        coupled_rate * float(eval_context.scenario.osl) / float(target.total_chips)
    )
    tot_tput = (
        coupled_rate
        * float(eval_context.scenario.isl + eval_context.scenario.osl)
        / float(target.total_chips)
    )
    return (
        est_ttft_d_ms,
        est_tpot_ms,
        interactivity,
        out_tput,
        tot_tput,
        coupled_rate,
        rate_d_cap,
    )


def _cached_eval_pp_decode_cycle(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    batch: int,
    shared_prefix_tokens: int | None,
    caches: _DisaggPairCaches | None,
) -> tuple[float, str]:
    """Return cached (serial_cycle_s, binding) keyed by decode state and shape."""
    if caches is None:
        serial_s, _, binding = _eval_pp_decode_cycle(
            eval_context,
            _PpDecodeQuery(dec.topology, dec.parallel, batch, shared_prefix_tokens),
        )
        return serial_s, binding
    key = (id(dec), batch, shared_prefix_tokens)
    cached = caches.dec_cycle.get(key)
    if cached is not None:
        return cached
    serial_s, _, binding = _eval_pp_decode_cycle(
        eval_context,
        _PpDecodeQuery(dec.topology, dec.parallel, batch, shared_prefix_tokens),
    )
    result = (serial_s, binding)
    caches.dec_cycle[key] = result
    return result


def _solve_decode_think_concurrency(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    clients: tuple[int, int, int],
    ttft_s: float,
    caches: _DisaggPairCaches,
) -> int:
    """Resolve the Little's-law active client count seen by a decode state.

    Decode pool records and disagg pairs both price decode at this count, so
    one decode state shows one TPOT under think time.

    Args:
        eval_context: Solve context with the scenario and think time.
        dec: Decode state to price.
        clients: (concurrency, decode replicas, working-set batch per replica).
        ttft_s: Time to first token each request spends before decode.
        caches: Pair caches for clamp, KV fit, and decode floors.

    Returns:
        Active clients in [1, concurrency]; all clients at zero think time.
    """
    concurrency, total_dec_replicas, working_set_decode = clients
    think_s = eval_context.scenario.think_time_s
    if think_s is None or think_s <= 0.0:
        return concurrency
    dec_steps_per_req = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    active_c_int = concurrency
    seen = {active_c_int}
    for _ in range(_THINK_FIXED_POINT_MAX_ITERS):
        probe_batch = min(
            dec.b_hbm_max, max(1, math.ceil(active_c_int / total_dec_replicas))
        )
        clamped = _cached_clamp_resident(eval_context, dec, probe_batch, caches)
        if clamped is None:
            break
        res_batch, _ = clamped
        _, eff_hit_decode = _cached_decode_kv_fit(
            eval_context, dec, res_batch, working_set_decode, caches
        )
        shared_tok = round(eff_hit_decode * eval_context.scenario.isl)
        decode_agg = _eval_decode_bucket_aggregate(
            eval_context,
            dec,
            (active_c_int, res_batch, total_dec_replicas, shared_tok),
            caches=caches,
        )
        service_time_s = ttft_s + dec_steps_per_req * decode_agg.decode_serial_s
        active_concurrency = (
            float(concurrency) * service_time_s / max(1e-9, service_time_s + think_s)
        )
        next_c_int = max(1, min(concurrency, math.ceil(active_concurrency)))
        if next_c_int == active_c_int:
            break
        if next_c_int in seen:
            active_c_int = max(active_c_int, next_c_int)
            break
        seen.add(next_c_int)
        active_c_int = next_c_int
    return active_c_int


def _cached_eval_pp_decode_floor_times(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    batch: int,
    shared_prefix_tokens: int | None,
    caches: _DisaggPairCaches,
) -> tuple[float, float, str, FloorTimes]:
    """Return cached (serial_s, hard_s, binding, FloorTimes) for decode."""
    key = (id(dec), batch, shared_prefix_tokens)
    cached = caches.dec_floor_cycle.get(key)
    if cached is not None:
        return cached
    result = _eval_pp_decode_floor_times(
        eval_context,
        dec.topology,
        dec.parallel,
        batch,
        shared_prefix_tokens,
    )
    caches.dec_floor_cycle[key] = result
    return result


def _solve_disagg_think_batch(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    pref: _PrefillOption,
    target: _DisaggRatioTarget,
    caches: _DisaggPairCaches | None = None,
) -> tuple[int, int]:
    """Resolve Little's-law active batch and concurrency under clamped KV hit.

    Args:
        eval_context: Solve context with the scenario and think time.
        dec: Decode state of the pair.
        pref: Prefill option of the pair, whose TTFT counts as service time.
        target: Concurrency and instance counts of the pair.
        caches: Optional pair caches; a fresh cache is used when None.

    Returns:
        (local batch per decode replica, active clients).
    """
    total_dec_replicas = max(1, target.decode_instances * dec.parallel.dp)
    local_batch = max(1, math.ceil(target.concurrency / total_dec_replicas))
    think_s = eval_context.scenario.think_time_s
    if think_s is None or think_s <= 0.0:
        return local_batch, target.concurrency
    pair_caches = caches if caches is not None else _DisaggPairCaches()
    working_set_decode = max(1, math.ceil(target.concurrency / total_dec_replicas))
    working_set_prefill = max(
        1,
        math.ceil(
            target.concurrency / max(1, target.prefill_instances * pref.parallel.dp)
        ),
    )
    _, ttft_eff_ms, _ = _cached_prefill_kv_eval(
        eval_context, pref, working_set_prefill, pair_caches
    )
    active_c_int = _solve_decode_think_concurrency(
        eval_context,
        dec,
        (target.concurrency, total_dec_replicas, working_set_decode),
        ttft_eff_ms / UNIT_MILLIS_PER_SECOND,
        pair_caches,
    )
    local_batch = max(1, math.ceil(active_c_int / total_dec_replicas))
    return local_batch, active_c_int


def _resolve_effective_prefill(
    eval_context: _SolveContext,
    pref: _PrefillOption,
    eff_hit_rate: float,
    cache: dict[tuple[str, Parallel, float], tuple[float, float, float, str]],
) -> tuple[float, float, float, str]:
    """Recompute cached prefill (ttft_ms, ttft_floor_ms, rate_p, binding) on clamp."""
    if eff_hit_rate >= eval_context.scenario.prefix_hit_rate:
        return pref.ttft_ms, pref.floor_ttft_ms, pref.rate_p, pref.binding
    p_key = (pref.topology.name, pref.parallel, round(eff_hit_rate, 6))
    cached_p = cache.get(p_key)
    if cached_p is not None:
        return cached_p
    timing = _prefill_chunk_timing(
        eval_context, pref.topology, pref.parallel, eff_hit_rate
    )
    # The floor is the minimum over HBM-feasible residual modes, the same rule
    # as the unclamped option, so it stays continuous across the clamp.
    floor_p_eff = min(
        (
            _prefill_chunk_timing(
                eval_context, pref.topology, parallel, eff_hit_rate
            ).hard_ttft_s
            for parallel in pref.floor_parallels
        ),
        default=timing.hard_ttft_s,
    )
    cached_p = (
        timing.ttft_s * UNIT_MILLIS_PER_SECOND,
        floor_p_eff * UNIT_MILLIS_PER_SECOND,
        timing.rate_per_s,
        timing.binding,
    )
    cache[p_key] = cached_p
    return cached_p


def _cached_clamp_resident(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    b_start: int,
    caches: _DisaggPairCaches,
) -> tuple[int, HbmBreakdown] | None:
    """Return cached (resident_batch, hbm_breakdown) for one decode state and cap."""
    clamp_key = (id(dec), b_start)
    if clamp_key in caches.clamp:
        return caches.clamp[clamp_key]
    clamped = _clamp_resident_batch(eval_context, dec.parallel, b_start)
    caches.clamp[clamp_key] = clamped
    return clamped


def _cached_decode_kv_fit(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    resident_batch: int,
    working_set_decode: int,
    caches: _DisaggPairCaches,
) -> tuple[int | None, float]:
    """Return cached (cap_tokens_int, effective_decode_hit_rate)."""
    dec_kv_key = (id(dec), resident_batch, working_set_decode)
    cached_dec_kv = caches.dec_kv.get(dec_kv_key)
    if cached_dec_kv is not None:
        return cached_dec_kv
    cap_tok, eff_hit_decode = kv_capacity_and_hit_rate(
        eval_context.geometry,
        eval_context.dtypes,
        dec.parallel,
        resident_batch,
        KvFitInput(
            working_set_batch=working_set_decode,
            ctx_full=eval_context.ctx_full,
            hbm_limit_b=eval_context.hbm_limit_b,
            w_base_b=dec.w_base_b,
            b_kv_phys_core=dec.kv_bytes_per_tok,
            offload_b_per_core=dec.offload_b_per_core,
            prefix_hit_rate=eval_context.scenario.prefix_hit_rate,
            kv_working_set_turns=eval_context.scenario.kv_working_set_turns,
            fixed_kv_per_seq_bytes=dec.fixed_kv_per_seq_b,
        ),
        chip=eval_context.chip,
    )
    cap_tok_int = None if math.isinf(cap_tok) else int(cap_tok)
    result = (cap_tok_int, eff_hit_decode)
    caches.dec_kv[dec_kv_key] = result
    return result


def _cached_prefill_kv_eval(
    eval_context: _SolveContext,
    pref: _PrefillOption,
    working_set_prefill: int,
    caches: _DisaggPairCaches,
) -> tuple[float, float, float]:
    """Return cached (eff_hit_prefill, ttft_eff_ms, rate_p_eff) on ISL working set."""
    pref_kv_key = (id(pref), working_set_prefill)
    cached_pref_kv = caches.pref_kv.get(pref_kv_key)
    if cached_pref_kv is not None:
        return cached_pref_kv
    _, eff_hit_prefill = kv_capacity_and_hit_rate(
        eval_context.geometry,
        eval_context.dtypes,
        pref.parallel,
        1,
        KvFitInput(
            working_set_batch=working_set_prefill,
            ctx_full=eval_context.scenario.isl,
            hbm_limit_b=eval_context.hbm_limit_b,
            w_base_b=pref.w_base_b,
            b_kv_phys_core=pref.kv_bytes_per_tok,
            offload_b_per_core=pref.offload_b_per_core,
            prefix_hit_rate=eval_context.scenario.prefix_hit_rate,
            kv_working_set_turns=eval_context.scenario.kv_working_set_turns,
            fixed_kv_per_seq_bytes=pref.fixed_kv_per_seq_b,
        ),
        chip=eval_context.chip,
    )
    ttft_eff_ms, _ttft_floor_eff_ms, rate_p_eff, _ = _resolve_effective_prefill(
        eval_context, pref, eff_hit_prefill, caches.prefill_ttft
    )
    result = (eff_hit_prefill, ttft_eff_ms, rate_p_eff)
    caches.pref_kv[pref_kv_key] = result
    return result


def _cached_disagg_pools(
    eval_context: _SolveContext,
    dec_res_hbm: tuple[_DisaggDecodeState, int, HbmBreakdown],
    pref: _PrefillOption,
    target: _DisaggRatioTarget,
    caches: _DisaggPairCaches,
) -> tuple[PoolMeshPlan, PoolMeshPlan]:
    """Return cached (prefill_pool, decode_pool) plans for a disaggregated ratio."""
    dec, resident_batch, hbm_bd = dec_res_hbm
    p_pool_key = (id(pref), target.prefill_instances)
    p_pool = caches.pref_pool.get(p_pool_key)
    if p_pool is None:
        p_pool = _build_pool_mesh_plan(
            _PoolPlanInput(
                role="prefill",
                instances=target.prefill_instances,
                topology=pref.topology,
                parallel=pref.parallel,
                hbm_bd=pref.hbm_bd,
                hbm_limit_gb=eval_context.hbm_limit_gb,
                resident_batch_cap=None,
            )
        )
        caches.pref_pool[p_pool_key] = p_pool
    d_pool_key = (id(dec), target.decode_instances, resident_batch)
    d_pool = caches.dec_pool.get(d_pool_key)
    if d_pool is None:
        d_pool = _build_pool_mesh_plan(
            _PoolPlanInput(
                role="decode",
                instances=target.decode_instances,
                topology=dec.topology,
                parallel=dec.parallel,
                hbm_bd=hbm_bd,
                hbm_limit_gb=eval_context.hbm_limit_gb,
                resident_batch_cap=resident_batch,
            )
        )
        caches.dec_pool[d_pool_key] = d_pool
    return p_pool, d_pool


def _evaluate_single_disagg_pair(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    pref: _PrefillOption,
    target: _DisaggRatioTarget,
    caches: _DisaggPairCaches,
) -> ParetoPoint | None:
    """Evaluate one instance ratio pair (x_p, y_d) for a single decode residual mode."""
    if (
        eval_context.max_chips is not None
        and target.total_chips > eval_context.max_chips
    ):
        return None
    if dec.b_hbm_max < 1:
        return None
    local_batch, active_c_int = _solve_disagg_think_batch(
        eval_context, dec, pref, target, caches
    )
    b_start = min(local_batch, dec.b_hbm_max)
    clamped = _cached_clamp_resident(eval_context, dec, b_start, caches)
    if clamped is None:
        return None
    resident_batch, hbm_bd = clamped
    total_dec_replicas = max(1, target.decode_instances * dec.parallel.dp)
    working_set_decode = max(1, math.ceil(target.concurrency / total_dec_replicas))
    cap_tok_int, eff_hit_decode = _cached_decode_kv_fit(
        eval_context, dec, resident_batch, working_set_decode, caches
    )
    working_set_prefill = max(
        1,
        math.ceil(
            target.concurrency / max(1, target.prefill_instances * pref.parallel.dp)
        ),
    )
    eff_hit_prefill, ttft_eff_ms, rate_p_eff = _cached_prefill_kv_eval(
        eval_context, pref, working_set_prefill, caches
    )
    shared_tok = round(eff_hit_decode * eval_context.scenario.isl)
    decode_agg = _eval_decode_bucket_aggregate(
        eval_context,
        dec,
        (active_c_int, resident_batch, total_dec_replicas, shared_tok),
        caches=caches,
        with_floor=True,
    )
    batch_stats = _DisaggBatchStats(resident_batch, ttft_eff_ms, rate_p_eff)
    (
        est_ttft_d_ms,
        est_tpot_ms,
        interactivity,
        out_tput,
        tot_tput,
        coupled_rate,
        rate_d_cap,
    ) = _compute_disagg_metrics(eval_context, target, batch_stats, decode_agg)
    # One Little's-law decode occupancy pass whenever the coupled rate leaves
    # decode below its own cap, whichever side (prefill or clients) binds.
    dec_steps_per_req = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    if dec_steps_per_req > 0.0 and coupled_rate < rate_d_cap:
        c_occ = max(
            1,
            min(
                active_c_int,
                math.ceil(
                    coupled_rate * dec_steps_per_req * decode_agg.decode_serial_s
                ),
            ),
        )
        if c_occ < decode_agg.c_served_int:
            decode_agg = _eval_decode_bucket_aggregate(
                eval_context,
                dec,
                (c_occ, resident_batch, total_dec_replicas, shared_tok),
                caches=caches,
                with_floor=True,
            )
            (
                est_ttft_d_ms,
                est_tpot_ms,
                interactivity,
                out_tput,
                tot_tput,
                coupled_rate,
                _,
            ) = _compute_disagg_metrics(eval_context, target, batch_stats, decode_agg)
    decode_binding = decode_agg.binding
    slo_ok = (
        eval_context.scenario.ttft_slo_ms is None
        or est_ttft_d_ms <= eval_context.scenario.ttft_slo_ms
    ) and _tpot_slo_satisfied(eval_context.scenario, est_tpot_ms)
    p_pool, d_pool = _cached_disagg_pools(
        eval_context, (dec, resident_batch, hbm_bd), pref, target, caches
    )
    out_slice = coupled_rate * float(eval_context.scenario.osl)
    return ParetoPoint(
        mode="disagg",
        concurrency=target.concurrency,
        total_chips=target.total_chips,
        prefill_pool=p_pool,
        decode_pool=d_pool,
        est_ttft_ms=est_ttft_d_ms,
        est_tpot_ms=est_tpot_ms,
        est_interactivity_tok_s=interactivity,
        output_throughput_per_chip=out_tput,
        token_throughput_per_chip=tot_tput,
        p_mixed=0.0,
        binding=decode_binding,
        slo_met=slo_ok,
        slo_verdict=(SLO_VERDICT_ESTIMATE_MEETS if slo_ok else SLO_VERDICT_RULED_OUT),
        decode_floor=decode_agg.decode_floor,
        kv_cache_capacity_tokens=cap_tok_int,
        effective_prefix_hit_rate=eff_hit_prefill,
        decode_effective_prefix_hit_rate=eff_hit_decode,
        output_throughput_per_slice=out_slice,
        request_rate_qps=coupled_rate,
    )


def _evaluate_disagg_instance_pair(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    pref: _PrefillOption,
    target: _DisaggRatioTarget,
    caches: _DisaggPairCaches,
) -> list[ParetoPoint]:
    """Evaluate one ratio pair (x_p, y_d), keeping non-dominated residual modes."""
    rep_point = _evaluate_single_disagg_pair(eval_context, dec, pref, target, caches)
    raw_points = [rep_point] if rep_point is not None else []
    if dec.alt_sp is not None:
        sp_point = _evaluate_single_disagg_pair(
            eval_context, dec.alt_sp, pref, target, caches
        )
        if sp_point is not None:
            raw_points.append(sp_point)
    kept = _select_non_dominated_residual_points(raw_points)
    eval_context.hbm_fit += len(kept)
    return kept


def _search_disagg_instance_ratios(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    pref: _PrefillOption,
    concurrency: int,
    caches: _DisaggPairCaches,
) -> list[ParetoPoint]:
    """Search instance multiplier ratios (x_p, y_d) for one prefill-decode pair."""
    if dec.b_hbm_max < 1:
        return []
    if (
        eval_context.max_chips is not None
        and pref.topology.num_chips + dec.topology.num_chips > eval_context.max_chips
    ):
        return []
    ratio_pairs = _iter_disagg_ratio_pairs(
        eval_context,
        pref.topology,
        dec.topology,
    )
    points: list[ParetoPoint] = []
    for prefill_instances, decode_instances, total_chips in ratio_pairs:
        points.extend(
            _evaluate_disagg_instance_pair(
                eval_context,
                dec,
                pref,
                _DisaggRatioTarget(
                    concurrency=concurrency,
                    prefill_instances=prefill_instances,
                    decode_instances=decode_instances,
                    total_chips=total_chips,
                ),
                caches,
            )
        )
    return points


def _evaluate_disaggregated_candidates(
    eval_context: _SolveContext,
    decode_states: list[_DisaggDecodeState],
    prefill_options: list[_PrefillOption],
) -> list[ParetoPoint]:
    """Evaluate Cartesian disaggregated P/D candidate pairs when requested."""
    if eval_context.mode not in ("auto", "disagg") or not prefill_options:
        return []
    candidates: list[ParetoPoint] = []
    caches = _DisaggPairCaches()
    for dec_state in decode_states:
        for concurrency in eval_context.scenario.concurrencies:
            for pref in prefill_options:
                candidates.extend(
                    _search_disagg_instance_ratios(
                        eval_context, dec_state, pref, concurrency, caches
                    )
                )
    return candidates


def resolve_solve_topologies(
    opts: SolveOptions,
    chip: ChipSpec | None = None,
) -> list[SliceTopology]:
    """Resolve provisioned topologies within max_chips budget, rejecting subhost."""
    if opts.topologies is not None:
        topologies = list(opts.topologies)
    elif chip is not None:
        topologies = list(topologies_for_chip(chip).values())
    else:
        topologies = list(TOPOLOGIES.values())
    if opts.max_chips is not None:
        if topologies:
            min_topo = min(topologies, key=lambda topology: topology.num_chips)
            if opts.max_chips < min_topo.num_chips:
                msg = (
                    f"max_chips={opts.max_chips} is below minimum provisionable TPU "
                    f"topology {min_topo.name!r} ({min_topo.num_chips} chips)"
                )
                raise ValueError(msg)
        return [
            topology_item
            for topology_item in topologies
            if topology_item.num_chips <= opts.max_chips
        ]
    return topologies


def _validate_topology_pins(
    opts: SolveOptions,
    *,
    chip: ChipSpec | None = None,
) -> None:
    """Validate optional prefill/decode topology pins against known topologies."""
    if opts.prefill_topology is None and opts.decode_topology is None:
        return
    known_topos = (
        {topology_item.name for topology_item in opts.topologies}
        if opts.topologies is not None
        else (set(topologies_for_chip(chip)) if chip is not None else set(TOPOLOGIES))
    )
    for pin_name, pin_val in (
        ("prefill_topology", opts.prefill_topology),
        ("decode_topology", opts.decode_topology),
    ):
        if pin_val is not None and pin_val not in known_topos:
            msg = f"Unknown {pin_name} {pin_val!r}; known: {sorted(known_topos)}"
            raise ValueError(msg)


def _validate_solve_options(
    opts: SolveOptions,
    *,
    chip: ChipSpec | None = None,
) -> None:
    """Validate SolveOptions numeric, mode, and topology pin invariants."""
    if not math.isfinite(opts.hbm_reserve_gb) or opts.hbm_reserve_gb < 0.0:
        msg = f"hbm_reserve_gb must be finite and >= 0, got {opts.hbm_reserve_gb}"
        raise ValueError(msg)
    if (
        not math.isfinite(opts.hbm_utilization)
        or opts.hbm_utilization <= 0.0
        or opts.hbm_utilization > 1.0
    ):
        msg = (
            "hbm_utilization must be finite and in (0.0, 1.0], "
            f"got {opts.hbm_utilization}"
        )
        raise ValueError(msg)
    if opts.hbm_reserve_gb > 0.0 and opts.hbm_utilization < 1.0:
        msg = (
            "hbm_reserve_gb and hbm_utilization are mutually exclusive "
            f"(got hbm_reserve_gb={opts.hbm_reserve_gb}, "
            f"hbm_utilization={opts.hbm_utilization})"
        )
        raise ValueError(msg)
    if not math.isfinite(opts.collective_latency_s) or opts.collective_latency_s < 0.0:
        msg = (
            "collective_latency_s must be finite and >= 0, "
            f"got {opts.collective_latency_s}"
        )
        raise ValueError(msg)
    if opts.max_chips is not None and opts.max_chips < 1:
        msg = f"max_chips must be >= 1, got {opts.max_chips}"
        raise ValueError(msg)
    if opts.max_instances is not None and opts.max_instances < 1:
        msg = f"max_instances must be >= 1, got {opts.max_instances}"
        raise ValueError(msg)
    if opts.mode == "mixed" and (
        opts.prefill_topology is not None or opts.pd_ratio is not None
    ):
        msg = "mode='mixed' cannot be combined with prefill_topology or pd_ratio"
        raise ValueError(msg)
    _validate_topology_pins(opts, chip=chip)


def _active_mode_min_ttft(
    mode: str,
    min_prefill_ttft_ms: float,
    min_mixed_ttft_ms: float,
) -> float:
    """Return minimum single-request TTFT floor for the requested serving mode."""
    if mode == "disagg":
        return min_prefill_ttft_ms
    if mode == "mixed":
        return min_mixed_ttft_ms
    return min(min_prefill_ttft_ms, min_mixed_ttft_ms)


@dataclass(frozen=True, slots=True)
class _WarningPoolContext:
    """Pool availability flags passed into warning generation."""

    has_any_pool: bool = True
    pools_meet_slo: bool = True
    disagg_pairs_skipped: bool = False
    disagg_pairs_budget_empty: bool = False
    pair_instances_capped: bool = False


def _collect_warnings(
    geometry: ModelGeometry,
    scenario: TrafficScenario,
    min_floors_ms: tuple[float, float],
    ordered_candidates: tuple[ParetoPoint, ...],
    pool_ctx: _WarningPoolContext | None = None,
) -> tuple[str, ...]:
    """Collect scenario context, capacity, and SLO infeasibility warnings."""
    ctx = pool_ctx or _WarningPoolContext()
    min_c1_tpot_ms, min_req_ttft_ms = min_floors_ms
    ctx_full = scenario.isl + scenario.osl
    warnings: list[str] = []
    if (
        geometry.max_position_embeddings > 0
        and ctx_full > geometry.max_position_embeddings
    ):
        warnings.append(
            f"CONTEXT_EXCEEDS_MAX_POSITION_EMBEDDINGS: ctx_full={ctx_full} > "
            f"max_position_embeddings={geometry.max_position_embeddings}"
        )
    if (
        _tpot_slo_applies(scenario)
        and scenario.tpot_slo_ms is not None
        and math.isfinite(min_c1_tpot_ms)
        and scenario.tpot_slo_ms < min_c1_tpot_ms
    ):
        warnings.append(
            f"INFEASIBLE_SLO: tpot_slo_ms={scenario.tpot_slo_ms:.2f} < "
            f"single-request floor {min_c1_tpot_ms:.2f} ms",
        )
    if (
        scenario.ttft_slo_ms is not None
        and math.isfinite(min_req_ttft_ms)
        and scenario.ttft_slo_ms < min_req_ttft_ms
    ):
        warnings.append(
            f"INFEASIBLE_SLO: ttft_slo_ms={scenario.ttft_slo_ms:.2f} < "
            f"single-request prefill floor {min_req_ttft_ms:.2f} ms",
        )
    if scenario.think_time_s is None and (
        scenario.ttft_slo_ms is not None or _tpot_slo_applies(scenario)
    ):
        warnings.append(UNKNOWN_THINK_TIME_WARNING)
    if not ordered_candidates and not ctx.has_any_pool:
        warnings.append(NO_FEASIBLE_LAYOUT_WARNING)
    elif ordered_candidates and not any(point.slo_met for point in ordered_candidates):
        slo_parts: list[str] = []
        if scenario.ttft_slo_ms is not None:
            slo_parts.append("TTFT")
        if _tpot_slo_applies(scenario):
            slo_parts.append("TPOT")
        slo_label = " and ".join(slo_parts) if slo_parts else "active"
        any_not_ruled = any(
            effective_slo_verdict(point) != SLO_VERDICT_RULED_OUT
            for point in ordered_candidates
        )
        if any_not_ruled:
            warnings.append(
                f"SLO_UNMET: no feasible topology estimate met the {slo_label} SLO "
                "(physical lower bounds remain feasible)"
            )
        else:
            warnings.append(
                f"SLO_UNMET: no feasible topology met the {slo_label} SLO bounds"
            )
    elif not ordered_candidates and ctx.has_any_pool and not ctx.pools_meet_slo:
        warnings.append("SLO_UNMET: no feasible pool estimate met the active SLOs")
    if ctx.disagg_pairs_skipped and ctx.has_any_pool:
        warnings.append(
            f"{DISAGG_PAIRS_NOT_EVALUATED_CODE}: disaggregated pool pairs were not "
            "evaluated (pass include_pairs=True or --pairs)"
        )
    if ctx.disagg_pairs_budget_empty and ctx.has_any_pool:
        warnings.append(
            f"{NO_DISAGG_PAIR_FITS_BUDGET_CODE}: prefill and decode pools fit "
            "individually, but no prefill+decode pair fits within the chip/instance "
            "budget"
        )
    if ctx.pair_instances_capped:
        warnings.append(
            f"PAIR_INSTANCES_CAPPED: max_instances is unset, so the pair search "
            f"stops at {DEFAULT_MAX_INSTANCES} prefill+decode instances before "
            f"max_chips is used up (set max_instances to search further)"
        )
    return tuple(warnings)


def _pair_instance_cap_binds(
    opts: SolveOptions, topologies: Sequence[SliceTopology]
) -> bool:
    """Return whether the default instance cap, not max_chips, bounds pair search.

    Args:
        opts: Solve options with the chip and instance budgets.
        topologies: Slice topologies the solve evaluates.

    Returns:
        True when pairs are searched with no explicit instance cap and the chip
        budget fits more than the default number of the smallest instances.
    """
    if not opts.include_pairs or opts.mode not in ("auto", "disagg"):
        return False
    if (
        opts.pd_ratio is not None
        or opts.max_instances is not None
        or opts.max_chips is None
        or not topologies
    ):
        return False
    min_chips = min(topology.num_chips for topology in topologies)
    return opts.max_chips // max(1, min_chips) > DEFAULT_MAX_INSTANCES


def _build_pins(opts: SolveOptions) -> dict[str, object] | None:
    """Validate and materialize optional prefill/decode topology and P:D pins."""
    pins: dict[str, object] = {}
    if opts.prefill_topology is not None:
        pins["prefill_topology"] = opts.prefill_topology
    if opts.decode_topology is not None:
        pins["decode_topology"] = opts.decode_topology
    if opts.pd_ratio is not None:
        prefill_instances, decode_instances = opts.pd_ratio
        if prefill_instances < 1 or decode_instances < 1:
            msg = f"pd_ratio must contain positive ints, got {opts.pd_ratio}"
            raise ValueError(msg)
        pins["pd_ratio"] = f"{prefill_instances}:{decode_instances}"
    return pins or None


def _resolve_budget_max_chips(
    opts: SolveOptions,
    *,
    chip: ChipSpec,
) -> int | None:
    """Resolve effective max_chips from explicit budget and complete disagg pins."""
    if (
        opts.pd_ratio is None
        or opts.prefill_topology is None
        or opts.decode_topology is None
    ):
        return opts.max_chips
    topo_map = (
        {topology_item.name: topology_item for topology_item in opts.topologies}
        if opts.topologies is not None
        else topologies_for_chip(chip)
    )
    if opts.prefill_topology not in topo_map or opts.decode_topology not in topo_map:
        return opts.max_chips
    prefill_instances, decode_instances = opts.pd_ratio
    pinned_chips = (
        prefill_instances * topo_map[opts.prefill_topology].num_chips
        + decode_instances * topo_map[opts.decode_topology].num_chips
    )
    if opts.max_chips is not None and opts.max_chips != pinned_chips:
        msg = (
            f"max_chips={opts.max_chips} conflicts with pinned "
            f"{prefill_instances}x{opts.prefill_topology} + "
            f"{decode_instances}x{opts.decode_topology} "
            f"({pinned_chips} chips)"
        )
        raise ValueError(msg)
    return pinned_chips


def _count_disagg_pair_grid(
    eval_context: _SolveContext,
    topologies: Sequence[SliceTopology],
    conc_count: int,
) -> int:
    """Count legal disaggregated pair tuples before HBM filtering."""
    total = 0
    for d_topo in topologies:
        if (
            eval_context.decode_topology is not None
            and d_topo.name != eval_context.decode_topology
        ):
            continue
        d_count = sum(
            len(_candidate_residual_parallels(eval_context.geometry, par))
            for par in _candidate_decode_parallels(eval_context.geometry, d_topo)
        )
        for p_topo in topologies:
            if (
                eval_context.prefill_topology is not None
                and p_topo.name != eval_context.prefill_topology
            ):
                continue
            p_count = len(_candidate_prefill_parallels(eval_context.geometry, p_topo))
            slots = _count_disagg_ratio_slots(eval_context, p_topo, d_topo)
            total += p_count * d_count * slots * conc_count
    return total


def _count_disagg_enumerated(
    eval_context: _SolveContext,
    topologies: Sequence[SliceTopology],
    *,
    include_pairs: bool,
) -> int:
    """Count legal disaggregated (layout, concurrency) tuples before HBM filtering."""
    if eval_context.mode not in ("auto", "disagg"):
        return 0
    conc_count = len(eval_context.scenario.concurrencies)
    if include_pairs:
        return _count_disagg_pair_grid(eval_context, topologies, conc_count)
    if eval_context.mode != "disagg":
        return 0
    pool_total = 0
    for topology in topologies:
        if (
            eval_context.prefill_topology is None
            or topology.name == eval_context.prefill_topology
        ):
            pool_total += (
                len(_candidate_prefill_parallels(eval_context.geometry, topology))
                * conc_count
            )
        if (
            eval_context.decode_topology is None
            or topology.name == eval_context.decode_topology
        ):
            pool_total += (
                len(_candidate_decode_parallels(eval_context.geometry, topology))
                * conc_count
            )
    return pool_total


def solve_serving_plan(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    options: SolveOptions | None = None,
) -> ServingPlan:
    """Evaluate all physics-legal layouts, mark Pareto members, and order per pool."""
    opts = options or SolveOptions()
    _validate_solve_options(opts, chip=chip)
    pins = _build_pins(opts)
    eff_max_chips = _resolve_budget_max_chips(opts, chip=chip)
    eff_opts = (
        replace(opts, max_chips=eff_max_chips)
        if eff_max_chips != opts.max_chips
        else opts
    )
    topos = resolve_solve_topologies(eff_opts, chip=chip)
    if eff_opts.hbm_utilization < 1.0:
        hbm_limit_b = float(chip.hbm_bytes) * eff_opts.hbm_utilization
        effective_reserve_gb = (
            float(chip.hbm_bytes) * (1.0 - eff_opts.hbm_utilization) / UNIT_GIGA
        )
        hbm_limit_source: Literal["default", "reserve_gb", "utilization"] = (
            "utilization"
        )
    else:
        hbm_limit_b = max(
            0.0, float(chip.hbm_bytes) - eff_opts.hbm_reserve_gb * UNIT_GIGA
        )
        effective_reserve_gb = eff_opts.hbm_reserve_gb
        hbm_limit_source = (
            "reserve_gb"
            if eff_opts.hbm_reserve_gb != DEFAULT_HBM_RESERVE_GB
            else "default"
        )
    effective_utilization = (
        hbm_limit_b / float(chip.hbm_bytes)
        if chip.hbm_bytes > 0
        else eff_opts.hbm_utilization
    )
    effective_accept_len = max(1.0, scenario.accept_len)
    spec_k = (
        scenario.spec_tokens
        if scenario.spec_tokens is not None
        else (
            max(geometry.mtp_layers, math.ceil(effective_accept_len) - 1)
            if effective_accept_len > 1.0
            else 0
        )
    )
    ctx_full = scenario.isl + scenario.osl
    eff_isl = max(1, math.ceil((1.0 - scenario.prefix_hit_rate) * scenario.isl))
    n_chunks = max(1, math.ceil(eff_isl / max(1, scenario.prefill_chunk)))
    should_eval_pairs = eff_opts.include_pairs or eff_opts.pd_ratio is not None

    eval_context = _SolveContext(
        geometry=geometry,
        dtypes=dtypes,
        chip=chip,
        scenario=scenario,
        mode=eff_opts.mode,
        max_chips=eff_opts.max_chips,
        max_instances=eff_opts.max_instances,
        hbm_reserve_gb=effective_reserve_gb,
        hbm_limit_b=hbm_limit_b,
        hbm_limit_gb=hbm_limit_b / UNIT_GIGA,
        effective_accept_len=effective_accept_len,
        spec_k=spec_k,
        ctx_full=ctx_full,
        ctx_mid=scenario.isl + scenario.osl // 2,
        eff_isl=eff_isl,
        n_chunks=n_chunks,
        c_max=max(scenario.concurrencies),
        shared_prefix_tokens=round(scenario.prefix_hit_rate * scenario.isl),
        collective_latency_s=eff_opts.collective_latency_s,
        sort_by=eff_opts.sort_by,
        prefill_topology=eff_opts.prefill_topology,
        decode_topology=eff_opts.decode_topology,
        pd_ratio=eff_opts.pd_ratio,
    )
    core_grid = _count_core_grid(eval_context, topos, include_pairs=should_eval_pairs)
    eval_context.enumerated += _count_disagg_enumerated(
        eval_context, topos, include_pairs=should_eval_pairs
    )

    prefill_options, min_prefill_ttft_ms = (
        _find_prefill_options(eval_context, topos)
        if eff_opts.mode in ("auto", "disagg")
        else ([], math.inf)
    )
    mixed_candidates, min_c1_tpot_ms, min_mixed_ttft_ms = _evaluate_mixed_candidates(
        eval_context, topos
    )
    decode_states = (
        _build_decode_pool_states(eval_context, topos)
        if eff_opts.mode in ("auto", "disagg")
        else []
    )
    prefill_pools = _order_and_mark_pool_records(
        _build_prefill_pool_records(eval_context, prefill_options),
        eff_opts.sort_by,
        scenario=eval_context.scenario,
    )
    decode_pools = _order_and_mark_pool_records(
        _build_decode_pool_records(eval_context, decode_states),
        eff_opts.sort_by,
        scenario=eval_context.scenario,
    )
    disagg_candidates = (
        _evaluate_disaggregated_candidates(eval_context, decode_states, prefill_options)
        if should_eval_pairs
        else []
    )
    all_candidates = mixed_candidates + disagg_candidates
    ordered_candidates, frontier = _order_and_mark_candidates(
        all_candidates,
        eff_opts.sort_by,
    )
    decode_required = scenario.osl > 1
    decode_pools_ok = not decode_required or (
        bool(decode_pools) and any(record.slo_met for record in decode_pools)
    )
    pools_meet_slo = (
        bool(prefill_pools) and any(record.slo_met for record in prefill_pools)
    ) and decode_pools_ok
    has_feasible_pools = bool(prefill_pools) and (
        bool(decode_pools) or not decode_required
    )
    warnings = _collect_warnings(
        geometry,
        scenario,
        (
            min_c1_tpot_ms,
            _active_mode_min_ttft(
                eff_opts.mode, min_prefill_ttft_ms, min_mixed_ttft_ms
            ),
        ),
        ordered_candidates,
        _WarningPoolContext(
            has_any_pool=has_feasible_pools,
            pools_meet_slo=pools_meet_slo,
            disagg_pairs_skipped=(
                eff_opts.mode in ("auto", "disagg") and not should_eval_pairs
            ),
            disagg_pairs_budget_empty=(
                eff_opts.mode in ("auto", "disagg")
                and should_eval_pairs
                and not disagg_candidates
                and has_feasible_pools
            ),
            pair_instances_capped=_pair_instance_cap_binds(eff_opts, topos),
        ),
    )
    slo_met_candidates = [point for point in ordered_candidates if point.slo_met]
    recommended = (
        min(
            slo_met_candidates,
            key=lambda point: candidate_sort_key(point, eff_opts.sort_by),
        )
        if slo_met_candidates
        else None
    )
    pairs_evaluated = not (eff_opts.mode == "disagg" and not should_eval_pairs)
    if pairs_evaluated:
        search_stats = SearchStats(
            enumerated=eval_context.enumerated,
            hbm_fit=eval_context.hbm_fit,
            slo_met=sum(1 for point in all_candidates if point.slo_met),
            frontier=len(frontier),
            core_grid=max(core_grid, eval_context.enumerated),
            pairs_evaluated=True,
        )
    else:
        pool_records = (*prefill_pools, *decode_pools)
        search_stats = SearchStats(
            enumerated=eval_context.enumerated,
            hbm_fit=len(pool_records),
            slo_met=sum(1 for record in pool_records if record.slo_met),
            frontier=sum(1 for record in pool_records if record.is_pareto),
            core_grid=max(core_grid, eval_context.enumerated),
            pairs_evaluated=False,
        )
    budget_val = eff_max_chips if eff_max_chips is not None else 0
    budget_source = (
        "flag"
        if opts.max_chips is not None
        else ("pins" if eff_max_chips is not None else "max_instances")
    )
    return ServingPlan(
        model_layers=geometry.num_layers,
        chip=chip.name,
        scenario=scenario,
        mode=eff_opts.mode,
        recommended=recommended,
        frontier=frontier,
        warnings=warnings,
        candidates=ordered_candidates,
        prefill_pools=prefill_pools,
        decode_pools=decode_pools,
        hbm_reserve_gb=effective_reserve_gb,
        collective_latency_s=eff_opts.collective_latency_s,
        spec_k=spec_k,
        sort_by=eff_opts.sort_by,
        model_id=geometry.model_id,
        hbm_utilization=effective_utilization,
        hbm_limit_source=hbm_limit_source,
        search=search_stats,
        has_moe=geometry.num_experts > 0,
        budget=budget_val,
        budget_source=budget_source,
        max_instances=eff_opts.max_instances,
        pins=pins,
    )


def _explain_mode_rejection(
    layout: Mapping[str, Mapping[str, int]],
    mode: str,
) -> str | None:
    """Return rejection reason if layout contradicts solver mode."""
    if mode == "mixed" and "prefill" in layout:
        return "a prefill and decode layout is only searched in disaggregated mode"
    if mode == "disagg" and "prefill" not in layout:
        return "a single-pool layout is only searched in mixed mode"
    return None


def _explain_pool_axis_rejection(
    geometry: ModelGeometry,
    axes: Mapping[str, int],
    role_label: str,
) -> str | None:
    """Return first physical divisibility rejection for a single pool layout."""
    tp = axes.get("tp", 1)
    dp = axes.get("dp", 1)
    ep = axes.get("ep", 1)
    pp = axes.get("pp", 1)
    pcp = axes.get("pcp", 1)
    kv_split = axes.get("kv_split", 1)
    if not is_valid_head_tp(geometry, tp):
        return f"{role_label} TP{tp} does not divide the attention heads"
    if not is_valid_gdn_degree(geometry, tp):
        return f"{role_label} TP{tp} is not a valid linear-attention shard degree"
    if pp > geometry.num_layers:
        return f"{role_label} PP{pp} exceeds model layers ({geometry.num_layers})"
    if kv_split not in valid_kv_splits_for_tp(geometry, tp):
        return f"{role_label} DCP{kv_split} is not physically valid for TP{tp}"
    ep_domain = tp * dp * pcp
    ep_valid = (
        is_valid_tp_slice_moe(geometry, tp)
        if ep == 1
        else (ep_domain % ep == 0 and is_valid_expert_parallel(geometry, tp, ep))
    )
    if not ep_valid:
        return (
            f"{role_label} EP{ep} is not physically divisible for "
            f"TP{tp} x DP{dp} x PCP{pcp}"
        )
    return None


def _explain_pool_enumeration_mismatch(
    geometry: ModelGeometry,
    axes: Mapping[str, int],
    matching_topos: Sequence[SliceTopology],
    role_label: str,
    *,
    is_disagg: bool = False,
) -> str | None:
    """Return enumeration mismatch reason when no legal pool matches axes."""
    tp = axes.get("tp", 1)
    dp = axes.get("dp", 1)
    pp = axes.get("pp", 1)
    pcp = axes.get("pcp", 1)
    ep = axes.get("ep", 1)
    kv_split = axes.get("kv_split", 1)
    enum_fn = (
        _candidate_decode_parallels
        if (not is_disagg or role_label == "decode")
        else _candidate_prefill_parallels
    )
    found = any(
        cand.tp == tp
        and cand.dp == dp
        and cand.pp == pp
        and cand.pcp == pcp
        and cand.ep == ep
        and cand.kv_split == kv_split
        for topology in matching_topos
        for cand in enum_fn(geometry, topology)
    )
    if not found:
        needed_cores = tp * dp * pp * pcp
        return (
            f"this {role_label} layout is not enumerated on a {needed_cores}-core slice"
        )
    return None


def _explain_pool_rejection(
    geometry: ModelGeometry,
    layout: Mapping[str, Mapping[str, int]],
    topologies: Sequence[SliceTopology],
    role_label: str,
    options: SolveOptions,
) -> str | None:
    """Return first physical or slice-size rejection for a pool layout."""
    axes = layout[role_label]
    is_disagg = "prefill" in layout
    pinned_topology = (
        options.prefill_topology if role_label == "prefill" else options.decode_topology
    )
    reason = _explain_pool_axis_rejection(geometry, axes, role_label)
    if (
        reason is None
        and (not is_disagg or role_label == "decode")
        and axes.get("pcp", 1) > 1
    ):
        reason = (
            "decode pool requires PCP1 in disaggregated mode"
            if is_disagg
            else "mixed layout requires PCP1"
        )
    if reason is not None:
        return reason
    if pinned_topology is not None and not topologies:
        return (
            f"{role_label} topology pin {pinned_topology!r} is not in the "
            "searched topologies"
        )
    needed_cores = (
        axes.get("tp", 1) * axes.get("dp", 1) * axes.get("pp", 1) * axes.get("pcp", 1)
    )
    matching_topos = [
        topology for topology in topologies if topology.num_cores == needed_cores
    ]
    if not matching_topos:
        if pinned_topology is not None:
            pinned_cores = topologies[0].num_cores
            return (
                f"{role_label} layout needs {needed_cores} cores, which does not "
                f"match pinned {role_label} topology {pinned_topology} "
                f"({pinned_cores} cores)"
            )
        return (
            f"{role_label} layout needs {needed_cores} cores and no searched "
            "slice has that many"
        )
    return _explain_pool_enumeration_mismatch(
        geometry, axes, matching_topos, role_label, is_disagg=is_disagg
    )


def _min_matching_chips(
    axes: Mapping[str, int],
    topologies: Sequence[SliceTopology],
) -> int | None:
    """Return smallest chip count among topologies matching a pool's core count."""
    needed_cores = (
        axes.get("tp", 1) * axes.get("dp", 1) * axes.get("pp", 1) * axes.get("pcp", 1)
    )
    chips = [
        topology.num_chips
        for topology in topologies
        if topology.num_cores == needed_cores
    ]
    return min(chips) if chips else None


def _explain_disagg_budget_rejection(
    layout: Mapping[str, Mapping[str, int]],
    decode_topologies: Sequence[SliceTopology],
    prefill_topologies: Sequence[SliceTopology],
    options: SolveOptions,
) -> str | None:
    """Return instance, chip-budget, or pair-flag rejection for disagg layout."""
    if options.max_instances is not None:
        needed_instances = (
            sum(options.pd_ratio)
            if options.pd_ratio is not None
            else MIN_DISAGG_INSTANCES
        )
        if needed_instances > options.max_instances:
            prefix = (
                f"disaggregated layout with --pd "
                f"{options.pd_ratio[0]}:{options.pd_ratio[1]} needs "
                f"{needed_instances} instances"
                if options.pd_ratio is not None
                else (
                    "disaggregated layout needs at least "
                    f"{MIN_DISAGG_INSTANCES} instances (1P+1D)"
                )
            )
            return f"{prefix}, exceeding max_instances={options.max_instances}"
    min_decode = _min_matching_chips(layout["decode"], decode_topologies)
    min_prefill = _min_matching_chips(layout["prefill"], prefill_topologies)
    if (
        options.max_chips is not None
        and min_decode is not None
        and min_prefill is not None
    ):
        prefill_instances, decode_instances = (
            options.pd_ratio if options.pd_ratio is not None else (1, 1)
        )
        needed_chips = prefill_instances * min_prefill + decode_instances * min_decode
        if needed_chips > options.max_chips:
            prefix = (
                f"disaggregated layout with --pd "
                f"{prefill_instances}:{decode_instances} needs at least "
                f"{needed_chips} chips"
                if options.pd_ratio is not None
                else f"disaggregated layout needs at least {needed_chips} chips (1P+1D)"
            )
            return f"{prefix}, exceeding max_chips={options.max_chips}"
    if not options.include_pairs and options.pd_ratio is None:
        return (
            "disaggregated pair candidates are off by default; "
            "pass --pairs or --pd to evaluate pairs"
        )
    return None


def explain_layout_rejection(
    geometry: ModelGeometry,
    layout: Mapping[str, Mapping[str, int]],
    topologies: Sequence[SliceTopology],
    opts: SolveOptions | None = None,
) -> str:
    """Name the first physical rule that leaves a reference layout absent."""
    options = opts or SolveOptions()
    mode_reason = _explain_mode_rejection(layout, options.mode)
    if mode_reason is not None:
        return mode_reason
    decode_topologies = [
        topology
        for topology in topologies
        if options.decode_topology is None or topology.name == options.decode_topology
    ]
    prefill_topologies = [
        topology
        for topology in topologies
        if options.prefill_topology is None or topology.name == options.prefill_topology
    ]
    decode_reason = _explain_pool_rejection(
        geometry, layout, decode_topologies, "decode", options
    )
    if decode_reason is not None:
        return decode_reason
    if "prefill" in layout:
        prefill_reason = _explain_pool_rejection(
            geometry, layout, prefill_topologies, "prefill", options
        )
        if prefill_reason is not None:
            return prefill_reason
        budget_reason = _explain_disagg_budget_rejection(
            layout, decode_topologies, prefill_topologies, options
        )
        if budget_reason is not None:
            return budget_reason
    else:
        min_decode_chips = _min_matching_chips(layout["decode"], decode_topologies)
        if (
            options.max_chips is not None
            and min_decode_chips is not None
            and min_decode_chips > options.max_chips
        ):
            return (
                f"decode layout needs at least {min_decode_chips} chips, "
                f"exceeding max_chips={options.max_chips}"
            )
    return (
        "enumerated, but no searched point with this layout passed the "
        "memory fit, the chip budget, and the latency targets"
    )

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
from functools import lru_cache
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypedDict, Unpack

from ..kernels.gdn.head_geometry import derive_gdn_head_geometry
from .chips import TOPOLOGIES, ChipSpec, SliceTopology, topologies_for_chip
from .collectives import (
    LinkCutLoad,
    eval_link_subset_bound_s,
    submesh_for_group,
)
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
    SLO_VERDICT_UNDECIDED,
    STEP_FLOOR_CACHE_MAXSIZE,
    UNDECIDED_SLO_WARNING,
    UNIT_GIBI,
    UNIT_GIGA,
    UNIT_MILLIS_PER_SECOND,
    UNKNOWN_THINK_TIME_WARNING,
)
from .crossover import prune_sweep_candidates, sweep_prefix_hit_crossovers
from .geometry import (
    balanced_pp_stage_ranges,
    draft_layer_geometry,
    slice_geometry_layers,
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
from .modules import (
    Dtypes,
    Parallel,
    StepShape,
    draft_kv_dtypes,
    draft_parallel_for_geometry,
    kv_group_for_tp,
)
from .occupancy import ExpertActivationModel
from .partition import (
    PpStageOptions,
    balanced_pp_partition,
    pp_microbatch_plan,
    pp_stage_breakdown_for_partition,
    pp_stage_breakdowns,
    pp_stage_kv_parts,
    pp_stage_memory_parts,
    pp_stage_per_stage_breakdowns,
    scale_pp_stage_floor,
    stage_slice_geometry,
)
from .partition import (
    binding_of_largest as _binding_of_largest,
)
from .partition import (
    pp_cycle_serial as _pp_cycle_serial,
)
from .partition import (
    pp_microbatch_shape as _pp_microbatch_shape,
)
from .partition import (
    split_rows_evenly as _split_rows_evenly,
)
from .schema import (
    FloorTimes,
    ParetoPoint,
    PoolFloorRecord,
    PoolMeshPlan,
    PoolVerdictQuery,
    ScenarioOverrides,
    SearchStats,
    ServingPlan,
    SortBy,
    TrafficScenario,
    candidate_sort_key,
    decode_tokens,
    effective_slo_verdict,
    pool_record_verdict,
    pool_structural_key,
    resolve_spec_k,
    shared_prefix_tokens,
    tpot_slo_applies,
)
from .step import (
    FloorOptions,
    SpecShape,
    StepFloor,
    UnpaddedFloorOptions,
    _min_link_cut_load,
    spec_cycle_floor,
    step_floor,
    unpadded_strict_resource_buckets_with_pcie,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from .constants import SloVerdict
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
_MAX_OFFLOAD_CHUNK_PROBES = 32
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
    "agentic-64k": TrafficScenario(
        name="example:agentic-64k",
        isl=65536,
        osl=1024,
        concurrencies=EXAMPLE_CONCURRENCIES,
        prefix_hit_rate=0.88,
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
        kv_offload_gb=(
            base.kv_offload_gb
            if overrides_val.kv_offload_gb is None
            else overrides_val.kv_offload_gb
        ),
        execution=(
            base.execution
            if overrides_val.execution is None
            else overrides_val.execution
        ),
        host_table_residency=(
            base.host_table_residency
            if overrides_val.host_table_residency is None
            else overrides_val.host_table_residency
        ),
        prefill_draft=(
            base.prefill_draft
            if overrides_val.prefill_draft is None
            else overrides_val.prefill_draft
        ),
    )


def _validate_hbm_reserve_gb(hbm_reserve_gb: float) -> None:
    """Validate that HBM reserve GB is finite and non-negative."""
    if not math.isfinite(hbm_reserve_gb) or hbm_reserve_gb < 0.0:
        msg = f"hbm_reserve_gb must be finite and >= 0, got {hbm_reserve_gb}"
        raise ValueError(msg)


def _validate_hbm_utilization(
    hbm_utilization: float,
    hbm_reserve_gb: float = DEFAULT_HBM_RESERVE_GB,
) -> None:
    """Validate HBM utilization in (0, 1] and mutual exclusion with reserve."""
    if (
        not math.isfinite(hbm_utilization)
        or hbm_utilization <= 0.0
        or hbm_utilization > 1.0
    ):
        msg = f"hbm_utilization must be finite and in (0.0, 1.0], got {hbm_utilization}"
        raise ValueError(msg)
    if hbm_reserve_gb > 0.0 and hbm_utilization < 1.0:
        msg = (
            "hbm_reserve_gb and hbm_utilization are mutually exclusive "
            f"(got hbm_reserve_gb={hbm_reserve_gb}, "
            f"hbm_utilization={hbm_utilization})"
        )
        raise ValueError(msg)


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
    activation_model: ExpertActivationModel = field(
        default_factory=ExpertActivationModel
    )
    compute_crossovers: bool = True
    draft_config_source: str | None = None

    def __post_init__(self) -> None:
        """Validate non-negative physical constraint overrides."""
        _validate_hbm_reserve_gb(self.hbm_reserve_gb)
        _validate_hbm_utilization(self.hbm_utilization, self.hbm_reserve_gb)


def _divisors(n: int) -> tuple[int, ...]:
    """Return all integer divisors of n in ascending order."""
    return tuple(d for d in range(1, n + 1) if n % d == 0)


def _decode_tokens(osl: int) -> int:
    """Return decode-phase output tokens excluding the first prefill token."""
    return decode_tokens(osl)


def _decode_steps_per_req(osl: int, effective_accept_len: float) -> float:
    """Return expected decode steps per request."""
    return float(_decode_tokens(osl)) / max(1.0, effective_accept_len)


def _tpot_slo_applies(scenario: TrafficScenario) -> bool:
    """Return whether TPOT SLO applies (requires at least one decode token)."""
    return tpot_slo_applies(scenario.osl, scenario.tpot_slo_ms)


def _tpot_slo_satisfied(scenario: TrafficScenario, tpot_ms: float) -> bool:
    """Return whether tpot_ms satisfies scenario.tpot_slo_ms when applicable."""
    if not _tpot_slo_applies(scenario):
        return True
    tpot_slo_ms = scenario.tpot_slo_ms
    return tpot_slo_ms is None or tpot_ms <= tpot_slo_ms


def _pool_record_not_ruled_out(
    scenario: TrafficScenario,
    record: PoolFloorRecord,
) -> bool:
    """Return True when an isolated pool record's lower bound fits applicable SLOs."""
    verdict = pool_record_verdict(
        PoolVerdictQuery(
            role=record.role,
            concurrency=record.concurrency,
            slo_met=record.slo_met,
            ttft_floor_ms=record.ttft_floor_ms,
            tpot_floor_ms=record.tpot_floor_ms,
            ttft_slo_ms=scenario.ttft_slo_ms,
            tpot_slo_ms=scenario.tpot_slo_ms,
            osl=scenario.osl,
        )
    )
    return verdict != SLO_VERDICT_RULED_OUT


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
    kv_group = kv_group_for_tp(geometry, tp)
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


_SOLVER_CACHE_MAXSIZE: Final[int] = 8192


def _scen_kv(scenario: TrafficScenario, seqs: int, ctx: int) -> SeqKvLayout:
    """Build SeqKvLayout carrying scenario host-table residency and KV offload."""
    return SeqKvLayout(
        seqs,
        ctx,
        host_table_residency=scenario.host_table_residency,
        kv_offload_enabled=scenario.kv_offload_gb > 0.0,
    )


@lru_cache(maxsize=_SOLVER_CACHE_MAXSIZE)
def _hbm_linear_terms(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    parallel: Parallel,
    layout: SeqKvLayout,
    chip: ChipSpec,
) -> tuple[float, float, float]:
    """Return (weight_bytes, kv_bytes_per_seq, state_bytes_per_seq) on one core."""
    if parallel.pp <= 1:
        layout_zero = SeqKvLayout(
            0,
            0,
            host_table_residency=layout.host_table_residency,
            kv_offload_enabled=layout.kv_offload_enabled,
        )
        bd0 = hbm_breakdown_per_core_bytes(
            geometry, dtypes, parallel, layout_zero, chip=chip
        )
        bd1 = hbm_breakdown_per_core_bytes(
            geometry, dtypes, parallel, layout, chip=chip
        )
        return (bd0.weights, bd1.kv, bd1.state)
    even_cap = max(1, math.ceil(geometry.num_layers / parallel.pp))
    pp_opts_even = PpStageOptions(
        max_stage_layers=even_cap,
        include_mtp_kv=layout.include_mtp_kv,
        host_table_residency=layout.host_table_residency,
        kv_offload_enabled=layout.kv_offload_enabled,
    )
    pp_part, _bd, _last_b, pp_feas = pp_stage_breakdowns(
        geometry,
        dtypes,
        parallel,
        (layout.context, 1),
        options=pp_opts_even,
        chip=chip,
    )
    pp_opts = PpStageOptions(
        include_mtp_kv=layout.include_mtp_kv,
        host_table_residency=layout.host_table_residency,
        kv_offload_enabled=layout.kv_offload_enabled,
    )
    if not pp_feas or not pp_part:
        pp_part, _bd, _last_b, pp_feas = pp_stage_breakdowns(
            geometry,
            dtypes,
            parallel,
            (layout.context, 1),
            options=pp_opts,
            chip=chip,
        )
    if not pp_feas or not pp_part:
        return (math.inf, 0.0, 0.0)
    per_stage = pp_stage_per_stage_breakdowns(
        geometry,
        dtypes,
        parallel,
        (layout.context, 1),
        pp_part,
        options=pp_opts,
        chip=chip,
    )
    return (
        max(bd.weights for bd in per_stage),
        max(bd.kv for bd in per_stage),
        max(bd.state for bd in per_stage),
    )


def _mixed_max_instances(eval_context: _SolveContext, topology: SliceTopology) -> int:
    """Return max mixed-pool identical slice replicas permitted within budgets."""
    if eval_context.max_instances is not None and eval_context.max_instances < 1:
        return 0
    if eval_context.max_chips is None:
        return 1
    if eval_context.max_chips < topology.num_chips:
        return 0
    cap = (
        eval_context.max_instances
        if eval_context.max_instances is not None
        else DEFAULT_MAX_INSTANCES
    )
    return max(1, min(cap, eval_context.max_chips // max(1, topology.num_chips)))


def _mixed_instance_counts(max_instances: int, concurrency: int) -> tuple[int, ...]:
    """Return feasible replica counts in 1..max_instances for one concurrency."""
    return tuple(
        inst for inst in range(1, max_instances + 1) if inst == 1 or inst <= concurrency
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
            max_instances = _mixed_max_instances(eval_context, topology)
            conc_inst_slots = sum(
                len(_mixed_instance_counts(max_instances, concurrency))
                for concurrency in eval_context.scenario.concurrencies
            )
            total += (
                _count_core_valid_layouts(
                    topology.num_cores, has_moe=has_moe, include_residual=True
                )
                * conc_inst_slots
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


@dataclass(slots=True)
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
    activation_model: ExpertActivationModel = field(
        default_factory=ExpertActivationModel
    )

    def __post_init__(self) -> None:
        """Validate non-negative physical constraint overrides."""
        _validate_hbm_reserve_gb(self.hbm_reserve_gb)

    enumerated: int = 0
    hbm_fit: int = 0
    decode_cache: dict[tuple[object, ...], StepFloor] = field(
        default_factory=dict, compare=False, hash=False
    )
    step_cache: dict[tuple[object, ...], StepFloor] = field(
        default_factory=dict, compare=False, hash=False
    )
    prefill_chunk_states: dict[
        tuple[str, Parallel, float, int, tuple[int, ...] | None], _PpChunkSearchState
    ] = field(default_factory=dict, compare=False, hash=False)
    kv_fit_cache: dict[tuple[object, ...], tuple[float, float]] = field(
        default_factory=dict, compare=False, hash=False
    )
    prefill_unit_cap_cache: dict[tuple[str, Parallel], float] = field(
        default_factory=dict, compare=False, hash=False
    )
    decode_unit_cap_cache: dict[tuple[str, Parallel, int], float] = field(
        default_factory=dict, compare=False, hash=False
    )
    bound_decode_cache: dict[tuple[str, Parallel, int], StepFloor] = field(
        default_factory=dict, compare=False, hash=False
    )
    xfer_cache: dict[tuple[int, int, int, bool], float] = field(
        default_factory=dict, compare=False, hash=False
    )


@dataclass(frozen=True)
class _PrefillOption:
    """Feasible prefill configuration for disaggregated serving."""

    topology: SliceTopology
    parallel: Parallel
    ttft_ms: float
    floor_ttft_ms: float
    envelope_ttft_ms: float
    rate_p: float
    hbm_bd: HbmBreakdown
    binding: str
    pp_part: tuple[int, ...] | None = None
    w_base_b: float = 0.0
    kv_bytes_per_tok: float = 0.0
    fixed_kv_per_seq_b: float = 0.0
    offload_b_per_core: float = 0.0
    pp_stage_partition: tuple[int, ...] | None = None
    state_per_seq_b: float | None = None
    stage_memory_parts: tuple[tuple[float, float, float, float], ...] | None = None
    offload_kv_bytes_per_tok: float | None = None
    offload_fixed_kv_per_seq_b: float | None = None


@dataclass(frozen=True, slots=True)
class _PrefillOffloadEval:
    """Evaluated prefill KV capacity and effective timing with optional host offload."""

    cap_tok_int: int | None
    eff_hit_rate: float
    ttft_eff_ms: float
    rate_p_eff: float
    binding: str


@dataclass(frozen=True)
class _DisaggDecodeState:
    """Decode configuration and memory bounds for disaggregated serving."""

    topology: SliceTopology
    parallel: Parallel
    w_base_b: float
    b_hbm_max: int
    kv_bytes_per_tok: float
    physical_batch_cap: int
    offload_b_per_core: float
    fixed_kv_per_seq_b: float = 0.0
    state_per_seq_b: float | None = None
    pp_stage_partition: tuple[int, ...] | None = None
    pp_part_opt: tuple[int, ...] | None = None
    alt_sp: _DisaggDecodeState | None = None
    stage_memory_parts: tuple[tuple[float, float, float, float], ...] | None = None
    offload_kv_bytes_per_tok: float | None = None
    offload_fixed_kv_per_seq_b: float | None = None


@dataclass(frozen=True)
class _MixedPointBounds:
    """Precomputed base weights and capacity limits for mixed search."""

    w_base_b: float
    kv_bytes_per_tok: float
    b_hbm_max: int
    physical_batch_cap: int
    sf_ttft: StepFloor
    fixed_kv_per_seq_b: float = 0.0
    state_per_seq_b: float | None = None
    pp_stage_partition: tuple[int, ...] | None = None
    pp_part_opt: tuple[int, ...] | None = None
    stage_memory_parts: tuple[tuple[float, float, float, float], ...] | None = None
    offload_kv_bytes_per_tok: float | None = None
    offload_fixed_kv_per_seq_b: float | None = None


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
    h_eff: float = 0.0


@dataclass(slots=True)
class _DisaggPairCaches:
    """Lossless per-solve lookup caches for disaggregated pair evaluation.

    Caches key on ``id(pref)`` and ``id(dec)``; callers keep the enumerated
    prefill and decode lists alive across ``solve_serving_plan`` and any
    subsequent ``sweep_prefix_hit_crossovers`` call sharing these caches.
    """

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
    dec_bucket: dict[tuple[object, ...], _DecodeBucketAggregate] = field(
        default_factory=dict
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
    physical_batch_cap: int | None = None
    pp_layer_partition: tuple[int, ...] | None = None
    kv_offload_gb: float = 0.0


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
        physical_batch_cap=spec.physical_batch_cap,
        pp_layer_partition=spec.pp_layer_partition,
        kv_offload_gb=spec.kv_offload_gb,
    )


def _residual_bounds_compare(
    candidate: ParetoPoint, other: ParetoPoint
) -> tuple[bool, bool]:
    """Compare physical bounds returning ``(other_better, candidate_better)``."""
    bound_better = False
    for cand_lat, other_lat in (
        (candidate.bound_tpot_ms, other.bound_tpot_ms),
        (candidate.bound_ttft_ms, other.bound_ttft_ms),
    ):
        if cand_lat is not None and other_lat is not None:
            lat_tol = _RESIDUAL_TIE_TOL * max(1.0, abs(cand_lat), abs(other_lat))
            if other_lat < cand_lat - lat_tol:
                return True, False
            if cand_lat < other_lat - lat_tol:
                bound_better = True
    cand_floor_tput = candidate.floor_output_throughput_per_chip
    other_floor_tput = other.floor_output_throughput_per_chip
    floor_tol = _RESIDUAL_TIE_TOL * max(
        1.0, abs(cand_floor_tput), abs(other_floor_tput)
    )
    if other_floor_tput > cand_floor_tput + floor_tol:
        return True, False
    if cand_floor_tput > other_floor_tput + floor_tol:
        bound_better = True
    return False, bound_better


def _offload_bytes_per_core(kv_offload_gb: float, num_cores: int) -> float:
    """Convert instance host KV offload budget (GiB) to bytes per core.

    Args:
        kv_offload_gb: Per-instance host offload capacity in GiB.
        num_cores: Total TensorCores per slice instance.

    Returns:
        Host offload capacity in bytes per TensorCore, or ``0.0`` when
        offload is disabled.
    """
    if kv_offload_gb <= 0.0:
        return 0.0
    return float(kv_offload_gb) * UNIT_GIBI / float(max(1, num_cores))


def _residual_dominates(candidate: ParetoPoint, other: ParetoPoint) -> bool:
    """Return True when candidate dominates or deterministically ties other.

    Args:
        candidate: Residual variant tested as dominator.
        other: Residual variant tested for pruning.

    Returns:
        True when ``candidate`` strictly beats or ties ``other`` (with
        ``replicated`` winning ties) on ``(verdict_rank, bound_tpot_ms,
        bound_ttft_ms, floor_output_throughput_per_chip,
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
    other_bound_better, bound_better = _residual_bounds_compare(candidate, other)
    if other_bound_better:
        return False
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


_FIXED_POINT_MAX_ITERS: Final[int] = 12
_FIXED_POINT_TOL: Final[float] = 1e-6
_RATE_FLOOR_EPS: Final[float] = 1e-9
_CAP_DENOM_EPS: Final[float] = 1e-12


def _within_slo_bounds(
    scenario: TrafficScenario,
    ttft_ms: float,
    tpot_ms: float,
) -> bool:
    """Return True when both TTFT and TPOT stay within any configured SLOs."""
    ttft_ok = scenario.ttft_slo_ms is None or ttft_ms <= scenario.ttft_slo_ms
    return ttft_ok and _tpot_slo_satisfied(scenario, tpot_ms)


def _resolve_slo_verdict(
    scenario: TrafficScenario,
    est_ttft_ms: float,
    est_tpot_ms: float,
    bound_ttft_ms: float,
    bound_tpot_ms: float,
) -> SloVerdict:
    """Classify lower-bound vs modeled-estimate SLO feasibility verdict."""
    if not _within_slo_bounds(scenario, bound_ttft_ms, bound_tpot_ms):
        return SLO_VERDICT_RULED_OUT
    return (
        SLO_VERDICT_ESTIMATE_MEETS
        if _within_slo_bounds(scenario, est_ttft_ms, est_tpot_ms)
        else SLO_VERDICT_UNDECIDED
    )


def _apply_capacity_ceiling_verdict(
    scenario: TrafficScenario,
    verdict: SloVerdict,
    *,
    concurrency: int = 0,
    pool_capacity_req_s: float | None = None,
) -> SloVerdict:
    """Rule out closed-loop dual-SLO workloads exceeding pool capacity ceiling."""
    if (
        verdict == SLO_VERDICT_RULED_OUT
        or pool_capacity_req_s is None
        or concurrency <= 0
        or scenario.think_time_s is None
        or scenario.ttft_slo_ms is None
        or not _tpot_slo_applies(scenario)
        or scenario.tpot_slo_ms is None
    ):
        return verdict
    x_min = float(concurrency) / max(
        _RATE_FLOOR_EPS,
        scenario.ttft_slo_ms / UNIT_MILLIS_PER_SECOND
        + float(_decode_tokens(scenario.osl))
        * (scenario.tpot_slo_ms / UNIT_MILLIS_PER_SECOND)
        + scenario.think_time_s,
    )
    return SLO_VERDICT_RULED_OUT if pool_capacity_req_s < x_min else verdict


class _BoundOpts(TypedDict, total=False):
    """Keyword options for analytical physical bound entry points."""

    prefill_par: Parallel | None
    prefill_topo: SliceTopology | None
    decode_par: Parallel | None
    decode_topo: SliceTopology | None
    replica_batch_cap: int
    concurrency: int
    prefill_instances: int
    decode_instances: int
    spec_k: int | None
    activation_model: ExpertActivationModel | None
    total_chips: int | None
    pp_part: tuple[int, ...] | None
    prefill_pp_part: tuple[int, ...] | None
    hbm_limit_b: float | None


@dataclass(frozen=True, slots=True)
class _BoundDecodeInput:
    """Pure physical parameters for evaluating decode step/spec floors."""

    geometry: ModelGeometry
    dtypes: Dtypes
    chip: ChipSpec
    scenario: TrafficScenario
    decode_par: Parallel
    decode_topo: SliceTopology
    spec_k: int
    activation_model: ExpertActivationModel
    ctx_mid: int
    effective_accept_len: float
    shared_prefix_tokens: int = 0


_BOUND_CACHE_MAXSIZE: Final[int] = 65536
_TTFT_BOUND_CACHE_MAXSIZE: Final[int] = 32768


def _eff_isl_floor(isl: int, prefix_hit_rate: float) -> int:
    """Return uncached floor prompt token count for lower-bound DCN/TTFT sizing."""
    return max(0, math.floor((1.0 - prefix_hit_rate) * float(isl)))


def _swa_shared_priv_kv(
    sliding_window: int,
    swa_per_token: float,
    shared_tokens: float,
    avg_priv_tokens: float,
) -> tuple[float, float]:
    """Split fixed sliding-window KV bytes per sequence into shared and private."""
    if sliding_window <= 0 or swa_per_token <= 0.0:
        return 0.0, 0.0
    priv_swa = min(avg_priv_tokens, float(sliding_window))
    shared_swa = max(0.0, min(shared_tokens, float(sliding_window) - priv_swa))
    return shared_swa * swa_per_token, priv_swa * swa_per_token


def _resolve_decode_pp_stages(
    eval_context: _SolveContext,
    parallel: Parallel,
    *,
    include_mtp_kv: bool,
) -> tuple[tuple[int, ...], tuple[HbmBreakdown, ...]] | None:
    """Resolve contiguous PP partition and per-stage HBM breakdowns at c=1.

    Note: uneven partitions are modeled analytically; runtime
    ``VLLM_PP_LAYER_PARTITION`` launch env generation is not emitted here.
    """
    scenario = eval_context.scenario
    kv_offload = scenario.kv_offload_gb > 0.0
    pp_opts = PpStageOptions(
        include_mtp_kv=include_mtp_kv,
        host_table_residency=scenario.host_table_residency,
        kv_offload_enabled=kv_offload,
    )
    even_cap = max(1, math.ceil(eval_context.geometry.num_layers / parallel.pp))
    pp_part, hbm_bd, _last_b, pp_feas = pp_stage_breakdowns(
        eval_context.geometry,
        eval_context.dtypes,
        parallel,
        (eval_context.ctx_full, 1),
        options=replace(pp_opts, max_stage_layers=even_cap),
        chip=eval_context.chip,
    )
    if not pp_feas or hbm_bd.total > eval_context.hbm_limit_b:
        pp_part, hbm_bd, _last_b, pp_feas = pp_stage_breakdowns(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            (eval_context.ctx_full, 1),
            options=pp_opts,
            chip=eval_context.chip,
        )
    if not pp_feas or not pp_part:
        return None
    per_stage = pp_stage_per_stage_breakdowns(
        eval_context.geometry,
        eval_context.dtypes,
        parallel,
        (eval_context.ctx_full, 1),
        pp_part,
        options=pp_opts,
        chip=eval_context.chip,
    )
    return pp_part, per_stage


def _stage_steady_state_cap(
    eval_context: _SolveContext,
    stage_geom: ModelGeometry,
    par1: Parallel,
    stage_static_b: tuple[float, float],
) -> int | None:
    """Compute steady-state HBM sequence cap for one stage, or ``None`` if uncapped."""
    w_stage_b, state_stage_b = stage_static_b
    dtypes = eval_context.dtypes
    chip = eval_context.chip
    scenario = eval_context.scenario
    h_rate = scenario.prefix_hit_rate
    shared_toks = h_rate * float(scenario.isl)
    avg_priv_toks = (1.0 - h_rate) * float(scenario.isl) + (
        float(_decode_tokens(scenario.osl)) / 2.0
    )
    include_mtp_kv = eval_context.spec_k > 0 and stage_geom.draft is None
    full_kv_per_tok, _ = kv_bytes_per_core_parts(
        stage_geom,
        dtypes=dtypes,
        parallel=par1,
        ctx_tokens=0,
        physical=False,
        include_mtp_kv=include_mtp_kv,
        chip=chip,
        kv_offload_enabled=False,
    )
    shared_kv = shared_toks * full_kv_per_tok
    avg_priv_kv = avg_priv_toks * full_kv_per_tok
    draft = stage_geom.draft
    if stage_geom.sliding_window > 0:
        target_geom = (
            replace(stage_geom, draft=None) if draft is not None else stage_geom
        )
        _, target_swa_per_tok = kv_bytes_per_core_parts(
            target_geom,
            dtypes,
            par1,
            1,
            physical=False,
            chip=chip,
            kv_offload_enabled=False,
        )
        target_shared_swa_b, target_priv_swa_b = _swa_shared_priv_kv(
            target_geom.sliding_window, target_swa_per_tok, shared_toks, avg_priv_toks
        )
        shared_kv += target_shared_swa_b
        avg_priv_kv += target_priv_swa_b
    if eval_context.spec_k > 0 and draft is not None:
        draft_geom = draft_layer_geometry(stage_geom)
        draft_dtypes = draft_kv_dtypes(stage_geom, dtypes)
        draft_par = draft_parallel_for_geometry(draft_geom, par1)
        draft_full_kv, _ = kv_bytes_per_core_parts(
            draft_geom,
            draft_dtypes,
            draft_par,
            0,
            physical=False,
            chip=chip,
            kv_offload_enabled=False,
        )
        shared_kv += shared_toks * draft_full_kv
        avg_priv_kv += avg_priv_toks * draft_full_kv
        if draft_geom.sliding_window > 0:
            _, draft_swa_per_tok = kv_bytes_per_core_parts(
                draft_geom,
                draft_dtypes,
                draft_par,
                1,
                physical=False,
                chip=chip,
                kv_offload_enabled=False,
            )
            draft_shared_swa_b, draft_priv_swa_b = _swa_shared_priv_kv(
                draft_geom.sliding_window, draft_swa_per_tok, shared_toks, avg_priv_toks
            )
            shared_kv += draft_shared_swa_b
            avg_priv_kv += draft_priv_swa_b
    avail = eval_context.hbm_limit_b - w_stage_b - shared_kv
    if avail < 0.0:
        return 0
    denom = state_stage_b + avg_priv_kv
    if denom <= 0.0:
        return None
    return math.floor(avail / denom)


def _steady_state_batch_cap_phys(
    eval_context: _SolveContext,
    parallel: Parallel,
    pp_part: tuple[int, ...] | None = None,
) -> int:
    """Compute unrounded steady-state physical HBM batch cap with shared prefix."""
    geometry = eval_context.geometry
    dtypes = eval_context.dtypes
    chip = eval_context.chip
    scenario = eval_context.scenario
    include_mtp_kv = eval_context.spec_k > 0
    if parallel.pp <= 1:
        w_base_phys = hbm_breakdown_per_core_bytes(
            geometry,
            dtypes,
            parallel,
            _scen_kv(scenario, 0, 0),
            chip=chip,
        ).weights
        state_phys = hbm_breakdown_per_core_bytes(
            geometry,
            dtypes,
            parallel,
            replace(_scen_kv(scenario, 1, 0), include_mtp_kv=include_mtp_kv),
            chip=chip,
        ).state
        stage_cap = _stage_steady_state_cap(
            eval_context, geometry, parallel, (w_base_phys, state_phys)
        )
        return max(1, eval_context.c_max) if stage_cap is None else stage_cap
    pp_opts = PpStageOptions(
        include_mtp_kv=include_mtp_kv,
        host_table_residency=scenario.host_table_residency,
        kv_offload_enabled=scenario.kv_offload_gb > 0.0,
    )
    if pp_part is None:
        resolved = _resolve_decode_pp_stages(
            eval_context, parallel, include_mtp_kv=include_mtp_kv
        )
        if resolved is None:
            return 0
        pp_part, per_stage = resolved
    else:
        per_stage = pp_stage_per_stage_breakdowns(
            geometry,
            dtypes,
            parallel,
            (0, 1),
            pp_part,
            options=pp_opts,
            chip=chip,
        )
    par1 = replace(parallel, pp=1)
    cap: int | None = None
    pos = 0
    for stage_idx, layer_count in enumerate(pp_part):
        end_idx = pos + layer_count
        stage_geom = stage_slice_geometry(geometry, pos, end_idx)
        stage_bd = per_stage[stage_idx]
        stage_cap = _stage_steady_state_cap(
            eval_context, stage_geom, par1, (stage_bd.weights, stage_bd.state)
        )
        if stage_cap == 0:
            return 0
        if stage_cap is not None:
            cap = stage_cap if cap is None else min(cap, stage_cap)
        pos = end_idx
    return max(1, eval_context.c_max) if cap is None else cap


@lru_cache(maxsize=_BOUND_CACHE_MAXSIZE)
def _eval_bound_decode_floor(bound_in: _BoundDecodeInput, batch: int) -> StepFloor:
    """Evaluate a pure physical decode step floor without latency calibration."""
    opts = FloorOptions(
        dtypes=bound_in.dtypes,
        topology=bound_in.decode_topo,
        activation_model=bound_in.activation_model,
    )
    if bound_in.spec_k > 0:
        return spec_cycle_floor(
            bound_in.geometry,
            bound_in.chip,
            bound_in.decode_par,
            SpecShape(
                batch=batch,
                context=bound_in.ctx_mid,
                spec_k=bound_in.spec_k,
                shared_prefix_tokens=bound_in.shared_prefix_tokens,
                execution=bound_in.scenario.execution,
                host_table_residency=bound_in.scenario.host_table_residency,
            ),
            opts,
        )
    return step_floor(
        bound_in.geometry,
        bound_in.chip,
        bound_in.decode_par,
        StepShape(
            batch=batch,
            context=bound_in.ctx_mid,
            shared_prefix_tokens=bound_in.shared_prefix_tokens,
            execution=bound_in.scenario.execution,
            host_table_residency=bound_in.scenario.host_table_residency,
        ),
        opts,
    )


@lru_cache(maxsize=_BOUND_CACHE_MAXSIZE)
def _validate_bound_parallel(
    geometry: ModelGeometry,
    parallel: Parallel,
    role_label: str,
) -> None:
    """Validate physical layout legality rules before computing analytical bounds.

    Args:
        geometry: Model geometry defining head, expert, and layer counts.
        parallel: Candidate parallel sharding layout to check.
        role_label: Human-readable pool role for error messages.

    Raises:
        ValueError: When any axis, MoE degree, KV split, or residual mode is
            physically illegal for ``geometry``.
    """
    axes = {
        "tp": parallel.tp,
        "dp": parallel.dp,
        "ep": parallel.ep,
        "pp": parallel.pp,
        "pcp": parallel.pcp,
        "kv_split": parallel.kv_split,
    }
    for axis_name, axis_val in axes.items():
        if axis_val < 1:
            msg = f"{role_label} {axis_name} must be >= 1, got {axis_val}"
            raise ValueError(msg)
    rejection = _explain_pool_axis_rejection(geometry, axes, role_label)
    if rejection is not None:
        raise ValueError(rejection)
    if parallel.moe == "tp_slice" and parallel.ep != 1:
        msg = f"{role_label} EP{parallel.ep} requires moe='ep'"
        raise ValueError(msg)
    if parallel.residual == "sp" and not _is_sp_residual_legal(geometry, parallel):
        msg = (
            f"{role_label} residual='sp' is illegal for tp={parallel.tp}, "
            f"pp={parallel.pp}, moe={parallel.moe!r}"
        )
        raise ValueError(msg)


@lru_cache(maxsize=_BOUND_CACHE_MAXSIZE)
def _eval_pp_bound_decode_cycle(
    bound_in: _BoundDecodeInput,
    batch: int,
) -> StepFloor:
    """Evaluate PP-aware decode step floor from ``pp_microbatch_plan``."""
    eff_batch = max(1, batch)
    pp = bound_in.decode_par.pp
    if pp <= 1:
        return _eval_bound_decode_floor(bound_in, eff_batch)
    bound_pp1 = replace(bound_in, decode_par=replace(bound_in.decode_par, pp=1))
    floor_mb = pp_microbatch_plan(eff_batch, pp)[0][0]
    sf_mb = _eval_bound_decode_floor(bound_pp1, floor_mb)
    sf_full = (
        sf_mb
        if floor_mb == eff_batch
        else _eval_bound_decode_floor(bound_pp1, eff_batch)
    )
    pp_f = float(pp)
    hbm_b = max(sf_mb.hbm_bound_s, sf_full.hbm_bound_s / pp_f)
    mm_b = max(sf_mb.matmul_bound_s, sf_full.matmul_bound_s / pp_f)
    vec_b = max(sf_mb.vector_bound_s, sf_full.vector_bound_s / pp_f)
    coll_b = max(sf_mb.coll_bound_s, sf_full.coll_bound_s / pp_f)
    pcie_s = max(sf_mb.pcie_s, sf_full.pcie_s / pp_f)
    hard_s = max(
        sf_mb.hard_floor_s,
        sf_full.hard_floor_s / pp_f,
        hbm_b,
        mm_b,
        vec_b,
        coll_b,
        pcie_s,
    )
    env_s = max(sf_mb.envelope_floor_s, sf_full.envelope_floor_s / pp_f, pcie_s)
    return replace(
        sf_mb,
        hard_floor_s=hard_s,
        envelope_floor_s=env_s,
        hbm_bound_s=hbm_b,
        matmul_bound_s=mm_b,
        vector_bound_s=vec_b,
        coll_bound_s=coll_b,
        pcie_s=pcie_s,
    )


def _disagg_replica_chips(
    topology: SliceTopology,
    parallel: Parallel,
    cores_per_chip: int,
) -> int:
    """Return whole physical chips spanned by one replica for DCN estimation."""
    replica_ranks = max(1, parallel.tp * parallel.pcp * parallel.pp)
    return min(
        topology.num_chips,
        max(1, math.ceil(replica_ranks / max(1, cores_per_chip))),
    )


@lru_cache(maxsize=_BOUND_CACHE_MAXSIZE)
def _disagg_kv_xfer_s(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    chip_counts: tuple[int, int],
    layout: SeqKvLayout,
) -> float:
    """Return transfer time in seconds to migrate KV cache across chip_counts NICs."""
    if layout.context <= 0 or chip.dcn_bw <= 0.0 or not math.isfinite(chip.dcn_bw):
        return 0.0
    bd_one = hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        Parallel(tp=1, pp=1, ranks_per_chip=chip.cores_per_chip),
        layout,
        chip=chip,
    )
    wire_b = bd_one.kv + bd_one.state
    chips_p, chips_d = chip_counts
    denom = float(max(1, min(chips_p, chips_d))) * chip.dcn_bw
    return wire_b / denom


def _disagg_kv_xfer_floor_s(
    model_spec: tuple[ModelGeometry, Dtypes, ChipSpec],
    topos: tuple[SliceTopology, SliceTopology | None],
    scenario: TrafficScenario,
    *,
    spec_k: int = 0,
) -> float:
    """Return L1 slice-bandwidth DCN KV-transfer floor in seconds."""
    geometry, dtypes, chip = model_spec
    pref_topo, dec_topo = topos
    if (
        dec_topo is None
        or scenario.isl <= 0
        or chip.dcn_bw <= 0.0
        or not math.isfinite(chip.dcn_bw)
    ):
        return 0.0
    eff_isl_floor = _eff_isl_floor(scenario.isl, scenario.prefix_hit_rate)
    if eff_isl_floor <= 0:
        return 0.0
    return _disagg_kv_xfer_s(
        geometry,
        dtypes,
        chip,
        (pref_topo.num_chips, dec_topo.num_chips),
        SeqKvLayout(
            1,
            eff_isl_floor,
            physical_kv_layout=False,
            include_mtp_kv=(spec_k > 0),
            host_table_residency=scenario.host_table_residency,
            kv_offload_enabled=scenario.kv_offload_gb > 0.0,
        ),
    )


def _dcn_pool_capacity_rate(
    pref_topo: SliceTopology,
    dec_topo: SliceTopology,
    prefill_instances: int,
    decode_instances: int,
    xfer_slice_s: float,
) -> float:
    """Return pooled DCN KV-transfer capacity ceiling (req/s) across slice NICs."""
    if xfer_slice_s <= 0.0:
        return math.inf
    min_one = float(min(pref_topo.num_chips, dec_topo.num_chips))
    min_pool = float(
        min(
            prefill_instances * pref_topo.num_chips,
            decode_instances * dec_topo.num_chips,
        )
    )
    return (min_pool / max(1.0, min_one)) / xfer_slice_s


def _pcie_read_s(
    eval_context: _SolveContext,
    kv_bytes_per_tok: float,
    h_eff: float,
    h_hbm_only: float,
    *,
    fixed_kv_per_seq_b: float = 0.0,
) -> float:
    """Compute host PCIe offload read time in seconds for spilled KV prefix."""
    spilled_frac = max(0.0, h_eff - h_hbm_only)
    if spilled_frac <= 0.0:
        return 0.0
    if kv_bytes_per_tok > 0.0:
        offload_read_b = (
            spilled_frac * float(eval_context.scenario.isl) * kv_bytes_per_tok
        )
    elif fixed_kv_per_seq_b > 0.0:
        offload_read_b = spilled_frac * fixed_kv_per_seq_b
    else:
        return 0.0
    pcie_core_bw = eval_context.chip.pcie_bw / float(
        max(1, eval_context.chip.cores_per_chip)
    )
    if offload_read_b > 0.0 and pcie_core_bw > 0.0 and math.isfinite(pcie_core_bw):
        return offload_read_b / pcie_core_bw
    return 0.0


def _offload_candidate_hits(
    isl: int,
    hit_bounds: tuple[float, float],
    chunk_cap: int | None,
) -> list[float]:
    """Build sorted host-offload candidate hit rates including chunk boundaries."""
    h_hbm_only, h_budget = hit_bounds
    candidates: list[float] = [h_hbm_only, h_budget]
    if chunk_cap is None or chunk_cap <= 0 or isl <= 0:
        return sorted(set(candidates))
    min_chunks = max(1, math.ceil((1.0 - h_budget) * float(isl) / float(chunk_cap)))
    max_chunks = max(1, math.ceil((1.0 - h_hbm_only) * float(isl) / float(chunk_cap)))
    span = max_chunks - min_chunks
    stride = (
        1
        if span <= _MAX_OFFLOAD_CHUNK_PROBES
        else max(1, span // _MAX_OFFLOAD_CHUNK_PROBES)
    )
    for n_chunks in range(min_chunks, max_chunks, stride):
        for uncached_target in (n_chunks * chunk_cap, n_chunks * chunk_cap + 1):
            if not 0 < uncached_target < isl:
                continue
            h_bound = 1.0 - float(uncached_target) / float(isl)
            while math.ceil((1.0 - h_bound) * float(isl)) > uncached_target:
                h_bound = math.nextafter(h_bound, 1.0)
            if h_hbm_only + _RESIDUAL_TIE_TOL < h_bound < h_budget - _RESIDUAL_TIE_TOL:
                candidates.append(h_bound)
    return sorted(set(candidates))


def _select_offload_served_hit[OffloadPayloadT](
    isl: int,
    hit_bounds: tuple[float, float],
    chunk_cap: int | None,
    eval_hit: Callable[[float], tuple[float, float, float, OffloadPayloadT]],
) -> tuple[float, OffloadPayloadT]:
    """Choose optimal host-offload prefix hit rate ``h*`` in ``[h_hbm, h_budget]``.

    Evaluates HBM-only recomputation ``h_hbm``, host offload ``h_budget``, and
    both sides of any chunk-count boundary hit rates strictly inside
    ``(h_hbm, h_budget)``, picking the served hit rate that minimizes TTFT
    without degrading served request rate or decode step floor.

    Args:
        isl: Prompt input length in tokens.
        hit_bounds: ``(h_hbm_only, h_budget)`` bounds on prefix hit rate.
        chunk_cap: Chunk token cap for chunk-boundary probes, or ``None``.
        eval_hit: Callback evaluating ``h`` to
            ``(ttft_s, rate, decode_step_s, payload)``.

    Returns:
        ``(best_hit_rate, best_payload)``.
    """
    h_hbm_only, h_budget = hit_bounds
    if h_budget <= h_hbm_only + _RESIDUAL_TIE_TOL:
        _, _, _, payload = eval_hit(h_budget)
        return h_budget, payload
    unique_hits = _offload_candidate_hits(isl, hit_bounds, chunk_cap)
    best_hit = unique_hits[0]
    best_ttft_s, best_rate, best_step_s, best_payload = eval_hit(best_hit)
    for cand_hit in unique_hits[1:]:
        cand_ttft_s, cand_rate, cand_step_s, cand_payload = eval_hit(cand_hit)
        rate_floor = best_rate * (1.0 - _RESIDUAL_TIE_TOL)
        step_ceil = best_step_s * (1.0 + _RESIDUAL_TIE_TOL) + _RESIDUAL_TIE_TOL
        if cand_rate < rate_floor or (best_step_s > 0.0 and cand_step_s > step_ceil):
            continue
        ttft_tol = _RESIDUAL_TIE_TOL * max(1.0, abs(best_ttft_s), abs(cand_ttft_s))
        rate_tol = _RESIDUAL_TIE_TOL * max(1.0, abs(best_rate), abs(cand_rate))
        improves_ttft = cand_ttft_s < best_ttft_s - ttft_tol
        ties_ttft_improves_rate = (
            abs(cand_ttft_s - best_ttft_s) <= ttft_tol
            and cand_rate >= best_rate - rate_tol
        )
        if improves_ttft or ties_ttft_improves_rate:
            best_hit = cand_hit
            best_ttft_s = cand_ttft_s
            best_rate = cand_rate
            best_step_s = cand_step_s
            best_payload = cand_payload
    return best_hit, best_payload


@dataclass(frozen=True, slots=True)
class _PrefillFloorKey:
    """Hashable cache key for pure physical prefill step-floor bound queries."""

    pref_par: Parallel | None
    pref_topo: SliceTopology | None
    act_model: ExpertActivationModel
    raw_pp_part: tuple[int, ...] | None
    pref_pp_part: tuple[int, ...] | None
    has_decode_par: bool
    spec_k_opt: int | None
    hbm_limit_b: float | None

    @classmethod
    def from_opts(cls, opts: _BoundOpts) -> _PrefillFloorKey:
        """Extract normalized hashable cache key from bound options."""
        return cls(
            pref_par=opts.get("prefill_par"),
            pref_topo=opts.get("prefill_topo"),
            act_model=opts.get("activation_model") or ExpertActivationModel(),
            raw_pp_part=opts.get("pp_part"),
            pref_pp_part=opts.get("prefill_pp_part"),
            has_decode_par=opts.get("decode_par") is not None,
            spec_k_opt=opts.get("spec_k"),
            hbm_limit_b=opts.get("hbm_limit_b"),
        )


@lru_cache(maxsize=_TTFT_BOUND_CACHE_MAXSIZE)
def _eval_bound_prefill_floor_cached(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    key: _PrefillFloorKey,
) -> StepFloor:
    """Memoized pure physical prefill step floor at scenario prefix_hit_rate."""
    pref_par = key.pref_par
    pref_topo = key.pref_topo
    if pref_par is None or pref_topo is None:
        msg = "prefill_par and prefill_topo are required for TTFT bounds"
        raise ValueError(msg)
    _validate_bound_parallel(geometry, pref_par, "prefill")
    spec_k = resolve_spec_k(geometry, scenario, key.spec_k_opt)
    shape = StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        state_writes=0,
        prefill_tokens=scenario.isl,
        prefix_hit_rate=scenario.prefix_hit_rate,
        execution=scenario.execution,
        host_table_residency=scenario.host_table_residency,
        prefill_draft=scenario.prefill_draft and spec_k > 0,
    )
    floor_opts = FloorOptions(
        dtypes=dtypes,
        topology=pref_topo,
        activation_model=key.act_model,
    )
    pp_part = key.pref_pp_part
    if (
        pp_part is None
        and key.raw_pp_part is not None
        and (not key.has_decode_par or len(key.raw_pp_part) == pref_par.pp)
    ):
        pp_part = key.raw_pp_part
    if pp_part is None and pref_par.pp > 1:
        eff_hbm_limit = (
            float(chip.hbm_bytes) if key.hbm_limit_b is None else key.hbm_limit_b
        )
        stage_info = _resolve_prefill_pp_breakdown_for(
            (geometry, dtypes, chip),
            pref_par,
            scenario.isl,
            hbm_limit_b=eff_hbm_limit,
            pp_opts=PpStageOptions(
                include_mtp_kv=spec_k > 0,
                host_table_residency=scenario.host_table_residency,
                kv_offload_enabled=scenario.kv_offload_gb > 0.0,
            ),
        )
        if stage_info is not None:
            pp_part = stage_info[1]
        elif geometry.num_layers >= pref_par.pp:
            pp_part = balanced_pp_partition(geometry.num_layers, pref_par.pp)
    if pp_part:
        return scale_pp_stage_floor(
            geometry, chip, pref_par, (shape, floor_opts), pp_part
        )
    return step_floor(geometry, chip, pref_par, shape, floor_opts)


def _eval_bound_prefill_floor(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    opts: _BoundOpts,
) -> StepFloor:
    """Evaluate a pure physical prefill step floor at scenario prefix_hit_rate."""
    return _eval_bound_prefill_floor_cached(
        geometry, dtypes, chip, scenario, _PrefillFloorKey.from_opts(opts)
    )


@lru_cache(maxsize=_TTFT_BOUND_CACHE_MAXSIZE)
def _ttft_bound_from_floor_cached(
    arch: tuple[ModelGeometry, Dtypes, ChipSpec],
    scenario: TrafficScenario,
    key: _PrefillFloorKey,
    decode_topo: SliceTopology | None,
    floor_mode: Literal["hard", "envelope"],
) -> float:
    """Memoized physical hard or envelope TTFT bound (ms) including disagg DCN."""
    geometry, dtypes, chip = arch
    floor_result = _eval_bound_prefill_floor_cached(
        geometry, dtypes, chip, scenario, key
    )
    spec_k = resolve_spec_k(geometry, scenario, key.spec_k_opt)
    xfer_s = (
        _disagg_kv_xfer_floor_s(
            (geometry, dtypes, chip),
            (key.pref_topo, decode_topo),
            scenario,
            spec_k=spec_k,
        )
        if key.pref_topo is not None
        else 0.0
    )
    floor_s = (
        floor_result.envelope_floor_s
        if floor_mode == "envelope"
        else floor_result.hard_floor_s
    )
    return (floor_s + xfer_s) * UNIT_MILLIS_PER_SECOND


def _ttft_bound_from_floor(
    arch: tuple[ModelGeometry, Dtypes, ChipSpec],
    scenario: TrafficScenario,
    opts: _BoundOpts,
    *,
    use_envelope: bool,
) -> float:
    """Compute physical hard or envelope TTFT bound (ms) including disagg DCN."""
    floor_mode: Literal["hard", "envelope"] = "envelope" if use_envelope else "hard"
    return _ttft_bound_from_floor_cached(
        arch,
        scenario,
        _PrefillFloorKey.from_opts(opts),
        opts.get("decode_topo"),
        floor_mode,
    )


def bound_ttft_ms(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    **opts: Unpack[_BoundOpts],
) -> float:
    """Return physical TTFT lower bound (ms) strictly at scenario prefix_hit_rate."""
    return _ttft_bound_from_floor(
        (geometry, dtypes, chip), scenario, opts, use_envelope=False
    )


def envelope_ttft_ms(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    **opts: Unpack[_BoundOpts],
) -> float:
    """Return activation-envelope TTFT bound (ms) at scenario prefix_hit_rate."""
    return _ttft_bound_from_floor(
        (geometry, dtypes, chip), scenario, opts, use_envelope=True
    )


def _scale_unpadded_buckets(
    buckets: tuple[float, float, float, LinkCutLoad, float],
    scale: float,
) -> tuple[float, float, float, LinkCutLoad, float]:
    """Scale unpadded resource buckets and link cuts by ``scale``."""
    hbm_s, mm_s, vec_s, load, pcie_s = buckets
    return (
        hbm_s * scale,
        mm_s * scale,
        vec_s * scale,
        load.scaled(scale),
        pcie_s * scale,
    )


def _eval_unpadded_prefill_buckets_with_pcie(
    bound_in: _BoundDecodeInput,
    pref_par: Parallel,
    pref_topo: SliceTopology,
    *,
    zero_weights: bool,
) -> tuple[float, float, float, LinkCutLoad, float]:
    """Return unpadded prefill (hbm, matmul, vector, LinkCutLoad, pcie_s)."""
    scenario = bound_in.scenario
    if scenario.isl <= 0:
        return (0.0, 0.0, 0.0, LinkCutLoad(), 0.0)
    eff_isl_floor = max(
        1,
        math.floor((1.0 - scenario.prefix_hit_rate) * float(scenario.isl)),
    )
    eff_hit_rate = (
        float(scenario.isl - eff_isl_floor) / float(scenario.isl)
        if eff_isl_floor < scenario.isl
        else 0.0
    )
    pre_shape = StepShape(
        batch=0,
        rows_per_seq=1,
        context=0,
        prefill_tokens=scenario.isl,
        prefix_hit_rate=eff_hit_rate,
        execution=scenario.execution,
        host_table_residency=scenario.host_table_residency,
        prefill_draft=scenario.prefill_draft and bound_in.spec_k > 0,
    )
    unp_opts = UnpaddedFloorOptions(
        dtypes=bound_in.dtypes,
        topology=pref_topo,
        zero_weights=zero_weights,
    )
    eval_par = replace(pref_par, pp=1) if pref_par.pp > 1 else pref_par
    if (
        pref_par.pp > 1
        and scenario.execution == "ced"
        and bound_in.geometry.sparse_attn is not None
        and bound_in.geometry.sliding_window > 0
        and bound_in.geometry.num_layers > 0
    ):
        best_hbm, best_mm, best_vec, best_pcie = 0.0, 0.0, 0.0, 0.0
        best_load = LinkCutLoad()
        best_coll = -1.0
        stage_ranges = balanced_pp_stage_ranges(
            bound_in.geometry.num_layers, pref_par.pp
        )
        last_stage_idx = len(stage_ranges) - 1
        for stage_idx, (start_layer, end_layer) in enumerate(stage_ranges):
            stage_geom = slice_geometry_layers(
                bound_in.geometry, start_layer, end_layer
            )
            stage_unp_opts = replace(
                unp_opts,
                include_embed=(stage_idx == 0),
                include_lm_head=(stage_idx == last_stage_idx),
            )
            sh_s, sm_s, sv_s, s_load, sp_s = unpadded_strict_resource_buckets_with_pcie(
                stage_geom,
                bound_in.chip,
                eval_par,
                pre_shape,
                stage_unp_opts,
            )
            best_hbm = max(best_hbm, sh_s)
            best_mm = max(best_mm, sm_s)
            best_vec = max(best_vec, sv_s)
            best_pcie = max(best_pcie, sp_s)
            s_coll = eval_link_subset_bound_s(s_load, bound_in.chip, pref_topo)
            if s_coll > best_coll:
                best_coll = s_coll
                best_load = s_load
        inv_pp = 1.0 / float(pref_par.pp)
        fh_s, fm_s, fv_s, f_load, fp_s = _scale_unpadded_buckets(
            unpadded_strict_resource_buckets_with_pcie(
                bound_in.geometry,
                bound_in.chip,
                eval_par,
                replace(pre_shape, execution="full"),
                unp_opts,
            ),
            inv_pp,
        )
        return (
            min(best_hbm, fh_s),
            min(best_mm, fm_s),
            min(best_vec, fv_s),
            _min_link_cut_load(best_load, f_load),
            min(best_pcie, fp_s),
        )
    raw_buckets = unpadded_strict_resource_buckets_with_pcie(
        bound_in.geometry,
        bound_in.chip,
        eval_par,
        pre_shape,
        unp_opts,
    )
    if pref_par.pp > 1:
        return _scale_unpadded_buckets(raw_buckets, 1.0 / float(pref_par.pp))
    return raw_buckets


def _eval_unpadded_decode_buckets_with_pcie(
    bound_in: _BoundDecodeInput,
    replica_batch_cap: int,
) -> tuple[float, float, float, LinkCutLoad, float]:
    """Return PP-aware unpadded decode (hbm, matmul, vector, LinkCutLoad, pcie_s)."""
    eff_batch = max(1, replica_batch_cap)
    pp = bound_in.decode_par.pp
    if pp <= 1:
        return unpadded_strict_resource_buckets_with_pcie(
            bound_in.geometry,
            bound_in.chip,
            bound_in.decode_par,
            StepShape(
                batch=eff_batch,
                rows_per_seq=bound_in.spec_k + 1,
                context=bound_in.ctx_mid,
                state_writes=1,
                shared_prefix_tokens=bound_in.shared_prefix_tokens,
                execution=bound_in.scenario.execution,
                host_table_residency=bound_in.scenario.host_table_residency,
            ),
            UnpaddedFloorOptions(
                dtypes=bound_in.dtypes,
                topology=bound_in.decode_topo,
                spec_k=bound_in.spec_k,
                zero_weights=False,
            ),
        )
    par_pp1 = replace(bound_in.decode_par, pp=1)
    floor_mb = pp_microbatch_plan(eff_batch, pp)[0][0]
    opts = UnpaddedFloorOptions(
        dtypes=bound_in.dtypes,
        topology=bound_in.decode_topo,
        spec_k=bound_in.spec_k,
        zero_weights=False,
    )
    hbm_mb, mm_mb, vec_mb, load_mb, pcie_mb = (
        unpadded_strict_resource_buckets_with_pcie(
            bound_in.geometry,
            bound_in.chip,
            par_pp1,
            StepShape(
                batch=floor_mb,
                rows_per_seq=bound_in.spec_k + 1,
                context=bound_in.ctx_mid,
                state_writes=1,
                shared_prefix_tokens=bound_in.shared_prefix_tokens,
                execution=bound_in.scenario.execution,
                host_table_residency=bound_in.scenario.host_table_residency,
            ),
            opts,
        )
    )
    if floor_mb == eff_batch:
        return (hbm_mb, mm_mb, vec_mb, load_mb, pcie_mb)
    hbm_f, mm_f, vec_f, load_f, pcie_f = unpadded_strict_resource_buckets_with_pcie(
        bound_in.geometry,
        bound_in.chip,
        par_pp1,
        StepShape(
            batch=eff_batch,
            rows_per_seq=bound_in.spec_k + 1,
            context=bound_in.ctx_mid,
            state_writes=1,
            shared_prefix_tokens=bound_in.shared_prefix_tokens,
            execution=bound_in.scenario.execution,
            host_table_residency=bound_in.scenario.host_table_residency,
        ),
        opts,
    )
    inv_pp = 1.0 / float(pp)
    scaled_load_f = load_f.scaled(inv_pp)
    coll_mb = eval_link_subset_bound_s(load_mb, bound_in.chip, bound_in.decode_topo)
    coll_f = eval_link_subset_bound_s(
        scaled_load_f, bound_in.chip, bound_in.decode_topo
    )
    return (
        max(hbm_mb, hbm_f * inv_pp),
        max(mm_mb, mm_f * inv_pp),
        max(vec_mb, vec_f * inv_pp),
        scaled_load_f if coll_f > coll_mb else load_mb,
        max(pcie_mb, pcie_f * inv_pp),
    )


@lru_cache(maxsize=_SOLVER_CACHE_MAXSIZE)
def _mixed_capacity_unit_rate(
    bound_in: _BoundDecodeInput,
    replica_batch_cap: int,
) -> float:
    """Return single-instance mixed-pool capacity ceiling (req/s)."""
    dec_steps = _decode_steps_per_req(
        bound_in.scenario.osl, bound_in.effective_accept_len
    )
    pre_hbm, pre_mm, pre_vec, pre_load, pre_pcie = (
        _eval_unpadded_prefill_buckets_with_pcie(
            bound_in,
            bound_in.decode_par,
            bound_in.decode_topo,
            zero_weights=True,
        )
    )
    if dec_steps <= 0.0:
        pre_coll = eval_link_subset_bound_s(
            pre_load, bound_in.chip, bound_in.decode_topo
        )
        req_time_s = max(pre_hbm, pre_mm, pre_vec, pre_coll, pre_pcie)
        if req_time_s <= 0.0:
            return math.inf
        return float(max(1, bound_in.decode_par.dp)) / max(_CAP_DENOM_EPS, req_time_s)
    dec_hbm, dec_mm, dec_vec, dec_load, dec_pcie = (
        _eval_unpadded_decode_buckets_with_pcie(bound_in, replica_batch_cap)
    )
    dec_scale = dec_steps / float(max(1, replica_batch_cap))
    comb_load = pre_load.add(dec_load.scaled(dec_scale))
    coll_req_s = eval_link_subset_bound_s(
        comb_load, bound_in.chip, bound_in.decode_topo
    )
    req_time_s = max(
        pre_hbm + dec_scale * dec_hbm,
        pre_mm + dec_scale * dec_mm,
        pre_vec + dec_scale * dec_vec,
        coll_req_s,
        pre_pcie + dec_scale * dec_pcie,
    )
    return float(max(1, bound_in.decode_par.dp)) / max(_CAP_DENOM_EPS, req_time_s)


def _mixed_capacity_work_bound(
    bound_in: _BoundDecodeInput,
    replica_batch_cap: int,
    *,
    instances: int = 1,
) -> float:
    """Return mixed-pool capacity ceiling (req/s) with link-axis cuts."""
    unit_rate = _mixed_capacity_unit_rate(bound_in, replica_batch_cap)
    return float(max(1, instances)) * unit_rate


@lru_cache(maxsize=_BOUND_CACHE_MAXSIZE)
def _disagg_capacity_work_bound(
    bound_in: _BoundDecodeInput,
    pref_par: Parallel,
    pref_topo: SliceTopology,
    ratio_cap: tuple[int, int, int],
) -> float:
    """Return disagg-pool capacity ceiling (req/s) across P and D pools."""
    prefill_instances, decode_instances, replica_batch_cap = ratio_cap
    dec_steps = _decode_steps_per_req(
        bound_in.scenario.osl, bound_in.effective_accept_len
    )
    pre_hbm, pre_mm, pre_vec, pre_load, pre_pcie = (
        _eval_unpadded_prefill_buckets_with_pcie(
            bound_in, pref_par, pref_topo, zero_weights=True
        )
    )
    pre_coll = eval_link_subset_bound_s(pre_load, bound_in.chip, pref_topo)
    pre_time = max(pre_hbm, pre_mm, pre_vec, pre_coll, pre_pcie)
    prefill_capacity_rate = (
        float(max(1, prefill_instances * pref_par.dp)) / max(_CAP_DENOM_EPS, pre_time)
        if pre_time > 0.0
        else math.inf
    )
    eff_isl_floor = _eff_isl_floor(
        bound_in.scenario.isl, bound_in.scenario.prefix_hit_rate
    )
    xfer_one_s = _disagg_kv_xfer_s(
        bound_in.geometry,
        bound_in.dtypes,
        bound_in.chip,
        (pref_topo.num_chips, bound_in.decode_topo.num_chips),
        SeqKvLayout(
            1,
            eff_isl_floor,
            physical_kv_layout=False,
            include_mtp_kv=(bound_in.spec_k > 0),
            host_table_residency=bound_in.scenario.host_table_residency,
            kv_offload_enabled=bound_in.scenario.kv_offload_gb > 0.0,
        ),
    )
    dcn_capacity_rate = _dcn_pool_capacity_rate(
        pref_topo,
        bound_in.decode_topo,
        prefill_instances,
        decode_instances,
        xfer_one_s,
    )
    if dec_steps <= 0.0:
        return min(prefill_capacity_rate, dcn_capacity_rate)
    dec_hbm, dec_mm, dec_vec, dec_load, dec_pcie = (
        _eval_unpadded_decode_buckets_with_pcie(bound_in, replica_batch_cap)
    )
    dec_coll = eval_link_subset_bound_s(dec_load, bound_in.chip, bound_in.decode_topo)
    dec_scale = dec_steps / float(max(1, replica_batch_cap))
    dec_time = dec_scale * max(dec_hbm, dec_mm, dec_vec, dec_coll, dec_pcie)
    decode_capacity_rate = float(
        max(1, decode_instances * bound_in.decode_par.dp)
    ) / max(_CAP_DENOM_EPS, dec_time)
    return min(prefill_capacity_rate, decode_capacity_rate, dcn_capacity_rate)


def _context_to_bound_input(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
) -> _BoundDecodeInput:
    """Extract pure physical bound input from a solver evaluation context."""
    return _BoundDecodeInput(
        geometry=eval_context.geometry,
        dtypes=eval_context.dtypes,
        chip=eval_context.chip,
        scenario=eval_context.scenario,
        decode_par=parallel,
        decode_topo=topology,
        spec_k=eval_context.spec_k,
        activation_model=eval_context.activation_model,
        ctx_mid=eval_context.ctx_mid,
        effective_accept_len=eval_context.effective_accept_len,
        shared_prefix_tokens=eval_context.shared_prefix_tokens,
    )


@lru_cache(maxsize=_BOUND_CACHE_MAXSIZE)
def _solve_fixed_point_residency(
    bound_in: _BoundDecodeInput,
    concurrency: int,
    replica_batch_cap: int,
    idp_val: int,
    x_cap_eff: float,
) -> tuple[float, StepFloor]:
    """Run bottom-up fixed-point pure-decode hard_floor residency fixed-point loop."""
    scenario = bound_in.scenario
    ttft_slo_ms = scenario.ttft_slo_ms
    think = scenario.think_time_s
    dec_toks = float(_decode_tokens(scenario.osl))
    if ttft_slo_ms is None or think is None or dec_toks <= 0.0:
        return (1.0, _eval_pp_bound_decode_cycle(bound_in, 1))
    ttft_upper_s = ttft_slo_ms / UNIT_MILLIS_PER_SECOND
    max_cap_seqs = float(min(concurrency, replica_batch_cap * idp_val))
    b_dec = 1.0
    for _ in range(_FIXED_POINT_MAX_ITERS):
        b_rep = max(1, min(replica_batch_cap, math.floor(b_dec / float(idp_val))))
        decode_floor = _eval_pp_bound_decode_cycle(bound_in, b_rep)
        t_dec_s = dec_toks * (decode_floor.hard_floor_s / bound_in.effective_accept_len)
        x_rate = min(
            x_cap_eff,
            float(concurrency) / max(_RATE_FLOOR_EPS, ttft_upper_s + t_dec_s + think),
        )
        b_next = max(1.0, min(max_cap_seqs, x_rate * t_dec_s))
        if abs(b_next - b_dec) <= _FIXED_POINT_TOL:
            b_dec = b_next
            break
        b_dec = b_next
    floor_b_replica = max(1, min(replica_batch_cap, math.floor(b_dec / float(idp_val))))
    return (b_dec, _eval_pp_bound_decode_cycle(bound_in, floor_b_replica))


def _build_bound_decode_input(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    opts: _BoundOpts,
) -> tuple[_BoundDecodeInput, int]:
    """Validate and construct physical decode input + effective b_cap_single."""
    decode_par = opts.get("decode_par")
    decode_topo = opts.get("decode_topo")
    if decode_par is None or decode_topo is None:
        msg = "decode_par and decode_topo are required for physical decode bounds"
        raise ValueError(msg)
    _validate_bound_parallel(geometry, decode_par, "decode")
    replica_batch_cap = max(1, opts.get("replica_batch_cap", 1))
    spec_k = resolve_spec_k(geometry, scenario, opts.get("spec_k"))
    act_model = opts.get("activation_model") or ExpertActivationModel()
    effective_accept_len = max(1.0, scenario.accept_len)
    ctx_mid = scenario.isl + scenario.osl // 2
    bound_in = _BoundDecodeInput(
        geometry=geometry,
        dtypes=dtypes,
        chip=chip,
        scenario=scenario,
        decode_par=decode_par,
        decode_topo=decode_topo,
        spec_k=spec_k,
        activation_model=act_model,
        ctx_mid=ctx_mid,
        effective_accept_len=effective_accept_len,
        shared_prefix_tokens=shared_prefix_tokens(scenario),
    )
    return (bound_in, replica_batch_cap)


def _resolve_pool_capacity_context(
    bound_in: _BoundDecodeInput,
    replica_batch_cap: int,
    opts: _BoundOpts,
) -> tuple[float, Parallel, SliceTopology, int, int]:
    """Return pool capacity bound, prefill pool, and instance counts."""
    pref_par = opts.get("prefill_par")
    pref_topo = opts.get("prefill_topo")
    if pref_par is not None and pref_topo is not None:
        _validate_bound_parallel(bound_in.geometry, pref_par, "prefill")
        prefill_instances = max(1, opts.get("prefill_instances", 1))
        decode_instances = max(1, opts.get("decode_instances", 1))
        capacity_rate_bound = _disagg_capacity_work_bound(
            bound_in,
            pref_par,
            pref_topo,
            (prefill_instances, decode_instances, replica_batch_cap),
        )
        return (
            capacity_rate_bound,
            pref_par,
            pref_topo,
            prefill_instances,
            decode_instances,
        )
    decode_instances = max(1, opts.get("decode_instances", 1))
    return (
        _mixed_capacity_work_bound(
            bound_in, replica_batch_cap, instances=decode_instances
        ),
        bound_in.decode_par,
        bound_in.decode_topo,
        1,
        decode_instances,
    )


def pool_capacity_bound(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    **opts: Unpack[_BoundOpts],
) -> float:
    """Return isolated unpadded physical pool request capacity ceiling (req/s)."""
    bound_in, replica_batch_cap = _build_bound_decode_input(
        geometry, dtypes, chip, scenario, opts
    )
    return _resolve_pool_capacity_context(bound_in, replica_batch_cap, opts)[0]


def _resolve_residency_floor(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    opts: _BoundOpts,
) -> tuple[_BoundDecodeInput, StepFloor]:
    """Compute physical fixed-point decode step floor for mixed or disagg bounds."""
    bound_in, replica_batch_cap = _build_bound_decode_input(
        geometry, dtypes, chip, scenario, opts
    )
    concurrency = max(1, opts.get("concurrency", 1))
    capacity_rate_bound, ttft_par, ttft_topo, prefill_instances, decode_instances = (
        _resolve_pool_capacity_context(bound_in, replica_batch_cap, opts)
    )
    if opts.get("prefill_par") is not None and opts.get("prefill_topo") is not None:
        raw_pp_part = opts.get("pp_part")
        pref_pp_part = opts.get("prefill_pp_part")
        if (
            pref_pp_part is None
            and raw_pp_part is not None
            and len(raw_pp_part) == ttft_par.pp
        ):
            pref_pp_part = raw_pp_part
        b_ttft_ms = bound_ttft_ms(
            geometry,
            dtypes,
            chip,
            scenario,
            prefill_par=ttft_par,
            prefill_topo=ttft_topo,
            spec_k=bound_in.spec_k,
            activation_model=bound_in.activation_model,
            pp_part=pref_pp_part,
            hbm_limit_b=opts.get("hbm_limit_b"),
        )
        rate_p_floor = float(max(1, prefill_instances * ttft_par.dp)) / max(
            _RATE_FLOOR_EPS, b_ttft_ms / UNIT_MILLIS_PER_SECOND
        )
        capacity_rate_bound = min(capacity_rate_bound, rate_p_floor)
    _, floor_result = _solve_fixed_point_residency(
        bound_in,
        concurrency,
        replica_batch_cap,
        max(1, decode_instances * bound_in.decode_par.dp),
        capacity_rate_bound,
    )
    return (bound_in, floor_result)


def _tpot_bound_from_floor(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    opts: _BoundOpts,
    *,
    use_envelope: bool,
) -> float:
    """Compute physical hard or envelope TPOT bound (ms) from residency floor."""
    bound_in, floor_result = _resolve_residency_floor(
        geometry, dtypes, chip, scenario, opts
    )
    floor_s = (
        floor_result.envelope_floor_s if use_envelope else floor_result.hard_floor_s
    )
    return (floor_s * UNIT_MILLIS_PER_SECOND) / bound_in.effective_accept_len


def bound_tpot_ms(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    **opts: Unpack[_BoundOpts],
) -> float:
    """Return TTFT-SLO-conditional physical TPOT lower bound (ms).

    The fixed-point residency lower bound assumes TTFT stays within
    ``scenario.ttft_slo_ms``; modeled estimates that violate ``ttft_slo_ms``
    can have lower residency and therefore lower ``est_tpot_ms``.
    """
    return _tpot_bound_from_floor(
        geometry, dtypes, chip, scenario, opts, use_envelope=False
    )


def envelope_tpot_ms(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    **opts: Unpack[_BoundOpts],
) -> float:
    """Return TTFT-SLO-conditional activation-envelope TPOT bound (ms).

    The fixed-point residency lower bound assumes TTFT stays within
    ``scenario.ttft_slo_ms``; modeled estimates that violate ``ttft_slo_ms``
    can have lower residency and therefore lower ``est_tpot_ms``.
    """
    return _tpot_bound_from_floor(
        geometry, dtypes, chip, scenario, opts, use_envelope=True
    )


@dataclass(frozen=True, slots=True)
class _RateBoundQuery:
    """Hashable normalized query matching _BoundOpts without total_chips."""

    prefill_par: Parallel | None
    prefill_topo: SliceTopology | None
    decode_par: Parallel | None
    decode_topo: SliceTopology | None
    replica_batch_cap: int
    concurrency: int
    prefill_instances: int
    decode_instances: int
    spec_k: int | None
    activation_model: ExpertActivationModel | None
    pp_part: tuple[int, ...] | None
    prefill_pp_part: tuple[int, ...] | None
    hbm_limit_b: float | None

    @classmethod
    def from_opts(cls, opts: _BoundOpts) -> _RateBoundQuery:
        """Build normalized hashable query key from bound options mapping."""
        return cls(
            prefill_par=opts.get("prefill_par"),
            prefill_topo=opts.get("prefill_topo"),
            decode_par=opts.get("decode_par"),
            decode_topo=opts.get("decode_topo"),
            replica_batch_cap=opts.get("replica_batch_cap", 1),
            concurrency=opts.get("concurrency", 1),
            prefill_instances=opts.get("prefill_instances", 1),
            decode_instances=opts.get("decode_instances", 1),
            spec_k=opts.get("spec_k"),
            activation_model=opts.get("activation_model"),
            pp_part=opts.get("pp_part"),
            prefill_pp_part=opts.get("prefill_pp_part"),
            hbm_limit_b=opts.get("hbm_limit_b"),
        )

    def to_opts(self) -> _BoundOpts:
        """Convert normalized query back to _BoundOpts dict."""
        return {
            "prefill_par": self.prefill_par,
            "prefill_topo": self.prefill_topo,
            "decode_par": self.decode_par,
            "decode_topo": self.decode_topo,
            "replica_batch_cap": self.replica_batch_cap,
            "concurrency": self.concurrency,
            "prefill_instances": self.prefill_instances,
            "decode_instances": self.decode_instances,
            "spec_k": self.spec_k,
            "activation_model": self.activation_model,
            "pp_part": self.pp_part,
            "prefill_pp_part": self.prefill_pp_part,
            "hbm_limit_b": self.hbm_limit_b,
        }


@lru_cache(maxsize=_BOUND_CACHE_MAXSIZE)
def _request_rate_bound_cached(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    query: _RateBoundQuery,
) -> float:
    """Memoized isolated physical request rate upper bound excluding total_chips."""
    opts = query.to_opts()
    bound_in, eff_replica_batch_cap = _build_bound_decode_input(
        geometry, dtypes, chip, scenario, opts
    )
    eff_concurrency = max(1, query.concurrency)
    capacity_rate_bound, ttft_par, ttft_topo, _, _ = _resolve_pool_capacity_context(
        bound_in, eff_replica_batch_cap, opts
    )
    if scenario.think_time_s is None:
        return capacity_rate_bound
    is_disagg = query.prefill_par is not None and query.prefill_topo is not None
    pref_pp_part = query.prefill_pp_part
    if (
        pref_pp_part is None
        and query.pp_part is not None
        and len(query.pp_part) == ttft_par.pp
    ):
        pref_pp_part = query.pp_part
    b_ttft_s = (
        bound_ttft_ms(
            geometry,
            dtypes,
            chip,
            scenario,
            prefill_par=ttft_par,
            prefill_topo=ttft_topo,
            decode_topo=bound_in.decode_topo if is_disagg else None,
            spec_k=bound_in.spec_k,
            activation_model=bound_in.activation_model,
            pp_part=pref_pp_part,
            hbm_limit_b=query.hbm_limit_b,
        )
        / UNIT_MILLIS_PER_SECOND
    )
    dec_toks = float(_decode_tokens(scenario.osl))
    dec_b1_s = (
        dec_toks
        * (
            _eval_pp_bound_decode_cycle(bound_in, 1).hard_floor_s
            / bound_in.effective_accept_len
        )
        if dec_toks > 0.0
        else 0.0
    )
    return min(
        capacity_rate_bound,
        float(eff_concurrency)
        / max(_RATE_FLOOR_EPS, b_ttft_s + dec_b1_s + scenario.think_time_s),
    )


def request_rate_bound(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    **opts: Unpack[_BoundOpts],
) -> float:
    """Return isolated physical request rate upper bound (req/s)."""
    return _request_rate_bound_cached(
        geometry, dtypes, chip, scenario, _RateBoundQuery.from_opts(opts)
    )


def _resolve_bound_total_chips(opts: _BoundOpts) -> int:
    """Resolve chip count for isolated bound throughput helpers."""
    total_chips = opts.get("total_chips")
    if total_chips is None:
        dec_topo = opts.get("decode_topo")
        pref_topo = opts.get("prefill_topo")
        if dec_topo is None:
            msg = "decode_topo or total_chips is required"
            raise ValueError(msg)
        if opts.get("prefill_par") is not None and pref_topo is not None:
            prefill_instances = max(1, opts.get("prefill_instances", 1))
            decode_instances = max(1, opts.get("decode_instances", 1))
            total_chips = (
                prefill_instances * pref_topo.num_chips
                + decode_instances * dec_topo.num_chips
            )
        else:
            decode_instances = max(1, opts.get("decode_instances", 1))
            total_chips = decode_instances * dec_topo.num_chips
    return max(1, total_chips)


def floor_request_rate_qps(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    **opts: Unpack[_BoundOpts],
) -> float:
    """Return isolated physical request-rate ceiling (req/s)."""
    return request_rate_bound(geometry, dtypes, chip, scenario, **opts)


def floor_output_throughput_per_slice(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    **opts: Unpack[_BoundOpts],
) -> float:
    """Return isolated per-slice output throughput ceiling (out tok/s/slice)."""
    return request_rate_bound(geometry, dtypes, chip, scenario, **opts) * float(
        scenario.osl
    )


def _floor_tokens_per_chip(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    opts: _BoundOpts,
    *,
    tokens_per_request: int,
) -> float:
    """Compute isolated physical per-chip throughput ceiling for token count."""
    x_rate_bound = request_rate_bound(geometry, dtypes, chip, scenario, **opts)
    return (x_rate_bound * float(tokens_per_request)) / float(
        _resolve_bound_total_chips(opts)
    )


def floor_output_throughput_per_chip(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    **opts: Unpack[_BoundOpts],
) -> float:
    """Return isolated physical per-chip output throughput ceiling (out tok/s/chip)."""
    return _floor_tokens_per_chip(
        geometry, dtypes, chip, scenario, opts, tokens_per_request=scenario.osl
    )


def floor_throughput_per_chip(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    **opts: Unpack[_BoundOpts],
) -> float:
    """Return isolated physical per-chip token throughput ceiling (tok/s/chip)."""
    return _floor_tokens_per_chip(
        geometry,
        dtypes,
        chip,
        scenario,
        opts,
        tokens_per_request=scenario.isl + scenario.osl,
    )


def _resolve_eff_pp_part(
    num_layers: int,
    pp: int,
    pp_part: tuple[int, ...] | None,
) -> tuple[int, ...] | None:
    """Return effective stage layer partition for any multi-stage PP layout."""
    if pp <= 1 or num_layers < pp:
        return None
    if pp_part is not None:
        return pp_part
    return balanced_pp_partition(num_layers, pp)


def _eval_pp_or_step_floor(
    eval_context: _SolveContext,
    layout: tuple[SliceTopology, Parallel],
    shape: StepShape,
    *,
    pp_part: tuple[int, ...] | None = None,
    spec_k: int = 0,
) -> StepFloor:
    """Evaluate per-stage PP floor (including balanced fallback) or whole-step floor.

    Args:
        eval_context: Solve context holding geometry, chip, dtypes, and options.
        layout: ``(topology, parallel)`` layout pair.
        shape: Workload step shape.
        pp_part: Explicit PP layer partition, or ``None`` for balanced stages.
        spec_k: Number of speculative draft tokens (``0`` for non-spec steps).

    Returns:
        Evaluated ``StepFloor`` over the slowest stage (when ``pp > 1`` and
        ``num_layers >= pp``) or the full model step/spec floor.
    """
    topology, parallel = layout
    opts = FloorOptions(
        dtypes=eval_context.dtypes,
        collective_latency_s=eval_context.collective_latency_s,
        topology=topology,
        activation_model=eval_context.activation_model,
    )
    eff_pp_part = _resolve_eff_pp_part(
        eval_context.geometry.num_layers, parallel.pp, pp_part
    )
    if eff_pp_part is not None:
        return scale_pp_stage_floor(
            eval_context.geometry,
            eval_context.chip,
            parallel,
            (shape, opts),
            eff_pp_part,
            reduce="max",
            spec_k=spec_k,
        )
    if spec_k > 0:
        return spec_cycle_floor(
            eval_context.geometry,
            eval_context.chip,
            parallel,
            SpecShape(
                batch=shape.batch,
                context=shape.context,
                spec_k=spec_k,
                shared_prefix_tokens=shape.shared_prefix_tokens,
                execution=shape.execution,
                host_table_residency=shape.host_table_residency,
            ),
            opts,
        )
    return step_floor(eval_context.geometry, eval_context.chip, parallel, shape, opts)


def _eval_decode_floor_stage(
    eval_context: _SolveContext,
    layout: tuple[SliceTopology, Parallel],
    decode_args: tuple[int, int | None, tuple[int, ...] | None],
) -> StepFloor:
    """Evaluate cached decode step/spec floor with optional explicit PP partition."""
    topology, parallel = layout
    batch, shared_prefix_tokens, pp_part = decode_args
    shared_tok = (
        eval_context.shared_prefix_tokens
        if shared_prefix_tokens is None
        else shared_prefix_tokens
    )
    eff_pp_part = _resolve_eff_pp_part(
        eval_context.geometry.num_layers, parallel.pp, pp_part
    )
    cache_key: tuple[object, ...] = (
        topology.name,
        parallel,
        batch,
        shared_tok,
        eff_pp_part,
    )
    cached = eval_context.decode_cache.get(cache_key)
    if cached is not None:
        return cached
    rows_per_seq = eval_context.spec_k + 1 if eval_context.spec_k > 0 else 1
    result = _eval_pp_or_step_floor(
        eval_context,
        layout,
        StepShape(
            batch=batch,
            rows_per_seq=rows_per_seq,
            context=eval_context.ctx_mid,
            shared_prefix_tokens=shared_tok,
            execution=eval_context.scenario.execution,
            host_table_residency=eval_context.scenario.host_table_residency,
        ),
        pp_part=eff_pp_part,
        spec_k=eval_context.spec_k,
    )
    eval_context.decode_cache[cache_key] = result
    return result


def _eval_decode_floor(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    batch: int,
    shared_prefix_tokens: int | None = None,
) -> StepFloor:
    """Evaluate single-step or speculative-cycle floor at midpoint context."""
    return _eval_decode_floor_stage(
        eval_context, (topology, parallel), (batch, shared_prefix_tokens, None)
    )


@dataclass(frozen=True, slots=True)
class _PpDecodeQuery:
    """Target topology, parallelism, batch size, prefix count, and PP partition."""

    topology: SliceTopology
    parallel: Parallel
    batch: int
    shared_prefix_tokens: int | None = None
    pp_part: tuple[int, ...] | None = None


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
            _eval_decode_floor_stage(
                eval_context,
                (query.topology, query.parallel),
                (rows, query.shared_prefix_tokens, query.pp_part),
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
    query: _PpDecodeQuery,
) -> tuple[float, float, str, FloorTimes]:
    """Return (serial_cycle_s, hard_cycle_s, binding, FloorTimes) for decode."""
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
        return (
            floor.serial_estimate_s,
            floor.hard_floor_s,
            floor.binding,
            _floor_times(floor),
        )
    norm_query = query if batch == query.batch else replace(query, batch=batch)
    serial_cycle_s, stage_floor, full_floor_mb, full_batch_floor = (
        _eval_pp_decode_stages(
            eval_context,
            norm_query,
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
    pcie_b_s = max(full_floor_mb.pcie_s, full_batch_floor.pcie_s / pp_f)
    hard_cycle_s = max(hbm_b_s, matmul_b_s, vector_b_s, coll_b_s, pcie_b_s)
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
    *,
    pp_part: tuple[int, ...] | None = None,
) -> StepFloor:
    """Evaluate step_floor or balanced PP stage floor with per-solve memoization."""
    eff_pp_part = _resolve_eff_pp_part(
        eval_context.geometry.num_layers, parallel.pp, pp_part
    )
    cache_key = (topology.name, parallel, shape, eff_pp_part)
    cached = eval_context.step_cache.get(cache_key)
    if cached is not None:
        return cached
    result = _eval_pp_or_step_floor(
        eval_context,
        (topology, parallel),
        shape,
        pp_part=eff_pp_part,
        spec_k=0,
    )
    eval_context.step_cache[cache_key] = result
    return result


def _eval_pp_step_serial(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    base_shape: StepShape,
    local_batch: int,
    *,
    pp_part: tuple[int, ...] | None = None,
) -> tuple[float, str]:
    """Return PP-serialized (serial_cycle_s, binding) for a batched step shape."""
    batch = max(1, local_batch)
    pp = parallel.pp
    if pp <= 1:
        floor = _eval_cached_step_floor(
            eval_context,
            topology,
            parallel,
            replace(base_shape, batch=batch),
            pp_part=pp_part,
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
            pp_part=pp_part,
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
    pp_part: tuple[int, ...] | None = None,
) -> tuple[int, HbmBreakdown] | None:
    """Decrease resident batch until HBM usage fits within hbm_limit_b."""
    include_mtp_kv = eval_context.spec_k > 0
    scenario = eval_context.scenario
    kv_offload = scenario.kv_offload_gb > 0.0
    pp_opts = PpStageOptions(
        include_mtp_kv=include_mtp_kv,
        host_table_residency=scenario.host_table_residency,
        kv_offload_enabled=kv_offload,
    )

    def _bd_for_batch(batch_size: int) -> HbmBreakdown:
        """Compute peak stage or full-model HBM breakdown for ``batch_size``."""
        if parallel.pp > 1 and pp_part:
            return pp_stage_breakdown_for_partition(
                eval_context.geometry,
                eval_context.dtypes,
                parallel,
                (eval_context.ctx_full, batch_size),
                pp_part,
                options=pp_opts,
                chip=eval_context.chip,
            )
        return hbm_breakdown_per_core_bytes(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            SeqKvLayout(
                batch_size,
                eval_context.ctx_full,
                include_mtp_kv=include_mtp_kv,
                host_table_residency=scenario.host_table_residency,
                kv_offload_enabled=kv_offload,
            ),
            chip=eval_context.chip,
        )

    limit = eval_context.hbm_limit_b
    if parallel.pp <= 1:
        w_bytes, kv_per_seq, state_per_seq = _hbm_linear_terms(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            SeqKvLayout(
                1,
                eval_context.ctx_full,
                include_mtp_kv=include_mtp_kv,
                host_table_residency=scenario.host_table_residency,
                kv_offload_enabled=kv_offload,
            ),
            eval_context.chip,
        )
        per_seq = kv_per_seq + state_per_seq
        if w_bytes + per_seq > limit:
            return None
        resident_batch = (
            min(b_start, max(1, int((limit - w_bytes) // per_seq)))
            if per_seq > 0.0
            else b_start
        )
    else:
        resident_batch = b_start
    hbm_bd = _bd_for_batch(resident_batch)
    while resident_batch > 1 and hbm_bd.total > limit:
        resident_batch -= 1
        hbm_bd = _bd_for_batch(resident_batch)
    if hbm_bd.total > limit:
        return None
    return resident_batch, hbm_bd


def _prefill_stage_step_floor(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    hit_rate: float,
    pp_part: tuple[int, ...] | None = None,
) -> StepFloor:
    """Evaluate single unchunked prefill step floor using exact PP stage slices."""
    return _eval_cached_step_floor(
        eval_context,
        topology,
        parallel,
        StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            state_writes=0,
            prefill_tokens=eval_context.scenario.isl,
            prefix_hit_rate=hit_rate,
            execution=eval_context.scenario.execution,
            host_table_residency=eval_context.scenario.host_table_residency,
            prefill_draft=(
                eval_context.scenario.prefill_draft and eval_context.spec_k > 0
            ),
        ),
        pp_part=pp_part,
    )


@lru_cache(maxsize=STEP_FLOOR_CACHE_MAXSIZE)
def _resolve_prefill_pp_breakdown_cached(
    model_spec: tuple[ModelGeometry, Dtypes, ChipSpec],
    parallel: Parallel,
    isl: int,
    hbm_limit_b: float | None,
    pp_opts: PpStageOptions,
) -> tuple[HbmBreakdown, tuple[int, ...] | None, tuple[int, ...] | None] | None:
    """Memoized prefill stage HBM breakdown and contiguous PP layer partition.

    Uneven partitions are modeled analytically; runtime
    ``VLLM_PP_LAYER_PARTITION`` launch env generation is not emitted here.
    """
    geometry, dtypes, chip = model_spec
    if parallel.pp <= 1:
        hbm_bd = hbm_breakdown_per_core_bytes(
            geometry,
            dtypes,
            parallel,
            SeqKvLayout(
                1,
                isl,
                include_mtp_kv=pp_opts.include_mtp_kv,
                host_table_residency=pp_opts.host_table_residency,
                kv_offload_enabled=pp_opts.kv_offload_enabled,
            ),
            chip=chip,
        )
        return (hbm_bd, None, None)
    even_cap = max(1, math.ceil(geometry.num_layers / parallel.pp))
    pp_part, hbm_bd, _last_b, pp_feas = pp_stage_breakdowns(
        geometry,
        dtypes,
        parallel,
        (isl, 1),
        options=replace(pp_opts, max_stage_layers=even_cap),
        chip=chip,
    )
    if not pp_feas or (hbm_limit_b is not None and hbm_bd.total > hbm_limit_b):
        pp_part, hbm_bd, _last_b, pp_feas = pp_stage_breakdowns(
            geometry,
            dtypes,
            parallel,
            (isl, 1),
            options=pp_opts,
            chip=chip,
        )
    if not pp_feas or not pp_part:
        return None
    pp_part_opt = pp_part if len(set(pp_part)) > 1 else None
    return (hbm_bd, pp_part, pp_part_opt)


def _resolve_prefill_pp_breakdown_for(
    model_spec: tuple[ModelGeometry, Dtypes, ChipSpec],
    parallel: Parallel,
    isl: int,
    *,
    hbm_limit_b: float | None = None,
    pp_opts: PpStageOptions | None = None,
) -> tuple[HbmBreakdown, tuple[int, ...] | None, tuple[int, ...] | None] | None:
    """Resolve prefill stage HBM breakdown and contiguous PP layer partition."""
    return _resolve_prefill_pp_breakdown_cached(
        model_spec,
        parallel,
        isl,
        hbm_limit_b,
        pp_opts if pp_opts is not None else PpStageOptions(),
    )


def _resolve_prefill_pp_breakdown(
    eval_context: _SolveContext,
    parallel: Parallel,
) -> tuple[HbmBreakdown, tuple[int, ...] | None, tuple[int, ...] | None] | None:
    """Resolve physics prefill stage HBM breakdown and contiguous PP partition."""
    return _resolve_prefill_pp_breakdown_for(
        (eval_context.geometry, eval_context.dtypes, eval_context.chip),
        parallel,
        eval_context.scenario.isl,
        hbm_limit_b=eval_context.hbm_limit_b,
        pp_opts=PpStageOptions(
            include_mtp_kv=eval_context.spec_k > 0,
            host_table_residency=eval_context.scenario.host_table_residency,
            kv_offload_enabled=eval_context.scenario.kv_offload_gb > 0.0,
        ),
    )


def _build_prefill_option(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    *,
    pp_part: tuple[int, ...] | None = None,
) -> _PrefillOption | None:
    """Build one HBM-feasible prefill option with uneven PP and offload fields."""
    if (
        pp_part is not None
        and parallel.pp > 1
        and len(pp_part) == parallel.pp
        and sum(pp_part) == eval_context.geometry.num_layers
        and all(layer_count > 0 for layer_count in pp_part)
    ):
        per_stage_pref = pp_stage_per_stage_breakdowns(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            (eval_context.scenario.isl, 1),
            pp_part,
            options=PpStageOptions(
                include_mtp_kv=eval_context.spec_k > 0,
                host_table_residency=eval_context.scenario.host_table_residency,
                kv_offload_enabled=eval_context.scenario.kv_offload_gb > 0.0,
            ),
            chip=eval_context.chip,
        )
        hbm_bd_pref = max(per_stage_pref, key=lambda stage_bd: stage_bd.total)
        stage_info: (
            tuple[HbmBreakdown, tuple[int, ...] | None, tuple[int, ...] | None] | None
        ) = (
            hbm_bd_pref,
            pp_part,
            pp_part if len(set(pp_part)) > 1 else None,
        )
    else:
        stage_info = _resolve_prefill_pp_breakdown(eval_context, parallel)
    if stage_info is None:
        return None
    hbm_bd, pp_part, pp_part_opt = stage_info
    if hbm_bd.total > eval_context.hbm_limit_b:
        return None
    include_mtp_kv = eval_context.spec_k > 0
    scenario = eval_context.scenario
    kv_offload = scenario.kv_offload_gb > 0.0
    prefill_timing = _prefill_chunk_timing(
        eval_context,
        topology,
        parallel,
        scenario.prefix_hit_rate,
        pp_part=pp_part,
    )
    prefill_floor = _prefill_stage_step_floor(
        eval_context,
        topology,
        parallel,
        scenario.prefix_hit_rate,
        pp_part,
    )
    ttft_ms = prefill_timing.ttft_s * UNIT_MILLIS_PER_SECOND
    floor_ttft_ms = prefill_floor.hard_floor_s * UNIT_MILLIS_PER_SECOND
    rate_p = prefill_timing.rate_per_s
    if parallel.pp > 1 and pp_part:
        stage_mem_parts = pp_stage_memory_parts(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            (pp_part, scenario.isl),
            include_mtp_kv=include_mtp_kv,
            host_table_residency=scenario.host_table_residency,
            chip=eval_context.chip,
        )
        pref_w_base_b = max(stage_part[0] for stage_part in stage_mem_parts)
        pref_state_b: float | None = max(
            stage_part[1] for stage_part in stage_mem_parts
        )
        pref_kv_per_tok, pref_fixed_kv_b = pp_stage_kv_parts(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            (pp_part, scenario.isl),
            include_mtp_kv=include_mtp_kv,
            chip=eval_context.chip,
            kv_offload_enabled=False,
        )
        pref_off_kv_per_tok, pref_off_fixed_kv_b = (
            pp_stage_kv_parts(
                eval_context.geometry,
                eval_context.dtypes,
                parallel,
                (pp_part, scenario.isl),
                include_mtp_kv=include_mtp_kv,
                chip=eval_context.chip,
                kv_offload_enabled=True,
            )
            if kv_offload
            else (pref_kv_per_tok, pref_fixed_kv_b)
        )
    else:
        stage_mem_parts = None
        pref_w_base_b = hbm_bd.total - hbm_bd.kv - hbm_bd.state
        pref_state_b = None
        pref_kv_per_tok, pref_fixed_kv_b = kv_bytes_per_core_parts(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            scenario.isl,
            include_mtp_kv=include_mtp_kv,
            chip=eval_context.chip,
            kv_offload_enabled=False,
        )
        pref_off_kv_per_tok, pref_off_fixed_kv_b = (
            kv_bytes_per_core_parts(
                eval_context.geometry,
                eval_context.dtypes,
                parallel,
                scenario.isl,
                include_mtp_kv=include_mtp_kv,
                chip=eval_context.chip,
                kv_offload_enabled=True,
            )
            if kv_offload
            else (pref_kv_per_tok, pref_fixed_kv_b)
        )
    pref_offload_b = _offload_bytes_per_core(
        eval_context.scenario.kv_offload_gb, topology.num_cores
    )
    return _PrefillOption(
        topology=topology,
        parallel=parallel,
        ttft_ms=ttft_ms,
        floor_ttft_ms=floor_ttft_ms,
        envelope_ttft_ms=prefill_floor.envelope_floor_s * UNIT_MILLIS_PER_SECOND,
        rate_p=rate_p,
        hbm_bd=hbm_bd,
        binding=prefill_timing.binding,
        pp_part=pp_part_opt,
        w_base_b=pref_w_base_b,
        kv_bytes_per_tok=pref_kv_per_tok,
        fixed_kv_per_seq_b=pref_fixed_kv_b,
        offload_b_per_core=pref_offload_b,
        pp_stage_partition=pp_part,
        state_per_seq_b=pref_state_b,
        stage_memory_parts=stage_mem_parts,
        offload_kv_bytes_per_tok=pref_off_kv_per_tok,
        offload_fixed_kv_per_seq_b=pref_off_fixed_kv_b,
    )


def _find_prefill_options(
    eval_context: _SolveContext,
    topos: list[SliceTopology],
) -> tuple[list[_PrefillOption], float]:
    """Enumerate all legal, HBM-feasible prefill configurations, collapsing residual."""
    if eval_context.mode == "mixed":
        return ([], math.inf)
    prefill_options: list[_PrefillOption] = []
    min_req_ttft_ms = math.inf
    eff_isl_floor = _eff_isl_floor(
        eval_context.scenario.isl, eval_context.scenario.prefix_hit_rate
    )
    charge_xfer = eval_context.mode not in ("auto", "mixed") and eff_isl_floor > 0
    for topology in topos:
        if (
            eval_context.prefill_topology is not None
            and topology.name != eval_context.prefill_topology
        ):
            continue
        xfer_min_ms = (
            _cached_disagg_kv_xfer_s(
                eval_context,
                (topology.num_chips, topology.num_chips),
                eff_isl_floor,
            )
            * UNIT_MILLIS_PER_SECOND
            if charge_xfer
            else 0.0
        )
        for base_parallel in _candidate_prefill_parallels(
            eval_context.geometry, topology
        ):
            fitting_opts: list[_PrefillOption] = []
            for parallel in _candidate_residual_parallels(
                eval_context.geometry, base_parallel
            ):
                opt = _build_prefill_option(eval_context, topology, parallel)
                if opt is not None:
                    fitting_opts.append(opt)
            if not fitting_opts:
                continue
            best_opt = fitting_opts[0]
            for cand_opt in fitting_opts[1:]:
                if cand_opt.ttft_ms < best_opt.ttft_ms - 1e-12:
                    best_opt = cand_opt
            min_mode_floor_ttft_ms = min(opt.floor_ttft_ms for opt in fitting_opts)
            min_req_ttft_ms = min(min_req_ttft_ms, min_mode_floor_ttft_ms + xfer_min_ms)
            prefill_options.append(best_opt)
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
    *,
    pp_part: tuple[int, ...] | None = None,
) -> StepFloor:
    """Evaluate one pure-prefill chunk floor at the scenario chunk size.

    Args:
        eval_context: Solve context with the prompt and chunk size.
        topology: Slice topology.
        parallel: Parallel layout.
        hit_rate: Prefix-cache hit rate applied to the prompt.
        pp_part: Optional PP stage layer partition.

    Returns:
        Floor of one chunk step.
    """
    n_chunks, _, _ = _chunk_span(
        eval_context.scenario.isl, eval_context.scenario.prefill_chunk, hit_rate
    )
    return _eval_chunk_step_floor_for_count(
        eval_context, topology, parallel, (hit_rate, n_chunks), pp_part=pp_part
    )


def _eval_chunk_step_floor_for_count(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    hit_and_count: tuple[float, int],
    *,
    pp_part: tuple[int, ...] | None = None,
) -> StepFloor:
    """Evaluate one prefill step that carries 1 / n of the uncached prompt.

    Args:
        eval_context: Solve context with the prompt length.
        topology: Slice topology.
        parallel: Parallel layout.
        hit_and_count: (prefix-cache hit rate, number of equal chunk steps).
        pp_part: Optional PP stage layer partition.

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
            execution=eval_context.scenario.execution,
            host_table_residency=eval_context.scenario.host_table_residency,
            prefill_draft=(
                eval_context.scenario.prefill_draft and eval_context.spec_k > 0
            ),
        ),
        pp_part=pp_part,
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
    topo_par: tuple[SliceTopology, Parallel],
    hit_rate: float,
    interval: tuple[int, int],
    *,
    pp_part: tuple[int, ...] | None = None,
) -> tuple[float, float]:
    """Return provable ``(ttft_s, hard_ttft_s)`` lower bounds on ``[lo, hi]``.

    For every ``n`` in ``[lo, hi]``, uncached chunk tokens are at least
    ``chunk_tokens(hi)``, cached prior tokens are at least ``avg_prior(lo)``,
    and the pipeline step multiplier is at least ``lo + pp - 1``.

    Args:
        eval_context: Solve context holding prompt length and step cache.
        topo_par: ``(topology, parallel)`` pair with ``pp >= 2``.
        hit_rate: Prefix-cache hit rate applied to the prompt.
        interval: Inclusive ``(lo, hi)`` chunk-count interval.
        pp_part: Optional PP stage layer partition.

    Returns:
        Lower bounds ``(lb_ttft_s, lb_hard_ttft_s)`` valid for all ``n`` in
        ``[lo, hi]``.
    """
    topology, parallel = topo_par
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
            execution=eval_context.scenario.execution,
            host_table_residency=eval_context.scenario.host_table_residency,
            prefill_draft=(
                eval_context.scenario.prefill_draft and eval_context.spec_k > 0
            ),
        ),
        pp_part=pp_part,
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
    topo_par: tuple[SliceTopology, Parallel],
    hit_rate: float,
    bounds: tuple[int, int],
    *,
    pp_part: tuple[int, ...] | None = None,
) -> tuple[int, StepFloor, float, float]:
    """Solve PP > 1 TTFT and hard-floor optima over ``[min_chunks, eff_isl]``.

    Args:
        eval_context: Solve context holding chunk evaluation and search caches.
        topo_par: ``(topology, parallel)`` pair with ``pp >= 2``.
        hit_rate: Prefix-cache hit rate applied to the prompt.
        bounds: ``(min_chunks, eff_isl)`` search range bounds.
        pp_part: Optional PP stage layer partition.

    Returns:
        ``(best_chunks, best_floor, best_ttft_s, best_hard_ttft_s)``.
    """
    topology, parallel = topo_par
    raw_min_chunks, eff_isl = bounds
    min_chunks = min(raw_min_chunks, eff_isl)
    eff_pp_part = _resolve_eff_pp_part(
        eval_context.geometry.num_layers, parallel.pp, pp_part
    )
    key = (topology.name, parallel, hit_rate, eff_isl, eff_pp_part)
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
            eval_context,
            topology,
            parallel,
            (hit_rate, n_chunks),
            pp_part=eff_pp_part,
        )
        scale = float(n_chunks + pp - 1)
        result = (floor, scale * floor.serial_estimate_s, scale * floor.hard_floor_s)
        state.table[n_chunks] = result
        return result

    def _eval_lb(lo: int, hi: int) -> tuple[float, float]:
        """Evaluate sound interval lower bounds on ``[lo, hi]``."""
        return _pp_chunk_interval_lower_bound(
            eval_context,
            (topology, parallel),
            hit_rate,
            (lo, hi),
            pp_part=eff_pp_part,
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
    pp_part: tuple[int, ...] | None = None,
) -> _PrefillTiming:
    """Price one request's prefill as equal chunk steps through the PP pipeline.

    The n chunks enter the pipeline one step apart, so the first token leaves
    after ``n + pp - 1`` chunk steps and the pipeline finishes one request
    every ``n`` steps per DP replica. With PP 1 there is no fill to hide, so
    the prompt runs as the fewest chunks the cap allows. With PP > 1 a
    cap-independent ladder plus HBM-crossing refinement and exact right-tail
    branch-and-bound minimizes TTFT and hard floor over ``[min_chunks, eff_isl]``
    and evaluates both TTFT and request rate at the same TTFT-optimal chunk
    count so each layout emits one reachable ``(TTFT, rate)`` operating point.

    Args:
        eval_context: Solve context with the scenario prompt.
        topology: Slice topology.
        parallel: Parallel layout.
        hit_rate: Prefix-cache hit rate applied to the prompt.
        chunk_cap: Largest chunk in tokens, or None when prefill picks its own
            chunk size (disagg prefill).
        pp_part: Optional PP stage layer partition.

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
        best_chunks = min_chunks
        best_floor = _eval_chunk_step_floor_for_count(
            eval_context, topology, parallel, (hit_rate, min_chunks), pp_part=pp_part
        )
        best_ttft_s = float(min_chunks) * best_floor.serial_estimate_s
        best_hard_ttft_s = float(min_chunks) * best_floor.hard_floor_s
    else:
        best_chunks, best_floor, best_ttft_s, best_hard_ttft_s = _solve_pp_chunk_optima(
            eval_context,
            (topology, parallel),
            hit_rate,
            (min_chunks, eff_isl),
            pp_part=pp_part,
        )
    best_work_s = float(best_chunks) * best_floor.serial_estimate_s
    return _PrefillTiming(
        ttft_s=best_ttft_s,
        hard_ttft_s=best_hard_ttft_s,
        rate_per_s=float(max(1, parallel.dp)) / max(1e-9, best_work_s),
        binding=best_floor.binding,
    )


def _eval_mixed_step_floors(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    resident_batch: int,
    eff_hit_rate: float,
    *,
    pp_part: tuple[int, ...] | None = None,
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
        eval_context, topology, parallel, eff_hit_rate, pp_part=pp_part
    )
    pure_chunk_serial_s = pure_chunk_floor.serial_estimate_s
    decode_serial_s, _, decode_binding, decode_floor_times = (
        _eval_pp_decode_floor_times(
            eval_context,
            _PpDecodeQuery(
                topology, parallel, resident_batch, shared_tok, pp_part=pp_part
            ),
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
        _PpDecodeQuery(topology, parallel, decode_rows, shared_tok, pp_part=pp_part),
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
                execution=eval_context.scenario.execution,
                host_table_residency=eval_context.scenario.host_table_residency,
            ),
            decode_rows,
            pp_part=pp_part,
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
            execution=eval_context.scenario.execution,
            host_table_residency=eval_context.scenario.host_table_residency,
            prefill_draft=(
                eval_context.scenario.prefill_draft and eval_context.spec_k > 0
            ),
        ),
        decode_rows,
        pp_part=pp_part,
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
    *,
    pp_part: tuple[int, ...] | None = None,
) -> _MixedCycleTimings:
    """Compute self-consistent chunked prefill and decode timings per request."""
    dec_steps = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    floors = _eval_mixed_step_floors(
        eval_context, topology, parallel, resident_batch, eff_hit_rate, pp_part=pp_part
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


@dataclass(frozen=True, slots=True)
class _MixedComputedBounds:
    """Resolved physical ceiling and latency bounds for a mixed candidate."""

    capacity_rate_bound: float
    floor_tput: float
    floor_out_chip: float
    floor_out_slice: float
    request_rate_limit: float
    min_decode_seqs: float
    bound_sf_dec: StepFloor
    bound_tpot_ms: float
    envelope_tpot_ms: float
    bound_ttft_ms: float
    envelope_ttft_ms: float


def _compute_mixed_bounds(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    conc_and_inst: tuple[int, int],
    bounds: _MixedPointBounds,
) -> _MixedComputedBounds:
    """Compute mixed-pool capacity ceiling, floor throughput, and latency bounds."""
    concurrency, instances = conc_and_inst
    eff_inst = max(1, instances)
    idp = eff_inst * max(1, parallel.dp)
    total_chips = eff_inst * topology.num_chips
    replica_batch_cap = max(1, bounds.physical_batch_cap)
    bound_in = _context_to_bound_input(eval_context, topology, parallel)
    capacity_rate_bound = _mixed_capacity_work_bound(
        bound_in, replica_batch_cap, instances=eff_inst
    )
    bound_ttft_val = bounds.sf_ttft.hard_floor_s * UNIT_MILLIS_PER_SECOND
    envelope_ttft_val = bounds.sf_ttft.envelope_floor_s * UNIT_MILLIS_PER_SECOND
    think_s = eval_context.scenario.think_time_s
    if think_s is not None:
        dec_toks = float(_decode_tokens(eval_context.scenario.osl))
        dec_b1_s = (
            dec_toks
            * (
                _eval_pp_bound_decode_cycle(bound_in, 1).hard_floor_s
                / eval_context.effective_accept_len
            )
            if dec_toks > 0.0
            else 0.0
        )
        request_rate_limit = min(
            capacity_rate_bound,
            float(concurrency)
            / max(
                _RATE_FLOOR_EPS,
                bound_ttft_val / UNIT_MILLIS_PER_SECOND + dec_b1_s + think_s,
            ),
        )
    else:
        request_rate_limit = capacity_rate_bound
    floor_out_slice = request_rate_limit * float(eval_context.scenario.osl)
    floor_out_chip = floor_out_slice / float(total_chips)
    floor_tput = (
        request_rate_limit
        * float(eval_context.scenario.isl + eval_context.scenario.osl)
    ) / float(total_chips)
    min_decode_seqs, bound_sf_dec = _solve_fixed_point_residency(
        bound_in,
        concurrency,
        replica_batch_cap,
        idp,
        capacity_rate_bound,
    )
    bound_tpot_val = (
        bound_sf_dec.hard_floor_s * UNIT_MILLIS_PER_SECOND
    ) / eval_context.effective_accept_len
    envelope_tpot_val = (
        bound_sf_dec.envelope_floor_s * UNIT_MILLIS_PER_SECOND
    ) / eval_context.effective_accept_len
    return _MixedComputedBounds(
        capacity_rate_bound=capacity_rate_bound,
        floor_tput=floor_tput,
        floor_out_chip=floor_out_chip,
        floor_out_slice=floor_out_slice,
        request_rate_limit=request_rate_limit,
        min_decode_seqs=min_decode_seqs,
        bound_sf_dec=bound_sf_dec,
        bound_tpot_ms=bound_tpot_val,
        envelope_tpot_ms=envelope_tpot_val,
        bound_ttft_ms=bound_ttft_val,
        envelope_ttft_ms=envelope_ttft_val,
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
    conc_and_inst: tuple[int, int],
    cycle_spec: tuple[int, float, float],
    *,
    pp_part: tuple[int, ...] | None = None,
) -> _MixedBucketAggregate:
    """Split active requests across DP replicas and rate-weight mixed timings."""
    active_concurrency, eff_instances = conc_and_inst
    idp = max(1, eff_instances) * max(1, parallel.dp)
    resident_batch, eff_hit_rate, pcie_read_s = cycle_spec
    b_lo, n_lo, b_hi, n_hi = _split_dp_replica_buckets(
        active_concurrency, resident_batch, idp
    )
    lo = _solve_mixed_cycle_timings(
        eval_context, topology, parallel, b_lo, eff_hit_rate, pp_part=pp_part
    )
    rate_lo = float(n_lo) / max(_RATE_FLOOR_EPS, lo.replica_req_time_s + pcie_read_s)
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
        eval_context, topology, parallel, b_hi, eff_hit_rate, pp_part=pp_part
    )
    rate_hi = float(n_hi) / max(_RATE_FLOOR_EPS, hi.replica_req_time_s + pcie_read_s)
    server_cap_rate = rate_lo + rate_hi
    weight_lo = rate_lo / max(_RATE_FLOOR_EPS, server_cap_rate)
    weight_hi = rate_hi / max(_RATE_FLOOR_EPS, server_cap_rate)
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


def _cached_kv_fit(
    eval_context: _SolveContext,
    parallel: Parallel,
    batch_spec: tuple[int, int, int],
    pool_spec: _PrefillOption | _DisaggDecodeState | _MixedPointBounds,
    offload_b_per_core: float,
) -> tuple[float, float]:
    """Compute or return cached KV capacity and effective hit rate for one pool."""
    resident_batch, working_set, ctx_tokens = batch_spec
    kv_key = (
        parallel,
        resident_batch,
        working_set,
        ctx_tokens,
        offload_b_per_core,
        eval_context.scenario.prefix_hit_rate,
        pool_spec.w_base_b,
        pool_spec.kv_bytes_per_tok,
        pool_spec.fixed_kv_per_seq_b,
        pool_spec.state_per_seq_b,
        pool_spec.stage_memory_parts,
        pool_spec.offload_kv_bytes_per_tok,
        pool_spec.offload_fixed_kv_per_seq_b,
        eval_context.scenario.host_table_residency,
        eval_context.spec_k > 0,
    )
    cached = eval_context.kv_fit_cache.get(kv_key)
    if cached is not None:
        return cached
    result = kv_capacity_and_hit_rate(
        eval_context.geometry,
        eval_context.dtypes,
        parallel,
        resident_batch,
        KvFitInput(
            working_set_batch=working_set,
            ctx_full=ctx_tokens,
            hbm_limit_b=eval_context.hbm_limit_b,
            w_base_b=pool_spec.w_base_b,
            b_kv_phys_core=pool_spec.kv_bytes_per_tok,
            offload_b_per_core=offload_b_per_core,
            prefix_hit_rate=eval_context.scenario.prefix_hit_rate,
            kv_working_set_turns=eval_context.scenario.kv_working_set_turns,
            fixed_kv_per_seq_bytes=pool_spec.fixed_kv_per_seq_b,
            state_per_seq_bytes=pool_spec.state_per_seq_b,
            stage_memory_parts=pool_spec.stage_memory_parts,
            offload_kv_per_tok_bytes=pool_spec.offload_kv_bytes_per_tok,
            offload_fixed_kv_per_seq_bytes=pool_spec.offload_fixed_kv_per_seq_b,
            include_mtp_kv=eval_context.spec_k > 0,
            host_table_residency=eval_context.scenario.host_table_residency,
        ),
        chip=eval_context.chip,
    )
    eval_context.kv_fit_cache[kv_key] = result
    return result


def _offload_pcie_read_s(
    eval_context: _SolveContext,
    parallel: Parallel,
    batch_spec: tuple[int, int, int],
    pool_spec: _PrefillOption | _DisaggDecodeState | _MixedPointBounds,
    offload_and_hit: tuple[float, float],
) -> float:
    """Compute cached host PCIe offload read time in seconds for spilled KV prefix."""
    offload_b_per_core, eff_hit_rate = offload_and_hit
    if offload_b_per_core <= 0.0:
        return 0.0
    _, h_hbm_only = _cached_kv_fit(
        eval_context,
        parallel,
        batch_spec,
        pool_spec,
        offload_b_per_core=0.0,
    )
    kv_tok_pcie = pool_spec.kv_bytes_per_tok
    fixed_seq_pcie = pool_spec.fixed_kv_per_seq_b
    draft = eval_context.geometry.draft
    if eval_context.spec_k > 0 and draft is not None and draft.skip_draft_kv_on_offload:
        if pool_spec.offload_kv_bytes_per_tok is not None:
            kv_tok_pcie = pool_spec.offload_kv_bytes_per_tok
        if pool_spec.offload_fixed_kv_per_seq_b is not None:
            fixed_seq_pcie = pool_spec.offload_fixed_kv_per_seq_b
        if (
            pool_spec.offload_kv_bytes_per_tok is None
            or pool_spec.offload_fixed_kv_per_seq_b is None
        ):
            draft_geom = draft_layer_geometry(eval_context.geometry)
            draft_lin, draft_fix = kv_bytes_per_core_parts(
                draft_geom,
                draft_kv_dtypes(eval_context.geometry, eval_context.dtypes),
                draft_parallel_for_geometry(draft_geom, parallel),
                batch_spec[2],
                physical=False,
                chip=eval_context.chip,
            )
            if pool_spec.offload_kv_bytes_per_tok is None:
                kv_tok_pcie = max(0.0, kv_tok_pcie - draft_lin)
            if pool_spec.offload_fixed_kv_per_seq_b is None:
                fixed_seq_pcie = max(0.0, fixed_seq_pcie - draft_fix)
    return _pcie_read_s(
        eval_context,
        kv_tok_pcie,
        eff_hit_rate,
        h_hbm_only,
        fixed_kv_per_seq_b=fixed_seq_pcie,
    )


def _eval_clamped_mixed_state(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    concurrency_pair: tuple[int, int, int],
    bounds: _MixedPointBounds,
    *,
    eff_instances: int = 1,
) -> _ClampedMixedState | None:
    """Clamp resident batch, compute effective KV hit rate, and solve mixed buckets."""
    concurrency, active_c_int, probe_batch = concurrency_pair
    eff_inst = max(1, eff_instances)
    idp = eff_inst * max(1, parallel.dp)
    clamped = _clamp_resident_batch(
        eval_context, parallel, probe_batch, pp_part=bounds.pp_stage_partition
    )
    if clamped is None:
        return None
    resident_batch, hbm_bd = clamped
    working_set_batch = max(1, math.ceil(concurrency / idp))
    offload_b_per_core = _offload_bytes_per_core(
        eval_context.scenario.kv_offload_gb, topology.num_cores
    )
    kv_batch_spec = (resident_batch, working_set_batch, eval_context.ctx_full)
    cap_tok, eff_hit_budget = _cached_kv_fit(
        eval_context,
        parallel,
        kv_batch_spec,
        bounds,
        offload_b_per_core,
    )
    cap_tok_int = None if math.isinf(cap_tok) else int(cap_tok)
    if offload_b_per_core > 0.0:
        _, h_hbm_only = _cached_kv_fit(
            eval_context,
            parallel,
            kv_batch_spec,
            bounds,
            offload_b_per_core=0.0,
        )

        def _eval_mixed_for_hit(
            cand_hit: float,
        ) -> tuple[float, float, float, tuple[float, _MixedBucketAggregate]]:
            """Evaluate mixed TTFT, served rate, step time, and buckets."""
            offload_kv = (
                bounds.offload_kv_bytes_per_tok
                if bounds.offload_kv_bytes_per_tok is not None
                else bounds.kv_bytes_per_tok
            )
            offload_fixed_kv = (
                bounds.offload_fixed_kv_per_seq_b
                if bounds.offload_fixed_kv_per_seq_b is not None
                else bounds.fixed_kv_per_seq_b
            )
            pcie_s = _pcie_read_s(
                eval_context,
                offload_kv,
                cand_hit,
                h_hbm_only,
                fixed_kv_per_seq_b=offload_fixed_kv,
            )
            cand_agg = _solve_mixed_dp_buckets(
                eval_context,
                topology,
                parallel,
                (active_c_int, eff_inst),
                (resident_batch, cand_hit, pcie_s),
                pp_part=bounds.pp_stage_partition,
            )
            return (
                cand_agg.ttft_own_s + pcie_s,
                cand_agg.server_cap_rate,
                cand_agg.eff_decode_step_s,
                (pcie_s, cand_agg),
            )

        eff_hit_rate, (pcie_read_s, agg) = _select_offload_served_hit(
            eval_context.scenario.isl,
            (h_hbm_only, eff_hit_budget),
            eval_context.scenario.prefill_chunk,
            _eval_mixed_for_hit,
        )
    else:
        eff_hit_rate = eff_hit_budget
        pcie_read_s = 0.0
        agg = _solve_mixed_dp_buckets(
            eval_context,
            topology,
            parallel,
            (active_c_int, eff_inst),
            (resident_batch, eff_hit_rate, 0.0),
            pp_part=bounds.pp_stage_partition,
        )
    # The chunk cycle owns in-server TTFT at every resident batch, including
    # the lone request and its pipeline fill.
    ttft_in_server_s = agg.ttft_own_s + pcie_read_s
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
    conc_and_inst: tuple[int, int],
    bounds: _MixedPointBounds,
) -> tuple[int, int]:
    """Resolve Little's-law active local batch and concurrency per instance."""
    concurrency, raw_instances = conc_and_inst
    eff_instances = max(1, raw_instances)
    dp = max(1, parallel.dp)
    idp = eff_instances * dp
    local_batch = max(1, math.ceil(concurrency / idp))
    think_s = eval_context.scenario.think_time_s
    if think_s is None or think_s <= 0.0:
        return local_batch, concurrency
    conc_per_inst = float(concurrency) / float(eff_instances)
    inst_conc_cap = max(1, math.ceil(conc_per_inst))
    active_per_inst = inst_conc_cap
    seen = {active_per_inst}
    for _ in range(_THINK_FIXED_POINT_MAX_ITERS):
        probe_batch = min(bounds.b_hbm_max, max(1, math.ceil(active_per_inst / dp)))
        active_c_int = max(1, min(concurrency, active_per_inst * eff_instances))
        state = _eval_clamped_mixed_state(
            eval_context,
            topology,
            parallel,
            (concurrency, active_c_int, probe_batch),
            bounds,
            eff_instances=eff_instances,
        )
        if state is None:
            break
        active_inst = (
            conc_per_inst
            * state.service_time_s
            / max(1e-9, state.service_time_s + think_s)
        )
        next_inst = max(1, min(inst_conc_cap, math.ceil(active_inst)))
        if next_inst == active_per_inst:
            break
        if next_inst in seen:
            active_per_inst = max(active_per_inst, next_inst)
            break
        seen.add(next_inst)
        active_per_inst = next_inst
    active_c_int = max(1, min(concurrency, active_per_inst * eff_instances))
    local_batch = max(1, math.ceil(active_c_int / idp))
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
    *,
    eff_instances: int = 1,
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
        eff_instances: Number of identical slice replicas.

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
            eff_instances=eff_instances,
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


@dataclass(frozen=True, slots=True)
class _MixedEstimate:
    """Modeled estimate latencies, throughput rates, and clamped mixed state."""

    resident_batch: int
    hbm_bd: HbmBreakdown
    state: _ClampedMixedState
    rate_req_s: float
    est_ttft_ms: float
    est_tpot_ms: float
    interactivity: float
    out_slice: float
    out_tput: float
    tot_tput: float


def _evaluate_mixed_estimate(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    conc_and_inst: tuple[int, int],
    bounds: _MixedPointBounds,
) -> _MixedEstimate | None:
    """Compute modeled latencies and throughput rates for one mixed layout."""
    if bounds.b_hbm_max < 1:
        return None
    concurrency, raw_instances = conc_and_inst
    eff_instances = max(1, raw_instances)
    total_chips = eff_instances * topology.num_chips
    local_batch, active_c_int = _solve_mixed_think_batch(
        eval_context, topology, parallel, (concurrency, eff_instances), bounds
    )
    b_start = min(local_batch, bounds.b_hbm_max)
    hbm_state = _eval_clamped_mixed_state(
        eval_context,
        topology,
        parallel,
        (concurrency, active_c_int, b_start),
        bounds,
        eff_instances=eff_instances,
    )
    if hbm_state is None:
        return None
    # The pool keeps the HBM-clamped resident capacity; the operating batch
    # may be smaller when that serves more requests per second.
    resident_batch = hbm_state.resident_batch
    hbm_bd = hbm_state.hbm_bd
    state, rate_req_s = _rate_maximizing_mixed_state(
        eval_context,
        (topology, parallel),
        (concurrency, active_c_int),
        bounds,
        hbm_state,
        eff_instances=eff_instances,
    )
    agg = state.agg
    think_s = eval_context.scenario.think_time_s
    ll_ttft_s = max(
        0.0,
        float(concurrency) / max(_RATE_FLOOR_EPS, rate_req_s)
        - agg.decode_req_s
        - (think_s or 0.0),
    )
    est_ttft_ms = max(state.ttft_in_server_s, ll_ttft_s) * UNIT_MILLIS_PER_SECOND
    est_tpot_ms = (
        agg.eff_decode_step_s
        * UNIT_MILLIS_PER_SECOND
        / eval_context.effective_accept_len
    )
    interactivity = UNIT_MILLIS_PER_SECOND / max(1e-6, est_tpot_ms)
    out_slice = rate_req_s * float(eval_context.scenario.osl)
    out_tput = out_slice / float(total_chips)
    tot_tput = (
        rate_req_s
        * float(eval_context.scenario.isl + eval_context.scenario.osl)
        / float(total_chips)
    )
    return _MixedEstimate(
        resident_batch=resident_batch,
        hbm_bd=hbm_bd,
        state=state,
        rate_req_s=rate_req_s,
        est_ttft_ms=est_ttft_ms,
        est_tpot_ms=est_tpot_ms,
        interactivity=interactivity,
        out_slice=out_slice,
        out_tput=out_tput,
        tot_tput=tot_tput,
    )


def _evaluate_mixed_point(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    conc_and_inst: tuple[int, int],
    bounds: _MixedPointBounds,
) -> ParetoPoint | None:
    """Evaluate one (concurrency, instances) mixed serving configuration."""
    estimate = _evaluate_mixed_estimate(
        eval_context, topology, parallel, conc_and_inst, bounds
    )
    if estimate is None:
        return None
    concurrency, raw_instances = conc_and_inst
    eff_instances = max(1, raw_instances)
    total_chips = eff_instances * topology.num_chips
    resident_batch = estimate.resident_batch
    hbm_bd = estimate.hbm_bd
    state = estimate.state
    cap_tok_int = state.cap_tok_int
    eff_hit_rate = state.eff_hit_rate
    agg = state.agg
    rate_req_s = estimate.rate_req_s
    est_ttft_ms = estimate.est_ttft_ms
    est_tpot_ms = estimate.est_tpot_ms
    interactivity = estimate.interactivity
    out_slice = estimate.out_slice
    out_tput = estimate.out_tput
    tot_tput = estimate.tot_tput
    mx_bounds = _compute_mixed_bounds(
        eval_context, topology, parallel, (concurrency, eff_instances), bounds
    )
    use_env = eval_context.activation_model.prunes_on_envelope
    verdict = _resolve_slo_verdict(
        eval_context.scenario,
        est_ttft_ms,
        est_tpot_ms,
        mx_bounds.envelope_ttft_ms if use_env else mx_bounds.bound_ttft_ms,
        mx_bounds.envelope_tpot_ms if use_env else mx_bounds.bound_tpot_ms,
    )
    verdict = _apply_capacity_ceiling_verdict(
        eval_context.scenario,
        verdict,
        concurrency=concurrency,
        pool_capacity_req_s=mx_bounds.capacity_rate_bound,
    )
    pool = _build_pool_mesh_plan(
        _PoolPlanInput(
            role="mixed",
            instances=eff_instances,
            topology=topology,
            parallel=parallel,
            hbm_bd=hbm_bd,
            hbm_limit_gb=eval_context.hbm_limit_gb,
            resident_batch_cap=resident_batch,
            physical_batch_cap=bounds.physical_batch_cap,
            pp_layer_partition=bounds.pp_part_opt,
            kv_offload_gb=eval_context.scenario.kv_offload_gb,
        )
    )
    return ParetoPoint(
        mode="mixed",
        concurrency=concurrency,
        total_chips=total_chips,
        prefill_pool=None,
        decode_pool=pool,
        est_ttft_ms=est_ttft_ms,
        est_tpot_ms=est_tpot_ms,
        est_interactivity_tok_s=interactivity,
        output_throughput_per_chip=out_tput,
        token_throughput_per_chip=tot_tput,
        p_mixed=agg.p_mix,
        binding=agg.binding,
        slo_met=verdict == SLO_VERDICT_ESTIMATE_MEETS,
        bound_tpot_ms=mx_bounds.bound_tpot_ms,
        bound_ttft_ms=mx_bounds.bound_ttft_ms,
        slo_verdict=verdict,
        decode_floor=_floor_times(mx_bounds.bound_sf_dec),
        kv_cache_capacity_tokens=cap_tok_int,
        effective_prefix_hit_rate=eff_hit_rate,
        decode_effective_prefix_hit_rate=eff_hit_rate,
        min_decode_seqs=mx_bounds.min_decode_seqs,
        floor_throughput_per_chip=mx_bounds.floor_tput,
        floor_output_throughput_per_chip=mx_bounds.floor_out_chip,
        floor_output_throughput_per_slice=mx_bounds.floor_out_slice,
        floor_request_rate_qps=mx_bounds.request_rate_limit,
        envelope_tpot_ms=mx_bounds.envelope_tpot_ms,
        envelope_ttft_ms=mx_bounds.envelope_ttft_ms,
        output_throughput_per_slice=out_slice,
        request_rate_qps=rate_req_s,
        operating_batch=state.resident_batch,
    )


@dataclass(frozen=True, slots=True)
class _DecodeCapacityProfile:
    """Per-core weight base, HBM batch ceiling, KV parts, and PP partition."""

    w_base_b: float
    b_hbm_max: int
    kv_bytes_core: float
    fixed_kv_per_seq_b: float
    hbm_c1: float
    state_per_seq_b: float | None = None
    pp_stage_partition: tuple[int, ...] | None = None
    pp_part_opt: tuple[int, ...] | None = None
    stage_memory_parts: tuple[tuple[float, float, float, float], ...] | None = None
    offload_kv_bytes_core: float | None = None
    offload_fixed_kv_per_seq_b: float | None = None


def _decode_capacity_profile(
    eval_context: _SolveContext,
    parallel: Parallel,
    *,
    pp_part: tuple[int, ...] | None = None,
) -> _DecodeCapacityProfile:
    """Compute base weights, HBM batch limit, and logical KV byte components."""
    include_mtp_kv = eval_context.spec_k > 0
    scenario = eval_context.scenario
    kv_offload = scenario.kv_offload_gb > 0.0
    if parallel.pp <= 1:
        w_base_b = hbm_footprint_per_core_bytes(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            _scen_kv(scenario, 0, 0),
            chip=eval_context.chip,
        )
        hbm_c1 = hbm_footprint_per_core_bytes(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            SeqKvLayout(
                1,
                eval_context.ctx_full,
                include_mtp_kv=include_mtp_kv,
                host_table_residency=scenario.host_table_residency,
                kv_offload_enabled=kv_offload,
            ),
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
            kv_offload_enabled=False,
        )
        off_kv_core, off_fixed_kv_b = (
            kv_bytes_per_core_parts(
                eval_context.geometry,
                eval_context.dtypes,
                parallel,
                eval_context.ctx_full,
                physical=False,
                include_mtp_kv=include_mtp_kv,
                chip=eval_context.chip,
                kv_offload_enabled=True,
            )
            if kv_offload
            else (kv_bytes_core, fixed_kv_per_seq_b)
        )
        return _DecodeCapacityProfile(
            w_base_b=w_base_b,
            b_hbm_max=b_hbm_max,
            kv_bytes_core=kv_bytes_core,
            fixed_kv_per_seq_b=fixed_kv_per_seq_b,
            hbm_c1=hbm_c1,
            offload_kv_bytes_core=off_kv_core,
            offload_fixed_kv_per_seq_b=off_fixed_kv_b,
        )
    if (
        pp_part is not None
        and len(pp_part) == parallel.pp
        and sum(pp_part) == eval_context.geometry.num_layers
        and all(layer_count > 0 for layer_count in pp_part)
    ):
        resolved: tuple[tuple[int, ...], tuple[HbmBreakdown, ...]] | None = (
            pp_part,
            pp_stage_per_stage_breakdowns(
                eval_context.geometry,
                eval_context.dtypes,
                parallel,
                (eval_context.ctx_full, 1),
                pp_part,
                options=PpStageOptions(
                    include_mtp_kv=include_mtp_kv,
                    host_table_residency=scenario.host_table_residency,
                    kv_offload_enabled=kv_offload,
                ),
                chip=eval_context.chip,
            ),
        )
    else:
        resolved = _resolve_decode_pp_stages(
            eval_context, parallel, include_mtp_kv=include_mtp_kv
        )
    if resolved is None:
        return _DecodeCapacityProfile(
            w_base_b=math.inf,
            b_hbm_max=0,
            kv_bytes_core=0.0,
            fixed_kv_per_seq_b=0.0,
            hbm_c1=math.inf,
        )
    pp_part, per_stage = resolved
    hbm_c1 = max(stage_bd.total for stage_bd in per_stage)
    w_base_b = max(stage_bd.weights for stage_bd in per_stage)
    state_per_seq_b = max(stage_bd.state for stage_bd in per_stage)
    if hbm_c1 > eval_context.hbm_limit_b:
        b_hbm_max = 0
    else:
        pp_b_hbm_max: int | None = None
        for stage_bd in per_stage:
            stage_per_seq = stage_bd.kv + stage_bd.state
            if stage_per_seq > 0.0:
                stage_cap = int(
                    (eval_context.hbm_limit_b - stage_bd.weights) // stage_per_seq
                )
                pp_b_hbm_max = (
                    stage_cap if pp_b_hbm_max is None else min(pp_b_hbm_max, stage_cap)
                )
        b_hbm_max = eval_context.c_max if pp_b_hbm_max is None else pp_b_hbm_max
    kv_bytes_core, fixed_kv_per_seq_b = pp_stage_kv_parts(
        eval_context.geometry,
        eval_context.dtypes,
        parallel,
        (pp_part, eval_context.ctx_full),
        include_mtp_kv=include_mtp_kv,
        chip=eval_context.chip,
        kv_offload_enabled=False,
    )
    off_kv_core, off_fixed_kv_b = (
        pp_stage_kv_parts(
            eval_context.geometry,
            eval_context.dtypes,
            parallel,
            (pp_part, eval_context.ctx_full),
            include_mtp_kv=include_mtp_kv,
            chip=eval_context.chip,
            kv_offload_enabled=True,
        )
        if kv_offload
        else (kv_bytes_core, fixed_kv_per_seq_b)
    )
    stage_mem_parts = pp_stage_memory_parts(
        eval_context.geometry,
        eval_context.dtypes,
        parallel,
        (pp_part, eval_context.ctx_full),
        include_mtp_kv=include_mtp_kv,
        host_table_residency=eval_context.scenario.host_table_residency,
        chip=eval_context.chip,
    )
    pp_part_opt = pp_part if len(set(pp_part)) > 1 else None
    return _DecodeCapacityProfile(
        w_base_b=w_base_b,
        b_hbm_max=b_hbm_max,
        kv_bytes_core=kv_bytes_core,
        fixed_kv_per_seq_b=fixed_kv_per_seq_b,
        hbm_c1=hbm_c1,
        state_per_seq_b=state_per_seq_b,
        pp_stage_partition=pp_part,
        pp_part_opt=pp_part_opt,
        stage_memory_parts=stage_mem_parts,
        offload_kv_bytes_core=off_kv_core,
        offload_fixed_kv_per_seq_b=off_fixed_kv_b,
    )


def _collect_mixed_fitting_modes(
    eval_context: _SolveContext,
    topology: SliceTopology,
    base_parallel: Parallel,
    *,
    max_instances: int = 1,
) -> tuple[list[tuple[Parallel, _MixedPointBounds]], float, float]:
    """Collect fitting residual modes and min c=1 / prefill bounds for one pool."""
    fitting_modes: list[tuple[Parallel, _MixedPointBounds]] = []
    min_c1_tpot_ms = math.inf
    min_req_ttft_ms = math.inf
    for parallel in _candidate_residual_parallels(eval_context.geometry, base_parallel):
        profile = _decode_capacity_profile(eval_context, parallel)
        if profile.hbm_c1 <= eval_context.hbm_limit_b:
            _, c1_hard_s, _ = _eval_pp_decode_cycle(
                eval_context,
                _PpDecodeQuery(topology, parallel, 1, pp_part=profile.pp_part_opt),
                need_hard_floor=True,
            )
            min_c1_tpot_ms = min(
                min_c1_tpot_ms,
                c1_hard_s * UNIT_MILLIS_PER_SECOND / eval_context.effective_accept_len,
            )
        if (
            eval_context.mode not in ("auto", "mixed")
            or max_instances < 1
            or profile.b_hbm_max < 1
        ):
            continue
        prefill_step_floor = _prefill_stage_step_floor(
            eval_context,
            topology,
            parallel,
            eval_context.scenario.prefix_hit_rate,
            profile.pp_stage_partition,
        )
        min_req_ttft_ms = min(
            min_req_ttft_ms,
            prefill_step_floor.hard_floor_s * UNIT_MILLIS_PER_SECOND,
        )
        physical_batch_cap = max(
            profile.b_hbm_max,
            _steady_state_batch_cap_phys(
                eval_context, parallel, profile.pp_stage_partition
            ),
        )
        fitting_modes.append(
            (
                parallel,
                _MixedPointBounds(
                    w_base_b=profile.w_base_b,
                    kv_bytes_per_tok=profile.kv_bytes_core,
                    b_hbm_max=profile.b_hbm_max,
                    physical_batch_cap=physical_batch_cap,
                    sf_ttft=prefill_step_floor,
                    fixed_kv_per_seq_b=profile.fixed_kv_per_seq_b,
                    state_per_seq_b=profile.state_per_seq_b,
                    pp_stage_partition=profile.pp_stage_partition,
                    pp_part_opt=profile.pp_part_opt,
                    stage_memory_parts=profile.stage_memory_parts,
                    offload_kv_bytes_per_tok=profile.offload_kv_bytes_core,
                    offload_fixed_kv_per_seq_b=profile.offload_fixed_kv_per_seq_b,
                ),
            )
        )
    return fitting_modes, min_c1_tpot_ms, min_req_ttft_ms


def _evaluate_mixed_base_parallel(
    eval_context: _SolveContext,
    topology: SliceTopology,
    base_parallel: Parallel,
    *,
    max_instances: int = 1,
) -> tuple[list[ParetoPoint], float, float]:
    """Evaluate residual modes for one base parallelism and return best per (c, m)."""
    fitting_modes, min_c1_tpot_ms, min_req_ttft_ms = _collect_mixed_fitting_modes(
        eval_context, topology, base_parallel, max_instances=max_instances
    )
    if not fitting_modes:
        return [], min_c1_tpot_ms, min_req_ttft_ms
    best_by_c: list[ParetoPoint] = []
    for concurrency in eval_context.scenario.concurrencies:
        for instances in _mixed_instance_counts(max_instances, concurrency):
            mode_points: list[ParetoPoint] = []
            for parallel, bounds in fitting_modes:
                point = _evaluate_mixed_point(
                    eval_context,
                    topology,
                    parallel,
                    (concurrency, instances),
                    bounds,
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
        max_m = _mixed_max_instances(eval_context, topology)
        for base_parallel in _candidate_decode_parallels(
            eval_context.geometry, topology
        ):
            if eval_context.mode in ("auto", "mixed") and max_m >= 1:
                res_count = len(
                    _candidate_residual_parallels(eval_context.geometry, base_parallel)
                )
                eval_context.enumerated += res_count * sum(
                    len(_mixed_instance_counts(max_m, concurrency))
                    for concurrency in eval_context.scenario.concurrencies
                )
            best_by_c, local_tpot_ms, local_ttft_ms = _evaluate_mixed_base_parallel(
                eval_context, topology, base_parallel, max_instances=max_m
            )
            candidates.extend(best_by_c)
            min_c1_tpot_ms = min(min_c1_tpot_ms, local_tpot_ms)
            min_req_ttft_ms = min(min_req_ttft_ms, local_ttft_ms)
    return candidates, min_c1_tpot_ms, min_req_ttft_ms


def _eval_prefill_offload_timing(
    eval_context: _SolveContext,
    pref: _PrefillOption,
    working_set_prefill: int,
    ttft_cache: dict[tuple[str, Parallel, float], tuple[float, float, float, str]],
) -> _PrefillOffloadEval:
    """Evaluate prefill KV capacity and host-offload optimal hit rate ``h*``.

    Args:
        eval_context: Solve context holding geometry, chip, and scenario.
        pref: Prefill pool option.
        working_set_prefill: Working-set concurrency per DP prefill replica.
        ttft_cache: Per-solve cache for ``_resolve_effective_prefill``.

    Returns:
        Evaluated prefill offload timing with ``eff_hit_rate = h*`` and
        ``ttft_eff_ms`` / ``rate_p_eff`` inclusive of PCIe read time.
    """
    kv_batch_spec = (1, working_set_prefill, eval_context.scenario.isl)
    cap_tok, eff_hit_budget = _cached_kv_fit(
        eval_context,
        pref.parallel,
        kv_batch_spec,
        pref,
        pref.offload_b_per_core,
    )
    cap_tok_int = None if math.isinf(cap_tok) else int(cap_tok)
    pref_dp = float(max(1, pref.parallel.dp))
    if pref.offload_b_per_core > 0.0:
        _, h_hbm_only = _cached_kv_fit(
            eval_context,
            pref.parallel,
            kv_batch_spec,
            pref,
            0.0,
        )

        def _eval_prefill_for_hit(
            cand_hit: float,
        ) -> tuple[float, float, float, tuple[float, float, str]]:
            """Evaluate disagg prefill TTFT, rate, and breakdown at ``cand_hit``."""
            raw_ttft_ms, _ttft_floor_ms, raw_rate_p, binding = (
                _resolve_effective_prefill(eval_context, pref, cand_hit, ttft_cache)
            )
            offload_kv = (
                pref.offload_kv_bytes_per_tok
                if pref.offload_kv_bytes_per_tok is not None
                else pref.kv_bytes_per_tok
            )
            offload_fixed_kv = (
                pref.offload_fixed_kv_per_seq_b
                if pref.offload_fixed_kv_per_seq_b is not None
                else pref.fixed_kv_per_seq_b
            )
            pcie_s = _pcie_read_s(
                eval_context,
                offload_kv,
                cand_hit,
                h_hbm_only,
                fixed_kv_per_seq_b=offload_fixed_kv,
            )
            ttft_ms = raw_ttft_ms + pcie_s * UNIT_MILLIS_PER_SECOND
            rate_eff = (
                pref_dp
                / max(
                    _RATE_FLOOR_EPS,
                    pref_dp / max(_RATE_FLOOR_EPS, raw_rate_p) + pcie_s,
                )
                if pcie_s > 0.0
                else raw_rate_p
            )
            return (
                ttft_ms / UNIT_MILLIS_PER_SECOND,
                rate_eff,
                0.0,
                (ttft_ms, rate_eff, binding),
            )

        (
            eff_hit_rate,
            (ttft_eff_ms, rate_p_eff, binding_eff),
        ) = _select_offload_served_hit(
            eval_context.scenario.isl,
            (h_hbm_only, eff_hit_budget),
            None,
            _eval_prefill_for_hit,
        )
    else:
        eff_hit_rate = eff_hit_budget
        ttft_eff_ms, _ttft_floor_eff_ms, rate_p_eff, binding_eff = (
            _resolve_effective_prefill(eval_context, pref, eff_hit_rate, ttft_cache)
        )
    return _PrefillOffloadEval(
        cap_tok_int=cap_tok_int,
        eff_hit_rate=eff_hit_rate,
        ttft_eff_ms=ttft_eff_ms,
        rate_p_eff=rate_p_eff,
        binding=binding_eff,
    )


def _resolve_prefill_pool_record(
    eval_context: _SolveContext,
    opt: _PrefillOption,
    pool: PoolMeshPlan,
    concurrency: int,
    cache: dict[tuple[str, Parallel, float], tuple[float, float, float, str]],
) -> PoolFloorRecord:
    """Evaluate one prefill pool record with per-concurrency KV capacity clamp."""
    working_set_batch = max(1, math.ceil(concurrency / max(1, opt.parallel.dp)))
    offload_eval = _eval_prefill_offload_timing(
        eval_context, opt, working_set_batch, cache
    )
    cap_tok_int = offload_eval.cap_tok_int
    eff_hit_rate = offload_eval.eff_hit_rate
    ttft_eff_ms = offload_eval.ttft_eff_ms
    rate_p_eff = offload_eval.rate_p_eff
    binding_eff = offload_eval.binding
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
                pp_layer_partition=opt.pp_part,
                kv_offload_gb=eval_context.scenario.kv_offload_gb,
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
    pcie_d_s: float = 0.0,
) -> _DecodeBucketAggregate:
    """Split active decode concurrency across total replicas and rate-weight timings."""
    active_concurrency, resident_batch, total_replicas, shared_tok = bucket_spec
    eff_replicas = max(1, total_replicas)
    c_served_int = max(1, min(active_concurrency, resident_batch * eff_replicas))
    need_floor = with_hard or with_floor
    dec_steps = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    bucket_key: tuple[object, ...] | None = None
    if caches is not None:
        bucket_key = (
            id(dec),
            active_concurrency,
            resident_batch,
            eff_replicas,
            shared_tok,
            need_floor,
            dec_steps,
            pcie_d_s,
        )
        cached_bucket = caches.dec_bucket.get(bucket_key)
        if cached_bucket is not None:
            return cached_bucket
    b_lo, n_lo, b_hi, n_hi = _split_dp_replica_buckets(
        active_concurrency, resident_batch, eff_replicas
    )
    if need_floor:
        if caches is not None:
            serial_lo, hard_lo, binding_lo, floor_lo = (
                _cached_eval_pp_decode_floor_times(
                    eval_context, dec, b_lo, shared_tok, caches
                )
            )
        else:
            serial_lo, hard_lo, binding_lo, floor_lo = _eval_pp_decode_floor_times(
                eval_context,
                _PpDecodeQuery(
                    dec.topology,
                    dec.parallel,
                    b_lo,
                    shared_tok,
                    pp_part=dec.pp_part_opt,
                ),
            )
    else:
        serial_lo, binding_lo = _cached_eval_pp_decode_cycle(
            eval_context, dec, b_lo, shared_tok, caches
        )
        hard_lo = 0.0
        floor_lo = None
    if n_hi <= 0:
        if dec_steps <= 0.0:
            rate_d = (
                float(eff_replicas) / max(_RATE_FLOOR_EPS, pcie_d_s)
                if pcie_d_s > 0.0
                else math.inf
            )
        else:
            rate_d = float(n_lo * b_lo) / max(
                _RATE_FLOOR_EPS, dec_steps * serial_lo + float(b_lo) * pcie_d_s
            )
        result = _DecodeBucketAggregate(
            rate_d_cap=rate_d,
            decode_serial_s=serial_lo,
            decode_hard_s=hard_lo,
            binding=binding_lo,
            c_served_int=c_served_int,
            decode_floor=floor_lo,
        )
        if caches is not None and bucket_key is not None:
            caches.dec_bucket[bucket_key] = result
        return result
    if need_floor:
        if caches is not None:
            serial_hi, hard_hi, binding_hi, floor_hi = (
                _cached_eval_pp_decode_floor_times(
                    eval_context, dec, b_hi, shared_tok, caches
                )
            )
        else:
            serial_hi, hard_hi, binding_hi, floor_hi = _eval_pp_decode_floor_times(
                eval_context,
                _PpDecodeQuery(
                    dec.topology,
                    dec.parallel,
                    b_hi,
                    shared_tok,
                    pp_part=dec.pp_part_opt,
                ),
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
        rate_d = (
            float(eff_replicas) / max(_RATE_FLOOR_EPS, pcie_d_s)
            if pcie_d_s > 0.0
            else math.inf
        )
    else:
        rate_lo = float(n_lo * b_lo) / max(
            _RATE_FLOOR_EPS, dec_steps * serial_lo + float(b_lo) * pcie_d_s
        )
        rate_hi = float(n_hi * b_hi) / max(
            _RATE_FLOOR_EPS, dec_steps * serial_hi + float(b_hi) * pcie_d_s
        )
        rate_d = rate_lo + rate_hi
        weight_lo = rate_lo / max(_RATE_FLOOR_EPS, rate_d)
        weight_hi = rate_hi / max(_RATE_FLOOR_EPS, rate_d)
    result = _DecodeBucketAggregate(
        rate_d_cap=rate_d,
        decode_serial_s=weight_lo * serial_lo + weight_hi * serial_hi,
        decode_hard_s=weight_lo * hard_lo + weight_hi * hard_hi,
        binding=binding_lo if weight_lo >= weight_hi else binding_hi,
        c_served_int=c_served_int,
        decode_floor=floor_lo if weight_lo >= weight_hi else floor_hi,
    )
    if caches is not None and bucket_key is not None:
        caches.dec_bucket[bucket_key] = result
    return result


def _eval_decode_offload_timing(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    decode_window: tuple[int, int, int, int],
    caches: _DisaggPairCaches | None = None,
    disagg_opts: tuple[bool, _PrefillOption | None, _DisaggRatioTarget | None] = (
        False,
        None,
        None,
    ),
) -> tuple[int | None, float, float, _DecodeBucketAggregate]:
    """Evaluate decode KV capacity, served offload hit ``h*``, PCIe read, and buckets.

    Args:
        eval_context: Solve context.
        dec: Decode pool state.
        decode_window: ``(active_c, resident_batch, total_replicas, working_set)``.
        caches: Optional per-pair cache bundle.
        disagg_opts: ``(with_floor, pref, target)`` controlling floor output and
            disaggregated DCN coupling.

    Returns:
        ``(cap_tok_int, eff_hit_rate, pcie_d_s, decode_agg)``.
    """
    active_c_int, resident_batch, total_dec_replicas, working_set_decode = decode_window
    with_floor, pref, target = disagg_opts
    kv_batch_spec = (resident_batch, working_set_decode, eval_context.ctx_full)
    if caches is not None:
        cap_tok_int, eff_hit_budget = _cached_decode_kv_fit(
            eval_context, dec, resident_batch, working_set_decode, caches
        )
    else:
        cap_tok, eff_hit_budget = _cached_kv_fit(
            eval_context, dec.parallel, kv_batch_spec, dec, dec.offload_b_per_core
        )
        cap_tok_int = None if math.isinf(cap_tok) else int(cap_tok)
    if dec.offload_b_per_core <= 0.0 or pref is None or target is None:
        # Standalone decode pools have no paired prefill/DCN transfer to trade off
        # against host PCIe reads, so evaluate at eff_hit_budget directly.
        pcie_d_s = _offload_pcie_read_s(
            eval_context,
            dec.parallel,
            kv_batch_spec,
            dec,
            (dec.offload_b_per_core, eff_hit_budget),
        )
        shared_tok = round(eff_hit_budget * eval_context.scenario.isl)
        decode_agg = _eval_decode_bucket_aggregate(
            eval_context,
            dec,
            (active_c_int, resident_batch, total_dec_replicas, shared_tok),
            caches=caches,
            with_hard=with_floor,
            with_floor=with_floor,
            pcie_d_s=pcie_d_s,
        )
        return cap_tok_int, eff_hit_budget, pcie_d_s, decode_agg
    _, h_hbm_only = _cached_kv_fit(
        eval_context, dec.parallel, kv_batch_spec, dec, offload_b_per_core=0.0
    )

    def _eval_dec_for_hit(
        cand_hit: float,
    ) -> tuple[float, float, float, tuple[float, _DecodeBucketAggregate]]:
        """Evaluate disagg decode offload TTFT impact, served rate, and buckets."""
        offload_kv = (
            dec.offload_kv_bytes_per_tok
            if dec.offload_kv_bytes_per_tok is not None
            else dec.kv_bytes_per_tok
        )
        offload_fixed_kv = (
            dec.offload_fixed_kv_per_seq_b
            if dec.offload_fixed_kv_per_seq_b is not None
            else dec.fixed_kv_per_seq_b
        )
        pcie_s = _pcie_read_s(
            eval_context,
            offload_kv,
            cand_hit,
            h_hbm_only,
            fixed_kv_per_seq_b=offload_fixed_kv,
        )
        shared_tok = round(cand_hit * eval_context.scenario.isl)
        cand_agg = _eval_decode_bucket_aggregate(
            eval_context,
            dec,
            (active_c_int, resident_batch, total_dec_replicas, shared_tok),
            caches=caches,
            with_hard=with_floor,
            with_floor=with_floor,
            pcie_d_s=pcie_s,
        )
        kv_xfer_ms, rate_dcn_cap = _compute_disagg_dcn_transfer(
            eval_context, pref, dec, target, cand_hit
        )
        ttft_s = pcie_s + kv_xfer_ms / UNIT_MILLIS_PER_SECOND
        eff_rate = min(cand_agg.rate_d_cap, rate_dcn_cap)
        return ttft_s, eff_rate, cand_agg.decode_serial_s, (pcie_s, cand_agg)

    eff_hit_rate, (pcie_d_s, decode_agg) = _select_offload_served_hit(
        eval_context.scenario.isl,
        (h_hbm_only, eff_hit_budget),
        None,
        _eval_dec_for_hit,
    )
    return cap_tok_int, eff_hit_rate, pcie_d_s, decode_agg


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
    clamped = _clamp_resident_batch(
        eval_context, dec.parallel, b_start, pp_part=dec.pp_stage_partition
    )
    if clamped is None:
        return None
    resident_batch, hbm_bd = clamped
    cap_tok_int, eff_hit_rate, pcie_d_s, decode_agg = _eval_decode_offload_timing(
        eval_context,
        dec,
        (active_c_int, resident_batch, dp, working_set_batch),
        disagg_opts=(True, None, None),
    )
    rate_d = decode_agg.rate_d_cap
    think_s = eval_context.scenario.think_time_s
    if think_s is not None:
        client_rate = float(concurrency) / max(
            _RATE_FLOOR_EPS,
            dec_steps * decode_agg.decode_serial_s + pcie_d_s + think_s,
        )
        rate_d = min(rate_d, client_rate)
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
            physical_batch_cap=dec.physical_batch_cap,
            pp_layer_partition=dec.pp_part_opt,
            kv_offload_gb=eval_context.scenario.kv_offload_gb,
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
        offload_b = _offload_bytes_per_core(
            eval_context.scenario.kv_offload_gb, topo_d.num_cores
        )
        for base_par_d in _candidate_decode_parallels(eval_context.geometry, topo_d):
            fitting: list[_DisaggDecodeState] = []
            for par_d in _candidate_residual_parallels(
                eval_context.geometry, base_par_d
            ):
                profile = _decode_capacity_profile(eval_context, par_d)
                if profile.b_hbm_max < 1:
                    continue
                fitting.append(
                    _DisaggDecodeState(
                        topology=topo_d,
                        parallel=par_d,
                        w_base_b=profile.w_base_b,
                        b_hbm_max=profile.b_hbm_max,
                        kv_bytes_per_tok=profile.kv_bytes_core,
                        physical_batch_cap=max(
                            profile.b_hbm_max,
                            _steady_state_batch_cap_phys(
                                eval_context, par_d, profile.pp_stage_partition
                            ),
                        ),
                        offload_b_per_core=offload_b,
                        fixed_kv_per_seq_b=profile.fixed_kv_per_seq_b,
                        state_per_seq_b=profile.state_per_seq_b,
                        pp_stage_partition=profile.pp_stage_partition,
                        pp_part_opt=profile.pp_part_opt,
                        stage_memory_parts=profile.stage_memory_parts,
                        offload_kv_bytes_per_tok=profile.offload_kv_bytes_core,
                        offload_fixed_kv_per_seq_b=profile.offload_fixed_kv_per_seq_b,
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


def _cached_disagg_kv_xfer_s(
    eval_context: _SolveContext,
    chip_counts: tuple[int, int],
    uncached_tokens: int,
) -> float:
    """Return cached single-request DCN KV-transfer latency in seconds."""
    if (
        uncached_tokens <= 0
        or eval_context.chip.dcn_bw <= 0.0
        or not math.isfinite(eval_context.chip.dcn_bw)
    ):
        return 0.0
    chips_p, chips_d = chip_counts
    include_mtp_kv = eval_context.spec_k > 0
    xfer_key = (chips_p, chips_d, uncached_tokens, include_mtp_kv)
    cached = eval_context.xfer_cache.get(xfer_key)
    if cached is not None:
        return cached
    xfer_s = _disagg_kv_xfer_s(
        eval_context.geometry,
        eval_context.dtypes,
        eval_context.chip,
        (chips_p, chips_d),
        SeqKvLayout(
            1,
            uncached_tokens,
            physical_kv_layout=False,
            include_mtp_kv=include_mtp_kv,
            host_table_residency=eval_context.scenario.host_table_residency,
            kv_offload_enabled=eval_context.scenario.kv_offload_gb > 0.0,
        ),
    )
    eval_context.xfer_cache[xfer_key] = xfer_s
    return xfer_s


def _compute_disagg_dcn_transfer(
    eval_context: _SolveContext,
    pref: _PrefillOption,
    dec: _DisaggDecodeState,
    target: _DisaggRatioTarget,
    h_eff: float,
) -> tuple[float, float]:
    """Return (kv_xfer_ms, rate_dcn_cap) using replica vs slice NICs cleanly."""
    uncached_tok = max(0, math.ceil((1.0 - h_eff) * eval_context.scenario.isl))
    rep_p = _disagg_replica_chips(
        pref.topology, pref.parallel, eval_context.chip.cores_per_chip
    )
    rep_d = _disagg_replica_chips(
        dec.topology, dec.parallel, eval_context.chip.cores_per_chip
    )
    xfer_est_s = _cached_disagg_kv_xfer_s(eval_context, (rep_p, rep_d), uncached_tok)
    xfer_slice_s = _cached_disagg_kv_xfer_s(
        eval_context,
        (pref.topology.num_chips, dec.topology.num_chips),
        uncached_tok,
    )
    return (
        xfer_est_s * UNIT_MILLIS_PER_SECOND,
        _dcn_pool_capacity_rate(
            pref.topology,
            dec.topology,
            target.prefill_instances,
            target.decode_instances,
            xfer_slice_s,
        ),
    )


def _compute_disagg_metrics(
    eval_context: _SolveContext,
    pools: tuple[_PrefillOption, _DisaggDecodeState],
    target: _DisaggRatioTarget,
    batch_stats: _DisaggBatchStats,
    decode_agg: _DecodeBucketAggregate,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute latencies, throughputs, coupled rate, and decode cap for disagg."""
    pref, dec = pools
    kv_xfer_ms, rate_dcn_cap = _compute_disagg_dcn_transfer(
        eval_context, pref, dec, target, batch_stats.h_eff
    )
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
            _RATE_FLOOR_EPS,
            (batch_stats.ttft_eff_ms + kv_xfer_ms) / UNIT_MILLIS_PER_SECOND
            + dec_steps_per_req * decode_serial_s
            + think_s,
        )
        coupled_rate = min(prefill_rate, rate_d_cap, rate_dcn_cap, client_rate)
    else:
        coupled_rate = min(prefill_rate, rate_d_cap, rate_dcn_cap)
    ll_ttft_s = max(
        0.0,
        float(target.concurrency) / max(_RATE_FLOOR_EPS, coupled_rate)
        - dec_steps_per_req * decode_serial_s
        - (think_s or 0.0),
    )
    est_ttft_d_ms = max(
        batch_stats.ttft_eff_ms + kv_xfer_ms,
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
            _PpDecodeQuery(
                dec.topology,
                dec.parallel,
                batch,
                shared_prefix_tokens,
                pp_part=dec.pp_part_opt,
            ),
        )
        return serial_s, binding
    key = (id(dec), batch, shared_prefix_tokens)
    cached = caches.dec_cycle.get(key)
    if cached is not None:
        return cached
    serial_s, _, binding = _eval_pp_decode_cycle(
        eval_context,
        _PpDecodeQuery(
            dec.topology,
            dec.parallel,
            batch,
            shared_prefix_tokens,
            pp_part=dec.pp_part_opt,
        ),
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
    *,
    pref: _PrefillOption | None = None,
    target: _DisaggRatioTarget | None = None,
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
        pref: Optional prefill option when solving a disaggregated pair.
        target: Optional disagg ratio target for DCN transfer accounting.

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
        _, eff_hit_decode, pcie_d_s, decode_agg = _eval_decode_offload_timing(
            eval_context,
            dec,
            (active_c_int, res_batch, total_dec_replicas, working_set_decode),
            caches=caches,
            disagg_opts=(False, pref, target),
        )
        kv_xfer_ms = 0.0
        if pref is not None and target is not None:
            kv_xfer_ms, _ = _compute_disagg_dcn_transfer(
                eval_context, pref, dec, target, eff_hit_decode
            )
        service_time_s = (
            ttft_s
            + pcie_d_s
            + kv_xfer_ms / UNIT_MILLIS_PER_SECOND
            + dec_steps_per_req * decode_agg.decode_serial_s
        )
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
        _PpDecodeQuery(
            dec.topology,
            dec.parallel,
            batch,
            shared_prefix_tokens,
            pp_part=dec.pp_part_opt,
        ),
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
        pref=pref,
        target=target,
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
        eval_context,
        pref.topology,
        pref.parallel,
        eff_hit_rate,
        pp_part=pref.pp_stage_partition,
    )
    prefill_floor = _prefill_stage_step_floor(
        eval_context,
        pref.topology,
        pref.parallel,
        eff_hit_rate,
        pref.pp_stage_partition,
    )
    cached_p = (
        timing.ttft_s * UNIT_MILLIS_PER_SECOND,
        prefill_floor.hard_floor_s * UNIT_MILLIS_PER_SECOND,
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
    clamped = _clamp_resident_batch(
        eval_context, dec.parallel, b_start, pp_part=dec.pp_stage_partition
    )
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
    cap_tok, eff_hit_decode = _cached_kv_fit(
        eval_context,
        dec.parallel,
        (resident_batch, working_set_decode, eval_context.ctx_full),
        dec,
        dec.offload_b_per_core,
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
    offload_eval = _eval_prefill_offload_timing(
        eval_context, pref, working_set_prefill, caches.prefill_ttft
    )
    result = (
        offload_eval.eff_hit_rate,
        offload_eval.ttft_eff_ms,
        offload_eval.rate_p_eff,
    )
    caches.pref_kv[pref_kv_key] = result
    return result


def _prefill_unit_capacity_rate(
    eval_context: _SolveContext,
    pref: _PrefillOption,
) -> float:
    """Return cached per-instance prefill capacity ceiling (req/s) for ``pref``."""
    cache_key = (pref.topology.name, pref.parallel)
    cached = eval_context.prefill_unit_cap_cache.get(cache_key)
    if cached is not None:
        return cached
    bound_in = _context_to_bound_input(eval_context, pref.topology, pref.parallel)
    pre_hbm, pre_mm, pre_vec, pre_load, pre_pcie = (
        _eval_unpadded_prefill_buckets_with_pcie(
            bound_in, pref.parallel, pref.topology, zero_weights=True
        )
    )
    pre_coll = eval_link_subset_bound_s(pre_load, eval_context.chip, pref.topology)
    pre_time = max(pre_hbm, pre_mm, pre_vec, pre_coll, pre_pcie)
    rate = (
        float(max(1, pref.parallel.dp)) / max(_CAP_DENOM_EPS, pre_time)
        if pre_time > 0.0
        else math.inf
    )
    eval_context.prefill_unit_cap_cache[cache_key] = rate
    return rate


def _decode_unit_capacity_rate(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    replica_batch_cap: int,
) -> float:
    """Return cached per-instance decode capacity ceiling (req/s)."""
    cache_key = (dec.topology.name, dec.parallel, replica_batch_cap)
    cached = eval_context.decode_unit_cap_cache.get(cache_key)
    if cached is not None:
        return cached
    dec_steps = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    if dec_steps <= 0.0:
        eval_context.decode_unit_cap_cache[cache_key] = math.inf
        return math.inf
    bound_in = _context_to_bound_input(eval_context, dec.topology, dec.parallel)
    dec_hbm, dec_mm, dec_vec, dec_load, dec_pcie = (
        _eval_unpadded_decode_buckets_with_pcie(bound_in, replica_batch_cap)
    )
    dec_coll = eval_link_subset_bound_s(dec_load, eval_context.chip, dec.topology)
    dec_scale = dec_steps / float(max(1, replica_batch_cap))
    dec_time = dec_scale * max(dec_hbm, dec_mm, dec_vec, dec_coll, dec_pcie)
    rate = float(max(1, dec.parallel.dp)) / max(_CAP_DENOM_EPS, dec_time)
    eval_context.decode_unit_cap_cache[cache_key] = rate
    return rate


@dataclass(frozen=True, slots=True)
class _DisaggPhysicsBounds:
    """Resolved physical ceiling and latency bounds for a disaggregated pair."""

    capacity_rate_bound: float
    floor_tput: float
    floor_out_chip: float
    floor_out_slice: float
    request_rate_limit: float
    min_decode_seqs: float
    bound_sf_d: StepFloor
    bound_tpot_ms: float
    envelope_tpot_ms: float
    bound_ttft_ms: float
    envelope_ttft_ms: float


def _disagg_dcn_capacity_rate(
    eval_context: _SolveContext,
    pref_topo: SliceTopology,
    dec_topo: SliceTopology,
    target: _DisaggRatioTarget,
) -> float:
    """Return cached DCN KV-transfer capacity ceiling (req/s) for a disagg pair."""
    eff_isl_floor = _eff_isl_floor(
        eval_context.scenario.isl, eval_context.scenario.prefix_hit_rate
    )
    xfer_one_s = _cached_disagg_kv_xfer_s(
        eval_context, (pref_topo.num_chips, dec_topo.num_chips), eff_isl_floor
    )
    return _dcn_pool_capacity_rate(
        pref_topo,
        dec_topo,
        target.prefill_instances,
        target.decode_instances,
        xfer_one_s,
    )


def _evaluate_disagg_physics_bounds(
    eval_context: _SolveContext,
    dec: _DisaggDecodeState,
    pref: _PrefillOption,
    target: _DisaggRatioTarget,
) -> _DisaggPhysicsBounds:
    """Compute capacity rate bound, throughput floor, min residency, and step floor."""
    replica_batch_cap = max(1, dec.physical_batch_cap)
    pref_cap_rate = float(target.prefill_instances) * _prefill_unit_capacity_rate(
        eval_context, pref
    )
    dec_cap_rate = float(target.decode_instances) * _decode_unit_capacity_rate(
        eval_context, dec, replica_batch_cap
    )
    dcn_cap_rate = _disagg_dcn_capacity_rate(
        eval_context, pref.topology, dec.topology, target
    )
    capacity_rate_bound = min(pref_cap_rate, dec_cap_rate, dcn_cap_rate)
    b1_key = (dec.topology.name, dec.parallel, 1)
    bound_sf_b1 = eval_context.bound_decode_cache.get(b1_key)
    if bound_sf_b1 is None:
        bound_in_init = _context_to_bound_input(
            eval_context, dec.topology, dec.parallel
        )
        bound_sf_b1 = _eval_pp_bound_decode_cycle(bound_in_init, 1)
        eval_context.bound_decode_cache[b1_key] = bound_sf_b1
    eff_isl_floor = _eff_isl_floor(
        eval_context.scenario.isl, eval_context.scenario.prefix_hit_rate
    )
    xfer_floor_s = _cached_disagg_kv_xfer_s(
        eval_context,
        (pref.topology.num_chips, dec.topology.num_chips),
        eff_isl_floor,
    )
    think_s = eval_context.scenario.think_time_s
    dec_toks = float(_decode_tokens(eval_context.scenario.osl))
    if think_s is not None:
        dec_b1_s = (
            dec_toks * (bound_sf_b1.hard_floor_s / eval_context.effective_accept_len)
            if dec_toks > 0.0
            else 0.0
        )
        request_rate_limit = min(
            capacity_rate_bound,
            float(target.concurrency)
            / max(
                _RATE_FLOOR_EPS,
                pref.floor_ttft_ms / UNIT_MILLIS_PER_SECOND
                + xfer_floor_s
                + dec_b1_s
                + think_s,
            ),
        )
    else:
        request_rate_limit = capacity_rate_bound
    floor_out_slice = request_rate_limit * float(eval_context.scenario.osl)
    floor_out_chip = floor_out_slice / float(target.total_chips)
    floor_tput = (
        request_rate_limit
        * float(eval_context.scenario.isl + eval_context.scenario.osl)
    ) / float(target.total_chips)
    if eval_context.scenario.ttft_slo_ms is None or think_s is None or dec_toks <= 0.0:
        min_decode_seqs = 1.0
        bound_sf_d = bound_sf_b1
    else:
        bound_in = _context_to_bound_input(eval_context, dec.topology, dec.parallel)
        rate_p_floor = float(max(1, target.prefill_instances * pref.parallel.dp)) / max(
            _RATE_FLOOR_EPS, pref.floor_ttft_ms / UNIT_MILLIS_PER_SECOND
        )
        min_decode_seqs, bound_sf_d = _solve_fixed_point_residency(
            bound_in,
            target.concurrency,
            replica_batch_cap,
            max(1, target.decode_instances * dec.parallel.dp),
            min(capacity_rate_bound, rate_p_floor),
        )
    xfer_floor_ms = xfer_floor_s * UNIT_MILLIS_PER_SECOND
    return _DisaggPhysicsBounds(
        capacity_rate_bound=capacity_rate_bound,
        floor_tput=floor_tput,
        floor_out_chip=floor_out_chip,
        floor_out_slice=floor_out_slice,
        request_rate_limit=request_rate_limit,
        min_decode_seqs=min_decode_seqs,
        bound_sf_d=bound_sf_d,
        bound_tpot_ms=(bound_sf_d.hard_floor_s * UNIT_MILLIS_PER_SECOND)
        / eval_context.effective_accept_len,
        envelope_tpot_ms=(bound_sf_d.envelope_floor_s * UNIT_MILLIS_PER_SECOND)
        / eval_context.effective_accept_len,
        bound_ttft_ms=pref.floor_ttft_ms + xfer_floor_ms,
        envelope_ttft_ms=pref.envelope_ttft_ms + xfer_floor_ms,
    )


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
                pp_layer_partition=pref.pp_part,
                kv_offload_gb=eval_context.scenario.kv_offload_gb,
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
                physical_batch_cap=dec.physical_batch_cap,
                pp_layer_partition=dec.pp_part_opt,
                kv_offload_gb=eval_context.scenario.kv_offload_gb,
            )
        )
        caches.dec_pool[d_pool_key] = d_pool
    return p_pool, d_pool


@dataclass(frozen=True, slots=True)
class _DisaggEstimate:
    """Modeled estimate latencies, rates, and KV fit state for one disagg pair."""

    resident_batch: int
    hbm_bd: HbmBreakdown
    cap_tok_int: int | None
    eff_hit_prefill: float
    eff_hit_decode: float
    decode_agg: _DecodeBucketAggregate
    est_ttft_d_ms: float
    est_tpot_ms: float
    interactivity: float
    out_tput: float
    tot_tput: float
    coupled_rate: float


def _evaluate_disagg_estimate(
    eval_context: _SolveContext,
    pair: tuple[_DisaggDecodeState, _PrefillOption],
    target: _DisaggRatioTarget,
    caches: _DisaggPairCaches,
    *,
    with_floor: bool = True,
) -> _DisaggEstimate | None:
    """Compute modeled latencies, rates, and decode occupancy for a disagg pair."""
    dec, pref = pair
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
    working_set_prefill = max(
        1,
        math.ceil(
            target.concurrency / max(1, target.prefill_instances * pref.parallel.dp)
        ),
    )
    eff_hit_prefill, prefill_ttft_eff_ms, rate_p_eff = _cached_prefill_kv_eval(
        eval_context, pref, working_set_prefill, caches
    )
    cap_tok_int, eff_hit_decode, pcie_d_s, decode_agg = _eval_decode_offload_timing(
        eval_context,
        dec,
        (active_c_int, resident_batch, total_dec_replicas, working_set_decode),
        caches=caches,
        disagg_opts=(with_floor, pref, target),
    )
    pcie_d_ms = pcie_d_s * UNIT_MILLIS_PER_SECOND
    ttft_eff_ms = prefill_ttft_eff_ms + pcie_d_ms
    shared_tok = round(eff_hit_decode * eval_context.scenario.isl)
    batch_stats = _DisaggBatchStats(
        resident_batch,
        ttft_eff_ms,
        rate_p_eff,
        eff_hit_decode,
    )
    (
        est_ttft_d_ms,
        est_tpot_ms,
        interactivity,
        out_tput,
        tot_tput,
        coupled_rate,
        rate_d_cap,
    ) = _compute_disagg_metrics(
        eval_context, (pref, dec), target, batch_stats, decode_agg
    )
    # One Little's-law decode occupancy pass whenever the coupled rate leaves
    # decode below its own cap, whichever side (prefill or clients) binds.
    dec_steps_per_req = _decode_steps_per_req(
        eval_context.scenario.osl, eval_context.effective_accept_len
    )
    if dec_steps_per_req > 0.0 and coupled_rate < rate_d_cap:
        pcie_occ_denom = 1.0 - (coupled_rate * pcie_d_s) / float(
            max(1, total_dec_replicas)
        )
        if pcie_occ_denom > 0.0:
            c_occ_raw = math.ceil(
                coupled_rate
                * dec_steps_per_req
                * decode_agg.decode_serial_s
                / pcie_occ_denom
            )
            c_occ = max(1, min(active_c_int, c_occ_raw))
        else:
            c_occ = active_c_int
        if c_occ < decode_agg.c_served_int:
            decode_agg = _eval_decode_bucket_aggregate(
                eval_context,
                dec,
                (c_occ, resident_batch, total_dec_replicas, shared_tok),
                caches=caches,
                with_floor=with_floor,
                pcie_d_s=pcie_d_s,
            )
            (
                est_ttft_d_ms,
                est_tpot_ms,
                interactivity,
                out_tput,
                tot_tput,
                coupled_rate,
                _,
            ) = _compute_disagg_metrics(
                eval_context, (pref, dec), target, batch_stats, decode_agg
            )
    return _DisaggEstimate(
        resident_batch=resident_batch,
        hbm_bd=hbm_bd,
        cap_tok_int=cap_tok_int,
        eff_hit_prefill=eff_hit_prefill,
        eff_hit_decode=eff_hit_decode,
        decode_agg=decode_agg,
        est_ttft_d_ms=est_ttft_d_ms,
        est_tpot_ms=est_tpot_ms,
        interactivity=interactivity,
        out_tput=out_tput,
        tot_tput=tot_tput,
        coupled_rate=coupled_rate,
    )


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
    estimate = _evaluate_disagg_estimate(eval_context, (dec, pref), target, caches)
    if estimate is None:
        return None
    resident_batch = estimate.resident_batch
    hbm_bd = estimate.hbm_bd
    cap_tok_int = estimate.cap_tok_int
    eff_hit_prefill = estimate.eff_hit_prefill
    eff_hit_decode = estimate.eff_hit_decode
    decode_agg = estimate.decode_agg
    est_ttft_d_ms = estimate.est_ttft_d_ms
    est_tpot_ms = estimate.est_tpot_ms
    interactivity = estimate.interactivity
    out_tput = estimate.out_tput
    tot_tput = estimate.tot_tput
    coupled_rate = estimate.coupled_rate
    decode_binding = decode_agg.binding
    d_bounds = _evaluate_disagg_physics_bounds(eval_context, dec, pref, target)
    bound_ttft_val = d_bounds.bound_ttft_ms
    envelope_ttft_val = d_bounds.envelope_ttft_ms
    bound_tpot_val = d_bounds.bound_tpot_ms
    envelope_tpot_val = d_bounds.envelope_tpot_ms
    use_env = eval_context.activation_model.prunes_on_envelope
    verdict = _resolve_slo_verdict(
        eval_context.scenario,
        est_ttft_d_ms,
        est_tpot_ms,
        envelope_ttft_val if use_env else bound_ttft_val,
        envelope_tpot_val if use_env else bound_tpot_val,
    )
    verdict = _apply_capacity_ceiling_verdict(
        eval_context.scenario,
        verdict,
        concurrency=target.concurrency,
        pool_capacity_req_s=d_bounds.capacity_rate_bound,
    )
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
        slo_met=verdict == SLO_VERDICT_ESTIMATE_MEETS,
        bound_tpot_ms=bound_tpot_val,
        bound_ttft_ms=bound_ttft_val,
        slo_verdict=verdict,
        decode_floor=_floor_times(d_bounds.bound_sf_d),
        kv_cache_capacity_tokens=cap_tok_int,
        effective_prefix_hit_rate=eff_hit_prefill,
        decode_effective_prefix_hit_rate=eff_hit_decode,
        min_decode_seqs=d_bounds.min_decode_seqs,
        floor_throughput_per_chip=d_bounds.floor_tput,
        floor_output_throughput_per_chip=d_bounds.floor_out_chip,
        floor_output_throughput_per_slice=d_bounds.floor_out_slice,
        floor_request_rate_qps=d_bounds.request_rate_limit,
        envelope_tpot_ms=envelope_tpot_val,
        envelope_ttft_ms=envelope_ttft_val,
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
    caches: _DisaggPairCaches | None = None,
) -> list[ParetoPoint]:
    """Evaluate Cartesian disaggregated P/D candidate pairs when requested."""
    if eval_context.mode not in ("auto", "disagg") or not prefill_options:
        return []
    candidates: list[ParetoPoint] = []
    pair_caches = caches if caches is not None else _DisaggPairCaches()
    for dec_state in decode_states:
        for concurrency in eval_context.scenario.concurrencies:
            for pref in prefill_options:
                candidates.extend(
                    _search_disagg_instance_ratios(
                        eval_context, dec_state, pref, concurrency, pair_caches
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
    _validate_hbm_reserve_gb(opts.hbm_reserve_gb)
    _validate_hbm_utilization(opts.hbm_utilization, opts.hbm_reserve_gb)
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
    spec_k: int = 0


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
    if scenario.prefill_draft and ctx.spec_k <= 0:
        warnings.append(
            "PREFILL_DRAFT_NO_SPEC: --prefill-draft has no effect when speculative "
            "decoding is disabled (spec_k=0; pass --accept-len > 1)"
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


def _pinned_pair_chips(
    opts: SolveOptions,
    topo_map: Mapping[str, SliceTopology],
) -> int | None:
    """Return pinned disaggregated chip total when complete pins are present."""
    if (
        opts.pd_ratio is None
        or opts.prefill_topology is None
        or opts.decode_topology is None
        or opts.prefill_topology not in topo_map
        or opts.decode_topology not in topo_map
    ):
        return None
    prefill_instances, decode_instances = opts.pd_ratio
    return (
        prefill_instances * topo_map[opts.prefill_topology].num_chips
        + decode_instances * topo_map[opts.decode_topology].num_chips
    )


def _resolve_budget_max_chips(
    opts: SolveOptions,
    *,
    chip: ChipSpec,
) -> int | None:
    """Resolve effective max_chips from explicit budget and complete disagg pins."""
    topo_map = (
        {topology_item.name: topology_item for topology_item in opts.topologies}
        if opts.topologies is not None
        else topologies_for_chip(chip)
    )
    pinned_chips = _pinned_pair_chips(opts, topo_map)
    if pinned_chips is None:
        return opts.max_chips
    if opts.max_chips is not None and opts.max_chips != pinned_chips:
        pd_ratio = opts.pd_ratio
        prefill_instances, decode_instances = (
            pd_ratio if pd_ratio is not None else (0, 0)
        )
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
                sum(
                    len(_candidate_residual_parallels(eval_context.geometry, par))
                    for par in _candidate_prefill_parallels(
                        eval_context.geometry, topology
                    )
                )
                * conc_count
            )
        if (
            eval_context.decode_topology is None
            or topology.name == eval_context.decode_topology
        ):
            pool_total += (
                sum(
                    len(_candidate_residual_parallels(eval_context.geometry, par))
                    for par in _candidate_decode_parallels(
                        eval_context.geometry, topology
                    )
                )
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
    """Evaluate all physics-legal layouts, mark Pareto members, and order per pool.

    Uneven ``pp_layer_partition`` schedules are modeled analytically here; runtime
    ``VLLM_PP_LAYER_PARTITION`` launch env generation is not emitted.
    """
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
    spec_k = resolve_spec_k(geometry, scenario)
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
        shared_prefix_tokens=shared_prefix_tokens(scenario),
        collective_latency_s=eff_opts.collective_latency_s,
        sort_by=eff_opts.sort_by,
        prefill_topology=eff_opts.prefill_topology,
        decode_topology=eff_opts.decode_topology,
        pd_ratio=eff_opts.pd_ratio,
        activation_model=eff_opts.activation_model,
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
    disagg_pair_caches = _DisaggPairCaches()
    disagg_candidates = (
        _evaluate_disaggregated_candidates(
            eval_context, decode_states, prefill_options, disagg_pair_caches
        )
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
            spec_k=spec_k,
        ),
    )
    meets_cands = [
        point
        for point in ordered_candidates
        if point.slo_verdict == SLO_VERDICT_ESTIMATE_MEETS
    ]
    not_ruled_cands = [
        point
        for point in ordered_candidates
        if point.slo_verdict != SLO_VERDICT_RULED_OUT
    ]
    rec_pool = meets_cands or not_ruled_cands
    recommended = (
        min(
            rec_pool,
            key=lambda point: candidate_sort_key(point, eff_opts.sort_by),
        )
        if rec_pool
        else None
    )
    warn_list = list(warnings)
    if recommended is not None and recommended.slo_verdict == SLO_VERDICT_UNDECIDED:
        warn_list.append(UNDECIDED_SLO_WARNING)
    warnings = tuple(warn_list)
    pairs_evaluated = not (eff_opts.mode == "disagg" and not should_eval_pairs)
    if pairs_evaluated:
        not_ruled_out_count = sum(
            1 for point in all_candidates if point.slo_verdict != SLO_VERDICT_RULED_OUT
        )
        env_feasible_count = sum(
            1
            for point in all_candidates
            if point.slo_verdict != SLO_VERDICT_RULED_OUT
            and _within_slo_bounds(
                scenario, point.envelope_ttft_ms, point.envelope_tpot_ms
            )
        )
        search_stats = SearchStats(
            enumerated=eval_context.enumerated,
            hbm_fit=eval_context.hbm_fit,
            slo_met=sum(1 for point in all_candidates if point.slo_met),
            frontier=len(frontier),
            core_grid=max(core_grid, eval_context.enumerated),
            not_ruled_out=not_ruled_out_count,
            envelope_feasible=env_feasible_count,
            pairs_evaluated=True,
        )
    else:
        pool_records = (*prefill_pools, *decode_pools)
        pool_not_ruled_out = sum(
            1 for record in pool_records if _pool_record_not_ruled_out(scenario, record)
        )
        search_stats = SearchStats(
            enumerated=eval_context.enumerated,
            hbm_fit=len(pool_records),
            slo_met=sum(1 for record in pool_records if record.slo_met),
            frontier=sum(1 for record in pool_records if record.is_pareto),
            core_grid=max(core_grid, eval_context.enumerated),
            not_ruled_out=pool_not_ruled_out,
            envelope_feasible=pool_not_ruled_out,
            pairs_evaluated=False,
        )
    budget_val = eff_max_chips if eff_max_chips is not None else 0
    budget_source = (
        "flag"
        if opts.max_chips is not None
        else ("pins" if eff_max_chips is not None else "max_instances")
    )
    pruned_sweep = (
        prune_sweep_candidates(geometry, dtypes, chip, scenario, ordered_candidates)
        if eff_opts.compute_crossovers
        else ()
    )
    base_plan = ServingPlan(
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
        spec_tokens=scenario.spec_tokens or 0,
        mtp_layers=geometry.mtp_layers,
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
        activation_model=eff_opts.activation_model,
        ruled_out_candidates=tuple(
            point
            for point in all_candidates
            if point.slo_verdict == SLO_VERDICT_RULED_OUT
        ),
        sweep_candidates=pruned_sweep,
        draft_config_source=eff_opts.draft_config_source,
    )
    if not eff_opts.compute_crossovers:
        return base_plan
    sweep_topos = (
        eff_opts.topologies
        if eff_opts.topologies is not None
        else topologies_for_chip(chip)
    )
    # Share per-solve caches inside solve_serving_plan lifetime for id()-keyed entries.
    win_range, cross_rate = sweep_prefix_hit_crossovers(
        geometry,
        dtypes,
        chip,
        base_plan,
        topologies=sweep_topos,
        _base_context=eval_context,
        _pair_caches=disagg_pair_caches,
    )
    if win_range is None:
        cross_rate = None
    return replace(
        base_plan,
        winner_prefix_hit_range=win_range,
        prefix_hit_crossover_rate=cross_rate,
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


def _resolve_rejection_budget_chips(
    options: SolveOptions,
    topologies: Sequence[SliceTopology],
) -> int | None:
    """Resolve effective chip budget for rejection checks from pins or max_chips."""
    if options.max_chips is not None:
        return options.max_chips
    topo_map = {topology.name: topology for topology in topologies}
    return _pinned_pair_chips(options, topo_map)


def _explain_mixed_instance_budget(
    layout: Mapping[str, Mapping[str, int]],
    decode_topologies: Sequence[SliceTopology],
    options: SolveOptions,
    *,
    effective_max_chips: int | None,
    concurrencies: Sequence[int] | None = None,
) -> str | None:
    """Return budget rejection reason when explicit Nx mixed instances exceed limits."""
    reason: str | None = None
    if "prefill" in layout or options.mode == "disagg":
        return None
    decode_axes = layout["decode"]
    instances = decode_axes.get("instances")
    if instances is not None and instances > 1:
        max_cap = (
            options.max_instances
            if options.max_instances is not None
            else DEFAULT_MAX_INSTANCES
        )
        needed_cores = (
            decode_axes.get("tp", 1)
            * decode_axes.get("dp", 1)
            * decode_axes.get("pp", 1)
            * decode_axes.get("pcp", 1)
        )
        matching_topos = [t for t in decode_topologies if t.num_cores == needed_cores]
        if concurrencies and instances > max(concurrencies):
            reason = (
                f"requested {instances}x mixed instances exceeds max concurrency "
                f"{max(concurrencies)}"
            )
        elif effective_max_chips is None:
            reason = (
                f"requested {instances}x mixed instances requires max_chips to exceed "
                "1 instance"
            )
        elif instances > max_cap:
            reason = f"requested {instances}x instances exceeds max_instances={max_cap}"
        elif matching_topos and all(
            instances * t.num_chips > effective_max_chips for t in matching_topos
        ):
            reason = (
                f"{instances}x slice footprint exceeds max_chips={effective_max_chips}"
            )
    return reason


def _explain_disagg_instance_budget(
    layout: Mapping[str, Mapping[str, int]],
    min_prefill_chips: int | None,
    min_decode_chips: int | None,
    options: SolveOptions,
    *,
    effective_max_chips: int | None,
) -> str | None:
    """Return budget or pin mismatch reason for disaggregated instance counts."""
    req_prefill_inst = layout["prefill"].get("instances")
    req_decode_inst = layout["decode"].get("instances")
    max_cap: int | None = (
        options.max_instances
        if options.max_instances is not None
        else (None if options.pd_ratio is not None else DEFAULT_MAX_INSTANCES)
    )
    p_req = req_prefill_inst or 1
    d_req = req_decode_inst or 1
    reason: str | None = None
    if options.pd_ratio is not None and (
        (req_prefill_inst is not None and req_prefill_inst != options.pd_ratio[0])
        or (req_decode_inst is not None and req_decode_inst != options.pd_ratio[1])
    ):
        pin_p, pin_d = options.pd_ratio
        reason = (
            f"requested {req_prefill_inst or '?'}P:{req_decode_inst or '?'}D "
            f"conflicts with --pd {pin_p}:{pin_d}"
        )
    elif (
        max_cap is not None
        and req_prefill_inst is not None
        and req_prefill_inst > max_cap
    ):
        reason = (
            f"requested {req_prefill_inst}x prefill instances exceeds "
            f"max_instances={max_cap}"
        )
    elif (
        max_cap is not None
        and req_decode_inst is not None
        and req_decode_inst > max_cap
    ):
        reason = (
            f"requested {req_decode_inst}x decode instances exceeds "
            f"max_instances={max_cap}"
        )
    elif max_cap is not None and p_req + d_req > max_cap:
        reason = (
            f"disaggregated layout needs at least {p_req + d_req} instances "
            f"({p_req}P+{d_req}D), exceeding max_instances={max_cap}"
        )
    elif (
        effective_max_chips is not None
        and min_decode_chips is not None
        and min_prefill_chips is not None
    ):
        p_cnt, d_cnt = (
            options.pd_ratio if options.pd_ratio is not None else (p_req, d_req)
        )
        needed_chips = p_cnt * min_prefill_chips + d_cnt * min_decode_chips
        if needed_chips > effective_max_chips:
            if options.pd_ratio is not None:
                reason = (
                    f"disaggregated layout with --pd {p_cnt}:{d_cnt} "
                    f"needs at least {needed_chips} chips, exceeding "
                    f"max_chips={effective_max_chips}"
                )
            else:
                reason = (
                    "disaggregated layout needs at least "
                    f"{needed_chips} chips ({p_cnt}P+{d_cnt}D), "
                    f"exceeding max_chips={effective_max_chips}"
                )
    return reason


def _explain_one_ref_topology(
    role_label: str,
    axes: Mapping[str, int],
    topo_name: str,
    topo_lookup: tuple[
        Mapping[str, SliceTopology],
        Mapping[str, SliceTopology],
        int | None,
        str | None,
    ],
) -> str | None:
    """Return rejection reason for one reference pool topology name, or None."""
    searched_by_name, all_by_name, effective_max_chips, pinned_topo = topo_lookup
    if pinned_topo is not None and pinned_topo != topo_name:
        return (
            f"{role_label} topology {topo_name} conflicts with pinned "
            f"--{role_label}-topology {pinned_topo}"
        )
    ref_topo = searched_by_name.get(topo_name)
    if ref_topo is None:
        catalog_topo = all_by_name.get(topo_name)
        if catalog_topo is None:
            return f"{role_label} topology {topo_name!r} is not in the chip topologies"
        if (
            effective_max_chips is not None
            and catalog_topo.num_chips > effective_max_chips
        ):
            return (
                f"{role_label} topology {topo_name} ({catalog_topo.num_chips} chips) "
                f"exceeds chip budget max_chips={effective_max_chips}"
            )
        return f"{role_label} topology {topo_name!r} is not in the searched topologies"
    needed_cores = (
        axes.get("tp", 1) * axes.get("dp", 1) * axes.get("pp", 1) * axes.get("pcp", 1)
    )
    if needed_cores != ref_topo.num_cores:
        return (
            f"{role_label} layout needs {needed_cores} cores, which does not match "
            f"topology {topo_name} ({ref_topo.num_cores} cores)"
        )
    return None


def explain_layout_topology_rejection(
    layout: Mapping[str, Mapping[str, int]],
    ref_topos: Mapping[str, str | None],
    topologies: Sequence[SliceTopology],
    opts: SolveOptions | None = None,
    *,
    chip: ChipSpec | None = None,
) -> str | None:
    """Return topology budget, pin, or core-count rejection for named ref topologies."""
    if not ref_topos:
        return None
    options = opts or SolveOptions()
    mode_reason = _explain_mode_rejection(layout, options.mode)
    if mode_reason is not None:
        return mode_reason
    searched_by_name = {topology.name: topology for topology in topologies}
    all_topologies: Sequence[SliceTopology] = (
        options.topologies
        if options.topologies is not None
        else (
            tuple(topologies_for_chip(chip).values())
            if chip is not None
            else topologies
        )
    )
    all_by_name = {topology.name: topology for topology in all_topologies}
    effective_max_chips = _resolve_rejection_budget_chips(options, topologies)
    for role_label in ("decode", "prefill"):
        topo_name = ref_topos.get(role_label)
        if topo_name is None or role_label not in layout:
            continue
        pinned_topo = (
            options.prefill_topology
            if role_label == "prefill"
            else options.decode_topology
        )
        reason = _explain_one_ref_topology(
            role_label,
            layout[role_label],
            topo_name,
            (searched_by_name, all_by_name, effective_max_chips, pinned_topo),
        )
        if reason is not None:
            return reason
    return None


def explain_layout_rejection(
    geometry: ModelGeometry,
    layout: Mapping[str, Mapping[str, int]],
    topologies: Sequence[SliceTopology],
    opts: SolveOptions | None = None,
    *,
    concurrencies: Sequence[int] | None = None,
) -> str:
    """Name the first physical rule that leaves a reference layout absent."""
    options = opts or SolveOptions()
    effective_max_chips = _resolve_rejection_budget_chips(options, topologies)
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
    min_decode_chips = _min_matching_chips(layout["decode"], decode_topologies)
    instance_reason = _explain_mixed_instance_budget(
        layout,
        decode_topologies,
        options,
        effective_max_chips=effective_max_chips,
        concurrencies=concurrencies,
    )
    if instance_reason is not None:
        return instance_reason
    if "prefill" in layout:
        prefill_reason = _explain_pool_rejection(
            geometry, layout, prefill_topologies, "prefill", options
        )
        if prefill_reason is not None:
            return prefill_reason
        if options.max_instances is not None:
            if options.pd_ratio is not None:
                prefill_inst, decode_inst = options.pd_ratio
                if prefill_inst + decode_inst > options.max_instances:
                    return (
                        f"disaggregated layout with --pd {prefill_inst}:{decode_inst} "
                        f"needs {prefill_inst + decode_inst} instances, exceeding "
                        f"max_instances={options.max_instances}"
                    )
            elif options.max_instances < MIN_DISAGG_INSTANCES:
                return (
                    "disaggregated layout needs at least "
                    f"{MIN_DISAGG_INSTANCES} instances (1P+1D), exceeding "
                    f"max_instances={options.max_instances}"
                )
        min_prefill_chips = _min_matching_chips(layout["prefill"], prefill_topologies)
        disagg_budget_reason = _explain_disagg_instance_budget(
            layout,
            min_prefill_chips,
            min_decode_chips,
            options,
            effective_max_chips=effective_max_chips,
        )
        if disagg_budget_reason is not None:
            return disagg_budget_reason
        if not options.include_pairs and options.pd_ratio is None:
            return (
                "disaggregated pair candidates are off by default; "
                "pass --pairs or --pd to evaluate pairs"
            )
    elif (
        effective_max_chips is not None
        and min_decode_chips is not None
        and min_decode_chips > effective_max_chips
    ):
        return (
            f"decode layout needs at least {min_decode_chips} chips, "
            f"exceeding max_chips={effective_max_chips}"
        )
    return (
        "enumerated, but no searched point with this layout passed the "
        "memory fit, the chip budget, and the latency targets"
    )


class _ApplyCapacityCeilingFn(Protocol):
    """Protocol for applying closed-loop capacity-ceiling verdict checks."""

    def __call__(
        self,
        scenario: TrafficScenario,
        verdict: SloVerdict,
        *,
        concurrency: int = 0,
        pool_capacity_req_s: float | None = None,
    ) -> SloVerdict:
        """Rule out closed-loop workloads exceeding pool capacity ceiling."""


def _bridge_prefill_chunk_timing(
    eval_context: _SolveContext,
    layout: tuple[SliceTopology, Parallel],
    hit_rate: float,
    *,
    chunk_cap: int | None = None,
    pp_part: tuple[int, ...] | None = None,
) -> _PrefillTiming:
    """Bridge adapter unpacking layout for ``_prefill_chunk_timing``."""
    topology, parallel = layout
    return _prefill_chunk_timing(
        eval_context,
        topology,
        parallel,
        hit_rate,
        chunk_cap=chunk_cap,
        pp_part=pp_part,
    )


def _bridge_eval_pp_step_serial(
    eval_context: _SolveContext,
    layout: tuple[SliceTopology, Parallel],
    base_shape: StepShape,
    local_batch: int,
    *,
    pp_part: tuple[int, ...] | None = None,
) -> tuple[float, str]:
    """Bridge adapter unpacking layout for ``_eval_pp_step_serial``."""
    topology, parallel = layout
    return _eval_pp_step_serial(
        eval_context,
        topology,
        parallel,
        base_shape,
        local_batch,
        pp_part=pp_part,
    )


class _EvaluateDisaggEstimateFn(Protocol):
    """Protocol for evaluating modeled disaggregated latency and rate."""

    def __call__(
        self,
        eval_context: _SolveContext,
        pair: tuple[_DisaggDecodeState, _PrefillOption],
        target: _DisaggRatioTarget,
        caches: _DisaggPairCaches,
        *,
        with_floor: bool = True,
    ) -> _DisaggEstimate | None:
        """Compute modeled latencies, rates, and decode occupancy."""


class _EvalPpDecodeCycleFn(Protocol):
    """Protocol for evaluating PP-aware decode step cycle latency."""

    def __call__(
        self,
        eval_context: _SolveContext,
        query: _PpDecodeQuery,
        *,
        need_hard_floor: bool = False,
    ) -> tuple[float, float, str]:
        """Return (serial_cycle_s, hard_cycle_s, binding) across PP stages."""


class _PrefillChunkTimingFn(Protocol):
    """Protocol for PP-aware chunked prefill timing evaluation."""

    def __call__(
        self,
        eval_context: _SolveContext,
        layout: tuple[SliceTopology, Parallel],
        hit_rate: float,
        *,
        chunk_cap: int | None = None,
        pp_part: tuple[int, ...] | None = None,
    ) -> _PrefillTiming:
        """Evaluate chunked prefill timing across pipeline stages."""


class _EvalPpStepSerialFn(Protocol):
    """Protocol for PP-aware step serial cycle evaluation."""

    def __call__(
        self,
        eval_context: _SolveContext,
        layout: tuple[SliceTopology, Parallel],
        base_shape: StepShape,
        local_batch: int,
        *,
        pp_part: tuple[int, ...] | None = None,
    ) -> tuple[float, str]:
        """Return (serial_cycle_s, binding) for a batched step shape."""


def _mixed_output_throughput_upper_bound(
    eval_context: _SolveContext,
    topology: SliceTopology,
    parallel: Parallel,
    conc_and_inst: tuple[int, int],
    phys_batch_cap: int,
) -> float:
    """Return sound pure-work and concurrency upper bound on mixed out_tput.

    Args:
        eval_context: Solver evaluation context for the target hit rate.
        topology: Slice topology.
        parallel: Candidate parallel layout.
        conc_and_inst: ``(concurrency, instances)`` pair.
        phys_batch_cap: HBM-feasible steady-state physical batch cap.

    Returns:
        Upper bound on ``output_throughput_per_chip`` across EP/PP/spec/offload.
    """
    concurrency, instances = conc_and_inst
    eff_inst = max(1, instances)
    total_chips = eff_inst * topology.num_chips
    bound_in = _context_to_bound_input(eval_context, topology, parallel)
    rate_ub = _mixed_capacity_work_bound(
        bound_in, max(1, phys_batch_cap), instances=eff_inst
    )
    dec_toks = float(_decode_tokens(eval_context.scenario.osl))
    if dec_toks > 0.0:
        dec_b1_s = dec_toks * (
            _eval_pp_bound_decode_cycle(bound_in, 1).hard_floor_s
            / eval_context.effective_accept_len
        )
        think_floor = eval_context.scenario.think_time_s or 0.0
        rate_ub = min(
            rate_ub,
            float(concurrency) / max(_RATE_FLOOR_EPS, dec_b1_s + think_floor),
        )
    return rate_ub * float(eval_context.scenario.osl) / float(total_chips)


class _DecodeCapacityProfileFn(Protocol):
    """Protocol for computing decode HBM capacity profile with optional PP split."""

    def __call__(
        self,
        eval_context: _SolveContext,
        parallel: Parallel,
        *,
        pp_part: tuple[int, ...] | None = None,
    ) -> _DecodeCapacityProfile:
        """Compute decode weights, HBM batch limit, and KV components."""


class _BuildPrefillOptionFn(Protocol):
    """Protocol for building a prefill option with optional PP stage partition."""

    def __call__(
        self,
        eval_context: _SolveContext,
        topology: SliceTopology,
        parallel: Parallel,
        *,
        pp_part: tuple[int, ...] | None = None,
    ) -> _PrefillOption | None:
        """Build one HBM-feasible prefill option."""


@dataclass(frozen=True, slots=True)
class CrossoverSolverBridge:
    """Shared solver primitives exposed to crossover sweeps without cyclic imports."""

    solve_context: type[_SolveContext]
    disagg_pair_caches: type[_DisaggPairCaches]
    mixed_point_bounds: type[_MixedPointBounds]
    disagg_decode_state: type[_DisaggDecodeState]
    disagg_ratio_target: type[_DisaggRatioTarget]
    pp_decode_query: type[_PpDecodeQuery]
    resolve_slo_verdict: Callable[
        [TrafficScenario, float, float, float, float], SloVerdict
    ]
    apply_capacity_ceiling_verdict: _ApplyCapacityCeilingFn
    prefill_stage_step_floor: Callable[
        [_SolveContext, SliceTopology, Parallel, float, tuple[int, ...] | None],
        StepFloor,
    ]
    prefill_chunk_timing: _PrefillChunkTimingFn
    evaluate_mixed_estimate: Callable[
        [_SolveContext, SliceTopology, Parallel, tuple[int, int], _MixedPointBounds],
        _MixedEstimate | None,
    ]
    evaluate_disagg_estimate: _EvaluateDisaggEstimateFn
    eval_pp_decode_cycle: _EvalPpDecodeCycleFn
    eval_pp_step_serial: _EvalPpStepSerialFn
    decode_capacity_profile: _DecodeCapacityProfileFn
    steady_state_batch_cap_phys: Callable[
        [_SolveContext, Parallel, tuple[int, ...] | None], int
    ]
    offload_bytes_per_core: Callable[[float, int], float]
    build_prefill_option: _BuildPrefillOptionFn
    compute_mixed_bounds: Callable[
        [
            _SolveContext,
            SliceTopology,
            Parallel,
            tuple[int, int],
            _MixedPointBounds,
        ],
        _MixedComputedBounds,
    ]
    evaluate_disagg_physics_bounds: Callable[
        [_SolveContext, _DisaggDecodeState, _PrefillOption, _DisaggRatioTarget],
        _DisaggPhysicsBounds,
    ]
    mixed_output_throughput_upper_bound: Callable[
        [_SolveContext, SliceTopology, Parallel, tuple[int, int], int], float
    ]
    decode_steps_per_req: Callable[[int, float], float]
    cached_disagg_kv_xfer_s: Callable[[_SolveContext, tuple[int, int], int], float]
    dcn_pool_capacity_rate: Callable[
        [SliceTopology, SliceTopology, int, int, float], float
    ]
    disagg_replica_chips: Callable[[SliceTopology, Parallel, int], int]
    prefill_unit_capacity_rate: Callable[[_SolveContext, _PrefillOption], float]
    cached_eval_pp_decode_cycle: Callable[
        [
            _SolveContext,
            _DisaggDecodeState,
            int,
            int | None,
            _DisaggPairCaches | None,
        ],
        tuple[float, str],
    ]
    cached_prefill_kv_eval: Callable[
        [_SolveContext, _PrefillOption, int, _DisaggPairCaches],
        tuple[float, float, float],
    ]


CROSSOVER_BRIDGE = CrossoverSolverBridge(
    solve_context=_SolveContext,
    disagg_pair_caches=_DisaggPairCaches,
    mixed_point_bounds=_MixedPointBounds,
    disagg_decode_state=_DisaggDecodeState,
    disagg_ratio_target=_DisaggRatioTarget,
    pp_decode_query=_PpDecodeQuery,
    resolve_slo_verdict=_resolve_slo_verdict,
    apply_capacity_ceiling_verdict=_apply_capacity_ceiling_verdict,
    prefill_stage_step_floor=_prefill_stage_step_floor,
    prefill_chunk_timing=_bridge_prefill_chunk_timing,
    evaluate_mixed_estimate=_evaluate_mixed_estimate,
    evaluate_disagg_estimate=_evaluate_disagg_estimate,
    eval_pp_decode_cycle=_eval_pp_decode_cycle,
    eval_pp_step_serial=_bridge_eval_pp_step_serial,
    decode_capacity_profile=_decode_capacity_profile,
    steady_state_batch_cap_phys=_steady_state_batch_cap_phys,
    offload_bytes_per_core=_offload_bytes_per_core,
    build_prefill_option=_build_prefill_option,
    compute_mixed_bounds=_compute_mixed_bounds,
    evaluate_disagg_physics_bounds=_evaluate_disagg_physics_bounds,
    mixed_output_throughput_upper_bound=_mixed_output_throughput_upper_bound,
    decode_steps_per_req=_decode_steps_per_req,
    cached_disagg_kv_xfer_s=_cached_disagg_kv_xfer_s,
    dcn_pool_capacity_rate=_dcn_pool_capacity_rate,
    disagg_replica_chips=_disagg_replica_chips,
    prefill_unit_capacity_rate=_prefill_unit_capacity_rate,
    cached_eval_pp_decode_cycle=_cached_eval_pp_decode_cycle,
    cached_prefill_kv_eval=_cached_prefill_kv_eval,
)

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
"""Hard and serial step floors for decode, prefill, mixed, and speculative cycles."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, TypedDict, Unpack

from .collectives import (
    Collective,
    CollectiveConfig,
    CutPlacementOptions,
    LinkCutLoad,
    _expand_mask_bytes,
    _has_finite_ici,
    _mask_lane_sum,
    _parent_axis_lanes,
    _valid_submesh_factorizations,
    collective_axis_cut_bytes,
    collective_cut_bound_s,
    collective_ici_hops,
    eval_link_subset_bound_s,
    make,
    min_collective_cut_bound_s,
    outer_submesh_for_group,
    submesh_for_group,
    torus_collective_s,
)
from .constants import (
    BF16_BYTES,
    DRAFT_PROJECTION_HIDDEN_VECTORS,
    STEP_FLOOR_CACHE_MAXSIZE,
    STRUCT_COLL_CACHE_MAXSIZE,
    UNIT_COLL_CACHE_MAXSIZE,
    VECTOR_MAX_ELEMENTS_PER_WORD,
    VECTOR_TO_BF16_RATIO_BRACKET,
)
from .geometry import (
    ExecutionMode,
    HostTableResidency,
    balanced_pp_stage_ranges,
    draft_layer_geometry,
    slice_geometry_layers,
)
from .modules import (
    _CED_HIT_TOL,
    Dtypes,
    ModuleCost,
    Parallel,
    StepShape,
    _ced_replay_shape,
    _MatmulBuckets,
    _route_matmul_flops,
    activation_wire_bytes,
    draft_kv_dtypes,
    draft_parallel_for_geometry,
    pass_costs,
    resolve_mtp_dtypes,
    routed_moe_min_unpack_vector_flops,
)
from .occupancy import ExpertActivationModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from .chips import ChipSpec, SliceTopology
    from .collectives import Kind
    from .geometry import ModelGeometry

type _CollKey = tuple[str, str, float, int, float, float, int]
type _SigItem = tuple[str, Kind, int, int, float, int]
type _UniformGroupPlan = tuple[
    tuple[tuple[int, float], ...], tuple[tuple[int, LinkCutLoad], ...]
]
type _MixedGroupPlan = tuple[
    int, tuple[tuple[int, float, tuple[tuple[int, LinkCutLoad], ...]], ...]
]


@dataclass(frozen=True, slots=True)
class FloorOptions:
    """Optional dtype, latency, topology, and activation parameters for step_floor."""

    dtypes: Dtypes = field(default_factory=Dtypes)
    collective_latency_s: float = 0.0
    topology: SliceTopology | None = None
    activation_model: ExpertActivationModel = field(
        default_factory=ExpertActivationModel
    )


@dataclass(frozen=True, slots=True)
class UnpaddedFloorOptions:
    """Optional dtype, topology, and spec options for unpadded strict ceilings."""

    dtypes: Dtypes = field(default_factory=Dtypes)
    topology: SliceTopology | None = None
    spec_k: int = 0
    zero_weights: bool = False
    include_embed: bool = True
    include_lm_head: bool = True


@dataclass(frozen=True, slots=True)
class SpecShape:
    """Batch, context window, and speculative lookahead length for spec_cycle_floor."""

    batch: int
    context: int = 0
    spec_k: int = 0
    shared_prefix_tokens: int = 0
    execution: ExecutionMode = "full"
    host_table_residency: HostTableResidency = "auto"


@dataclass(frozen=True, slots=True)
class StepFloor:
    """Resource times, physical lower bound, and serial estimate for one step."""

    modules: tuple[ModuleCost, ...]
    hbm_s: float
    matmul_s: float
    vector_s: float
    ici_s: float
    chain_s: float
    hard_floor_s: float
    serial_estimate_s: float
    binding: str
    hbm_bound_s: float = 0.0
    matmul_bound_s: float = 0.0
    vector_bound_s: float = 0.0
    coll_bound_s: float = 0.0
    latency_assumed_s: float = 0.0
    envelope_floor_s: float = 0.0
    link_load: LinkCutLoad = field(default_factory=LinkCutLoad)
    pcie_s: float = 0.0

    @property
    def resource_bound_s(self) -> float:
        """Maximum time across HBM, matmul, vector, collective, and PCIe bounds."""
        return max(
            self.hbm_bound_s,
            self.matmul_bound_s,
            self.vector_bound_s,
            self.coll_bound_s,
            self.pcie_s,
        )


@lru_cache(maxsize=UNIT_COLL_CACHE_MAXSIZE)
def _unit_coll_times(
    collective: Collective,
    topology: SliceTopology | None,
    ranks_and_conc: tuple[int, int],
    c_axes: tuple[int, int, int, int] | None,
    chip: ChipSpec,
) -> tuple[float, float, int]:
    """Compute assumed hop latency, analytic torus duration, and ICI hop count."""
    ranks_per_chip, concurrent_groups_per_chip = ranks_and_conc
    has_finite_ici = chip.ici_bw > 0.0 and math.isfinite(chip.ici_bw)
    unit_hop_lat_s = (
        chip.ici_hop_latency_s
        if (
            has_finite_ici
            and chip.ici_hop_latency_s > 0.0
            and math.isfinite(chip.ici_hop_latency_s)
        )
        else 0.0
    )
    c_hops = collective_ici_hops(collective, topology, ranks_per_chip, c_axes)
    hop_s = c_hops * unit_hop_lat_s
    submesh = submesh_for_group(collective.group, topology, ranks_per_chip, c_axes)
    anal_s = torus_collective_s(
        collective.kind,
        collective.payload,
        submesh,
        chip,
        topology,
        concurrent_groups_per_chip=concurrent_groups_per_chip,
    )
    return (hop_s, anal_s, c_hops)


def _collective_partition_key_for_group(
    coll_name: str,
    coll_group: int,
    parallel: Parallel | None,
) -> str:
    """Return canonical parallel-partition identity from collective name and group."""
    if parallel is None:
        return ""
    key = ""
    if coll_name == "pp_p2p":
        key = "pp"
    elif coll_name.startswith("pcp_"):
        key = "pcp"
    elif coll_name.startswith(("dcp_", "kv_")):
        key = "dcp"
    elif coll_name.startswith(("dispatch_", "combine_")) or coll_name == "ep_a2a":
        key = "ep"
    elif coll_group == parallel.tp and parallel.tp > 1:
        key = "tp"
    else:
        key = f"g{coll_group}"
    return key


def _collective_partition_key(
    collective: Collective,
    parallel: Parallel | None,
) -> str:
    """Return canonical parallel-partition identity for bisection accounting."""
    return _collective_partition_key_for_group(
        collective.name, collective.group, parallel
    )


def _vertex_only_push_load(
    collective: Collective,
    chip: ChipSpec,
    topology: SliceTopology | None,
) -> LinkCutLoad:
    """Return vertex-only off-chip pigeonhole push load with zero bisection."""
    payload = collective.payload
    if payload <= 0.0 or not _has_finite_ici(chip):
        return LinkCutLoad()
    if topology is not None:
        ax, ay, az = topology.chip_axes
        mask = (1 if ax > 1 else 0) | (2 if ay > 1 else 0) | (4 if az > 1 else 0)
        if mask == 0:
            return LinkCutLoad()
        lanes = _mask_lane_sum(_parent_axis_lanes(topology), mask)
    else:
        mask = 1
        lanes = 1.0
    if lanes <= 0.0:
        return LinkCutLoad()
    return LinkCutLoad(
        d2d_bytes=0.0,
        vertex_mask_bytes=_expand_mask_bytes(mask, payload),
        edge_mask_bytes=_expand_mask_bytes(mask, payload),
        partition_axis_bisect=(),
        isolated_cut_s=payload / (lanes * chip.ici_link_bw),
    )


def _pool_core_count(parallel: Parallel | None, fallback_group: int) -> int:
    """Return total active cores in the parallel pool (including EP)."""
    if parallel is None:
        return max(1, fallback_group)
    return max(
        1,
        parallel.tp * parallel.dp * parallel.pp * parallel.pcp,
        parallel.ep * parallel.pp,
    )


def _pp_inner_ranks(
    parallel: Parallel,
    topology: SliceTopology | None,
) -> int:
    """Return per-stage inner rank count for pipeline stage-boundary P2P."""
    inner = max(1, parallel.tp * parallel.dp * max(1, parallel.pcp))
    if topology is not None and parallel.pp > 0:
        inner = min(inner, max(1, topology.num_cores // parallel.pp))
    return max(1, inner)


def _pp_concurrent_groups_per_chip(
    parallel: Parallel,
    pp_intra_ranks: int,
    ranks_per_chip: int,
    *,
    off_chip: bool,
) -> int:
    """Return distinct PP activation streams crossing off-chip links per chip."""
    if not off_chip:
        return 1
    # pp_p2p carries the full activation tensor; sibling TP ranks on one chip
    # hold the same activation, while independent DP/PCP ranks carry distinct
    # batches or sequence chunks.
    distinct_streams = max(1, parallel.dp * max(1, parallel.pcp))
    inner_per_chip = max(1, ranks_per_chip // max(1, pp_intra_ranks))
    tp_per_chip = min(max(1, parallel.tp), inner_per_chip)
    streams_per_chip = max(1, inner_per_chip // tp_per_chip)
    return min(distinct_streams, streams_per_chip)


def _pp_submesh_permutations(
    pp_axes: tuple[int, int, int, int],
    topology: SliceTopology,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return distinct valid (x, y, z) permutations of pp_axes inside topology."""
    intra, ax, ay, az = pp_axes
    bx, by, bz = topology.chip_axes
    perms = (
        (ax, ay, az),
        (ax, az, ay),
        (ay, ax, az),
        (ay, az, ax),
        (az, ax, ay),
        (az, ay, ax),
    )
    valid: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for px, py, pz in perms:
        if (px, py, pz) in seen:
            continue
        if px <= bx and py <= by and pz <= bz:
            seen.add((px, py, pz))
            valid.append((intra, px, py, pz))
    return tuple(valid) if valid else (pp_axes,)


def _pp_axes(
    parallel: Parallel,
    topology: SliceTopology | None,
    ranks_per_chip: int,
) -> tuple[int, int, int, int]:
    """Return outer PP submesh axes after packing inner ranks."""
    inner = _pp_inner_ranks(parallel, topology)
    return outer_submesh_for_group(parallel.pp, inner, topology, ranks_per_chip)


def _estimate_axes_for_group(
    coll_name: str,
    coll_group: int,
    topology: SliceTopology | None,
    parallel: Parallel | None,
    ranks_per_chip: int,
) -> tuple[int, int, int, int] | None:
    """Return submesh axes used for analytical torus/hop estimates."""
    if coll_name == "pp_p2p" and parallel is not None and parallel.pp > 1:
        return _pp_axes(parallel, topology, ranks_per_chip)
    if (
        parallel is not None
        and parallel.mesh_axes is not None
        and coll_group == parallel.tp
    ):
        return parallel.mesh_axes
    return None


def _estimate_axes_for_collective(
    collective: Collective,
    topology: SliceTopology | None,
    parallel: Parallel | None,
    ranks_per_chip: int,
) -> tuple[int, int, int, int] | None:
    """Return submesh axes used for analytical torus/hop estimates."""
    return _estimate_axes_for_group(
        collective.name, collective.group, topology, parallel, ranks_per_chip
    )


def _unit_coll_bound_load(
    collective: Collective,
    chip: ChipSpec,
    topology: SliceTopology | None,
    parallel: Parallel | None,
    ranks_per_chip: int,
) -> tuple[tuple[int, int, int, int] | None, LinkCutLoad]:
    """Return estimate axes and sound per-link-axis LinkCutLoad for one collective."""
    partition_key = _collective_partition_key(collective, parallel)
    c_axes = _estimate_axes_for_collective(
        collective, topology, parallel, ranks_per_chip
    )
    if collective.name in ("dispatch_vertex_push", "combine_vertex_push"):
        return c_axes, _vertex_only_push_load(collective, chip, topology)

    if collective.name == "pp_p2p" and parallel is not None and parallel.pp > 1:
        pp_axes = _pp_axes(parallel, topology, ranks_per_chip)
        off_chip = pp_axes[1] * pp_axes[2] * pp_axes[3] > 1
        conc = _pp_concurrent_groups_per_chip(
            parallel, pp_axes[0], ranks_per_chip, off_chip=off_chip
        )
        opts = CutPlacementOptions(
            topology=topology,
            ranks_per_chip=ranks_per_chip,
            concurrent_groups_per_chip=conc,
            partition_key=partition_key,
        )
        return pp_axes, collective_axis_cut_bytes(
            collective.kind, collective.payload, pp_axes, chip, opts
        )

    pool_cores = _pool_core_count(parallel, collective.group)
    if topology is None or pool_cores < topology.num_cores:
        opts = CutPlacementOptions(
            topology=topology,
            ranks_per_chip=ranks_per_chip,
            mesh_axes=c_axes,
            concurrent_groups_per_chip=1,
            partition_key=partition_key,
        )
        _, best_submesh = min_collective_cut_bound_s(
            collective.kind, collective.payload, collective.group, chip, opts
        )
        return c_axes, collective_axis_cut_bytes(
            collective.kind, collective.payload, best_submesh, chip, opts
        )

    num_groups = max(1, pool_cores // max(1, collective.group))
    max_intra = min(topology.cores_per_chip, max(1, ranks_per_chip))
    axes_prod = (
        c_axes[0] * c_axes[1] * c_axes[2] * c_axes[3] if c_axes is not None else 0
    )
    bounds = (
        c_axes
        if (
            c_axes is not None
            and c_axes[0] <= max_intra
            and collective.group <= axes_prod
            and axes_prod % collective.group == 0
        )
        else (max_intra, *topology.chip_axes)
    )
    best_s = math.inf
    best_submesh = submesh_for_group(collective.group, topology, ranks_per_chip, c_axes)
    best_conc = 1
    for cand in _valid_submesh_factorizations(collective.group, bounds):
        intra, axis_x, axis_y, axis_z = cand
        off_chip = axis_x * axis_y * axis_z > 1
        concurrency = (
            min(num_groups, max(1, ranks_per_chip // intra)) if off_chip else 1
        )
        base_s = collective_cut_bound_s(
            collective.kind, collective.payload, cand, chip, topology
        )
        cand_s = float(concurrency) * base_s if off_chip else base_s
        if cand_s < best_s:
            best_s = cand_s
            best_submesh = cand
            best_conc = concurrency
    load_opts = CutPlacementOptions(
        topology=topology,
        ranks_per_chip=ranks_per_chip,
        concurrent_groups_per_chip=best_conc,
        partition_key=partition_key,
    )
    return c_axes, collective_axis_cut_bytes(
        collective.kind, collective.payload, best_submesh, chip, load_opts
    )


@lru_cache(maxsize=STRUCT_COLL_CACHE_MAXSIZE)
def _placement_candidates_with_unit_loads(
    coll_identity: tuple[str, Kind, int, str],
    chip: ChipSpec,
    topology: SliceTopology,
    parallel: Parallel | None,
    ranks_per_chip: int,
) -> tuple[tuple[int, LinkCutLoad], ...]:
    """Return cached (axis_mask, unit_link_load) placement candidates."""
    name, kind, group, partition_key = coll_identity
    if name == "pp_p2p" and parallel is not None and parallel.pp > 1:
        inner = _pp_inner_ranks(parallel, topology)
        pp_axes = outer_submesh_for_group(parallel.pp, inner, topology, ranks_per_chip)
        candidates = _pp_submesh_permutations(pp_axes, topology)
        use_pp_conc = True
        num_groups = inner
    else:
        c_axes = _estimate_axes_for_group(
            name, group, topology, parallel, ranks_per_chip
        )
        max_intra = min(topology.cores_per_chip, max(1, ranks_per_chip))
        axes_prod = (
            c_axes[0] * c_axes[1] * c_axes[2] * c_axes[3] if c_axes is not None else 0
        )
        bounds = (
            c_axes
            if (
                c_axes is not None
                and c_axes[0] <= max_intra
                and group <= axes_prod
                and axes_prod % group == 0
            )
            else (max_intra, *topology.chip_axes)
        )
        candidates = _valid_submesh_factorizations(group, bounds)
        if not candidates:
            candidates = (submesh_for_group(group, topology, ranks_per_chip, c_axes),)
        pool_cores = _pool_core_count(parallel, group)
        use_pp_conc = False
        num_groups = (
            max(1, pool_cores // max(1, group))
            if pool_cores >= topology.num_cores
            else 1
        )
    out: list[tuple[int, LinkCutLoad]] = []
    for cand in candidates:
        intra, axis_x, axis_y, axis_z = cand
        off_chip = axis_x * axis_y * axis_z > 1
        if use_pp_conc and parallel is not None:
            conc = _pp_concurrent_groups_per_chip(
                parallel, intra, ranks_per_chip, off_chip=off_chip
            )
        elif off_chip:
            conc = (
                min(num_groups, max(1, ranks_per_chip // max(1, intra)))
                if num_groups > 1
                else 1
            )
        else:
            conc = 1
        mask = (
            (1 if axis_x > 1 else 0)
            | (2 if axis_y > 1 else 0)
            | (4 if axis_z > 1 else 0)
        )
        opts = CutPlacementOptions(
            topology=topology,
            ranks_per_chip=ranks_per_chip,
            concurrent_groups_per_chip=conc,
            partition_key=partition_key,
        )
        unit_load = collective_axis_cut_bytes(kind, 1.0, cand, chip, opts)
        out.append((mask, unit_load))
    return tuple(out)


@lru_cache(maxsize=STRUCT_COLL_CACHE_MAXSIZE)
def _topo_none_units(
    sig_key: tuple[_SigItem, ...],
    chip: ChipSpec,
    parallel: Parallel | None,
    ranks_per_chip: int,
) -> tuple[LinkCutLoad, ...]:
    """Return unit-payload LinkCutLoads for topology=None strict collectives."""
    units: list[LinkCutLoad] = []
    for name, kind, group, hops, offchip, call_count in sig_key:
        dummy_c = Collective(name, group, 1.0, hops, offchip, kind, 1.0)
        _, unit_load = _unit_coll_bound_load(
            dummy_c, chip, None, parallel, ranks_per_chip
        )
        units.append(unit_load.scaled(float(call_count)))
    return tuple(units)


def _append_group_plan(
    group_key: tuple[str, int],
    items: list[tuple[int, str, Kind, int]],
    topo_ctx: tuple[ChipSpec, SliceTopology, Parallel | None, int],
    uniform_plans: list[_UniformGroupPlan],
    mixed_plans: list[_MixedGroupPlan],
) -> None:
    """Build and append uniform or mixed placement plan for one partition group."""
    pkey, group = group_key
    chip, topology, parallel, ranks_per_chip = topo_ctx
    _, first_name, first_kind, _ = items[0]
    base_cands = _placement_candidates_with_unit_loads(
        (first_name, first_kind, group, pkey),
        chip,
        topology,
        parallel,
        ranks_per_chip,
    )
    if len({kind for _, _, kind, _ in items}) == 1:
        indices = tuple((idx, float(cc)) for idx, _, _, cc in items)
        uniform_plans.append((indices, base_cands))
        return
    per_item_cands = tuple(
        (
            idx,
            float(cc),
            _placement_candidates_with_unit_loads(
                (first_name, kind, group, pkey),
                chip,
                topology,
                parallel,
                ranks_per_chip,
            ),
        )
        for idx, _, kind, cc in items
    )
    mixed_plans.append((len(base_cands), per_item_cands))


@lru_cache(maxsize=STRUCT_COLL_CACHE_MAXSIZE)
def _topo_plan_units(
    sig_key: tuple[_SigItem, ...],
    chip: ChipSpec,
    topology: SliceTopology,
    parallel: Parallel | None,
    ranks_per_chip: int,
) -> tuple[
    tuple[tuple[int, LinkCutLoad], ...],
    tuple[_UniformGroupPlan, ...],
    tuple[_MixedGroupPlan, ...],
]:
    """Precompute unit-payload fixed specs and grouped placement plans."""
    fixed_specs: list[tuple[int, LinkCutLoad]] = []
    grouped: dict[tuple[str, int], list[tuple[int, str, Kind, int]]] = {}
    for idx, (name, kind, group, hops, offchip, call_count) in enumerate(sig_key):
        if name in ("dispatch_vertex_push", "combine_vertex_push"):
            dummy_c = Collective(name, group, 1.0, hops, offchip, kind, 1.0)
            u_load = _vertex_only_push_load(dummy_c, chip, topology)
            fixed_specs.append((idx, u_load.scaled(float(call_count))))
            continue
        pkey = _collective_partition_key_for_group(name, group, parallel)
        if not pkey:
            dummy_c = Collective(name, group, 1.0, hops, offchip, kind, 1.0)
            _, u_load = _unit_coll_bound_load(
                dummy_c, chip, topology, parallel, ranks_per_chip
            )
            fixed_specs.append((idx, u_load.scaled(float(call_count))))
            continue
        grouped.setdefault((pkey, group), []).append((idx, name, kind, call_count))

    topo_ctx = (chip, topology, parallel, ranks_per_chip)
    uniform_plans: list[_UniformGroupPlan] = []
    mixed_plans: list[_MixedGroupPlan] = []
    for group_key, items in grouped.items():
        _append_group_plan(group_key, items, topo_ctx, uniform_plans, mixed_plans)
    return tuple(fixed_specs), tuple(uniform_plans), tuple(mixed_plans)


def _best_loads_by_mask(
    candidate_loads: list[tuple[int, LinkCutLoad]],
    chip: ChipSpec,
    topology: SliceTopology,
) -> tuple[LinkCutLoad, ...]:
    """Return candidate loads deduplicated by axis mask and sorted by bound."""
    best_by_mask: dict[int, tuple[float, LinkCutLoad]] = {}
    for mask, agg in candidate_loads:
        cand_s = eval_link_subset_bound_s(agg, chip, topology)
        prev = best_by_mask.get(mask)
        if prev is None or cand_s < prev[0]:
            best_by_mask[mask] = (cand_s, agg)
    return tuple(
        load for _, load in sorted(best_by_mask.values(), key=lambda pair: pair[0])
    )


def _best_uniform_option_loads(
    uplan: _UniformGroupPlan,
    payloads: tuple[float, ...],
    chip: ChipSpec,
    topology: SliceTopology,
) -> tuple[LinkCutLoad, ...]:
    """Scale uniform-kind group placement candidates by payloads."""
    indices, base_cands = uplan
    max_single_load = max(payloads[idx] * cc for idx, cc in indices)
    total_weighted_payload = sum(payloads[idx] * cc for idx, cc in indices)
    cands: list[tuple[int, LinkCutLoad]] = []
    for mask, unit_l in base_cands:
        scaled = unit_l.scaled(total_weighted_payload)
        cands.append(
            (
                mask,
                replace(
                    scaled,
                    isolated_cut_s=unit_l.isolated_cut_s * max_single_load,
                ),
            )
        )
    return _best_loads_by_mask(cands, chip, topology)


def _best_mixed_option_loads(
    mplan: _MixedGroupPlan,
    payloads: tuple[float, ...],
    chip: ChipSpec,
    topology: SliceTopology,
) -> tuple[LinkCutLoad, ...]:
    """Scale and sum mixed-kind group placement candidates by payloads."""
    n_cands, per_item_cands = mplan
    cands: list[tuple[int, LinkCutLoad]] = []
    for ci in range(n_cands):
        agg = LinkCutLoad()
        mask = per_item_cands[0][2][ci][0]
        for idx, cc, cands_i in per_item_cands:
            _, ul = cands_i[ci]
            agg = agg.add(ul.scaled(payloads[idx] * cc))
        cands.append((mask, agg))
    return _best_loads_by_mask(cands, chip, topology)


@dataclass(frozen=True, slots=True)
class _OptionGroupSearchContext:
    """Immutable search inputs for recursive link-cut option-group minimization."""

    option_groups: tuple[tuple[LinkCutLoad, ...], ...]
    chip: ChipSpec
    topology: SliceTopology


def _search_option_groups(
    context: _OptionGroupSearchContext,
    group_index: int,
    accumulated_load: LinkCutLoad,
    best_state: list[tuple[float, LinkCutLoad]],
) -> None:
    """Recursively search placement option groups to minimize link-cut bound."""
    best_s, _ = best_state[0]
    if group_index == len(context.option_groups):
        cand_s = eval_link_subset_bound_s(
            accumulated_load, context.chip, context.topology
        )
        if cand_s < best_s:
            best_state[0] = (cand_s, accumulated_load)
        return
    for opt in context.option_groups[group_index]:
        next_load = accumulated_load.add(opt)
        if (
            eval_link_subset_bound_s(next_load, context.chip, context.topology)
            >= best_state[0][0]
        ):
            continue
        _search_option_groups(
            context,
            group_index + 1,
            next_load,
            best_state,
        )


def _minimize_option_group_load(
    fixed_load: LinkCutLoad,
    option_groups: list[tuple[LinkCutLoad, ...]],
    chip: ChipSpec,
    topology: SliceTopology,
) -> tuple[LinkCutLoad, float]:
    """Select the placement across option groups minimizing link-cut bound."""
    if not option_groups:
        return fixed_load, eval_link_subset_bound_s(fixed_load, chip, topology)
    if len(option_groups) == 1:
        best_load = fixed_load.add(option_groups[0][0])
        best_s = eval_link_subset_bound_s(best_load, chip, topology)
        for opt in option_groups[0][1:]:
            cand_load = fixed_load.add(opt)
            cand_s = eval_link_subset_bound_s(cand_load, chip, topology)
            if cand_s < best_s:
                best_s = cand_s
                best_load = cand_load
        return best_load, best_s
    best_state: list[tuple[float, LinkCutLoad]] = [(math.inf, fixed_load)]
    search_context = _OptionGroupSearchContext(
        option_groups=tuple(option_groups),
        chip=chip,
        topology=topology,
    )
    _search_option_groups(search_context, 0, fixed_load, best_state)
    best_s, best_load = best_state[0]
    return best_load, best_s


@lru_cache(maxsize=UNIT_COLL_CACHE_MAXSIZE)
def _resolve_strict_link_load_cached(
    strict_items: tuple[tuple[Collective, int], ...],
    chip: ChipSpec,
    topology: SliceTopology | None,
    parallel: Parallel | None,
    ranks_per_chip: int,
) -> tuple[LinkCutLoad, float]:
    """Resolve joint minimum-bound LinkCutLoad across all strict collectives."""
    if not strict_items:
        return LinkCutLoad(), 0.0
    sig_key = tuple(
        (c.name, c.kind, c.group, c.hops, c.offchip, cnt) for c, cnt in strict_items
    )
    payloads = tuple(c.payload for c, _ in strict_items)
    if topology is None:
        units = _topo_none_units(sig_key, chip, parallel, ranks_per_chip)
        total = LinkCutLoad()
        for unit_load, payload in zip(units, payloads):
            total = total.add(unit_load.scaled(payload))
        return total, eval_link_subset_bound_s(total, chip, None)
    fixed_specs, uniform_plans, mixed_plans = _topo_plan_units(
        sig_key, chip, topology, parallel, ranks_per_chip
    )
    fixed_load = LinkCutLoad()
    for idx, unit_load in fixed_specs:
        fixed_load = fixed_load.add(unit_load.scaled(payloads[idx]))
    option_groups: list[tuple[LinkCutLoad, ...]] = []
    for uplan in uniform_plans:
        opts = _best_uniform_option_loads(uplan, payloads, chip, topology)
        if len(opts) == 1:
            fixed_load = fixed_load.add(opts[0])
        elif opts:
            option_groups.append(opts)
    for mplan in mixed_plans:
        opts = _best_mixed_option_loads(mplan, payloads, chip, topology)
        if len(opts) == 1:
            fixed_load = fixed_load.add(opts[0])
        elif opts:
            option_groups.append(opts)
    return _minimize_option_group_load(fixed_load, option_groups, chip, topology)


def _dedup_module_collectives(
    modules: tuple[ModuleCost, ...],
    *,
    use_strict: bool = False,
) -> tuple[dict[_CollKey, int], list[tuple[_CollKey, Collective]]]:
    """Aggregate collective call counts across all modules in a step."""
    coll_counts: dict[_CollKey, int] = {}
    coll_samples: list[tuple[_CollKey, Collective]] = []
    for module in modules:
        if use_strict and module.strict_collectives is not None:
            entries = module.strict_collectives
        elif module.unique_collectives is not None:
            entries = module.unique_collectives
        else:
            entries = tuple(
                (collective_item, 1) for collective_item in module.collectives
            )
        for collective, m_cnt in entries:
            if collective.group <= 1 or m_cnt <= 0:
                continue
            collective_key = (
                collective.name,
                collective.kind,
                collective.payload,
                collective.group,
                collective.wire_bytes,
                collective.offchip,
                collective.hops,
            )
            if collective_key not in coll_counts:
                coll_counts[collective_key] = m_cnt
                coll_samples.append((collective_key, collective))
            else:
                coll_counts[collective_key] += m_cnt
    return coll_counts, coll_samples


def _div_peak(flops: float, peak: float, *, precision: str) -> float:
    """Divide precision FLOPs by chip peak, guarding unsupported precision."""
    if flops == 0.0:
        return 0.0
    if peak <= 0.0:
        msg = (
            f"chip does not support {precision} matrix compute "
            f"(peak={peak}, required_flops={flops})"
        )
        raise ValueError(msg)
    return flops / peak


def _precision_time_raw_s(
    fp8_flops: float,
    bf16_flops: float,
    int8_flops: float,
    fp4_flops: float,
    int4_flops: float,
    chip: ChipSpec,
    *,
    scale: float = 1.0,
) -> float:
    """Sum per-precision matrix times across all hardware precision peaks."""
    total = 0.0
    if fp8_flops != 0.0:
        total += _div_peak(fp8_flops * scale, chip.fp8_flops, precision="fp8")
    if bf16_flops != 0.0:
        total += _div_peak(bf16_flops * scale, chip.bf16_flops, precision="bf16")
    if int8_flops != 0.0:
        total += _div_peak(int8_flops * scale, chip.int8_flops, precision="int8")
    if fp4_flops != 0.0:
        total += _div_peak(fp4_flops * scale, chip.fp4_flops, precision="fp4")
    if int4_flops != 0.0:
        total += _div_peak(int4_flops * scale, chip.int4_flops, precision="int4")
    return total


def _precision_time_s(
    buckets: _MatmulBuckets,
    chip: ChipSpec,
    *,
    scale: float = 1.0,
) -> float:
    """Sum per-precision matrix times across all hardware precision peaks."""
    return _precision_time_raw_s(
        buckets.fp8,
        buckets.bf16,
        buckets.int8,
        buckets.fp4,
        buckets.int4,
        chip,
        scale=scale,
    )


def _strict_vector_peak(chip: ChipSpec) -> float:
    """Return strict lower-bound vector peak rate matching the bracket fast end."""
    if chip.vector_flops_overridden:
        return chip.vector_flops
    return max(chip.vector_flops, chip.bf16_flops * VECTOR_TO_BF16_RATIO_BRACKET[1])


def module_serial_s(
    module: ModuleCost,
    chip: ChipSpec,
    *,
    matmul_scale: float = 1.0,
) -> float:
    """Return single-module serial time across HBM, matmul, vector, and PCIe H2D."""
    return module.pcie_h2d_s + max(
        module.hbm_bytes / chip.hbm_bw,
        _precision_time_raw_s(
            module.fp8_flops,
            module.bf16_flops,
            module.int8_flops,
            module.fp4_flops,
            module.int4_flops,
            chip,
            scale=matmul_scale,
        ),
        module.vector_flops / chip.vector_flops,
    )


def _sum_module_resources(
    modules: tuple[ModuleCost, ...],
    chip: ChipSpec,
    *,
    has_finite_ici: bool,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Sum per-module HBM, FLOPs, vector, ICI, and serial module execution times."""
    tot_hbm_b = 0.0
    tot_hbm_min_b = 0.0
    nom_fp8 = 0.0
    nom_bf16 = 0.0
    nom_int8 = 0.0
    nom_fp4 = 0.0
    nom_int4 = 0.0
    min_fp8 = 0.0
    min_bf16 = 0.0
    min_int8 = 0.0
    min_fp4 = 0.0
    min_int4 = 0.0
    tot_vector = 0.0
    tot_vector_min = 0.0
    tot_ici_b = 0.0
    mod_serial_s = 0.0
    hbm_bw = chip.hbm_bw
    vector_peak = chip.vector_flops
    for module in modules:
        tot_hbm_b += module.hbm_bytes
        tot_hbm_min_b += module.strict_hbm_bytes
        nom_fp8 += module.fp8_flops
        nom_bf16 += module.bf16_flops
        nom_int8 += module.int8_flops
        nom_fp4 += module.fp4_flops
        nom_int4 += module.int4_flops
        min_fp8 += module.strict_fp8_flops
        min_bf16 += module.strict_bf16_flops
        min_int8 += module.strict_int8_flops
        min_fp4 += module.strict_fp4_flops
        min_int4 += module.strict_int4_flops
        tot_vector += module.vector_flops
        tot_vector_min += module.strict_vector_flops
        if has_finite_ici:
            tot_ici_b += module.ici_bytes
        mod_serial_s += module_serial_s(module, chip)
    hbm_s = tot_hbm_b / hbm_bw
    matmul_s = _precision_time_raw_s(
        nom_fp8, nom_bf16, nom_int8, nom_fp4, nom_int4, chip
    )
    vector_s = tot_vector / vector_peak
    ici_s = tot_ici_b / chip.ici_bw if has_finite_ici else 0.0
    hbm_bound_s = tot_hbm_min_b / hbm_bw
    matmul_bound_s = _precision_time_raw_s(
        min_fp8, min_bf16, min_int8, min_fp4, min_int4, chip
    )
    # Strict lower bound uses the fast end of the public vector-to-BF16 bracket
    # (1/64) unless chip.vector_flops was explicitly overridden, ensuring
    # bound <= estimate across the entire public bracket.
    strict_vector_peak = (
        vector_peak
        if chip.vector_flops_overridden
        else max(vector_peak, chip.bf16_flops * VECTOR_TO_BF16_RATIO_BRACKET[1])
    )
    vector_bound_s = tot_vector_min / (
        VECTOR_MAX_ELEMENTS_PER_WORD * strict_vector_peak
    )
    return (
        hbm_s,
        matmul_s,
        vector_s,
        ici_s,
        hbm_bound_s,
        matmul_bound_s,
        vector_bound_s,
        mod_serial_s,
    )


def _sum_envelope_resources(
    modules: tuple[ModuleCost, ...],
    chip: ChipSpec,
) -> tuple[float, float]:
    """Sum per-module activation-envelope memory and matrix-compute spans."""
    total_bytes_envelope = 0.0
    env_fp8 = 0.0
    env_bf16 = 0.0
    env_int8 = 0.0
    env_fp4 = 0.0
    env_int4 = 0.0
    for module in modules:
        total_bytes_envelope += module.envelope_hbm_bytes
        env_fp8 += module.envelope_fp8_flops
        env_bf16 += module.envelope_bf16_flops
        env_int8 += module.envelope_int8_flops
        env_fp4 += module.envelope_fp4_flops
        env_int4 += module.envelope_int4_flops
    return (
        total_bytes_envelope / chip.hbm_bw,
        _precision_time_raw_s(env_fp8, env_bf16, env_int8, env_fp4, env_int4, chip),
    )


def combine_modules(
    modules: tuple[ModuleCost, ...],
    chip: ChipSpec,
    collective_latency_s: float = 0.0,
    *,
    topology: SliceTopology | None = None,
    parallel: Parallel | None = None,
) -> StepFloor:
    """Combine per-module resource costs into a StepFloor summary."""
    eff_parallel = parallel
    has_finite_ici = chip.ici_bw > 0.0 and math.isfinite(chip.ici_bw)
    (
        hbm_s,
        matmul_s,
        vector_s,
        ici_s,
        hbm_bound_s,
        matmul_bound_s,
        vector_bound_s,
        mod_serial_s,
    ) = _sum_module_resources(modules, chip, has_finite_ici=has_finite_ici)
    mesh_axes = eff_parallel.mesh_axes if eff_parallel is not None else None
    ranks_per_chip = (
        eff_parallel.ranks_per_chip
        if eff_parallel is not None and eff_parallel.ranks_per_chip is not None
        else chip.cores_per_chip
    )
    use_torus = topology is not None or mesh_axes is not None

    call_counts, coll_samples = _dedup_module_collectives(modules, use_strict=False)
    hop_lat_s = 0.0
    analytic_chain_s = 0.0
    user_chain_lat_s = 0.0
    for collective_key, collective in coll_samples:
        call_count = call_counts[collective_key]
        if (
            collective.name == "pp_p2p"
            and eff_parallel is not None
            and eff_parallel.pp > 1
        ):
            pp_submesh = _pp_axes(eff_parallel, topology, ranks_per_chip)
            c_axes: tuple[int, int, int, int] | None = pp_submesh
            off_chip = pp_submesh[1] * pp_submesh[2] * pp_submesh[3] > 1
            conc = _pp_concurrent_groups_per_chip(
                eff_parallel, pp_submesh[0], ranks_per_chip, off_chip=off_chip
            )
        else:
            c_axes = _estimate_axes_for_collective(
                collective, topology, eff_parallel, ranks_per_chip
            )
            conc = 1
        hop_s, anal_s, c_hops = _unit_coll_times(
            collective, topology, (ranks_per_chip, conc), c_axes, chip
        )
        hop_lat_s += call_count * hop_s
        analytic_chain_s += call_count * anal_s
        if collective_latency_s > 0.0:
            user_chain_lat_s += call_count * (c_hops * collective_latency_s)

    strict_counts, strict_samples = _dedup_module_collectives(modules, use_strict=True)
    strict_items = tuple(
        (collective, strict_counts[collective_key])
        for collective_key, collective in strict_samples
    )
    total_link_load, coll_bound_s = _resolve_strict_link_load_cached(
        strict_items, chip, topology, eff_parallel, ranks_per_chip
    )
    chain_s = analytic_chain_s + user_chain_lat_s

    tot_pcie_s = sum(module.pcie_h2d_s for module in modules)
    hard_floor_s = max(
        hbm_bound_s, matmul_bound_s, vector_bound_s, coll_bound_s, tot_pcie_s
    )
    serial_estimate_s = mod_serial_s + chain_s
    memory_envelope_s, matmul_envelope_s = _sum_envelope_resources(modules, chip)
    envelope_floor_s = max(
        memory_envelope_s,
        matmul_envelope_s,
        vector_bound_s,
        coll_bound_s,
        tot_pcie_s,
    )
    if hard_floor_s == hbm_bound_s:
        binding = "hbm"
    elif hard_floor_s == matmul_bound_s:
        binding = "matmul"
    elif hard_floor_s == vector_bound_s:
        binding = "vector"
    elif tot_pcie_s > 0.0 and hard_floor_s == tot_pcie_s:
        binding = "pcie"
    elif use_torus:
        binding = "chain"
    else:
        binding = "ici"
    return StepFloor(
        modules=modules,
        hbm_s=hbm_s,
        matmul_s=matmul_s,
        vector_s=vector_s,
        ici_s=ici_s,
        chain_s=chain_s,
        hard_floor_s=hard_floor_s,
        serial_estimate_s=serial_estimate_s,
        binding=binding,
        hbm_bound_s=hbm_bound_s,
        matmul_bound_s=matmul_bound_s,
        vector_bound_s=vector_bound_s,
        coll_bound_s=coll_bound_s,
        latency_assumed_s=hop_lat_s + user_chain_lat_s,
        envelope_floor_s=envelope_floor_s,
        link_load=total_link_load,
        pcie_s=tot_pcie_s,
    )


def _scale_opt(value: float | None, spec_k: int) -> float | None:
    """Scale an optional float metric by ``k`` draft steps."""
    return None if value is None else value * spec_k


def _scale_draft_module(module: ModuleCost, spec_k: int) -> ModuleCost:
    """Scale one draft module's per-step resources across ``k`` draft steps."""
    scaled_unique = (
        None
        if module.unique_collectives is None
        else tuple(
            (collective, cnt * spec_k) for collective, cnt in module.unique_collectives
        )
    )
    scaled_strict = (
        None
        if module.strict_collectives is None
        else tuple(
            (collective, cnt * spec_k) for collective, cnt in module.strict_collectives
        )
    )
    return ModuleCost(
        name=f"draft_{module.name}",
        hbm_bytes=module.hbm_bytes * spec_k,
        fp8_flops=module.fp8_flops * spec_k,
        bf16_flops=module.bf16_flops * spec_k,
        fp4_flops=module.fp4_flops * spec_k,
        int8_flops=module.int8_flops * spec_k,
        int4_flops=module.int4_flops * spec_k,
        collectives=module.collectives * spec_k,
        hbm_bytes_min=_scale_opt(module.hbm_bytes_min, spec_k),
        unique_collectives=scaled_unique,
        fp8_flops_min=_scale_opt(module.fp8_flops_min, spec_k),
        bf16_flops_min=_scale_opt(module.bf16_flops_min, spec_k),
        fp4_flops_min=_scale_opt(module.fp4_flops_min, spec_k),
        int8_flops_min=_scale_opt(module.int8_flops_min, spec_k),
        int4_flops_min=_scale_opt(module.int4_flops_min, spec_k),
        vector_flops=module.vector_flops * spec_k,
        strict_vector_flops=module.strict_vector_flops * spec_k,
        hbm_bytes_envelope=_scale_opt(module.hbm_bytes_envelope, spec_k),
        fp8_flops_envelope=_scale_opt(module.fp8_flops_envelope, spec_k),
        bf16_flops_envelope=_scale_opt(module.bf16_flops_envelope, spec_k),
        fp4_flops_envelope=_scale_opt(module.fp4_flops_envelope, spec_k),
        int8_flops_envelope=_scale_opt(module.int8_flops_envelope, spec_k),
        int4_flops_envelope=_scale_opt(module.int4_flops_envelope, spec_k),
        strict_collectives=scaled_strict,
        pcie_h2d_s=module.pcie_h2d_s * spec_k,
    )


@lru_cache(maxsize=64)
def _draft_geom_for_spec(geometry: ModelGeometry) -> ModelGeometry:
    """Build draft sub-geometry for one speculative MTP or DraftSpec pass."""
    if geometry.draft is not None:
        return draft_layer_geometry(
            geometry, single_layer=(geometry.draft.kind == "mtp")
        )
    draft_layer_type = (
        "dsa"
        if (geometry.kv_lora_rank > 0 and geometry.index_topk > 0)
        else ("mla" if geometry.kv_lora_rank > 0 else "full_attention")
    )
    use_dense_mtp = geometry.mtp_inter > 0
    return replace(
        geometry,
        num_layers=1,
        layer_types=(draft_layer_type,),
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        num_experts=0 if use_dense_mtp else geometry.num_experts,
        top_k=0 if use_dense_mtp else geometry.top_k,
        moe_inter=0 if use_dense_mtp else geometry.moe_inter,
        shared_inter=0 if use_dense_mtp else geometry.shared_inter,
        dense_inter=geometry.mtp_inter if use_dense_mtp else geometry.dense_inter,
        first_k_dense_replace=0,
        ffn_kinds=(
            ("dense",) if (use_dense_mtp or geometry.num_experts <= 0) else ("moe",)
        ),
        n_moe_layers=None,
        n_dense_layers=None,
        compress_ratios=(),
        indexer_types=(
            ("shared",)
            if (draft_layer_type == "dsa" and geometry.index_share_for_mtp_iteration)
            else ()
        ),
        mtp_layers=0,
        ple_dim=0,
        ple_layer_ids=(),
        sparse_attn=None,
        host_tables=(),
    )


def _draft_fc_module(
    geometry: ModelGeometry,
    parallel: Parallel,
    batch_and_spec_k: tuple[float, int],
    dtypes: Dtypes,
    *,
    chip: ChipSpec,
) -> ModuleCost:
    """Construct the physics ModuleCost for speculative draft input projections."""
    batch, spec_k = batch_and_spec_k
    draft = geometry.draft
    fc_mult = float(draft.fc_in_mult) if draft else DRAFT_PROJECTION_HIDDEN_VECTORS
    fc_rep = draft.fc_replicated if draft else False
    step_mult = 1 if (draft and draft.kind == "dspark") else spec_k
    fc_elems = fc_mult * float(
        geometry.hidden * geometry.hidden // (1 if fc_rep else max(1, parallel.tp))
    )
    fc_buckets = _route_matmul_flops(
        batch,
        fc_elems,
        dtypes.w_aux,
        dtypes.act,
        chip=chip,
        weight_dtype=dtypes.w_aux_dtype,
    )
    eff_ranks = (
        parallel.ranks_per_chip
        if parallel.ranks_per_chip is not None
        else chip.cores_per_chip
    )
    coll_cfg = CollectiveConfig(parallel.ar_algo, eff_ranks)
    act_bytes = activation_wire_bytes(dtypes.act)
    fc_unit = (
        make(
            "draft_fc_ag",
            "ag",
            float(batch * geometry.hidden) * act_bytes,
            parallel.tp,
            coll_cfg,
        )
        if (parallel.tp > 1 and not fc_rep)
        else None
    )
    return ModuleCost(
        name="draft_fc",
        hbm_bytes=fc_elems * dtypes.w_aux * step_mult,
        fp8_flops=fc_buckets.fp8 * step_mult,
        bf16_flops=fc_buckets.bf16 * step_mult,
        fp4_flops=fc_buckets.fp4 * step_mult,
        int8_flops=fc_buckets.int8 * step_mult,
        int4_flops=fc_buckets.int4 * step_mult,
        collectives=(fc_unit,) * step_mult if fc_unit is not None else (),
        unique_collectives=((fc_unit, step_mult),) if fc_unit is not None else (),
    )


def _markov_head_dtypes(opts_dtypes: Dtypes, draft_dtypes: Dtypes) -> Dtypes:
    """Return effective Dtypes for the DSpark Markov head matmul and weights."""
    if opts_dtypes.w_mtp_aux is not None or opts_dtypes.w_mtp is not None:
        return replace(
            opts_dtypes,
            lm_head=draft_dtypes.w_aux,
            lm_head_dtype=draft_dtypes.w_aux_dtype,
        )
    return opts_dtypes


def _draft_markov_module(
    geometry: ModelGeometry,
    parallel: Parallel,
    batch_and_spec_k: tuple[int, int],
    dtypes: Dtypes,
    *,
    chip: ChipSpec,
) -> ModuleCost | None:
    """Construct optional low-rank Markov draft head cost when markov_rank > 0."""
    draft = geometry.draft
    if draft is None or draft.markov_rank <= 0:
        return None
    batch, spec_k = batch_and_spec_k
    is_dspark = draft.kind == "dspark"
    rows = batch * max(1, spec_k) if is_dspark else batch
    steps = 1 if is_dspark else spec_k
    elems = float(2 * geometry.vocab * draft.markov_rank // max(1, parallel.tp))
    dtype_tol = 1e-6
    markov_weight_dtype = (
        dtypes.lm_head_dtype
        or (dtypes.w_dense_dtype if "lm_head" in dtypes.tied_to_dense else "")
        or (
            dtypes.w_aux_dtype
            if abs(dtypes.lm_head - dtypes.w_aux) <= dtype_tol and dtypes.w_aux_dtype
            else ("bfloat16" if dtypes.lm_head >= BF16_BYTES else "")
        )
    )
    bkt = _route_matmul_flops(
        rows,
        elems,
        dtypes.lm_head,
        dtypes.act,
        chip=chip,
        weight_dtype=markov_weight_dtype,
    )
    return ModuleCost(
        name="draft_markov",
        hbm_bytes=elems * dtypes.lm_head * steps,
        fp8_flops=bkt.fp8 * steps,
        bf16_flops=bkt.bf16 * steps,
        fp4_flops=bkt.fp4 * steps,
        int8_flops=bkt.int8 * steps,
        int4_flops=bkt.int4 * steps,
    )


def _strip_moe_routed_unpack(
    step_ctx: tuple[ModelGeometry, Parallel, Dtypes, ChipSpec, int, int],
    vector_m: float,
    *,
    is_draft: bool = False,
) -> float:
    """Remove per-step routed expert unpack vector FLOPs when stripping weights."""
    geometry, parallel, dtypes, chip, spec_k, active_rows = step_ctx
    is_dspark = (
        is_draft and geometry.draft is not None and geometry.draft.kind == "dspark"
    )
    target_geom = _draft_geom_for_spec(geometry) if is_draft else geometry
    target_parallel = (
        draft_parallel_for_geometry(target_geom, parallel) if is_draft else parallel
    )
    scale = 1.0 if (not is_draft or is_dspark) else float(max(1, spec_k))
    target_rows = active_rows * max(1, spec_k) if is_dspark else active_rows
    target_dtypes = (
        draft_kv_dtypes(geometry, resolve_mtp_dtypes(dtypes)) if is_draft else dtypes
    )
    unpack_min = scale * routed_moe_min_unpack_vector_flops(
        target_geom,
        target_parallel,
        target_dtypes,
        chip=chip,
        active_rows=target_rows,
    )
    return max(0.0, vector_m - unpack_min)


def _zero_weight_strict_hbm_vector(
    module: ModuleCost,
    zero_map: dict[str, ModuleCost],
    step_ctx: tuple[ModelGeometry, Parallel, Dtypes, ChipSpec, int, int],
) -> tuple[float, float]:
    """Return strict (hbm_bytes, vector_flops) with weight-loading work subtracted."""
    zero_mod = zero_map.get(module.name)
    if module.name.removeprefix("draft_") in ("moe", "mlp", "lm_head"):
        hbm_m = 0.0
    else:
        zero_hbm = zero_mod.strict_hbm_bytes if zero_mod is not None else 0.0
        hbm_m = max(0.0, module.strict_hbm_bytes - zero_hbm)
    zero_vector = zero_mod.strict_vector_flops if zero_mod is not None else 0.0
    vector_m = max(0.0, module.strict_vector_flops - zero_vector)
    if module.name == "moe":
        vector_m = _strip_moe_routed_unpack(step_ctx, vector_m)
    elif module.name == "draft_moe":
        vector_m = _strip_moe_routed_unpack(step_ctx, vector_m, is_draft=True)
    return hbm_m, vector_m


def _draft_activation_model(
    geometry: ModelGeometry,
    draft_geom: ModelGeometry,
    activation_model: ExpertActivationModel,
) -> ExpertActivationModel:
    """Drop mismatched target empirical hull when evaluating draft MoE layers."""
    if activation_model.regime == "empirical_hull" and (
        draft_geom.num_experts,
        draft_geom.top_k,
    ) != (geometry.num_experts, geometry.top_k):
        return ExpertActivationModel()
    return activation_model


def _build_prefill_draft_modules(
    step_ctx: tuple[ModelGeometry, ChipSpec, Parallel, StepShape, Dtypes],
    run_fn: Callable[
        [ModelGeometry, Parallel, StepShape, Dtypes], tuple[ModuleCost, ...]
    ],
    *,
    unpadded_strict: bool,
    zero_shape: StepShape | None = None,
) -> tuple[list[ModuleCost], dict[str, ModuleCost]]:
    """Build prefill-time draft modules and optional zero-weight baselines."""
    geometry, chip, parallel, shape, dtypes = step_ctx
    has_drafter = geometry.draft is not None or geometry.mtp_layers > 0
    if not (shape.prefill_draft and shape.prefill_tokens > 0 and has_drafter):
        return [], {}
    draft_geom = _draft_geom_for_spec(geometry)
    draft_parallel = draft_parallel_for_geometry(draft_geom, parallel)
    draft_dtypes = draft_kv_dtypes(geometry, resolve_mtp_dtypes(dtypes))
    eff_shape = shape
    sparse = geometry.sparse_attn
    if (
        shape.execution == "ced"
        and sparse is not None
        and (sparse.ced_post_only or sparse.ced_boundary > 0)
        and geometry.sliding_window > 0
    ):
        eff_shape = _ced_replay_shape(geometry, shape, unpadded_linear=unpadded_strict)
    draft_shape = replace(
        eff_shape,
        batch=0,
        rows_per_seq=0,
        prefill_draft=False,
        execution="full" if unpadded_strict else eff_shape.execution,
    )
    draft_modules = [
        _scale_draft_module(module, 1)
        for module in run_fn(draft_geom, draft_parallel, draft_shape, draft_dtypes)
    ]
    uncached = float(eff_shape.prefill_tokens) * max(
        0.0, 1.0 - eff_shape.prefix_hit_rate
    )
    effective_prefill: float = (
        uncached / float(max(1, parallel.pcp))
        if unpadded_strict
        else float(max(1, math.ceil(uncached / max(1, parallel.pcp))))
    )
    draft_modules.append(
        _draft_fc_module(
            geometry, parallel, (effective_prefill, 1), draft_dtypes, chip=chip
        )
    )
    zero_entries: dict[str, ModuleCost] = {}
    if zero_shape is not None:
        zero_entries = {
            scaled.name: scaled
            for module in run_fn(draft_geom, draft_parallel, zero_shape, draft_dtypes)
            for scaled in (_scale_draft_module(module, 1),)
        }
        zero_fc = _draft_fc_module(geometry, parallel, (0, 1), draft_dtypes, chip=chip)
        zero_entries[zero_fc.name] = zero_fc
    return draft_modules, zero_entries


def _is_ced_pp_unpadded_active(
    geometry: ModelGeometry,
    parallel: Parallel,
    shape: StepShape,
) -> bool:
    """Return True when active PP>1 CED replay differs from full execution."""
    if not (
        shape.execution == "ced"
        and geometry.sparse_attn is not None
        and shape.prefill_tokens > 0
        and geometry.sliding_window > 0
        and parallel.pp > 1
        and geometry.num_layers > 0
    ):
        return False
    replay = _ced_replay_shape(geometry, shape, unpadded_linear=True)
    return (
        replay.prefill_tokens != shape.prefill_tokens
        or abs(replay.prefix_hit_rate - shape.prefix_hit_rate) > _CED_HIT_TOL
    )


def _min_link_cut_load(left: LinkCutLoad, right: LinkCutLoad) -> LinkCutLoad:
    """Return componentwise minimum LinkCutLoad across all sound cut families."""
    right_bisect = dict(right.partition_axis_bisect)
    min_bisect: list[tuple[str, tuple[float, float, float]]] = []
    for key, (lx, ly, lz) in left.partition_axis_bisect:
        rb = right_bisect.get(key)
        if rb is None:
            continue
        mx, my, mz = min(lx, rb[0]), min(ly, rb[1]), min(lz, rb[2])
        if max(mx, my, mz) > 0.0:
            min_bisect.append((key, (mx, my, mz)))
    return LinkCutLoad(
        d2d_bytes=min(left.d2d_bytes, right.d2d_bytes),
        vertex_mask_bytes=(
            min(left.vertex_mask_bytes[0], right.vertex_mask_bytes[0]),
            min(left.vertex_mask_bytes[1], right.vertex_mask_bytes[1]),
            min(left.vertex_mask_bytes[2], right.vertex_mask_bytes[2]),
            min(left.vertex_mask_bytes[3], right.vertex_mask_bytes[3]),
            min(left.vertex_mask_bytes[4], right.vertex_mask_bytes[4]),
            min(left.vertex_mask_bytes[5], right.vertex_mask_bytes[5]),
            min(left.vertex_mask_bytes[6], right.vertex_mask_bytes[6]),
        ),
        edge_mask_bytes=(
            min(left.edge_mask_bytes[0], right.edge_mask_bytes[0]),
            min(left.edge_mask_bytes[1], right.edge_mask_bytes[1]),
            min(left.edge_mask_bytes[2], right.edge_mask_bytes[2]),
            min(left.edge_mask_bytes[3], right.edge_mask_bytes[3]),
            min(left.edge_mask_bytes[4], right.edge_mask_bytes[4]),
            min(left.edge_mask_bytes[5], right.edge_mask_bytes[5]),
            min(left.edge_mask_bytes[6], right.edge_mask_bytes[6]),
        ),
        partition_axis_bisect=tuple(min_bisect),
        isolated_cut_s=min(left.isolated_cut_s, right.isolated_cut_s),
    )


def _build_decode_draft_modules(
    step_ctx: tuple[ModelGeometry, ChipSpec, Parallel, StepShape, Dtypes],
    run_fn: Callable[
        [ModelGeometry, Parallel, StepShape, Dtypes], tuple[ModuleCost, ...]
    ],
    *,
    spec_k: int,
    zero_shape: StepShape | None = None,
) -> tuple[list[ModuleCost], dict[str, ModuleCost]]:
    """Build decode-time draft modules and optional zero-weight baselines."""
    geometry, chip, parallel, shape, dtypes = step_ctx
    if not (spec_k > 0 and shape.batch > 0 and shape.prefill_tokens == 0):
        return [], {}
    draft_dtypes = draft_kv_dtypes(geometry, resolve_mtp_dtypes(dtypes))
    is_dspark = geometry.draft is not None and geometry.draft.kind == "dspark"
    draft_scale = 1 if is_dspark else spec_k
    draft_geom = _draft_geom_for_spec(geometry)
    draft_parallel = draft_parallel_for_geometry(draft_geom, parallel)
    draft_shape = StepShape(
        batch=shape.batch,
        rows_per_seq=max(1, spec_k) if is_dspark else 1,
        context=shape.context,
        state_writes=1,
        shared_prefix_tokens=shape.shared_prefix_tokens,
        execution=shape.execution,
        host_table_residency=shape.host_table_residency,
    )
    decode_mods = [
        _scale_draft_module(module, draft_scale)
        for module in run_fn(draft_geom, draft_parallel, draft_shape, draft_dtypes)
    ]
    decode_mods.append(
        _draft_fc_module(
            geometry, parallel, (shape.batch, spec_k), draft_dtypes, chip=chip
        )
    )
    markov_dtypes = _markov_head_dtypes(dtypes, draft_dtypes)
    markov_mod = _draft_markov_module(
        geometry, parallel, (shape.batch, spec_k), markov_dtypes, chip=chip
    )
    if markov_mod is not None:
        decode_mods.append(markov_mod)
    decode_zeros: dict[str, ModuleCost] = {}
    if zero_shape is not None:
        decode_zeros = {
            scaled.name: scaled
            for module in run_fn(draft_geom, draft_parallel, zero_shape, draft_dtypes)
            for scaled in (_scale_draft_module(module, draft_scale),)
        }
        zero_draft_fc = _draft_fc_module(
            geometry, parallel, (0, spec_k), draft_dtypes, chip=chip
        )
        decode_zeros[zero_draft_fc.name] = zero_draft_fc
        zero_draft_markov = _draft_markov_module(
            geometry, parallel, (0, spec_k), markov_dtypes, chip=chip
        )
        if zero_draft_markov is not None:
            decode_zeros[zero_draft_markov.name] = zero_draft_markov
    return decode_mods, decode_zeros


def _eval_unpadded_modules(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    shape: StepShape,
    opts: UnpaddedFloorOptions,
) -> tuple[list[ModuleCost], dict[str, ModuleCost]]:
    """Build unpadded step/draft module list and optional zero-weight baseline map."""
    fp8_ratio = chip.fp8_flops / chip.bf16_flops if chip.fp8_flops > 0.0 else 0.0

    def _run(
        target_geom: ModelGeometry,
        target_parallel: Parallel,
        target_shape: StepShape,
        target_dtypes: Dtypes,
        *,
        include_embed: bool = opts.include_embed,
        include_lm_head: bool = opts.include_lm_head,
    ) -> tuple[ModuleCost, ...]:
        """Evaluate unpadded module costs for one geometry, parallel, and shape."""
        return pass_costs(
            target_geom,
            target_parallel,
            target_shape,
            target_dtypes,
            mxu_m_tile=1,
            mxu_lhs_rows_bf16=1,
            mxu_lhs_rows_fp8=1,
            fp8_to_bf16_ratio=fp8_ratio,
            unpadded_linear=True,
            chip=chip,
            topology=opts.topology,
            include_embed=include_embed,
            include_lm_head=include_lm_head,
            stage_ranker=_rank_ced_stage,
        )

    def _keep_stage_boundary(mod_name: str) -> bool:
        """Keep embed and lm_head only on PP stages that own them."""
        return (opts.include_embed or mod_name != "embed") and (
            opts.include_lm_head or mod_name != "lm_head"
        )

    zero_shape = (
        StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            prefill_tokens=0,
            host_table_residency=shape.host_table_residency,
        )
        if opts.zero_weights
        else None
    )
    decode_draft_mods, decode_draft_zeros = _build_decode_draft_modules(
        (geometry, chip, parallel, shape, opts.dtypes),
        _run,
        spec_k=opts.spec_k,
        zero_shape=zero_shape,
    )
    zero_target_geom = geometry
    zero_target_parallel = parallel
    zero_keep_embed = opts.include_embed
    zero_keep_lm_head = opts.include_lm_head
    attach_last_stage_draft = True
    sparse = geometry.sparse_attn
    ced_requested = (
        shape.execution == "ced"
        and sparse is not None
        and shape.prefill_tokens > 0
        and geometry.sliding_window > 0
    )
    if parallel.pp > 1 and geometry.num_layers > 0:
        replay = (
            _ced_replay_shape(geometry, shape, unpadded_linear=True)
            if ced_requested
            else shape
        )
        ced_active = ced_requested and (
            replay.prefill_tokens != shape.prefill_tokens
            or abs(replay.prefix_hit_rate - shape.prefix_hit_rate) > _CED_HIT_TOL
        )
        stage_run_shape = shape if ced_active else replace(shape, execution="full")
        prefill_mods_for_last, _ = _build_prefill_draft_modules(
            (geometry, chip, parallel, stage_run_shape, opts.dtypes),
            _run,
            unpadded_strict=True,
            zero_shape=None,
        )
        stages_info = _eval_balanced_pp_stages(
            geometry,
            chip,
            parallel,
            stage_run_shape,
            FloorOptions(
                dtypes=opts.dtypes,
                topology=opts.topology,
                activation_model=ExpertActivationModel(),
            ),
            unpadded_linear=True,
            run_fn=lambda sg, p1, st, inc_emb, inc_lm: _run(
                sg,
                p1,
                st,
                opts.dtypes,
                include_embed=inc_emb,
                include_lm_head=inc_lm,
            ),
            extra_last_stage=(*prefill_mods_for_last, *decode_draft_mods),
            include_embed=opts.include_embed,
            include_lm_head=opts.include_lm_head,
        )
        best_stage_geom, best_stage_idx, best_mods, _ = max(
            stages_info,
            key=lambda item: _rank_ced_stage(item[2], chip, opts.topology, parallel),
        )
        num_stages = len(stages_info)
        mods = list(best_mods)
        zero_target_geom = best_stage_geom
        zero_target_parallel = replace(parallel, pp=1)
        zero_keep_embed = opts.include_embed and best_stage_idx == 0
        zero_keep_lm_head = opts.include_lm_head and (best_stage_idx == num_stages - 1)
        attach_last_stage_draft = best_stage_idx == num_stages - 1
    else:
        mods = [
            module
            for module in _run(geometry, parallel, shape, opts.dtypes)
            if _keep_stage_boundary(module.name)
        ]
        if decode_draft_mods:
            mods.extend(decode_draft_mods)
    zero_map: dict[str, ModuleCost] = {}
    if zero_shape is not None:
        zero_map = {
            module.name: module
            for module in _run(
                zero_target_geom,
                zero_target_parallel,
                zero_shape,
                opts.dtypes,
                include_embed=zero_keep_embed,
                include_lm_head=zero_keep_lm_head,
            )
            if (zero_keep_embed or module.name != "embed")
            and (zero_keep_lm_head or module.name != "lm_head")
        }
        if attach_last_stage_draft and decode_draft_zeros:
            zero_map.update(decode_draft_zeros)
    if attach_last_stage_draft:
        prefill_mods, prefill_zeros = _build_prefill_draft_modules(
            (geometry, chip, parallel, shape, opts.dtypes),
            _run,
            unpadded_strict=True,
            zero_shape=zero_shape,
        )
        if parallel.pp <= 1 or geometry.num_layers <= 0:
            mods.extend(prefill_mods)
        zero_map.update(prefill_zeros)
    return mods, zero_map


@lru_cache(maxsize=STEP_FLOOR_CACHE_MAXSIZE)
def unpadded_strict_resource_buckets_with_pcie(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    shape: StepShape,
    options: UnpaddedFloorOptions | None = None,
) -> tuple[float, float, float, LinkCutLoad, float]:
    """Return unpadded-linear (hbm_s, matmul_s, vector_s, LinkCutLoad, pcie_s)."""
    opts = options or UnpaddedFloorOptions()
    mods, zero_map = _eval_unpadded_modules(geometry, chip, parallel, shape, opts)
    tot_hbm_min_b = 0.0
    min_fp8 = 0.0
    min_bf16 = 0.0
    min_fp4 = 0.0
    min_int8 = 0.0
    min_int4 = 0.0
    tot_vector_min = 0.0
    active_rows = shape.batch * shape.rows_per_seq + shape.prefill_tokens
    for module in mods:
        if opts.zero_weights:
            hbm_m, vector_m = _zero_weight_strict_hbm_vector(
                module,
                zero_map,
                (geometry, parallel, opts.dtypes, chip, opts.spec_k, active_rows),
            )
        else:
            hbm_m = module.strict_hbm_bytes
            vector_m = module.strict_vector_flops
        tot_hbm_min_b += hbm_m
        min_fp8 += module.strict_fp8_flops
        min_bf16 += module.strict_bf16_flops
        min_fp4 += module.strict_fp4_flops
        min_int8 += module.strict_int8_flops
        min_int4 += module.strict_int4_flops
        tot_vector_min += vector_m
    tot_min = _MatmulBuckets(
        fp8=min_fp8,
        bf16=min_bf16,
        fp4=min_fp4,
        int8=min_int8,
        int4=min_int4,
    )
    combined_floor = combine_modules(
        tuple(mods),
        chip,
        collective_latency_s=0.0,
        topology=opts.topology,
        parallel=parallel,
    )
    hbm_s = _div_peak(tot_hbm_min_b, chip.hbm_bw, precision="hbm")
    mm_s = _precision_time_s(tot_min, chip)
    vec_s = _div_peak(
        tot_vector_min,
        VECTOR_MAX_ELEMENTS_PER_WORD * _strict_vector_peak(chip),
        precision="vector",
    )
    link_load = combined_floor.link_load
    pcie_s = combined_floor.pcie_s
    if _is_ced_pp_unpadded_active(geometry, parallel, shape):
        full_hbm_s, full_mm_s, full_vec_s, full_load, full_pcie_s = (
            unpadded_strict_resource_buckets_with_pcie(
                geometry,
                chip,
                parallel,
                replace(shape, execution="full"),
                opts,
            )
        )
        return (
            min(hbm_s, full_hbm_s),
            min(mm_s, full_mm_s),
            min(vec_s, full_vec_s),
            _min_link_cut_load(link_load, full_load),
            min(pcie_s, full_pcie_s),
        )
    return (hbm_s, mm_s, vec_s, link_load, pcie_s)


@lru_cache(maxsize=STEP_FLOOR_CACHE_MAXSIZE)
def unpadded_strict_resource_buckets(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    shape: StepShape,
    options: UnpaddedFloorOptions | None = None,
) -> tuple[float, float, float, LinkCutLoad]:
    """Return unpadded-linear (hbm_s, matmul_s, vector_s, LinkCutLoad) buckets."""
    hbm_s, mm_s, vec_s, load, _pcie_s = unpadded_strict_resource_buckets_with_pcie(
        geometry, chip, parallel, shape, options
    )
    return (hbm_s, mm_s, vec_s, load)


class _ChipPassOptions(TypedDict, total=False):
    """Optional embedding and LM-head boundary flags for ``_chip_pass_costs``."""

    include_embed: bool
    include_lm_head: bool


def _chip_pass_costs(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    shape: StepShape,
    options: FloorOptions,
    **pass_opts: Unpack[_ChipPassOptions],
) -> tuple[ModuleCost, ...]:
    """Evaluate pass_costs with chip tiling, LHS row, and FP8 ratio settings."""
    fp8_ratio = chip.fp8_flops / chip.bf16_flops if chip.fp8_flops > 0.0 else 0.0
    return pass_costs(
        geometry,
        parallel,
        shape,
        options.dtypes,
        mxu_m_tile=chip.mxu_m_tile,
        mxu_lhs_rows_bf16=chip.mxu_lhs_rows_bf16,
        mxu_lhs_rows_fp8=chip.mxu_lhs_rows_fp8,
        activation_model=options.activation_model,
        fp8_to_bf16_ratio=fp8_ratio,
        chip=chip,
        topology=options.topology,
        include_embed=pass_opts.get("include_embed", True),
        include_lm_head=pass_opts.get("include_lm_head", True),
        stage_ranker=_rank_ced_stage,
    )


def prefill_draft_modules(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    shape: StepShape,
    options: FloorOptions,
) -> list[ModuleCost]:
    """Return optional prefill-time draft modules when shape.prefill_draft is set."""

    def _run_padded(
        target_geom: ModelGeometry,
        target_parallel: Parallel,
        target_shape: StepShape,
        target_dtypes: Dtypes,
    ) -> tuple[ModuleCost, ...]:
        """Evaluate padded draft module costs for prefill-time drafting."""
        draft_act_model = _draft_activation_model(
            geometry, target_geom, options.activation_model
        )
        return _chip_pass_costs(
            target_geom,
            chip,
            target_parallel,
            target_shape,
            replace(options, dtypes=target_dtypes, activation_model=draft_act_model),
        )

    draft_modules, _ = _build_prefill_draft_modules(
        (geometry, chip, parallel, shape, options.dtypes),
        _run_padded,
        unpadded_strict=False,
    )
    return draft_modules


@lru_cache(maxsize=STEP_FLOOR_CACHE_MAXSIZE)
def _rank_ced_stage(
    stage_mods: tuple[ModuleCost, ...],
    chip: ChipSpec,
    topology: SliceTopology | None,
    parallel: Parallel,
) -> tuple[float, float]:
    """Score one CED PP stage by (hard_floor_s, serial_estimate_s)."""
    floor = combine_modules(stage_mods, chip, topology=topology, parallel=parallel)
    return (floor.hard_floor_s, floor.serial_estimate_s)


class _BalancedStageOptions(TypedDict, total=False):
    """Optional stage overrides for ``_eval_balanced_pp_stages``."""

    unpadded_linear: bool
    run_fn: (
        Callable[
            [ModelGeometry, Parallel, StepShape, bool, bool], tuple[ModuleCost, ...]
        ]
        | None
    )
    extra_last_stage: tuple[ModuleCost, ...]
    include_embed: bool
    include_lm_head: bool


def _eval_balanced_pp_stages(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    shape: StepShape,
    opts: FloorOptions,
    **stage_opts: Unpack[_BalancedStageOptions],
) -> list[tuple[ModelGeometry, int, tuple[ModuleCost, ...], StepFloor]]:
    """Build per-stage modules and StepFloors across balanced PP stage ranges."""
    unpadded_linear = stage_opts.get("unpadded_linear", False)
    run_fn = stage_opts.get("run_fn")
    extra_last_stage = stage_opts.get("extra_last_stage", ())
    include_embed = stage_opts.get("include_embed", True)
    include_lm_head = stage_opts.get("include_lm_head", True)
    replay = _ced_replay_shape(geometry, shape, unpadded_linear=unpadded_linear)
    stages = balanced_pp_stage_ranges(geometry.num_layers, parallel.pp)
    par1 = replace(parallel, pp=1)
    eff_ranks = (
        parallel.ranks_per_chip
        if parallel.ranks_per_chip is not None
        else chip.cores_per_chip
    )
    eff_par = (
        parallel
        if parallel.ranks_per_chip is not None
        else replace(parallel, ranks_per_chip=eff_ranks)
    )
    n_stages = len(stages)
    results: list[tuple[ModelGeometry, int, tuple[ModuleCost, ...], StepFloor]] = []
    for stage_idx, (start_layer, end_layer) in enumerate(stages):
        stage_geom = slice_geometry_layers(geometry, start_layer, end_layer)
        is_first = stage_idx == 0
        is_last = stage_idx == n_stages - 1
        keep_embed = include_embed and is_first
        keep_lm_head = include_lm_head and is_last
        if run_fn is not None:
            raw_mods = run_fn(stage_geom, par1, shape, keep_embed, keep_lm_head)
        else:
            raw_mods = _chip_pass_costs(
                stage_geom,
                chip,
                par1,
                shape,
                opts,
                include_embed=keep_embed,
                include_lm_head=keep_lm_head,
            )
        filtered = tuple(
            m
            for m in raw_mods
            if (m.name != "embed" or keep_embed)
            and (m.name != "lm_head" or keep_lm_head)
        )
        if is_last and extra_last_stage:
            filtered = (*filtered, *extra_last_stage)
        if stage_idx < n_stages - 1:
            stage_sparse = stage_geom.sparse_attn
            handoff = (
                replay
                if shape.execution == "ced"
                and stage_sparse is not None
                and (
                    stage_sparse.ced_post_only
                    or stage_sparse.ced_handoff_at_end
                    or stage_sparse.ced_boundary > 0
                )
                else shape
            )
            decode_rows = handoff.batch * handoff.rows_per_seq
            raw_uncached = (
                handoff.prefill_tokens
                * max(0.0, 1.0 - handoff.prefix_hit_rate)
                / max(1, eff_par.pcp)
            )
            eff_prefill = (
                (raw_uncached if unpadded_linear else max(1, math.ceil(raw_uncached)))
                if handoff.prefill_tokens > 0
                else 0
            )
            handoff_rows = decode_rows + eff_prefill
            p2p_bytes = float(
                handoff_rows * geometry.hidden * geometry.hc_mult
            ) * activation_wire_bytes("a16")
            p2p_coll = make(
                "pp_p2p",
                "p2p",
                p2p_bytes,
                eff_par.pp,
                CollectiveConfig(eff_par.ar_algo, eff_ranks),
            )
            filtered = (
                *filtered,
                ModuleCost(
                    name="pp_p2p",
                    hbm_bytes=0.0,
                    fp8_flops=0.0,
                    bf16_flops=0.0,
                    collectives=(p2p_coll,),
                    unique_collectives=((p2p_coll, 1),),
                ),
            )
        stage_fl = combine_modules(
            filtered,
            chip,
            collective_latency_s=opts.collective_latency_s,
            topology=opts.topology,
            parallel=parallel,
        )
        results.append((stage_geom, stage_idx, filtered, stage_fl))
    return results


def _merge_balanced_pp_stage_floors(stage_floors: list[StepFloor]) -> StepFloor:
    """Reduce balanced PP stage StepFloors to pipeline bottleneck metrics."""
    peak = max(stage_floors, key=lambda fl: (fl.serial_estimate_s, fl.hard_floor_s))
    peak_floor = max(
        stage_floors, key=lambda fl: (fl.hard_floor_s, fl.serial_estimate_s)
    )
    peak_coll = max(
        stage_floors, key=lambda fl: (fl.coll_bound_s, fl.ici_s, fl.chain_s)
    )
    return replace(
        peak,
        binding=peak_floor.binding,
        hbm_s=max(peak.hbm_s, peak_floor.hbm_s),
        matmul_s=max(peak.matmul_s, peak_floor.matmul_s),
        vector_s=max(peak.vector_s, peak_floor.vector_s),
        ici_s=max(fl.ici_s for fl in stage_floors),
        chain_s=max(fl.chain_s for fl in stage_floors),
        latency_assumed_s=max(fl.latency_assumed_s for fl in stage_floors),
        hbm_bound_s=peak_floor.hbm_bound_s,
        matmul_bound_s=peak_floor.matmul_bound_s,
        vector_bound_s=peak_floor.vector_bound_s,
        coll_bound_s=peak_coll.coll_bound_s,
        hard_floor_s=peak_floor.hard_floor_s,
        envelope_floor_s=max(fl.envelope_floor_s for fl in stage_floors),
        link_load=peak_coll.link_load,
        pcie_s=max(fl.pcie_s for fl in stage_floors),
    )


@lru_cache(maxsize=STEP_FLOOR_CACHE_MAXSIZE)
def step_floor(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    shape: StepShape,
    options: FloorOptions | None = None,
) -> StepFloor:
    """Compute the floor for one decode, prefill, or mixed forward pass."""
    opts = options or FloorOptions()
    sparse = geometry.sparse_attn
    ced_requested = (
        shape.execution == "ced"
        and sparse is not None
        and shape.prefill_tokens > 0
        and geometry.sliding_window > 0
    )
    if parallel.pp > 1 and geometry.num_layers > 0:
        replay = _ced_replay_shape(geometry, shape) if ced_requested else shape
        ced_active = ced_requested and (
            replay.prefill_tokens != shape.prefill_tokens
            or abs(replay.prefix_hit_rate - shape.prefix_hit_rate) > _CED_HIT_TOL
        )
        eval_shape = shape if ced_active else replace(shape, execution="full")
        extra_draft = tuple(
            prefill_draft_modules(geometry, chip, parallel, eval_shape, opts)
        )
        stages_info = _eval_balanced_pp_stages(
            geometry,
            chip,
            parallel,
            eval_shape,
            opts,
            extra_last_stage=extra_draft,
        )
        return _merge_balanced_pp_stage_floors([item[3] for item in stages_info])
    mods = _chip_pass_costs(geometry, chip, parallel, shape, opts)
    extra = prefill_draft_modules(geometry, chip, parallel, shape, opts)
    return combine_modules(
        (*mods, *extra) if extra else mods,
        chip,
        collective_latency_s=opts.collective_latency_s,
        topology=opts.topology,
        parallel=parallel,
    )


def build_spec_draft_modules(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    spec: SpecShape,
    options: FloorOptions | None = None,
) -> tuple[ModuleCost, ...]:
    """Build scaled MTP or DraftSpec pass and projection modules for ``spec.spec_k``."""
    if spec.spec_k <= 0:
        return ()
    opts = options or FloorOptions()
    is_dspark = geometry.draft is not None and geometry.draft.kind == "dspark"
    draft_scale = 1 if is_dspark else spec.spec_k
    draft_dtypes = draft_kv_dtypes(geometry, resolve_mtp_dtypes(opts.dtypes))
    draft_geom = _draft_geom_for_spec(geometry)
    d_opts = replace(
        opts,
        dtypes=draft_dtypes,
        activation_model=_draft_activation_model(
            geometry, draft_geom, opts.activation_model
        ),
    )
    draft_shape = StepShape(
        batch=spec.batch,
        rows_per_seq=max(1, spec.spec_k) if is_dspark else 1,
        context=spec.context,
        state_writes=1,
        shared_prefix_tokens=spec.shared_prefix_tokens,
        execution=spec.execution,
        host_table_residency=spec.host_table_residency,
    )
    one_draft = _chip_pass_costs(
        draft_geom,
        chip,
        draft_parallel_for_geometry(draft_geom, parallel),
        draft_shape,
        d_opts,
    )
    draft_mods = [_scale_draft_module(module, draft_scale) for module in one_draft]
    draft_mods.append(
        _draft_fc_module(
            geometry, parallel, (spec.batch, spec.spec_k), draft_dtypes, chip=chip
        )
    )
    markov_mod = _draft_markov_module(
        geometry,
        parallel,
        (spec.batch, spec.spec_k),
        _markov_head_dtypes(opts.dtypes, draft_dtypes),
        chip=chip,
    )
    if markov_mod is not None:
        draft_mods.append(markov_mod)
    return tuple(draft_mods)


@lru_cache(maxsize=STEP_FLOOR_CACHE_MAXSIZE)
def spec_cycle_floor(
    geometry: ModelGeometry,
    chip: ChipSpec,
    parallel: Parallel,
    spec: SpecShape,
    options: FloorOptions | None = None,
) -> StepFloor:
    """Compute the floor for one speculative cycle (verify + draft passes)."""
    opts = options or FloorOptions()
    verify_shape = StepShape(
        batch=spec.batch,
        rows_per_seq=spec.spec_k + 1,
        context=spec.context,
        state_writes=1,
        shared_prefix_tokens=spec.shared_prefix_tokens,
        execution=spec.execution,
        host_table_residency=spec.host_table_residency,
    )
    verify_mods = list(_chip_pass_costs(geometry, chip, parallel, verify_shape, opts))
    if spec.spec_k <= 0:
        return combine_modules(
            tuple(verify_mods),
            chip,
            collective_latency_s=opts.collective_latency_s,
            topology=opts.topology,
            parallel=parallel,
        )

    verify_mods.extend(build_spec_draft_modules(geometry, chip, parallel, spec, opts))
    return combine_modules(
        tuple(verify_mods),
        chip,
        collective_latency_s=opts.collective_latency_s,
        topology=opts.topology,
        parallel=parallel,
    )

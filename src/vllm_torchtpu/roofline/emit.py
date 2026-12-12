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
"""Build versioned solve JSON payloads and ceiling curves from serving plans."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict, Unpack

from .chips import (
    CHIPS,
    JAX_VERSION,
    chip_catalog,
    get_solver_assumptions,
    topologies_for_chip,
)
from .constants import (
    DEFAULT_CHIPS_PER_HOST,
    DEFAULT_CORES_PER_CHIP,
    DEFAULT_HBM_RESERVE_GB,
    PERCENT_SCALE,
    SLO_VERDICT_ESTIMATE_MEETS,
    SLO_VERDICT_RANK,
    SLO_VERDICT_RULED_OUT,
    SOLVE_SCHEMA,
    UNIT_GIGA,
    UNIT_MICRO,
)
from .families import (
    build_bound_families_by_concurrency,
    ordered_candidates_by_concurrency,
)
from .occupancy import ExpertActivationModel
from .schema import (
    CeilingRow,
    HfConfigDiffPayload,
    Layer1EnvelopePayload,
    ParetoPoint,
    PoolFloorRecord,
    PoolStructKey,
    ProvenancePayload,
    ServingPlan,
    SolvePayload,
    SortBy,
    TopKEntry,
    _point_struct_key,
    candidate_sort_key,
    dataclass_to_dict,
    effective_slo_verdict,
    format_parallelism,
    format_submodule_parallelism,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .chips import ChipSpec, SliceTopology
    from .modules import Dtypes

__all__ = [
    "CeilingRow",
    "HfConfigDiffPayload",
    "ProvenancePayload",
    "SolvePayload",
    "TopKEntry",
    "build_bound_families_by_concurrency",
    "build_solve_payload",
    "emit_ceiling_rows",
    "format_parallelism",
    "format_solve_json",
    "format_submodule_parallelism",
    "ordered_candidates_by_concurrency",
    "top_layout_roles",
    "top_layouts",
]


class _BuildSolvePayloadOpts(TypedDict, total=False):
    """Optional keyword arguments for :func:`build_solve_payload`."""

    dtypes: Dtypes | None
    model: str | None
    top_k: int | None
    topologies: Mapping[str, SliceTopology] | Sequence[SliceTopology] | None
    cli_dcn_gbit_per_s: float | None


def slice_per_concurrency[T: (ParetoPoint, PoolFloorRecord)](
    items: Sequence[T],
    top_k: int | None,
) -> tuple[T, ...]:
    """Keep up to ``top_k`` ordered items per concurrency for presentation."""
    if top_k is None:
        return tuple(items)
    counts: dict[int, int] = {}
    sliced: list[T] = []
    for item in items:
        seen = counts.get(item.concurrency, 0)
        if seen < top_k:
            sliced.append(item)
            counts[item.concurrency] = seen + 1
    return tuple(sliced)


def _filter_eligible(points: Sequence[ParetoPoint]) -> list[ParetoPoint]:
    """Return non-ruled-out points, preferring ``estimate_meets`` when present."""
    eligible = [
        point
        for point in points
        if effective_slo_verdict(point) != SLO_VERDICT_RULED_OUT
    ]
    meets = [
        point
        for point in eligible
        if effective_slo_verdict(point) == SLO_VERDICT_ESTIMATE_MEETS
    ]
    return meets if meets else eligible


def _supplied_entry(
    name: str,
    flag: str,
    kind: str,
    value: object,
    unit: str,
) -> dict[str, object]:
    """Build one structured supplied-override provenance record."""
    return {"name": name, "flag": flag, "kind": kind, "value": value, "unit": unit}


def _append_execution_and_draft_provenance(
    plan: ServingPlan, supplied_values: list[dict[str, object]]
) -> None:
    """Append non-default execution, host-table, and draft CLI provenance entries."""
    scenario = plan.scenario
    entries: tuple[tuple[bool, str, str, object, str], ...] = (
        (
            scenario.execution != "full",
            "execution",
            "--execution",
            scenario.execution,
            "mode",
        ),
        (
            scenario.host_table_residency != "auto",
            "host_table_residency",
            "--host-table-residency",
            scenario.host_table_residency,
            "mode",
        ),
        (
            scenario.prefill_draft,
            "prefill_draft",
            "--prefill-draft",
            True,
            "flag",
        ),
        (
            plan.draft_config_source is not None,
            "draft_config",
            "--draft-config",
            plan.draft_config_source,
            "path",
        ),
    )
    for active, name, flag, value, unit in entries:
        if active:
            supplied_values.append(
                _supplied_entry(name, flag, "constraint", value, unit)
            )


def _is_hbm_utilization_supplied(plan: ServingPlan) -> bool:
    """Return True when HBM limit came from an explicit --hbm-utilization cap."""
    if plan.hbm_limit_source is not None:
        return plan.hbm_limit_source == "utilization"
    return plan.hbm_utilization < 1.0


def _append_dtype_provenance(
    dtypes: Dtypes | None,
    supplied_values: list[dict[str, object]],
) -> None:
    """Append CLI dtype flag provenance entries when dtypes are supplied."""
    if dtypes is None:
        return
    for source, entry_name, flag_name, dtype_value in (
        (
            dtypes.w_dense_source,
            "weight_dtype",
            "--weight-dtype",
            dtypes.w_dense_dtype,
        ),
        (
            dtypes.w_expert_source,
            "expert_weight_dtype",
            "--expert-weight-dtype",
            dtypes.w_expert_dtype,
        ),
        (
            dtypes.w_aux_source,
            "aux_dtype",
            "--aux-dtype",
            dtypes.w_aux_dtype,
        ),
        (dtypes.kv_source, "kv_dtype", "--kv-dtype", dtypes.kv_dtype),
        (
            dtypes.draft_kv_source,
            "draft_kv_dtype",
            "--draft-kv-dtype",
            dtypes.draft_kv_dtype or dtypes.kv_dtype,
        ),
        (dtypes.state_source, "state_dtype", "--state-dtype", dtypes.state_dtype),
    ):
        if source == "flag":
            supplied_values.append(
                _supplied_entry(
                    entry_name,
                    flag_name,
                    "constraint",
                    dtype_value,
                    "dtype",
                )
            )


def _build_provenance_payload(
    plan: ServingPlan,
    *,
    dtypes: Dtypes | None = None,
    cli_dcn_gbit_per_s: float | None = None,
) -> ProvenancePayload:
    """Build provenance block recording active calibrations and supplied overrides."""
    active_calibrations: list[str] = []
    supplied_values: list[dict[str, object]] = []
    if plan.collective_latency_s > 0.0:
        supplied_values.append(
            _supplied_entry(
                "collective_latency_us",
                "--collective-latency-us",
                "calibration",
                plan.collective_latency_s / UNIT_MICRO,
                "us",
            )
        )
        active_calibrations.append("collective_latency_s")
    if _is_hbm_utilization_supplied(plan):
        supplied_values.append(
            _supplied_entry(
                "hbm_utilization",
                "--hbm-utilization",
                "constraint",
                plan.hbm_utilization,
                "ratio",
            )
        )
    elif plan.hbm_reserve_gb != DEFAULT_HBM_RESERVE_GB:
        supplied_values.append(
            _supplied_entry(
                "hbm_reserve_gb",
                "--hbm-reserve-gb",
                "constraint",
                plan.hbm_reserve_gb,
                "GB",
            )
        )
    if plan.activation_model.regime != ExpertActivationModel().regime:
        is_cal = plan.activation_model.prunes_on_envelope
        supplied_values.append(
            _supplied_entry(
                "moe_activation",
                "--moe-activation",
                "calibration" if is_cal else "constraint",
                plan.activation_model.regime,
                "mode",
            )
        )
        if is_cal:
            active_calibrations.append("moe_activation")
    if plan.scenario.kv_offload_gb > 0.0:
        supplied_values.append(
            _supplied_entry(
                "kv_offload_gb",
                "--kv-offload-gb",
                "constraint",
                plan.scenario.kv_offload_gb,
                "GiB",
            )
        )
    if cli_dcn_gbit_per_s is not None:
        supplied_values.append(
            _supplied_entry(
                "dcn_gbit_per_s",
                "--dcn-gbit-per-s",
                "constraint",
                cli_dcn_gbit_per_s,
                "Gbit/s",
            )
        )
    _append_dtype_provenance(dtypes, supplied_values)
    _append_execution_and_draft_provenance(plan, supplied_values)
    provenance: ProvenancePayload = {
        "calibrated": bool(active_calibrations),
        "supplied_values": supplied_values,
        "ranking_basis": (
            "modeled serial_estimate_s estimate ordering with ceiling tie-break for "
            "candidates and top_k; active TPOT floor ordering for bound families"
        ),
        "basis": (
            "Analytical step floors and uncalibrated serial-phase roofline "
            "estimates; est_* values are modeled estimates, bound_* values are "
            "physical lower bounds, envelope_* values track the active MoE "
            "activation envelope, and floor_throughput_per_chip / "
            "floor_output_throughput_per_chip are the ceilings"
        ),
        "hf_config_diffs": _serialize_hf_config_diffs(dtypes),
    }
    if _is_hbm_utilization_supplied(plan):
        provenance["hbm_utilization"] = plan.hbm_utilization
    return provenance


def _non_dominated_2d_ids(peers: Sequence[ParetoPoint]) -> set[int]:
    """Return object ids of 2D non-dominated points in O(N log N) time."""
    if not peers:
        return set()
    unique: list[ParetoPoint] = list({id(pt): pt for pt in peers}.values())
    unique.sort(
        key=lambda pt: (-pt.est_interactivity_tok_s, -pt.output_throughput_per_chip)
    )
    non_dom: set[int] = set()
    prev_max_y = float("-inf")
    idx = 0
    count = len(unique)
    while idx < count:
        group_x = unique[idx].est_interactivity_tok_s
        end = idx + 1
        while end < count and unique[end].est_interactivity_tok_s == group_x:
            end += 1
        group_max_y = unique[idx].output_throughput_per_chip
        if group_max_y > prev_max_y:
            for pos in range(idx, end):
                if unique[pos].output_throughput_per_chip == group_max_y:
                    non_dom.add(id(unique[pos]))
                else:
                    break
            prev_max_y = group_max_y
        idx = end
    return non_dom


def _metric_pair(point: ParetoPoint, sort_by: str) -> tuple[float, float]:
    """Return (primary, secondary) objective values for the active sort_by mode."""
    if sort_by == "interactivity":
        return (point.est_interactivity_tok_s, point.output_throughput_per_chip)
    return (point.output_throughput_per_chip, point.est_interactivity_tok_s)


def _opposite_sort_by(sort_by: SortBy) -> SortBy:
    """Return the complementary sort objective for diversity selection."""
    return "throughput" if sort_by == "interactivity" else "interactivity"


def top_layouts(
    plan: ServingPlan,
    top_k: int | None = None,
) -> tuple[ParetoPoint, ...]:
    """Return distinct layouts ordered by verdict, metric, and ceiling."""
    if top_k is not None and top_k <= 0:
        return ()
    eligible_cands = _filter_eligible(plan.candidates)
    if not eligible_cands:
        return ()
    best: dict[tuple[str, PoolStructKey | None, PoolStructKey | None], ParetoPoint] = {}
    for point in eligible_cands:
        key = _point_struct_key(point)
        current_best = best.get(key)
        if current_best is None or candidate_sort_key(
            point, plan.sort_by
        ) < candidate_sort_key(current_best, plan.sort_by):
            best[key] = point
    ranked = sorted(
        best.values(),
        key=lambda point_item: candidate_sort_key(point_item, plan.sort_by),
    )
    if top_k is None:
        return tuple(ranked)
    return tuple(ranked[:top_k])


def top_layout_roles(
    top_pts: tuple[ParetoPoint, ...],
    frontier: Sequence[ParetoPoint] = (),
    *,
    sort_by: SortBy = "throughput",
) -> list[tuple[ParetoPoint, str, float]]:
    """Annotate ordered eligible points with role labels and Rank-1 metric margins."""
    is_interactivity = sort_by == "interactivity"
    primary_role = "max_interactivity" if is_interactivity else "max_throughput"
    opp_role = "max_throughput" if is_interactivity else "max_interactivity"
    top1_metric = _metric_pair(top_pts[0], sort_by)[0] if top_pts else 0.0
    opposite_sort = _opposite_sort_by(sort_by)
    eligible_frontier = [
        point_item
        for point_item in frontier
        if effective_slo_verdict(point_item) != SLO_VERDICT_RULED_OUT
    ]
    fastest_idx = (
        max(
            range(len(top_pts)),
            key=lambda i: _metric_pair(top_pts[i], opposite_sort),
        )
        if len(top_pts) > 1
        else -1
    )
    rank0_also_opposite = False
    if fastest_idx == 0 and len(top_pts) > 1:
        opp_best = _metric_pair(top_pts[0], opposite_sort)[0]
        opp_tol = 1e-12 * max(1.0, abs(opp_best))
        runner_idx = max(
            range(1, len(top_pts)),
            key=lambda i: _metric_pair(top_pts[i], opposite_sort),
        )
        frontier_beats_rank0 = any(
            _metric_pair(f_pt, opposite_sort)[0] > opp_best + opp_tol
            for f_pt in eligible_frontier
        )
        if (
            abs(_metric_pair(top_pts[runner_idx], opposite_sort)[0] - opp_best)
            <= opp_tol
        ):
            fastest_idx = runner_idx
        elif not frontier_beats_rank0:
            rank0_also_opposite = True
    dominance_pool: tuple[ParetoPoint, ...] = (*top_pts, *eligible_frontier)
    non_dom_ids = _non_dominated_2d_ids(dominance_pool)
    lowest_bound = min(
        (point_item.bound_tpot_ms for point_item in top_pts), default=0.0
    )
    bound_idx = next(
        (
            i
            for i, point_item in enumerate(top_pts)
            if point_item.bound_tpot_ms == lowest_bound
        ),
        -1,
    )
    if any(
        top_pts[i].bound_tpot_ms == lowest_bound
        for i in (0, fastest_idx)
        if 0 <= i < len(top_pts)
    ):
        bound_idx = -1
    out: list[tuple[ParetoPoint, str, float]] = []
    for idx, point in enumerate(top_pts):
        if idx == 0:
            role = f"{primary_role}+{opp_role}" if rank0_also_opposite else primary_role
        elif idx == fastest_idx:
            role = opp_role
        elif idx == bound_idx:
            role = "min_tpot_bound"
        elif id(point) not in non_dom_ids:
            role = "off_frontier_alt"
        else:
            role = "balanced_knee"
        point_metric = _metric_pair(point, sort_by)[0]
        margin = round(
            PERCENT_SCALE * (point_metric - top1_metric) / max(1e-9, top1_metric),
            2,
        )
        out.append((point, role, margin))
    return out


def _resolve_single_host_topology(
    chips_per_host: int,
    chip: ChipSpec | None,
    topologies: Mapping[str, SliceTopology] | Sequence[SliceTopology] | None,
) -> str:
    """Return single-host slice topology name matching ``chips_per_host``."""
    if topologies is not None:
        topo_seq = (
            list(topologies.values())
            if isinstance(topologies, Mapping)
            else list(topologies)
        )
    elif chip is not None:
        topo_seq = list(topologies_for_chip(chip).values())
    else:
        topo_seq = list(topologies_for_chip("tpu7x").values())
    return next(
        (
            topology.name
            for topology in topo_seq
            if topology.num_chips == chips_per_host
        ),
        f"{chips_per_host}chip",
    )


def _compute_single_host_fit(
    plan: ServingPlan,
    *,
    chip: ChipSpec | None = None,
    topologies: Mapping[str, SliceTopology] | Sequence[SliceTopology] | None = None,
) -> dict[str, object]:
    """Compute single-host slice fit verdict, capacity, and status."""
    eff_chip = chip if chip is not None else CHIPS.get(plan.chip)
    chips_per_host = (
        eff_chip.chips_per_host if eff_chip is not None else DEFAULT_CHIPS_PER_HOST
    )
    cores_per_chip = (
        eff_chip.cores_per_chip if eff_chip is not None else DEFAULT_CORES_PER_CHIP
    )
    cores_per_host = chips_per_host * cores_per_chip
    host_topo = _resolve_single_host_topology(chips_per_host, eff_chip, topologies)
    host_desc = f"(1 host, {chips_per_host} chips, {cores_per_host} TensorCores)"
    host_points = [
        point_item
        for point_item in (*plan.frontier, *plan.candidates)
        if point_item.total_chips == chips_per_host
        and point_item.decode_pool.topology == host_topo
        and point_item.prefill_pool is None
        and effective_slo_verdict(point_item) != SLO_VERDICT_RULED_OUT
    ]
    if host_points:
        best_pt = max(
            host_points,
            key=lambda point: (
                SLO_VERDICT_RANK[effective_slo_verdict(point)],
                point.output_throughput_per_chip,
            ),
        )
        pool = best_pt.decode_pool
        return {
            "feasible": True,
            "status": "FEASIBLE",
            "reason": f"Fits single-host {host_topo} {host_desc}",
            "topology": host_topo,
            "chips_per_host": chips_per_host,
            "cores_per_host": cores_per_host,
            "hbm_used_gb": round(pool.hbm_used_gb, 2),
            "hbm_limit_gb": round(pool.hbm_limit_gb, 2),
            "best_parallelism": format_parallelism(dataclass_to_dict(pool)),
            "best_submodule_parallelism": format_submodule_parallelism(
                dataclass_to_dict(pool), has_moe=plan.has_moe
            ),
        }
    per_core_bytes = eff_chip.hbm_bytes if eff_chip else CHIPS["tpu7x"].hbm_bytes
    limit_gb = round(
        max(0.0, float(per_core_bytes) / float(UNIT_GIGA) - plan.hbm_reserve_gb),
        2,
    )
    if plan.mode == "disagg":
        reason = (
            f"Disaggregated mode selected; single-host {host_topo} requires mixed mode "
            f"{host_desc}"
        )
    elif 0 < plan.budget < chips_per_host:
        reason = (
            f"Chip budget ({plan.budget}) is below 1 host "
            f"({host_topo} requires {chips_per_host} chips, "
            f"{cores_per_host} TensorCores)"
        )
    else:
        reason = (
            f"No feasible {host_topo} layout within physical HBM, head-divisibility, "
            f"or SLO bounds {host_desc}"
        )
    return {
        "feasible": False,
        "status": "REJECTED",
        "reason": reason,
        "topology": host_topo,
        "chips_per_host": chips_per_host,
        "cores_per_host": cores_per_host,
        "hbm_used_gb": 0.0,
        "hbm_limit_gb": limit_gb,
        "best_parallelism": None,
        "best_submodule_parallelism": None,
    }


def _serialize_hf_config_diffs(dtypes: Dtypes | None) -> list[HfConfigDiffPayload]:
    """Serialize HfConfigDiff entries into JSON-ready typed dictionaries."""
    if dtypes is None:
        return []
    return [
        HfConfigDiffPayload(
            field=diff.field,
            hf_config=diff.hf_config,
            effective=diff.effective,
            source=diff.source,
            reason=diff.reason,
        )
        for diff in dtypes.hf_config_diffs
    ]


def _build_solver_assumptions(
    plan: ServingPlan,
    chip: ChipSpec,
) -> list[dict[str, object]]:
    """Return active solver assumptions populated from ``plan`` and ``chip``."""
    active_values: dict[str, object] = {
        "hbm_reserve_gb": plan.hbm_reserve_gb,
        "prefill_chunk_tokens": plan.scenario.prefill_chunk,
        "collective_latency_us": plan.collective_latency_s / UNIT_MICRO,
        "ep_uniform_routing": plan.activation_model.regime,
    }
    rows = get_solver_assumptions(chip)
    if plan.mode == "disagg":
        rows = [row for row in rows if row.get("name") != "prefill_chunk_tokens"]
    for row in rows:
        name = row.get("name")
        if isinstance(name, str) and name in active_values:
            row["value"] = active_values[name]
    if _is_hbm_utilization_supplied(plan):
        rows.append(
            {
                "name": "hbm_utilization",
                "flag": "--hbm-utilization",
                "kind": "constraint",
                "value": plan.hbm_utilization,
                "unit": "ratio",
                "description": (
                    "Active HBM capacity utilization fraction applied to physical "
                    "per-core memory."
                ),
                "source": "cli",
            }
        )
    return rows


def _build_layer1_envelope(
    plan: ServingPlan, *, truncated: bool = False
) -> Layer1EnvelopePayload:
    """Compute untruncated Layer-1 physical envelope extrema over the full plan."""
    accept_len = max(1.0, float(plan.scenario.accept_len))
    surviving = [
        point
        for point in plan.candidates
        if effective_slo_verdict(point) != SLO_VERDICT_RULED_OUT
    ]
    tpot_bounds: list[float] = []
    ceil_best: tuple[float, float | None, float | None] | None = None
    hbm_vals: list[float] = []
    for point in surviving:
        bt_opt = getattr(point, "bound_tpot_ms", None)
        if bt_opt is not None and bt_opt > 0.0:
            tpot_bounds.append(float(bt_opt))
        elif point.decode_floor is not None and point.decode_floor.hard_floor_ms > 0.0:
            tpot_bounds.append(point.decode_floor.hard_floor_ms / accept_len)
        ft_opt = getattr(point, "floor_output_throughput_per_chip", None)
        if ft_opt is not None and ft_opt > 0.0:
            ft_val = float(ft_opt)
            slice_opt = getattr(point, "floor_output_throughput_per_slice", None)
            qps_opt = getattr(point, "floor_request_rate_qps", None)
            slice_val = (
                float(slice_opt) if slice_opt is not None and slice_opt > 0.0 else None
            )
            qps_val = float(qps_opt) if qps_opt is not None and qps_opt > 0.0 else None
        elif point.output_throughput_per_chip > 0.0:
            ft_val = float(point.output_throughput_per_chip)
            slice_val = None
            qps_val = None
        else:
            ft_val = 0.0
            slice_val = None
            qps_val = None
        if ft_val > 0.0 and (ceil_best is None or ft_val > ceil_best[0]):
            ceil_best = (ft_val, slice_val, qps_val)
        max_hbm = point.decode_pool.hbm_used_gb
        if point.prefill_pool is not None:
            max_hbm = max(max_hbm, point.prefill_pool.hbm_used_gb)
        hbm_vals.append(max_hbm)

    ttft_slo = plan.scenario.ttft_slo_ms
    tpot_slo = plan.scenario.tpot_slo_ms
    osl = plan.scenario.osl
    surv_pref = [
        rec
        for rec in plan.prefill_pools
        if rec.slo_met
        or ttft_slo is None
        or rec.ttft_floor_ms is None
        or rec.ttft_floor_ms <= ttft_slo
    ]
    surv_dec = [
        rec
        for rec in plan.decode_pools
        if rec.slo_met
        or tpot_slo is None
        or osl <= 1
        or rec.concurrency > 1
        or rec.tpot_floor_ms is None
        or rec.tpot_floor_ms <= tpot_slo
    ]
    dec_floors = [
        rec.tpot_floor_ms
        for rec in surv_dec
        if rec.tpot_floor_ms is not None and rec.tpot_floor_ms > 0.0
    ]
    pool_hbms = [rec.pool.hbm_used_gb for rec in (*surv_dec, *surv_pref)]
    return {
        "min_bound_tpot_ms": min(tpot_bounds) if tpot_bounds else None,
        "max_output_ceiling_per_chip": ceil_best[0] if ceil_best else None,
        "max_output_ceiling_per_slice": ceil_best[1] if ceil_best else None,
        "max_output_ceiling_qps": ceil_best[2] if ceil_best else None,
        "min_hbm_gb": min(hbm_vals) if hbm_vals else None,
        "surviving_count": len(surviving),
        "concurrencies": sorted({point.concurrency for point in surviving}),
        "raw_prefill_count": len(plan.prefill_pools),
        "raw_decode_count": len(plan.decode_pools),
        "surviving_prefill_count": len(surv_pref),
        "surviving_decode_count": len(surv_dec),
        "pools_min_tpot_floor_ms": min(dec_floors) if dec_floors else None,
        "pools_min_hbm_gb": min(pool_hbms) if pool_hbms else None,
        "pool_concurrencies": sorted(
            {rec.concurrency for rec in (*surv_dec, *surv_pref) if rec.concurrency > 0}
        ),
        "truncated": truncated,
    }


def build_solve_payload(
    plan: ServingPlan,
    *,
    chip: ChipSpec,
    **opts: Unpack[_BuildSolvePayloadOpts],
) -> SolvePayload:
    """Build versioned solve JSON payload with analytical provenance and pools."""
    dtypes = opts.get("dtypes")
    model = opts.get("model")
    top_k = opts.get("top_k")
    topologies = opts.get("topologies")
    cli_dcn_gbit_per_s = opts.get("cli_dcn_gbit_per_s")
    dc_cache: dict[int, dict[str, object]] = {}
    all_top_pts = top_layouts(plan, None)
    all_top_roles = top_layout_roles(all_top_pts, plan.frontier, sort_by=plan.sort_by)
    visible_top_roles = (
        all_top_roles[: max(0, top_k)] if top_k is not None else all_top_roles
    )
    top_entries: list[TopKEntry] = [
        {
            "frontier_role": role,
            "margin_vs_rank1_pct": margin,
            "point": dataclass_to_dict(point, cache=dc_cache),
        }
        for point, role, margin in visible_top_roles
    ]
    pins_map = plan.pins or {}
    chip_dict: dict[str, object] = dict(dataclass_to_dict(chip).items())
    chip_dict["jax_version"] = JAX_VERSION
    chip_dict["catalog"] = chip_catalog(chip)
    target_chips = (
        plan.recommended.total_chips if plan.recommended is not None else plan.budget
    )
    visible_candidates = slice_per_concurrency(plan.candidates, top_k)
    visible_prefill = slice_per_concurrency(plan.prefill_pools, top_k)
    visible_decode = slice_per_concurrency(plan.decode_pools, top_k)
    diff_entries = _serialize_hf_config_diffs(dtypes)
    payload: SolvePayload = {
        "model_layers": plan.model_layers,
        "chip": plan.chip,
        "scenario": dataclass_to_dict(plan.scenario),
        "mode": plan.mode,
        "recommended": (
            dataclass_to_dict(plan.recommended, cache=dc_cache)
            if plan.recommended is not None
            else None
        ),
        "frontier": tuple(
            dataclass_to_dict(point, cache=dc_cache) for point in plan.frontier
        ),
        "warnings": plan.warnings,
        "candidates": tuple(
            dataclass_to_dict(point, cache=dc_cache) for point in visible_candidates
        ),
        "prefill_pools": tuple(
            dataclass_to_dict(record, cache=dc_cache) for record in visible_prefill
        ),
        "decode_pools": tuple(
            dataclass_to_dict(record, cache=dc_cache) for record in visible_decode
        ),
        "hbm_reserve_gb": plan.hbm_reserve_gb,
        "hbm_utilization": plan.hbm_utilization,
        "sort_by": plan.sort_by,
        "top_k_limit": top_k,
        "search": dataclass_to_dict(plan.search) if plan.search is not None else None,
        "schema": SOLVE_SCHEMA,
        "provenance": _build_provenance_payload(
            plan, dtypes=dtypes, cli_dcn_gbit_per_s=cli_dcn_gbit_per_s
        ),
        "chip_spec": chip_dict,
        "model": model,
        "top_k": top_entries,
        "layer1_envelope": _build_layer1_envelope(plan, truncated=top_k is not None),
        "has_moe": plan.has_moe,
        "single_host_fit": _compute_single_host_fit(
            plan, chip=chip, topologies=topologies
        ),
        "target_chips": target_chips,
        "budget": plan.budget,
        "budget_source": plan.budget_source,
        "max_instances": plan.max_instances,
        "pins": plan.pins,
        "chip_budget": {
            "max_chips": (
                None
                if plan.budget_source == "max_instances"
                else (plan.budget if plan.budget > 0 else None)
            ),
            "budget_source": plan.budget_source,
            "max_instances": plan.max_instances,
            "prefill_topology": pins_map.get("prefill_topology"),
            "decode_topology": pins_map.get("decode_topology"),
            "pd_ratio": pins_map.get("pd_ratio"),
        },
    }
    ordered_by_conc = (
        {}
        if top_k is not None and top_k <= 0
        else ordered_candidates_by_concurrency(plan, top_k=None)
    )
    concurrency_top_k: dict[str, list[TopKEntry]] = {}
    for concurrency, concurrency_points in ordered_by_conc.items():
        eligible_conc = tuple(_filter_eligible(concurrency_points))
        eligible_ids = {id(point) for point in eligible_conc}
        ruled_conc = [
            point for point in concurrency_points if id(point) not in eligible_ids
        ]
        conc_non_dom_ids = _non_dominated_2d_ids(eligible_conc)
        conc_frontier = [
            point for point in eligible_conc if id(point) in conc_non_dom_ids
        ]
        all_rows: list[tuple[ParetoPoint, str, float]] = list(
            top_layout_roles(eligible_conc, conc_frontier, sort_by=plan.sort_by)
        )
        rank1_point = (
            eligible_conc[0]
            if eligible_conc
            else next(
                (
                    point
                    for point in ruled_conc
                    if effective_slo_verdict(point) != SLO_VERDICT_RULED_OUT
                ),
                None,
            )
        )
        rank1_metric = (
            (
                rank1_point.est_interactivity_tok_s
                if plan.sort_by == "interactivity"
                else rank1_point.output_throughput_per_chip
            )
            if rank1_point is not None
            else 0.0
        )
        for point in ruled_conc:
            verdict = effective_slo_verdict(point)
            if verdict != SLO_VERDICT_RULED_OUT and rank1_metric > 0.0:
                val = (
                    point.est_interactivity_tok_s
                    if plan.sort_by == "interactivity"
                    else point.output_throughput_per_chip
                )
                margin_pct = round(
                    ((val - rank1_metric) / rank1_metric) * PERCENT_SCALE, 2
                )
            else:
                margin_pct = 0.0
            all_rows.append((point, verdict, margin_pct))
        visible_rows = all_rows[: max(0, top_k)] if top_k is not None else all_rows
        concurrency_top_k[str(concurrency)] = [
            {
                "frontier_role": role,
                "margin_vs_rank1_pct": margin,
                "point": dataclass_to_dict(point, cache=dc_cache),
            }
            for point, role, margin in visible_rows
        ]
    payload["concurrency_top_k"] = concurrency_top_k
    payload["bound_families_by_concurrency"] = build_bound_families_by_concurrency(
        plan, dc_cache=dc_cache
    )
    payload["solver_assumptions"] = _build_solver_assumptions(plan, chip)
    payload["activation_regime"] = plan.activation_model.regime
    payload["spec_tokens"] = plan.spec_tokens
    payload["mtp_layers"] = plan.mtp_layers
    payload["winner_prefix_hit_range"] = plan.winner_prefix_hit_range
    payload["prefix_hit_crossover_rate"] = plan.prefix_hit_crossover_rate
    if dtypes is not None:
        dtypes_dict: dict[str, object] = dict(dataclass_to_dict(dtypes).items())
        dtypes_dict["hf_config_diffs"] = diff_entries
        payload["dtypes"] = dtypes_dict
    return payload


def format_solve_json(payload: SolvePayload) -> str:
    """Serialize a ``SolvePayload`` mapping as a JSON string."""
    return json.dumps(payload, allow_nan=False)


def emit_ceiling_rows(
    plan: ServingPlan,
    *,
    top_k: int | None = None,
) -> list[CeilingRow]:
    """Export ordered candidate rows covering legal candidates in ``plan``."""
    visible = slice_per_concurrency(plan.candidates, top_k)
    dc_cache: dict[int, dict[str, object]] = {}
    return [
        {
            "est_interactivity_tok_s": point.est_interactivity_tok_s,
            "token_throughput_per_chip": point.token_throughput_per_chip,
            "output_throughput_per_chip": point.output_throughput_per_chip,
            "output_throughput_per_slice": point.output_throughput_per_slice,
            "request_rate_qps": point.request_rate_qps,
            "est_ttft_ms": point.est_ttft_ms,
            "est_tpot_ms": point.est_tpot_ms,
            "bound_ttft_ms": point.bound_ttft_ms,
            "bound_tpot_ms": point.bound_tpot_ms,
            "concurrency": point.concurrency,
            "total_chips": point.total_chips,
            "decode_instances": point.decode_pool.instances,
            "prefill_instances": (
                point.prefill_pool.instances if point.prefill_pool is not None else None
            ),
            "mode": point.mode,
            "binding_unit": point.binding,
            "min_decode_seqs": point.min_decode_seqs,
            "floor_throughput_per_chip": point.floor_throughput_per_chip,
            "floor_output_throughput_per_chip": point.floor_output_throughput_per_chip,
            "floor_output_throughput_per_slice": (
                point.floor_output_throughput_per_slice
            ),
            "floor_request_rate_qps": point.floor_request_rate_qps,
            "slo_met": point.slo_met,
            "slo_verdict": effective_slo_verdict(point),
            "is_pareto": point.is_pareto,
            "decode_topology": point.decode_pool.topology,
            "decode_parallelism": format_parallelism(
                dataclass_to_dict(point.decode_pool, cache=dc_cache)
            ),
            "decode_residual": point.decode_pool.residual,
            "decode_moe_dispatch": point.decode_pool.moe_dispatch,
            "decode_pp_layer_partition": point.decode_pool.pp_layer_partition,
            "prefill_topology": (
                point.prefill_pool.topology if point.prefill_pool is not None else None
            ),
            "prefill_parallelism": (
                format_parallelism(
                    dataclass_to_dict(point.prefill_pool, cache=dc_cache)
                )
                if point.prefill_pool is not None
                else None
            ),
            "prefill_residual": (
                point.prefill_pool.residual if point.prefill_pool is not None else None
            ),
            "prefill_moe_dispatch": (
                point.prefill_pool.moe_dispatch
                if point.prefill_pool is not None
                else None
            ),
            "prefill_pp_layer_partition": (
                point.prefill_pool.pp_layer_partition
                if point.prefill_pool is not None
                else None
            ),
        }
        for point in visible
    ]

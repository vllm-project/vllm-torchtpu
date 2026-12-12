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
"""Layout-family grouping, per-concurrency ordering, and reference ranking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

from .constants import (
    DEFAULT_TOP_K,
    SLO_VERDICT_RULED_OUT,
)
from .modules import LayoutAxes, format_layout_label
from .schema import (
    BoundFamilyEntry,
    ParetoPoint,
    PoolFloorRecord,
    PoolMeshPlan,
    PoolVerdictQuery,
    ReferenceLayoutReport,
    ServingPlan,
    SolvePayload,
    SortBy,
    TrafficScenario,
    _point_struct_key,
    _pool_key,
    candidate_sort_key,
    dataclass_to_dict,
    effective_slo_verdict,
    format_parallelism,
    pool_record_verdict,
    tpot_slo_applies,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .constants import SloVerdict
_REF_AXIS_MAP: Final[dict[str, str]] = {
    "TP": "tp",
    "DP": "dp",
    "EP": "ep",
    "PP": "pp",
    "PCP": "pcp",
    "DCP": "kv_split",
}
_EXPECTED_DISAGG_POOL_PARTS: Final[int] = 2
_INSTANCE_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^(\d+)[xX]\s+(.+)$")
_TOPOLOGY_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(\d+(?:x\d+)+)\s+(.+)$", re.IGNORECASE
)

__all__ = [
    "attach_reference_report",
    "build_bound_families_by_concurrency",
    "candidate_matches_layout",
    "ordered_candidates_by_concurrency",
    "parse_layout",
    "parse_layout_specs",
    "reference_layout_report",
    "strict_rank",
]


def strict_rank(
    value: float,
    values: Sequence[float],
    *,
    lower_is_better: bool,
) -> int:
    """Return 1 plus the number of entries strictly better than ``value``."""
    if lower_is_better:
        return 1 + sum(1 for other in values if other < value)
    return 1 + sum(1 for other in values if other > value)


def _point_tpot_floor_ms(
    point: ParetoPoint,
    *,
    accept_len: float = 1.0,
    use_envelope: bool = False,
) -> float:
    """Return active decode TPOT lower bound (ms) for a candidate point."""
    if use_envelope and point.envelope_tpot_ms > 0.0:
        return point.envelope_tpot_ms
    if point.bound_tpot_ms > 0.0:
        return point.bound_tpot_ms
    if point.decode_floor is not None:
        return point.decode_floor.hard_floor_ms / max(1.0, accept_len)
    return point.est_tpot_ms


def _point_ttft_floor_ms(
    point: ParetoPoint,
    *,
    use_envelope: bool = False,
) -> float:
    """Return active prefill TTFT lower bound (ms) for a candidate point."""
    if use_envelope and point.envelope_ttft_ms > 0.0:
        return point.envelope_ttft_ms
    if point.bound_ttft_ms > 0.0:
        return point.bound_ttft_ms
    return point.est_ttft_ms


def _pool_mesh_family(pool: PoolMeshPlan | None) -> tuple[object, ...] | None:
    """Return mesh family key ignoring KV split and MoE dispatch variant."""
    if pool is None:
        return None
    return (
        pool.topology,
        pool.instances,
        pool.tp,
        pool.dp,
        pool.ep,
        pool.pp,
        pool.pcp,
    )


def _bound_family_key(
    point: ParetoPoint,
) -> tuple[str, tuple[object, ...] | None, tuple[object, ...] | None]:
    """Return structural (mode, prefill_mesh_family, decode_mesh_family) key."""
    return (
        point.mode,
        _pool_mesh_family(point.prefill_pool),
        _pool_mesh_family(point.decode_pool),
    )


def _ordered_concurrency_candidates(
    points: Sequence[ParetoPoint],
    *,
    sort_by: SortBy,
    limit: int | None,
) -> tuple[ParetoPoint, ...]:
    """Order all legal candidates at one concurrency and optionally cut to limit."""
    ordered = sorted(
        points,
        key=lambda point: candidate_sort_key(point, sort_by),
    )
    if limit is not None:
        return tuple(ordered[:limit])
    return tuple(ordered)


def ordered_candidates_by_concurrency(
    plan: ServingPlan,
    top_k: int | None = None,
) -> dict[int, tuple[ParetoPoint, ...]]:
    """Return ordered legal layouts per concurrency, cutting to ``top_k`` when set."""
    if (top_k is not None and top_k <= 0) or not plan.candidates:
        return {}
    by_concurrency: dict[int, list[ParetoPoint]] = {}
    for point in plan.candidates:
        by_concurrency.setdefault(point.concurrency, []).append(point)
    return {
        concurrency: _ordered_concurrency_candidates(
            by_concurrency[concurrency],
            sort_by=plan.sort_by,
            limit=top_k,
        )
        for concurrency in sorted(by_concurrency)
    }


def _pool_family_label(pool: PoolMeshPlan) -> str:
    """Format mesh topology and non-DCP parallelism label for one pool."""
    topology = (
        f"{pool.instances}x {pool.topology}" if pool.instances > 1 else pool.topology
    )
    axes_label = format_layout_label(
        LayoutAxes(
            tp=pool.tp,
            dp=pool.dp,
            ep=pool.ep,
            pp=pool.pp,
            pcp=pool.pcp,
        )
    )
    return f"{topology} {axes_label}"


def _bound_family_label(point: ParetoPoint) -> tuple[str, ...]:
    """Build human-readable multi-part family label tuple for bound tables."""
    decode_label = _pool_family_label(point.decode_pool)
    if point.prefill_pool is None:
        return (point.mode, decode_label)
    prefill_label = _pool_family_label(point.prefill_pool)
    return (point.mode, f"P:{prefill_label}", f"D:{decode_label}")


@dataclass(frozen=True, slots=True)
class _BoundFamilySummary:
    """Intermediate sortable family summary for one concurrency level."""

    sort_key: tuple[bool, float, float, float, bool, float, int, tuple[str, ...]]
    payload: BoundFamilyEntry


def _candidate_member_tie_key(point: ParetoPoint) -> tuple[object, ...]:
    """Return deterministic tie-break key across equal-bound candidate members."""
    pref = point.prefill_pool
    dec = point.decode_pool
    return (
        point.total_chips,
        str(_point_struct_key(point)),
        dec.moe_dispatch,
        dec.residual,
        pref.moe_dispatch if pref is not None else "",
        pref.residual if pref is not None else "",
        point.binding,
    )


def _summarize_bound_family(
    family_label: tuple[str, ...],
    group: Sequence[ParetoPoint],
    *,
    accept_len: float = 1.0,
    use_envelope: bool = False,
    dc_cache: dict[int, dict[str, object]] | None = None,
) -> _BoundFamilySummary:
    """Aggregate one structural family into per-metric bound envelopes.

    ``min_bound_tpot_ms`` and ``min_bound_ttft_ms`` are independent per-metric
    minima over active family members.
    """
    active = [
        point
        for point in group
        if effective_slo_verdict(point) != SLO_VERDICT_RULED_OUT
    ]
    any_not_ruled_out = bool(active)
    pool = active if any_not_ruled_out else list(group)
    sorted_members = sorted(
        pool,
        key=lambda point: (
            _point_tpot_floor_ms(
                point, accept_len=accept_len, use_envelope=use_envelope
            ),
            _point_tpot_floor_ms(point, accept_len=accept_len),
            _point_ttft_floor_ms(point),
            not point.is_pareto,
            -point.output_throughput_per_chip,
            _candidate_member_tie_key(point),
        ),
    )
    best_point = sorted_members[0]
    any_pareto = any(point.is_pareto for point in pool)
    min_bound_tpot = min(
        _point_tpot_floor_ms(point, accept_len=accept_len) for point in pool
    )
    min_bound_ttft = min(_point_ttft_floor_ms(point) for point in pool)
    min_env_tpot = min(
        _point_tpot_floor_ms(point, accept_len=accept_len, use_envelope=True)
        for point in pool
    )
    min_env_ttft = min(_point_ttft_floor_ms(point, use_envelope=True) for point in pool)
    active_tpot = min_env_tpot if use_envelope else min_bound_tpot
    cache = dc_cache if dc_cache is not None else {}
    members: list[dict[str, object]] = [
        dataclass_to_dict(point, cache=cache) for point in sorted_members
    ]
    payload: BoundFamilyEntry = {
        "rank": 0,
        "family": family_label,
        "min_bound_tpot_ms": min_bound_tpot,
        "min_bound_ttft_ms": min_bound_ttft,
        "min_envelope_tpot_ms": min_env_tpot,
        "min_envelope_ttft_ms": min_env_ttft,
        "binding": best_point.binding,
        "any_not_ruled_out": any_not_ruled_out,
        "member_count": len(members),
        "members": members,
    }
    return _BoundFamilySummary(
        sort_key=(
            not any_not_ruled_out,
            active_tpot,
            min_bound_tpot,
            min_bound_ttft,
            not any_pareto,
            -best_point.output_throughput_per_chip,
            best_point.total_chips,
            family_label,
        ),
        payload=payload,
    )


def _summarize_pool_record_family(
    family_label: tuple[str, ...],
    group: Sequence[PoolFloorRecord],
    *,
    scenario: TrafficScenario | None = None,
    dc_cache: dict[int, dict[str, object]] | None = None,
) -> _BoundFamilySummary:
    """Aggregate one single-pool record family into role-specific bound metadata."""
    if scenario is not None:
        active = [
            record
            for record in group
            if pool_record_verdict(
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
            != SLO_VERDICT_RULED_OUT
        ]
    else:
        active = [record for record in group if record.slo_met]
    any_slo_met = bool(active)
    pool = active if any_slo_met else list(group)
    is_decode = pool[0].role == "decode"
    sorted_members = sorted(
        pool,
        key=lambda record: (
            (
                record.tpot_floor_ms
                if is_decode and record.tpot_floor_ms is not None
                else (
                    record.ttft_floor_ms
                    if not is_decode and record.ttft_floor_ms is not None
                    else float("inf")
                )
            ),
            not record.is_pareto,
            -record.output_throughput_per_chip,
            record.pool.chips_per_instance * record.pool.instances,
            str(_pool_key(record.pool)),
            record.pool.moe_dispatch,
            record.pool.residual,
            record.binding,
        ),
    )
    best_record = sorted_members[0]
    any_pareto = any(record.is_pareto for record in pool)
    min_tpot: float | None = (
        min(
            (
                record.tpot_floor_ms
                for record in pool
                if record.tpot_floor_ms is not None
            ),
            default=None,
        )
        if is_decode
        else None
    )
    min_ttft: float | None = (
        min(
            (
                record.ttft_floor_ms
                for record in pool
                if record.ttft_floor_ms is not None
            ),
            default=None,
        )
        if not is_decode
        else None
    )
    primary_bound = (
        min_tpot
        if is_decode and min_tpot is not None
        else (min_ttft if not is_decode and min_ttft is not None else float("inf"))
    )
    min_bound_tpot = min_tpot if min_tpot is not None else float("inf")
    min_bound_ttft = min_ttft if min_ttft is not None else float("inf")
    cache = dc_cache if dc_cache is not None else {}
    members: list[dict[str, object]] = [
        dataclass_to_dict(record, cache=cache) for record in sorted_members
    ]
    payload: BoundFamilyEntry = {
        "rank": 0,
        "family": family_label,
        "min_bound_tpot_ms": min_tpot,
        "min_bound_ttft_ms": min_ttft,
        "binding": best_record.binding,
        "any_not_ruled_out": any_slo_met,
        "member_count": len(members),
        "members": members,
    }
    return _BoundFamilySummary(
        sort_key=(
            not any_slo_met,
            primary_bound,
            min_bound_tpot,
            min_bound_ttft,
            not any_pareto,
            -best_record.output_throughput_per_chip,
            best_record.pool.chips_per_instance * best_record.pool.instances,
            family_label,
        ),
        payload=payload,
    )


def _assign_family_ranks(
    summaries: Sequence[_BoundFamilySummary],
) -> list[BoundFamilyEntry]:
    """Sort bound-family summaries and assign 1-based rank indices."""
    ranked: list[BoundFamilyEntry] = []
    for rank, item in enumerate(
        sorted(summaries, key=lambda summary: summary.sort_key), start=1
    ):
        entry: BoundFamilyEntry = {**item.payload, "rank": rank}
        ranked.append(entry)
    return ranked


def _rank_pool_role_families(
    records: Sequence[PoolFloorRecord],
    *,
    scenario: TrafficScenario | None = None,
    dc_cache: dict[int, dict[str, object]] | None = None,
) -> list[BoundFamilyEntry]:
    """Group and rank single-role pool floor records by their active bound."""
    grouped: dict[tuple[object, ...], list[PoolFloorRecord]] = {}
    labels: dict[tuple[object, ...], tuple[str, ...]] = {}
    for record in records:
        key = (record.role, _pool_mesh_family(record.pool))
        if key not in grouped:
            grouped[key] = [record]
            labels[key] = (record.role, _pool_family_label(record.pool))
        else:
            grouped[key].append(record)
    summaries = [
        _summarize_pool_record_family(
            labels[key], group, scenario=scenario, dc_cache=dc_cache
        )
        for key, group in grouped.items()
    ]
    return _assign_family_ranks(summaries)


def _build_pool_families_by_concurrency(
    records: Sequence[PoolFloorRecord],
    *,
    scenario: TrafficScenario | None = None,
    dc_cache: dict[int, dict[str, object]] | None = None,
) -> dict[str, list[BoundFamilyEntry]]:
    """Group per-pool floor records by (role, mesh_family), ranking roles separately."""
    cache = dc_cache if dc_cache is not None else {}
    by_concurrency: dict[int, list[PoolFloorRecord]] = {}
    for record in records:
        by_concurrency.setdefault(record.concurrency, []).append(record)
    result: dict[str, list[BoundFamilyEntry]] = {}
    for concurrency in sorted(by_concurrency):
        conc_records = by_concurrency[concurrency]
        decode_ranked = _rank_pool_role_families(
            [record for record in conc_records if record.role == "decode"],
            scenario=scenario,
            dc_cache=cache,
        )
        prefill_ranked = _rank_pool_role_families(
            [record for record in conc_records if record.role == "prefill"],
            scenario=scenario,
            dc_cache=cache,
        )
        result[str(concurrency)] = [*decode_ranked, *prefill_ranked]
    return result


def build_bound_families_by_concurrency(
    plan: ServingPlan,
    dc_cache: dict[int, dict[str, object]] | None = None,
) -> dict[str, list[BoundFamilyEntry]]:
    """Group and rank layout families per pool by active lower bound per concurrency."""
    cache = dc_cache if dc_cache is not None else {}
    if not plan.candidates:
        pool_records = (*plan.decode_pools, *plan.prefill_pools)
        if not pool_records:
            return {}
        return _build_pool_families_by_concurrency(
            pool_records, scenario=plan.scenario, dc_cache=cache
        )
    accept_len = max(1.0, plan.scenario.accept_len)
    by_concurrency: dict[int, list[ParetoPoint]] = {}
    for point in plan.candidates:
        by_concurrency.setdefault(point.concurrency, []).append(point)
    result: dict[str, list[BoundFamilyEntry]] = {}
    for concurrency in sorted(by_concurrency):
        grouped: dict[tuple[object, ...], list[ParetoPoint]] = {}
        labels: dict[tuple[object, ...], tuple[str, ...]] = {}
        for point in by_concurrency[concurrency]:
            key = _bound_family_key(point)
            if key not in grouped:
                grouped[key] = [point]
                labels[key] = _bound_family_label(point)
            else:
                grouped[key].append(point)
        use_env = plan.activation_model.prunes_on_envelope
        summaries = [
            _summarize_bound_family(
                labels[key],
                group,
                accept_len=accept_len,
                use_envelope=use_env,
                dc_cache=cache,
            )
            for key, group in grouped.items()
        ]
        result[str(concurrency)] = _assign_family_ranks(summaries)
    return result


def _extract_pool_prefixes(pool_text: str) -> tuple[str, int | None, str | None]:
    """Strip optional Nx instance and slice topology prefixes from one pool."""
    remainder = pool_text.strip()
    if not remainder:
        msg = f"empty layout string: {pool_text!r}"
        raise ValueError(msg)
    instances: int | None = None
    topology: str | None = None
    inst_match = _INSTANCE_PREFIX_RE.match(remainder)
    if inst_match is not None:
        instances = int(inst_match.group(1))
        if instances < 1:
            msg = f"instance count must be at least 1: {pool_text!r}"
            raise ValueError(msg)
        remainder = inst_match.group(2).strip()
    topo_match = _TOPOLOGY_PREFIX_RE.match(remainder)
    if topo_match is not None:
        topology = topo_match.group(1).lower()
        remainder = topo_match.group(2).strip()
    if instances is None:
        inst_after = _INSTANCE_PREFIX_RE.match(remainder)
        if inst_after is not None:
            instances = int(inst_after.group(1))
            if instances < 1:
                msg = f"instance count must be at least 1: {pool_text!r}"
                raise ValueError(msg)
            remainder = inst_after.group(2).strip()
    return remainder, instances, topology


def _parse_single_pool_spec(pool_text: str) -> tuple[dict[str, int], str | None]:
    """Parse one pool layout string into (axes, optional slice topology)."""
    axes_text, instances, topology = _extract_pool_prefixes(pool_text)
    raw_tokens = re.split(r"\s*[xX]\s*", axes_text)
    seen_axes: set[str] = set()
    axis_values: dict[str, int] = dict.fromkeys(_REF_AXIS_MAP.values(), 1)
    if instances is not None:
        axis_values["instances"] = instances
    for raw_token in raw_tokens:
        token = raw_token.strip()
        if not token:
            msg = f"empty axis token in layout: {pool_text!r}"
            raise ValueError(msg)
        match = re.fullmatch(r"([a-zA-Z]+)(\d+)", token)
        if not match:
            msg = f"malformed parallelism axis token: {token!r}"
            raise ValueError(msg)
        axis_name = match.group(1).upper()
        if axis_name not in _REF_AXIS_MAP:
            msg = f"unknown parallelism axis in layout: {token!r}"
            raise ValueError(msg)
        if axis_name in seen_axes:
            msg = f"axis given twice in layout: {token!r}"
            raise ValueError(msg)
        seen_axes.add(axis_name)
        axis_degree = int(match.group(2))
        if axis_degree < 1:
            msg = f"parallelism degree must be at least 1: {token!r}"
            raise ValueError(msg)
        axis_values[_REF_AXIS_MAP[axis_name]] = axis_degree
    return axis_values, topology


def _parse_disagg_layout_parts(
    layout_text: str, pool_parts: Sequence[str]
) -> tuple[str, str]:
    """Extract prefill and decode pool strings from disaggregated layout parts."""
    if len(pool_parts) != _EXPECTED_DISAGG_POOL_PARTS:
        msg = (
            f"disaggregated layout requires two parts separated by '/': {layout_text!r}"
        )
        raise ValueError(msg)
    prefill_part: str | None = None
    decode_part: str | None = None
    for part in pool_parts:
        upper_part = part.upper()
        if upper_part.startswith("P:"):
            if prefill_part is not None:
                msg = f"multiple prefill parts in layout: {part!r}"
                raise ValueError(msg)
            prefill_part = part[2:].strip()
        elif upper_part.startswith("D:"):
            if decode_part is not None:
                msg = f"multiple decode parts in layout: {part!r}"
                raise ValueError(msg)
            decode_part = part[2:].strip()
        else:
            msg = (
                f"unrecognized pool prefix in layout (expected 'P:' or 'D:'): {part!r}"
            )
            raise ValueError(msg)
    if prefill_part is None:
        msg = f"layout needs a prefill part: {layout_text!r}"
        raise ValueError(msg)
    if decode_part is None:
        msg = f"layout needs a decode part: {layout_text!r}"
        raise ValueError(msg)
    return prefill_part, decode_part


def _parse_disagg_layout_specs(
    layout_text: str, stripped_layout: str
) -> tuple[dict[str, dict[str, int]], dict[str, str | None]]:
    """Parse disaggregated layout text into axes and optional topologies."""
    pool_parts = [part.strip() for part in stripped_layout.split("/")]
    prefill_part, decode_part = _parse_disagg_layout_parts(layout_text, pool_parts)
    prefill_axes, prefill_topo = _parse_single_pool_spec(prefill_part)
    decode_axes, decode_topo = _parse_single_pool_spec(decode_part)
    return (
        {"prefill": prefill_axes, "decode": decode_axes},
        {"prefill": prefill_topo, "decode": decode_topo},
    )


def _parse_single_layout_specs(
    layout_text: str, stripped_layout: str
) -> tuple[dict[str, dict[str, int]], dict[str, str | None]]:
    """Parse single-pool layout text into decode axes and optional topology."""
    decode_text = stripped_layout
    if decode_text.upper().startswith("D:"):
        decode_text = decode_text[2:].strip()
    elif decode_text.upper().startswith("P:"):
        msg = f"layout needs a decode part: {layout_text!r}"
        raise ValueError(msg)
    decode_axes, decode_topo = _parse_single_pool_spec(decode_text)
    return {"decode": decode_axes}, {"decode": decode_topo}


def parse_layout_specs(
    layout_text: str,
) -> tuple[dict[str, dict[str, int]], dict[str, str | None]]:
    """Parse reference layout specification into axes and optional slice topologies."""
    stripped_layout = layout_text.strip()
    if not stripped_layout:
        msg = f"empty layout text: {layout_text!r}"
        raise ValueError(msg)
    if "/" in stripped_layout:
        return _parse_disagg_layout_specs(layout_text, stripped_layout)
    return _parse_single_layout_specs(layout_text, stripped_layout)


def parse_layout(layout_text: str) -> dict[str, dict[str, int]]:
    """Parse reference layout specification into decode and optional prefill axes."""
    parsed_axes, _ = parse_layout_specs(layout_text)
    return parsed_axes


def _pool_matches_axes(
    pool: PoolMeshPlan,
    axes: Mapping[str, int],
    requested_topology: str | None = None,
) -> bool:
    """Check if a pool mesh plan matches exact reference axes and optional topology."""
    if requested_topology is not None and pool.topology != requested_topology:
        return False
    if "instances" in axes and pool.instances != axes["instances"]:
        return False
    return (
        pool.tp == axes["tp"]
        and pool.dp == axes["dp"]
        and pool.ep == axes["ep"]
        and pool.pp == axes["pp"]
        and pool.pcp == axes["pcp"]
        and pool.kv_split == axes["kv_split"]
    )


def candidate_matches_layout(
    candidate: ParetoPoint,
    parsed_layout: Mapping[str, Mapping[str, int]],
    parsed_topologies: Mapping[str, str | None] | None = None,
) -> bool:
    """Check if a candidate matches reference decode and prefill pools."""
    topo_map = parsed_topologies or {}
    if not _pool_matches_axes(
        candidate.decode_pool,
        parsed_layout["decode"],
        requested_topology=topo_map.get("decode"),
    ):
        return False
    if "prefill" in parsed_layout:
        if candidate.prefill_pool is None:
            return False
        return _pool_matches_axes(
            candidate.prefill_pool,
            parsed_layout["prefill"],
            requested_topology=topo_map.get("prefill"),
        )
    return candidate.prefill_pool is None


type _PoolAxisKey = tuple[str, int, int, int, int, int, int, int]


def _pool_axis_key(pool: PoolMeshPlan | None) -> _PoolAxisKey | None:
    """Return topology, instance count, and parallelism axes for peer grouping."""
    if pool is None:
        return None
    return (
        pool.topology,
        pool.instances,
        pool.tp,
        pool.dp,
        pool.ep,
        pool.pp,
        pool.pcp,
        pool.kv_split,
    )


def _point_axis_layout_key(
    point: ParetoPoint,
) -> tuple[str, _PoolAxisKey | None, _PoolAxisKey | None]:
    """Return (mode, prefill_peer_key, decode_peer_key) for peer grouping."""
    return (
        point.mode,
        _pool_axis_key(point.prefill_pool),
        _pool_axis_key(point.decode_pool),
    )


def _format_parsed_pool_layout(
    axes: Mapping[str, int],
    topology: str | None = None,
) -> str:
    """Format parsed pool axes while preserving any explicit Nx and topology."""
    base_layout = format_parallelism(axes)
    topo_prefix = f"{topology} " if topology is not None else ""
    if "instances" in axes:
        return f"{axes['instances']}x {topo_prefix}{base_layout}"
    return f"{topo_prefix}{base_layout}"


def _format_candidate_layout(point: ParetoPoint) -> str:
    """Format a candidate topology, instance count, and parallelism axes as text."""
    decode_prefix = (
        f"{point.decode_pool.instances}x " if point.decode_pool.instances > 1 else ""
    )
    decode_dict = cast("dict[str, object]", dataclass_to_dict(point.decode_pool))
    decode_text = (
        f"{decode_prefix}{point.decode_pool.topology} {format_parallelism(decode_dict)}"
    )
    if point.prefill_pool is None:
        return decode_text
    prefill_prefix = (
        f"{point.prefill_pool.instances}x " if point.prefill_pool.instances > 1 else ""
    )
    prefill_dict = cast("dict[str, object]", dataclass_to_dict(point.prefill_pool))
    prefill_text = (
        f"{prefill_prefix}{point.prefill_pool.topology} "
        f"{format_parallelism(prefill_dict)}"
    )
    return f"P: {prefill_text} / D: {decode_text}"


def _find_ordered_family_peer(
    serving_plan: ServingPlan,
    target_point: ParetoPoint | None,
    *,
    top_k: int | None = DEFAULT_TOP_K,
) -> tuple[bool, str | None]:
    """Return whether target_point mesh family has a top-k ordered peer."""
    if target_point is None:
        return False, None
    ordered_by_conc = ordered_candidates_by_concurrency(serving_plan, top_k=top_k)
    target_family = _bound_family_key(target_point)
    for peer in ordered_by_conc.get(target_point.concurrency, ()):
        if _bound_family_key(peer) == target_family:
            return True, _format_candidate_layout(peer)
    return False, None


def _format_ruled_out_reason(candidate: ParetoPoint, serving_plan: ServingPlan) -> str:
    """Format physical bound vs SLO margin explaining why candidate was ruled out."""
    use_envelope = serving_plan.activation_model.prunes_on_envelope
    active_tpot_ms = (
        candidate.envelope_tpot_ms if use_envelope else candidate.bound_tpot_ms
    )
    active_ttft_ms = (
        candidate.envelope_ttft_ms if use_envelope else candidate.bound_ttft_ms
    )
    violations: list[str] = []
    if (
        tpot_slo_applies(serving_plan.scenario.osl, serving_plan.scenario.tpot_slo_ms)
        and serving_plan.scenario.tpot_slo_ms is not None
        and active_tpot_ms > serving_plan.scenario.tpot_slo_ms
    ):
        margin_ms = active_tpot_ms - serving_plan.scenario.tpot_slo_ms
        violations.append(
            f"TPOT lower bound {active_tpot_ms:.3f} ms exceeds TPOT SLO "
            f"{serving_plan.scenario.tpot_slo_ms:.3f} ms (+{margin_ms:.3f} ms)"
        )
    if (
        serving_plan.scenario.ttft_slo_ms is not None
        and active_ttft_ms > serving_plan.scenario.ttft_slo_ms
    ):
        margin_ms = active_ttft_ms - serving_plan.scenario.ttft_slo_ms
        violations.append(
            f"TTFT lower bound {active_ttft_ms:.2f} ms exceeds TTFT SLO "
            f"{serving_plan.scenario.ttft_slo_ms:.2f} ms (+{margin_ms:.2f} ms)"
        )
    if violations:
        return "; ".join(violations)
    return (
        "ruled out by closed-loop capacity ceiling "
        f"(TPOT bound {active_tpot_ms:.3f} ms, TTFT bound {active_ttft_ms:.2f} ms)"
    )


def _point_diagnostics(
    point: ParetoPoint | None,
) -> tuple[
    SloVerdict | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    """Extract uniform scalar bound and memory diagnostic fields for one candidate."""
    if point is None:
        return (None, None, None, None, None, None)
    hbm_used_gb = point.decode_pool.hbm_used_gb
    if point.prefill_pool is not None:
        hbm_used_gb = max(hbm_used_gb, point.prefill_pool.hbm_used_gb)
    return (
        effective_slo_verdict(point),
        point.bound_tpot_ms,
        point.bound_ttft_ms,
        point.floor_throughput_per_chip,
        hbm_used_gb,
        point.min_decode_seqs,
    )


def reference_layout_report(
    plan: ServingPlan,
    layout_text: str,
    rejected_by: str,
    *,
    top_k: int | None = DEFAULT_TOP_K,
) -> ReferenceLayoutReport:
    """Compile reference layout ranking report against same-concurrency peers."""
    parsed_layout, parsed_topologies = parse_layout_specs(layout_text)
    if "prefill" in parsed_layout:
        pref_fmt = _format_parsed_pool_layout(
            parsed_layout["prefill"], parsed_topologies.get("prefill")
        )
        dec_fmt = _format_parsed_pool_layout(
            parsed_layout["decode"], parsed_topologies.get("decode")
        )
        normalized_layout = f"P: {pref_fmt} / D: {dec_fmt}"
    else:
        normalized_layout = _format_parsed_pool_layout(
            parsed_layout["decode"], parsed_topologies.get("decode")
        )

    accept_len = max(1.0, plan.scenario.accept_len)
    use_envelope = plan.activation_model.prunes_on_envelope
    all_searched = (
        (*plan.candidates, *plan.ruled_out_candidates)
        if plan.ruled_out_candidates
        else plan.candidates
    )
    matching_candidates = [
        candidate
        for candidate in all_searched
        if candidate_matches_layout(candidate, parsed_layout, parsed_topologies)
    ]
    found = len(matching_candidates) > 0
    diag_point: ParetoPoint | None = None

    if found:
        best_candidate = min(
            matching_candidates,
            key=lambda candidate: candidate_sort_key(candidate, plan.sort_by),
        )
        ruled_out = effective_slo_verdict(best_candidate) == SLO_VERDICT_RULED_OUT
        best_layout_key = _point_axis_layout_key(best_candidate)
        matching_same_concurrency = [
            candidate
            for candidate in plan.candidates
            if candidate.concurrency == best_candidate.concurrency
            and _point_axis_layout_key(candidate) == best_layout_key
            and (ruled_out or effective_slo_verdict(candidate) != SLO_VERDICT_RULED_OUT)
        ]
        if not matching_same_concurrency:
            matching_same_concurrency = [
                candidate
                for candidate in all_searched
                if candidate.concurrency == best_candidate.concurrency
                and _point_axis_layout_key(candidate) == best_layout_key
                and (
                    ruled_out
                    or effective_slo_verdict(candidate) != SLO_VERDICT_RULED_OUT
                )
            ]
        matching_ids = {id(candidate) for candidate in matching_same_concurrency}
        non_matching_by_layout: dict[
            tuple[str, _PoolAxisKey | None, _PoolAxisKey | None],
            list[ParetoPoint],
        ] = {}
        for candidate in plan.candidates:
            if (
                candidate.concurrency == best_candidate.concurrency
                and id(candidate) not in matching_ids
                and (
                    ruled_out
                    or effective_slo_verdict(candidate) != SLO_VERDICT_RULED_OUT
                )
            ):
                non_matching_by_layout.setdefault(
                    _point_axis_layout_key(candidate), []
                ).append(candidate)
        reference_bound = min(
            _point_tpot_floor_ms(
                candidate, accept_len=accept_len, use_envelope=use_envelope
            )
            for candidate in matching_same_concurrency
        )
        other_bounds = [
            min(
                _point_tpot_floor_ms(
                    candidate, accept_len=accept_len, use_envelope=use_envelope
                )
                for candidate in group
            )
            for group in non_matching_by_layout.values()
        ]
        num_candidates = 1 + len(non_matching_by_layout)
        rank_by_tpot_bound: int | None = strict_rank(
            reference_bound, other_bounds, lower_is_better=True
        )
        reference_throughput = max(
            candidate.output_throughput_per_chip
            for candidate in matching_same_concurrency
        )
        other_throughputs = [
            max(candidate.output_throughput_per_chip for candidate in group)
            for group in non_matching_by_layout.values()
        ]
        rank_by_estimated_throughput: int | None = strict_rank(
            reference_throughput, other_throughputs, lower_is_better=False
        )
        reference_concurrency: int | None = best_candidate.concurrency
        diag_point = best_candidate
        final_rejection_reason = ""
        if ruled_out:
            final_rejection_reason = _format_ruled_out_reason(best_candidate, plan)
        candidate_point_dict: Mapping[str, object] | None = cast(
            "dict[str, object]", dataclass_to_dict(best_candidate)
        )
    else:
        num_candidates = len(
            {_point_axis_layout_key(candidate) for candidate in plan.candidates}
        )
        ruled_out = False
        reference_concurrency = None
        rank_by_tpot_bound = None
        rank_by_estimated_throughput = None
        candidate_point_dict = None
        final_rejection_reason = rejected_by

    family_in_ordered_top_k, ordered_family_peer = _find_ordered_family_peer(
        plan, diag_point, top_k=top_k
    )
    (
        slo_verdict,
        bound_tpot_ms,
        bound_ttft_ms,
        floor_throughput_per_chip,
        hbm_used_gb,
        min_decode_seqs,
    ) = _point_diagnostics(diag_point)
    return {
        "layout": normalized_layout,
        "found": found,
        "ruled_out": ruled_out,
        "concurrency": reference_concurrency,
        "candidates": num_candidates,
        "rank_by_tpot_bound": rank_by_tpot_bound,
        "rank_by_estimated_throughput": rank_by_estimated_throughput,
        "point": candidate_point_dict,
        "family_in_ordered_top_k": family_in_ordered_top_k,
        "ordered_family_peer": ordered_family_peer,
        "rejected_by": final_rejection_reason,
        "slo_verdict": slo_verdict,
        "bound_tpot_ms": bound_tpot_ms,
        "bound_ttft_ms": bound_ttft_ms,
        "floor_throughput_per_chip": floor_throughput_per_chip,
        "hbm_used_gb": hbm_used_gb,
        "min_decode_seqs": min_decode_seqs,
    }


def attach_reference_report(
    payload: SolvePayload,
    reference: Mapping[str, object],
) -> SolvePayload:
    """Attach a physics reference-layout report to a solve payload."""
    updated = dict(payload)
    updated["reference"] = dict(reference)
    return cast("SolvePayload", updated)

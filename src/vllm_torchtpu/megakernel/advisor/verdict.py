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
"""Physics-only fusion scope verdict engine and search utilities."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import groupby
from math import ceil, gcd
from types import MappingProxyType
from typing import TYPE_CHECKING, overload

from vllm_torchtpu.megakernel.core import errors

from . import models
from .chips import ChipSpec, resolve_chip_spec
from .constants import (
    BOUNDARY_SYNC_HOP_FACTOR,
    BYTES_PER_GB,
    BYTES_PER_MB,
    COLLECTIVE_PATH_IN_KERNEL,
    COLLECTIVE_PATH_XLA,
    CORE_LIMITS,
    DECODER_COVERAGE_STATEMENT,
    DEFAULT_CHIP,
    FUSED_ELIGIBLE_PHASES,
    GAIN_BASIS_CALIBRATED_E2E,
    GAIN_BASIS_DEVICE_ONLY,
    LAYER_GROUP_PRICING_NOTE,
    MICROSECONDS_PER_SECOND,
    MULTI_LAYER_FUSED_SCOPES,
    PER_OP_COLLECTIVE_CALL_FACTOR,
    PERCENT_SCALE,
    QUANTILE_DECIMALS,
    SUBLAYER_BOUNDARIES_PER_LAYER,
    TFLOPS_DIVISOR,
    XLA_COLLECTIVE_HBM_STAGING_PASSES,
    canonical_kv_dtype,
)
from .models import (
    ModelProfile,
    ParallelLayout,
    canonicalize_model_name,
    resolve_model_profile,
)
from .roofline import (
    EvaluatedScopes,
    PipelineScopeTotals,
    ScopeContext,
    ScopeEvalOptions,
    critical_path_core_time,
    evaluate_pipeline_stage_totals,
    evaluate_scopes_for_context,
    evaluate_scopes_with_context,
    is_calibrated_trace,
    is_hbm_pool_overflow,
    matching_ar_calls,
    per_op_non_overlapped_comm_us,
    resolve_launch_gap_spec,
)
from .specs import (
    DEFAULT_COST_MODEL_PRIORS,
    DEFAULT_SEARCH_POLICY,
    AdvisorReport,
    CostModelPriors,
    FusionScope,
    GainBasis,
    LayerGroupCandidate,
    LayerGroupSearchReport,
    MeasurementScopeTarget,
    MeasurementsData,
    MoEMode,
    ParallelismComparisonRow,
    ProvenanceMetric,
    ProvenanceTag,
    ScopeEstimate,
    SearchPolicy,
    StepFloorKind,
    WorkloadSpec,
    format_measurements_source,
    load_measurements,
    resolve_scoped_measurements,
)
from .vmem import (
    CoreLegalityContext,
    active_fusion_break_layers,
    can_group_moe_in_scope,
    effective_dcp,
    effective_host_table_hbm_resident,
    effective_moe_mode_for_scope,
    effective_pcp,
    effective_tp,
    equal_layer_partition,
    evaluate_core_legality,
    exceeds_default_buckets,
    format_effective_layout_label,
    fusion_break_layer_groups,
    max_ici_slice_cores,
    mesh_divisibility_reasons,
    scope_per_token_vmem_bytes,
    stage_layer_cuts,
    validate_advise_inputs,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

FLOOR_TIE_EPSILON_US = 1e-6
SECONDS_PER_MICROSECOND = 1.0 / MICROSECONDS_PER_SECOND
MIB_BIT_SHIFT = 20
STEP_DENOM_FLOOR_US = 1e-6
TIME_DENOM_FLOOR_S = 1e-9
ROUND_US_DECIMALS = 2
ROUND_GB_DECIMALS = 3
ROUND_RATIO_DECIMALS = 4
PAIR_COUNT = 2
STEP_SETTLE_HINT = "Supply calibrated step trace measurements for this chip and mesh"
ETA_SETTLE_HINT = "Calibrate achievable unit utilization from XProf"
SUPPORTED_SCOPE_STATUSES = ("baseline", "within_core_limits")
SEARCHED_MOE_MODES: tuple[MoEMode, MoEMode] = ("masked_on_chip", "grouped_on_chip")
SCOPE_VERDICT_MAP: Mapping[FusionScope, str] = MappingProxyType(
    {
        "whole_step": "megakernel_likely",
        "layer_group": "megakernel_likely",
        "single_layer": "fused_layer_likely",
        "per_op": "separate_likely",
    }
)


@dataclass(frozen=True, slots=True)
class _ScopeTotalsView:
    """Unified E2E view of a scope from StagePlan totals or `lat_mult`."""

    bound_us: float
    upper_us: float
    achievable_us: float
    ops: int
    host_head_us: float
    pure_us: float

    @classmethod
    def from_totals(
        cls,
        tot: PipelineScopeTotals,
        gap_floor: float,
    ) -> _ScopeTotalsView:
        """Build `_ScopeTotalsView` from StagePlan `PipelineScopeTotals`."""
        return cls(
            bound_us=tot.e2e_bound_us,
            upper_us=tot.e2e_upper_us,
            achievable_us=tot.e2e_achievable_us,
            ops=tot.e2e_ops,
            host_head_us=tot.host_head_us,
            pure_us=tot.e2e_bound_us - tot.e2e_ops * gap_floor - tot.host_head_us,
        )

    @classmethod
    def from_estimate(
        cls,
        est: ScopeEstimate,
        lat_mult: int,
        gap_floor: float,
        *,
        upper_override_us: float | None = None,
    ) -> _ScopeTotalsView:
        """Build `_ScopeTotalsView` from 1-stage `ScopeEstimate` and multiplier."""
        upper = est.step_upper_us if upper_override_us is None else upper_override_us
        pure_1stg = est.step_bound_us - est.ops_per_step * gap_floor - est.host_head_us
        return cls(
            bound_us=est.step_bound_us * lat_mult,
            upper_us=upper * lat_mult,
            achievable_us=est.step_achievable_us * lat_mult,
            ops=est.ops_per_step * lat_mult,
            host_head_us=est.host_head_us * lat_mult,
            pure_us=pure_1stg * lat_mult,
        )

    def at_gap(self, launch_gap_us: float) -> float:
        """Return step time evaluated at `launch_gap_us` per op."""
        return self.pure_us + self.ops * launch_gap_us + self.host_head_us


@dataclass(frozen=True, slots=True)
class _PriorInterval:
    """Resolved scalar prior, inclusive `[lo, hi]` interval, tag, and source."""

    value_us: float
    lo_us: float
    hi_us: float
    tag: ProvenanceTag
    source: str


@dataclass(frozen=True, slots=True)
class _StepCoveragePrior:
    """Resolved active-step coverage fraction, `[lo, hi]` band, tag, and source."""

    value: float
    band: tuple[float, float]
    tag: ProvenanceTag
    source: str


@dataclass(frozen=True, slots=True)
class _CalibratedPriors:
    """Resolved empirical or prior intervals used across roofline bands."""

    launch_gap: _PriorInterval
    collective_latency: _PriorInterval
    step_coverage: _StepCoveragePrior
    xla_all_reduce: _PriorInterval
    in_kernel_all_reduce: _PriorInterval


@dataclass(frozen=True, slots=True)
class _EvalInputs:
    """Resolved context, priors, and estimates handed to report assembly."""

    profile: ModelProfile
    effective_workload: WorkloadSpec
    eval_workload: WorkloadSpec
    chip_spec: ChipSpec
    scope_context: ScopeContext
    measurements_data: MeasurementsData | None
    priors: _CalibratedPriors
    estimates: tuple[ScopeEstimate, ...]
    raw_step_map: Mapping[FusionScope, float]


@dataclass(frozen=True, slots=True)
class _ScopeSelection:
    """Fastest and core-ready scopes under HBM and mesh constraints."""

    hbm_fits: bool
    hbm_pool_overflow: bool
    divisibility_reasons: tuple[str, ...]
    fastest: ScopeEstimate
    core_ready: ScopeEstimate
    runner_up: ScopeEstimate | None
    upper_winner: ScopeEstimate
    filtered_lower_floor: ScopeEstimate | None = None
    measured_per_op_us: float | None = None


@dataclass(frozen=True, slots=True)
class _ResolvedPerOpBaseline:
    """Resolved `per_op` baseline band, provenance, and un-gapped floor."""

    base_per_op_us: float
    raw_1stg_us: float
    raw_e2e_us: float
    band: tuple[float, float, float]
    tag: ProvenanceTag
    source: str
    is_per_stage_trace: bool = False


@dataclass(frozen=True, slots=True)
class _SaturationOutcome:
    """Updated verdict string, flags, and rationale after saturation check."""

    verdict: str
    flags: tuple[str, ...]
    rationale: str


@dataclass(frozen=True, slots=True)
class _GainSummary:
    """Fact vs assumed fusion gains, per-op baseline, and chip throughput band."""

    base_per_op_us: float
    pure_diff_us: float
    fact_diff_us: float
    assumed_diff_us: float
    per_op_overlap_us: float
    per_op_overlap_e2e_us: float
    ar_band_extra_us: float
    collectives_measured: bool
    collectives_settled: bool
    ar_measured: bool
    device_gain_tag: ProvenanceTag
    boundary_band: tuple[float, float, float]
    boundary_tag: ProvenanceTag
    per_op_band: tuple[float, float, float]
    per_op_tag: ProvenanceTag
    per_op_source: str
    per_op_is_per_stage: bool
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None
    fusion_gain_band: tuple[float, float, float]
    expected_gain_band: tuple[float, float, float]
    gain_basis: GainBasis
    break_even_host_head_us: float
    throughput_low: float
    throughput_high: float
    recommended_upper_us: float


@dataclass(frozen=True, slots=True)
class _VerdictBundle:
    """Resolved verdict string, confidence, flags, metrics, and assumptions."""

    verdict: str
    confidence: str
    recommended_scope: FusionScope
    recommended: ScopeEstimate
    core_ready_scope: FusionScope
    flags: tuple[str, ...]
    metrics: dict[str, ProvenanceMetric]
    unresolved_assumptions: tuple[dict[str, object], ...]
    rationale: str
    divisibility_reasons: tuple[str, ...]


PROVENANCE_METRIC_META: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "fits_hbm": ("bool", "hbm_used <= chip_spec.hbm_capacity_bytes"),
        "tokens_per_core": ("tok", "WorkloadSpec batch * phase tokens / (dp * pcp)"),
        "onchip_ceiling": (
            "tok",
            "(vmem_budget - static_vmem_bytes) // per_token_vmem_bytes",
        ),
        "compute_bound_at": (
            "tok",
            "ceil((full_weight_bytes / bw_hbm) / "
            "(dense_w_flops / peak_w + moe_w_flops / peak_e))",
        ),
        "gain_fact_us": (
            "us",
            "per_op_ref_zero_hop_us - best_zero_hop_us (overlapped per_op "
            "counterfactual when fastest overlaps; HBM/staging save)",
        ),
        "break_even_host_head_delta_us": (
            "us",
            "max(0, fused_device_bound_us - per_op_device_bound_us)",
        ),
        "throughput_tok_s_per_chip": (
            "tok/s/chip",
            "real_step_tokens * devices_per_chip / (eff_tp * pp * eff_pcp) / "
            "stage_bound",
        ),
        "boundary_cost_us": (
            "us",
            "(per_op_ops - scope_ops) * launch_gap_us + collective_saving_us + "
            "host_head_delta",
        ),
        "gain_assumed_us": (
            "us",
            "compiler_proof_gain_us - gain_fact_us "
            "(collective hop, overlap & call save)",
        ),
        "compiler_proof_gain_us": (
            "us",
            "per_op_physics_us - best_scope_physics_us (0 us boundary gap)",
        ),
        "compiler_proof_gain_pct": (
            "pct",
            "100 * compiler_proof_gain_us / per_op_physics_us",
        ),
        "achievable_gain_pct": (
            "pct",
            "100 * achievable_saving_us / per_op_achievable_us",
        ),
        "dispatch_bubble_gain_us": (
            "us",
            "(per_op_ops - best_scope_ops) * launch_gap_us",
        ),
        "fusion_gain_max": ("ratio", "boundary_cost_us / per_op_step_us"),
        "expected_gain_max": ("ratio", "fusion_gain_max * step_coverage"),
        "gain_basis": ("mode", "per_op_step_us and step_coverage provenance"),
        "per_op_collective_call_factor": (
            "x",
            "constants.PER_OP_COLLECTIVE_CALL_FACTOR",
        ),
        "boundary_sync_hop_factor": ("hops", "constants.BOUNDARY_SYNC_HOP_FACTOR"),
    }
)

ASSUMPTION_META: Mapping[str, tuple[str, str, str]] = MappingProxyType(
    {
        "launch_gap_us": ("us", "scope", STEP_SETTLE_HINT),
        "collective_latency_us": ("us/hop", "scope", STEP_SETTLE_HINT),
        "prefill_attn_dot_dtype": (
            "TFLOP/s",
            "scope",
            "Inspect compiler profile HLO attention dot precision",
        ),
        "boundary_sync_hop_factor": (
            "hops",
            "scope",
            "Run an A/B step trace comparing per_op vs fused boundary fill/drain",
        ),
        "per_op_collective_call_factor": (
            "x",
            "scope",
            "Run an A/B step trace comparing per_op vs fused all-reduce latency",
        ),
        "decoding_sequences": (
            "seqs",
            "support",
            "Specify active decoding batch size matching the target serving regime",
        ),
        "context": (
            "tok",
            "gain",
            "Provide an explicit context length matching the serving KV window",
        ),
        "weight_dtype": (
            "dtype",
            "gain",
            "Provide an explicit weight dtype or resolve a quantized HF config",
        ),
        "max_rows_per_call": (
            "rows",
            "support",
            "Specify an explicit per-call row ceiling within core limits",
        ),
        "step_coverage": ("ratio", "gain", STEP_SETTLE_HINT),
        "per_op_step_us": (
            "us",
            "gain",
            "Provide a measured per_op baseline step latency from step traces",
        ),
        "host_head_us": (
            "us",
            "gain",
            "Measure pre-first-op host dispatch head from baseline step traces",
        ),
        "eta_hbm": ("ratio", "gain", ETA_SETTLE_HINT),
        "eta_dense": ("ratio", "gain", ETA_SETTLE_HINT),
        "eta_moe_grouped": ("ratio", "gain", ETA_SETTLE_HINT),
        "eta_ici": ("ratio", "gain", ETA_SETTLE_HINT),
        "pcie_h2d_bw_bytes_per_s": (
            "GB/s",
            "gain",
            "Measure PCIe Gen5 H2D transfer bandwidth on host-table step traces",
        ),
        "per_op_collective_overlap": (
            "us",
            "gain",
            "Measure per_op collective serialization vs overlap in step traces",
        ),
    }
)


def _make_assumption(
    name: str,
    value: float | str,
    band: list[float | str],
    sensitivity_us: float,
) -> dict[str, object]:
    """Serialize one unresolved ASSUMED parameter entry from `ASSUMPTION_META`."""
    unit, affects, hint = ASSUMPTION_META[name]
    return {
        "name": name,
        "value": value,
        "band": band,
        "unit": unit,
        "sensitivity_us": sensitivity_us,
        "affects": affects,
        "how_to_settle": hint,
    }


def _format_unapplied_collectives(
    measurements_data: MeasurementsData | None,
    *,
    exclude_path_group: tuple[str, int, float] | None = None,
) -> str:
    """Summarize loaded collective entries that were not applied to a path."""
    if measurements_data is None or not measurements_data.collective_calls:
        return ""
    applied_ids = (
        set()
        if exclude_path_group is None
        else {
            id(call)
            for call in matching_ar_calls(
                measurements_data.collective_calls, *exclude_path_group
            )
        }
    )
    unapplied = [
        f"{c.op or 'unnamed'} (path={c.path}, group_size={c.group_size})"
        for c in measurements_data.collective_calls
        if id(c) not in applied_ids
    ]
    if not unapplied:
        return ""
    prefix = (
        f"; not applied from {measurements_data.source_desc}"
        if exclude_path_group is None
        else "; not applied"
    )
    return f"{prefix}: {', '.join(dict.fromkeys(unapplied))}"


def _resolve_collective_call_prior(
    scope_context: ScopeContext,
    measurements_data: MeasurementsData | None,
    path: str,
    measured_s: float | None,
) -> _PriorInterval:
    """Return single-call all-reduce cost, band, tag, and source on `path`."""
    if (eff_tp := scope_context.eff_tp) <= 1:
        return _PriorInterval(
            0.0,
            0.0,
            0.0,
            "DERIVED",
            "single-rank workload (no tensor-parallel all-reduce)",
        )
    expected_bytes = scope_context.token_residual_bytes
    if (
        measured_s is not None
        and measurements_data is not None
        and is_calibrated_trace(measurements_data)
    ):
        matched = matching_ar_calls(
            measurements_data.collective_calls, path, eff_tp, expected_bytes
        )
        total_n = sum(call.n for call in matched)
        stat_label = (
            "mean"
            if any(call.mean_latency_us is not None for call in matched)
            else "median"
        )
        rounded_us = round(measured_s * MICROSECONDS_PER_SECOND, QUANTILE_DECIMALS)
        note = _format_unapplied_collectives(
            measurements_data, exclude_path_group=(path, eff_tp, expected_bytes)
        )
        src = f"{measurements_data.source_desc} ({stat_label}, n={total_n}){note}"
        return _PriorInterval(rounded_us, rounded_us, rounded_us, "MEASURED", src)
    call_factor = PER_OP_COLLECTIVE_CALL_FACTOR if path == COLLECTIVE_PATH_XLA else 1
    hbm_staging_s = (
        (
            XLA_COLLECTIVE_HBM_STAGING_PASSES
            * expected_bytes
            * scope_context.ced_token_scale
        )
        / scope_context.bw_hbm
        if path == COLLECTIVE_PATH_XLA
        else 0.0
    )
    lo_s = (
        scope_context.ar_transfer_time_s + scope_context.ar_base_lat_s + hbm_staging_s
    )
    extra_hop_s = max(0.0, scope_context.lat_coll_upper - scope_context.lat_coll)
    hi_s = (
        scope_context.ar_transfer_time_s
        + call_factor
        * (scope_context.ar_base_lat_s + scope_context.ar_intra_hops * extra_hop_s)
        + hbm_staging_s
    )
    lo_us = round(lo_s * MICROSECONDS_PER_SECOND, QUANTILE_DECIMALS)
    hi_us = round(hi_s * MICROSECONDS_PER_SECOND, QUANTILE_DECIMALS)
    note = _format_unapplied_collectives(measurements_data)
    src = f"modelled {path} all-reduce call prior at group_size={eff_tp}{note}"
    return _PriorInterval(lo_us, lo_us, hi_us, "ASSUMED", src)


def _resolve_launch_gap_prior(
    workload: WorkloadSpec,
    measurements_data: MeasurementsData | None,
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> _PriorInterval:
    """Resolve launch gap bounds and provenance tag across dispatch regimes."""
    s = resolve_launch_gap_spec(workload, measurements_data, priors=priors)
    return _PriorInterval(s.nominal_us, s.lo_us, s.upper_gap_us, s.tag, s.source)


def _build_calibrated_priors(
    evaluated: EvaluatedScopes,
    chip_spec: ChipSpec,
    measurements_data: MeasurementsData | None,
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> _CalibratedPriors:
    """Assemble provenance priors from evaluated scopes, chip spec, and traces."""
    workload, scope_context = evaluated.effective_workload, evaluated.scope_context
    use_prior_bracket = priors.collective_latency_us_bracket is not None
    coll_low_us, coll_high_us = (
        priors.collective_latency_us_bracket
        if priors.collective_latency_us_bracket is not None
        else chip_spec.collective_latency_us_bracket
    )
    coll_source = (
        "CostModelPriors.collective_latency_us_bracket"
        if use_prior_bracket
        else (chip_spec.sources or {}).get(
            "collective_latency_us_bracket", "uncalibrated ICI hop latency bracket"
        )
    )
    coll_val_us = round(
        evaluated.collective_latency_s * MICROSECONDS_PER_SECOND, ROUND_GB_DECIMALS
    )
    coll_info = _PriorInterval(
        coll_val_us,
        min(coll_low_us, coll_val_us),
        max(coll_high_us, coll_val_us),
        "ASSUMED",
        coll_source,
    )
    if workload.step_coverage is not None and evaluated.step_coverage is not None:
        coverage_value = evaluated.step_coverage
        coverage_prior = _StepCoveragePrior(
            coverage_value,
            (coverage_value, coverage_value),
            "MEASURED",
            "caller WorkloadSpec.step_coverage (workload step_coverage)",
        )
    elif (
        measurements_data is not None
        and measurements_data.step_coverage is not None
        and evaluated.step_coverage is not None
    ):
        coverage_value = evaluated.step_coverage
        coverage_tag: ProvenanceTag = (
            "MEASURED" if is_calibrated_trace(measurements_data) else "ASSUMED"
        )
        coverage_prior = _StepCoveragePrior(
            coverage_value,
            (coverage_value, coverage_value),
            coverage_tag,
            f"{measurements_data.source_desc} step_coverage",
        )
    elif workload.phase == "mixed":
        decode_tokens = scope_context.batch_local * max(1, scope_context.verify_tokens)
        coverage_value = round(
            min(1.0, decode_tokens / max(1, scope_context.active_tokens)),
            ROUND_RATIO_DECIMALS,
        )
        coverage_prior = _StepCoveragePrior(
            coverage_value,
            (0.0, 1.0),
            "ASSUMED",
            "decode token share on mixed step (settle via calibrated measurements)",
        )
    else:
        coverage_prior = _StepCoveragePrior(
            1.0,
            (0.0, 1.0),
            "ASSUMED",
            "single-phase step coverage prior (settle via calibrated measurements)",
        )
    return _CalibratedPriors(
        launch_gap=_resolve_launch_gap_prior(
            workload, measurements_data, priors=priors
        ),
        collective_latency=coll_info,
        step_coverage=coverage_prior,
        xla_all_reduce=_resolve_collective_call_prior(
            scope_context,
            measurements_data,
            COLLECTIVE_PATH_XLA,
            evaluated.measured_ar_xla_s,
        ),
        in_kernel_all_reduce=_resolve_collective_call_prior(
            scope_context,
            measurements_data,
            COLLECTIVE_PATH_IN_KERNEL,
            evaluated.measured_ar_in_kernel_s,
        ),
    )


def _round2(value: float) -> float:
    """Round a microsecond or percentage value to display precision."""
    return round(value, ROUND_US_DECIMALS)


def _metric(
    unit: str,
    tag: ProvenanceTag,
    source: str,
    band: tuple[float, float],
    *,
    value: float | str | bool,
) -> ProvenanceMetric:
    """Build a normalized `ProvenanceMetric` entry with ordered band bounds."""
    low, high = band
    return {
        "value": value,
        "unit": unit,
        "tag": tag,
        "source": source,
        "band": [min(low, high), max(low, high)],
    }


def _select_scopes(
    inputs: _EvalInputs,
    *,
    measured_per_op_us: float | None = None,
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None = None,
) -> _ScopeSelection:
    """Select fastest scope beating modeled and measured per_op, plus core-ready."""
    estimates = inputs.estimates
    raw_step_map = inputs.raw_step_map
    scope_context = inputs.scope_context
    workload = inputs.effective_workload
    chip_spec = inputs.chip_spec
    hbm_used_bytes = scope_context.hbm_used
    hbm_fits = hbm_used_bytes <= chip_spec.hbm_capacity_bytes
    hbm_pool_overflow = is_hbm_pool_overflow(
        hbm_used_bytes,
        chip_spec.hbm_capacity_bytes,
        workload.hbm_utilization_cap,
    )
    divisibility_reasons = tuple(
        mesh_divisibility_reasons(inputs.profile, workload, chip_spec)
    )
    mesh_ok = hbm_fits and not divisibility_reasons
    per_op_estimate = estimates[0]
    gap = (
        0.0
        if inputs.eval_workload.op_overhead_us is None
        else inputs.eval_workload.op_overhead_us
    )
    views = {
        e.scope: (
            _ScopeTotalsView.from_totals(pp_totals[e.scope], gap)
            if pp_totals is not None
            else _ScopeTotalsView.from_estimate(e, 1, gap)
        )
        for e in estimates
    }
    rank_keys = {
        e.scope: (
            round(
                (
                    views[e.scope].bound_us
                    if pp_totals is not None
                    else raw_step_map.get(e.scope, e.step_bound_us)
                )
                / FLOOR_TIE_EPSILON_US
            ),
            views[e.scope].upper_us,
            views[e.scope].ops,
            views[e.scope].achievable_us,
        )
        for e in estimates
    }
    po_v = views[per_op_estimate.scope]
    candidates = [per_op_estimate]
    if mesh_ok:
        candidates = [
            e
            for e in estimates
            if e.scope == "per_op"
            or (
                e.feasible
                and views[e.scope].bound_us <= po_v.bound_us
                and views[e.scope].achievable_us <= po_v.achievable_us
                and (
                    measured_per_op_us is None
                    or views[e.scope].achievable_us <= measured_per_op_us
                )
            )
        ]
    fastest = (
        min(candidates, key=lambda e: rank_keys[e.scope])
        if mesh_ok
        else per_op_estimate
    )
    candidate_scopes = {estimate.scope for estimate in candidates}
    filtered_lower = (
        [
            e
            for e in estimates
            if e.feasible
            and e.scope not in candidate_scopes
            and views[e.scope].bound_us < views[fastest.scope].bound_us
        ]
        if mesh_ok
        else []
    )
    core_ready_candidates = (
        (
            [e for e in candidates if e.support in SUPPORTED_SCOPE_STATUSES]
            or [per_op_estimate]
        )
        if mesh_ok
        else [per_op_estimate]
    )
    others = [e for e in candidates if e.scope != fastest.scope] if mesh_ok else []
    upper_winner = (
        min(
            candidates,
            key=lambda e: (
                views[e.scope].upper_us,
                views[e.scope].bound_us,
                views[e.scope].ops,
            ),
        )
        if mesh_ok
        else per_op_estimate
    )
    return _ScopeSelection(
        hbm_fits=hbm_fits,
        hbm_pool_overflow=hbm_pool_overflow,
        divisibility_reasons=divisibility_reasons,
        fastest=fastest,
        core_ready=min(core_ready_candidates, key=lambda e: rank_keys[e.scope])
        if mesh_ok
        else per_op_estimate,
        runner_up=min(others, key=lambda e: rank_keys[e.scope]) if others else None,
        upper_winner=upper_winner,
        filtered_lower_floor=(
            min(filtered_lower, key=lambda e: rank_keys[e.scope])
            if filtered_lower
            else None
        ),
        measured_per_op_us=measured_per_op_us,
    )


def _compute_asymptotic_intensity(
    workload: WorkloadSpec,
    scope_context: ScopeContext,
    state_bytes: float,
) -> float | None:
    """Compute asymptotic long-context decode/verify arithmetic intensity."""
    if not state_bytes or workload.phase not in FUSED_ELIGIBLE_PHASES:
        return None
    return round(
        (scope_context.flops_dense + scope_context.flops_moe) / state_bytes,
        ROUND_US_DECIMALS,
    )


def _select_recommended_moe_mode(
    inputs: _EvalInputs,
    fastest: ScopeEstimate,
) -> str:
    """Select optimal MoE dispatch mode for the fastest scope."""
    scope_context = inputs.scope_context
    if scope_context.local_moe_layers == 0:
        return "dense_mlp"
    return effective_moe_mode_for_scope(
        fastest.scope,
        inputs.effective_workload,
        scope_context.eff_tp,
        scope_context.ep_dp,
        scope_context.max_ici_cores,
    )


def _is_per_stage_measurements(measurements_data: MeasurementsData) -> bool:
    """Return True when calibrated step timing measures a single PP stage."""
    return measurements_data.step_unit == "per_stage" or (
        measurements_data.step_unit == "" and measurements_data.source_pp > 1
    )


def _is_per_op_source_scope(measurements_data: MeasurementsData) -> bool:
    """Return True when calibrated step timing measures an unfused `per_op` baseline."""
    return measurements_data.source_scope in ("", "per_op")


def _resolve_pp_totals(
    inputs: _EvalInputs,
) -> dict[FusionScope, PipelineScopeTotals] | None:
    """Return exact `StagePlan` E2E scope totals when `pp > 1`, else `None`."""
    if inputs.effective_workload.pp <= 1:
        return None
    return evaluate_pipeline_stage_totals(
        inputs.profile,
        inputs.eval_workload,
        inputs.chip_spec,
        inputs.estimates,
        (inputs.scope_context.launch_gap_upper_us, inputs.measurements_data),
        priors=inputs.scope_context.priors,
    )


def _resolve_per_op_baseline(
    inputs: _EvalInputs, pp_totals: dict[FusionScope, PipelineScopeTotals] | None = None
) -> _ResolvedPerOpBaseline:
    """Resolve modeled or calibrated `per_op` baseline band, provenance, and 1-stage."""
    workload, measurements_data, per_op_estimate = (
        inputs.effective_workload,
        inputs.measurements_data,
        inputs.estimates[0],
    )
    gap_floor = (
        0.0
        if inputs.eval_workload.op_overhead_us is None
        else inputs.eval_workload.op_overhead_us
    )
    base_per_op_us = (
        per_op_estimate.step_bound_us
        - per_op_estimate.ops_per_step * gap_floor
        - per_op_estimate.host_head_us
    )
    lat_mult, _ = _pp_e2e_factors(workload)
    scale = (
        pp_totals["per_op"].e2e_bound_us
        / max(STEP_DENOM_FLOOR_US, per_op_estimate.step_bound_us)
        if pp_totals is not None
        else float(max(1, lat_mult))
    )
    if workload.per_op_step_us is not None:
        return _ResolvedPerOpBaseline(
            base_per_op_us,
            workload.per_op_step_us / max(1.0, scale),
            workload.per_op_step_us,
            (round(workload.per_op_step_us, ROUND_US_DECIMALS),) * 3,
            "MEASURED",
            "caller WorkloadSpec.per_op_step_us",
        )
    if (
        measurements_data is not None
        and is_calibrated_trace(measurements_data)
        and not (
            _is_per_stage_measurements(measurements_data)
            and measurements_data.source_pp != workload.pp
        )
    ):
        suffix = (
            f" [image={measurements_data.source_image}]"
            if measurements_data.source_image
            else ""
        )
        per_stage = _is_per_stage_measurements(measurements_data)
        note = " (scaled from 1-stage trace)" if (per_stage and scale > 1) else ""
        step_time = measurements_data.step_time_us
        candidates = (
            (
                measurements_data.per_op_step_us,
                f"{measurements_data.source_desc} per_op_step_us{suffix}{note}",
            ),
            (
                step_time
                if step_time is not None
                and step_time > 0.0
                and _is_per_op_source_scope(measurements_data)
                else None,
                f"{measurements_data.source_desc} step_time_us{suffix}{note}",
            ),
        )
        for raw_step, source in candidates:
            if raw_step is not None:
                raw_e2e_us = raw_step * scale if per_stage else raw_step
                e2e_us = round(raw_e2e_us, ROUND_US_DECIMALS)
                tag: ProvenanceTag = (
                    "DERIVED" if (per_stage and scale > 1.0) else "MEASURED"
                )
                return _ResolvedPerOpBaseline(
                    base_per_op_us,
                    raw_step if per_stage else raw_step / max(1.0, scale),
                    raw_e2e_us,
                    (e2e_us,) * 3,
                    tag,
                    source,
                    is_per_stage_trace=per_stage,
                )
    raw_modeled_1stg = (
        base_per_op_us
        + per_op_estimate.ops_per_step * inputs.priors.launch_gap.value_us
        + per_op_estimate.host_head_us
    )
    if pp_totals is not None:
        po_tot = pp_totals["per_op"]
        raw_e2e_modeled = po_tot.e2e_bound_us
        band: tuple[float, float, float] = (
            _round2(po_tot.e2e_bound_us),
            _round2(po_tot.e2e_bound_us),
            _round2(po_tot.e2e_upper_us),
        )
    else:
        raw_e2e_modeled = raw_modeled_1stg * scale
        raw_hi = max(per_op_estimate.step_bound_us, per_op_estimate.step_upper_us)
        band = (
            round(raw_modeled_1stg * scale, ROUND_US_DECIMALS),
            round(per_op_estimate.step_bound_us * scale, ROUND_US_DECIMALS)
            if scale > 1
            else per_op_estimate.step_bound_us,
            round(raw_hi * scale, ROUND_US_DECIMALS) if scale > 1 else raw_hi,
        )
    return _ResolvedPerOpBaseline(
        base_per_op_us,
        raw_modeled_1stg,
        raw_e2e_modeled,
        band,
        "ASSUMED",
        "modeled per_op step bound (settle via measured baseline step trace)",
    )


def _clamped_ratio_band(
    value_num: float,
    low_num: float,
    high_num: float,
    denom: float,
) -> tuple[float, float, float]:
    """Normalize `(value, low, high)` numerators into clamped `[0, 1]` ratios."""
    val = round(min(1.0, max(0.0, value_num / denom)), ROUND_RATIO_DECIMALS)
    low = round(min(val, max(0.0, low_num / denom)), ROUND_RATIO_DECIMALS)
    high = round(max(val, min(1.0, high_num / denom)), ROUND_RATIO_DECIMALS)
    return (val, low, high)


def _compute_fusion_gain_band(
    per_op_view: _ScopeTotalsView,
    best_view: _ScopeTotalsView,
    fastest_scope: FusionScope,
    per_op_resolved: tuple[float, ProvenanceTag],
    boundary_band: tuple[float, float, float],
    launch_gap_us: float,
) -> tuple[float, float, float]:
    """Compute fractional step-time reduction band vs `per_op`."""
    per_op_value, per_op_tag = per_op_resolved
    if per_op_tag == "MEASURED":
        if fastest_scope == "per_op":
            return (0.0, 0.0, 0.0)
        denom = max(STEP_DENOM_FLOOR_US, per_op_value)
        best_at_gap = best_view.at_gap(launch_gap_us)
        best_hi = max(best_view.bound_us, best_view.upper_us)
        return _clamped_ratio_band(
            per_op_value - best_at_gap,
            per_op_value - best_hi,
            per_op_value - best_view.bound_us,
            denom,
        )
    denom = max(STEP_DENOM_FLOOR_US, per_op_view.at_gap(launch_gap_us))
    return _clamped_ratio_band(*boundary_band, denom)


def _fastest_overlaps_collectives(
    fastest: ScopeEstimate,
    scope_context: ScopeContext,
) -> bool:
    """Return whether `fastest` overlaps collectives across all active tokens."""
    if fastest.scope not in MULTI_LAYER_FUSED_SCOPES:
        return False
    single_call_rows = scope_context.single_call_rows
    summed_calls = (
        ceil(scope_context.active_tokens / single_call_rows)
        if 0 < single_call_rows < scope_context.active_tokens
        else 1
    )
    return fastest.num_vmem_splits == summed_calls


def _compute_overlap_counterfactual_us(
    per_op_est: ScopeEstimate,
    scope_context: ScopeContext,
) -> float:
    """Return overlapped `per_op` counterfactual step time excluding sync stages."""
    sync_stage_us = round(
        per_op_non_overlapped_comm_us(scope_context), ROUND_US_DECIMALS
    )
    ovl_comm_us = round(max(0.0, per_op_est.comm_us - sync_stage_us), ROUND_US_DECIMALS)
    if ovl_comm_us <= 0.0:
        return per_op_est.step_bound_us
    overlapped = (
        critical_path_core_time(
            max(per_op_est.hbm_us, per_op_est.pcie_h2d_us),
            per_op_est.chain_us,
            ovl_comm_us,
            fused=True,
        )
        + sync_stage_us
        + per_op_est.fill_drain_us
        + per_op_est.launch_us
        + per_op_est.host_head_us
    )
    return min(per_op_est.step_bound_us, overlapped)


def _zero_hop_gain_split(
    inputs: _EvalInputs,
    fastest: ScopeEstimate,
    pure_diff_us: float,
) -> tuple[float, float]:
    """Return `(fact_diff_us, assumed_diff_us)` with collective hops zeroed."""
    pp_zero = (
        inputs.scope_context.token_residual_bytes
        / inputs.chip_spec.ici_link_bw_bytes_per_s
        if inputs.effective_workload.pp > 1 and inputs.scope_context.include_pp_handoff
        else 0.0
    )
    zero_hop_context = replace(
        inputs.scope_context,
        lat_coll=0.0,
        lat_coll_upper=0.0,
        ar_base_lat_s=0.0,
        pp_stage_time=pp_zero,
        launch_gap_upper_us=0.0,
        measured_ar_xla_s=None,
        measured_ar_in_kernel_s=None,
    )
    zero_hop_workload = replace(
        inputs.effective_workload,
        op_overhead_us=0.0,
        host_head_per_op_us=0.0,
        host_head_fused_us=0.0,
    )
    zero_est, _ = evaluate_scopes_for_context(
        zero_hop_context, inputs.profile, zero_hop_workload
    )
    zero_by_scope = {e.scope: e for e in zero_est}
    pure_rounded = round(pure_diff_us, ROUND_US_DECIMALS)
    per_op_zero = zero_by_scope["per_op"]
    per_op_ref_us = (
        round(
            _compute_overlap_counterfactual_us(per_op_zero, zero_hop_context),
            ROUND_US_DECIMALS,
        )
        if _fastest_overlaps_collectives(fastest, inputs.scope_context)
        else per_op_zero.step_bound_us
    )
    zero_diff_us = round(
        max(0.0, per_op_ref_us - zero_by_scope[fastest.scope].step_bound_us),
        ROUND_US_DECIMALS,
    )
    factual_diff_us = min(pure_rounded, zero_diff_us)
    return factual_diff_us, round(
        max(0.0, pure_rounded - factual_diff_us), ROUND_US_DECIMALS
    )


def _pp_e2e_factors(workload: WorkloadSpec) -> tuple[int, int]:
    """Return `(latency_multiplier, token_multiplier)` for pipeline/microbatch E2E."""
    if (
        workload.phase == "prefill"
        and workload.chunk_size == 0
        and (workload.pp > 1 or workload.microbatches > 1)
    ):
        microbatches = max(1, workload.microbatches)
        return microbatches + workload.pp - 1, microbatches
    return (workload.pp, 1) if workload.pp > 1 else (1, 1)


def _step_floor_kind(workload: WorkloadSpec, lat_mult: int) -> StepFloorKind:
    """Classify E2E step-floor scaling as single-pass, pipeline, or microbatch."""
    if lat_mult <= 1:
        return "single"
    return "pipeline" if workload.pp > 1 else "microbatch"


def _compute_throughput_band(
    inputs: _EvalInputs,
    recommended: ScopeEstimate,
    *,
    hbm_fits: bool,
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None = None,
) -> tuple[float, float, float]:
    """Return steady-state `(throughput_low, throughput_high, recommended_upper_us)`."""
    workload = inputs.effective_workload
    scope_context = inputs.scope_context
    eff_pcp = effective_pcp(workload)
    tokens_per_chip = (
        scope_context.real_step_tokens
        * inputs.chip_spec.devices_per_chip
        / max(1, scope_context.eff_tp * workload.pp * eff_pcp)
    )
    pp_slow = pp_totals.get(recommended.scope) if pp_totals is not None else None
    rec_bound_us = (
        pp_slow.slowest_bound_us if pp_slow is not None else recommended.step_bound_us
    )
    recommended_upper_us = max(
        rec_bound_us,
        pp_slow.slowest_upper_us if pp_slow is not None else recommended.step_upper_us,
    )
    if not (hbm_fits and recommended.feasible):
        return 0.0, 0.0, recommended_upper_us
    high, low = (
        round(
            tokens_per_chip / max(TIME_DENOM_FLOOR_S, t * SECONDS_PER_MICROSECOND),
            ROUND_US_DECIMALS,
        )
        for t in (rec_bound_us, recommended_upper_us)
    )
    return low, high, recommended_upper_us


def _pp_pure_and_scale(
    po_view: _ScopeTotalsView,
    f_view: _ScopeTotalsView,
    fastest: ScopeEstimate,
    pure_diff_us: float,
) -> tuple[int, float, float, float]:
    """Return `(delta_ops, base_per_op_us, pure_diff_us, scale)` from views."""
    d_ops = max(0, po_view.ops - f_view.ops)
    pure = max(0.0, po_view.pure_us - f_view.pure_us)
    scale = (
        pure / pure_diff_us
        if pure_diff_us > 0.0
        else f_view.bound_us / max(STEP_DENOM_FLOOR_US, fastest.step_bound_us)
    )
    return d_ops, po_view.pure_us, pure, scale


def _compute_per_op_overlap_us(
    inputs: _EvalInputs,
    fastest: ScopeEstimate,
    per_op_tag: ProvenanceTag,
    pure_diff_us: float,
    assumed_diff_us: float,
) -> float:
    """Compute bounded per_op collective overlap sensitivity when fused wins."""
    if (
        not _fastest_overlaps_collectives(fastest, inputs.scope_context)
        or per_op_tag == "MEASURED"
        or pure_diff_us <= 0.0
    ):
        return 0.0
    per_op_estimate = inputs.estimates[0]
    counterfactual_us = _compute_overlap_counterfactual_us(
        per_op_estimate, inputs.scope_context
    )
    raw_ovl_us = max(0.0, per_op_estimate.step_bound_us - counterfactual_us)
    return round(min(assumed_diff_us, raw_ovl_us), ROUND_US_DECIMALS)


def _compute_break_even_host_head(
    inputs: _EvalInputs, selection: _ScopeSelection
) -> float:
    """Return break-even host head delta for the recommended or best fused scope."""
    if not (selection.hbm_fits and not selection.divisibility_reasons):
        return 0.0
    if selection.fastest.scope != "per_op":
        return selection.fastest.break_even_host_head_delta_us
    feasible_fused = [e for e in inputs.estimates if e.scope != "per_op" and e.feasible]
    pool = [
        e for e in feasible_fused if e.support == "within_core_limits"
    ] or feasible_fused
    return min((est.break_even_host_head_delta_us for est in pool), default=0.0)


def _compute_gains_and_throughput(
    inputs: _EvalInputs,
    selection: _ScopeSelection,
    per_op_baseline: _ResolvedPerOpBaseline,
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None = None,
) -> _GainSummary:
    """Compute zero-hop device gains, boundary savings, and chip throughput."""
    per_op_estimate, fastest = inputs.estimates[0], selection.fastest
    gap_floor = (
        0.0
        if inputs.eval_workload.op_overhead_us is None
        else inputs.eval_workload.op_overhead_us
    )
    base_po = per_op_baseline.base_per_op_us
    raw_diff_us = base_po - (
        fastest.step_bound_us - fastest.ops_per_step * gap_floor - fastest.host_head_us
    )
    pure_diff_us = max(0.0, raw_diff_us)
    fact_diff_us, assumed_diff_us = _zero_hop_gain_split(inputs, fastest, pure_diff_us)
    priors = inputs.priors
    ar_measured = (
        priors.xla_all_reduce.tag == "MEASURED"
        and priors.in_kernel_all_reduce.tag == "MEASURED"
    )
    total_hops = inputs.scope_context.collective_schedule.total_hops
    ar_hops = inputs.scope_context.num_ar * inputs.scope_context.ar_hops
    coll_settled = total_hops == 0 or (
        (ar_hops == 0 or ar_measured) and max(0, total_hops - ar_hops) == 0
    )
    coll_span_us = max(
        0.0, priors.collective_latency.hi_us - priors.collective_latency.lo_us
    )
    ar_extra_us = (
        0.0 if (ar_measured or fastest.scope == "per_op") else ar_hops * coll_span_us
    )
    per_op_band, po_tag = per_op_baseline.band, per_op_baseline.tag
    per_op_ovl_us = _compute_per_op_overlap_us(
        inputs, fastest, po_tag, pure_diff_us, assumed_diff_us
    )
    device_tag: ProvenanceTag = (
        "ASSUMED"
        if ((assumed_diff_us > 0.0 and not coll_settled) or per_op_ovl_us > 0.0)
        else "DERIVED"
    )
    lp = priors.launch_gap
    lat_mult, _ = _pp_e2e_factors(inputs.effective_workload)
    if pp_totals is not None:
        per_op_view = _ScopeTotalsView.from_totals(pp_totals["per_op"], gap_floor)
        fastest_view = _ScopeTotalsView.from_totals(pp_totals[fastest.scope], gap_floor)
        d_ops, _, base_gain_us, scale = _pp_pure_and_scale(
            per_op_view, fastest_view, fastest, pure_diff_us
        )
        per_op_band_input = (per_op_band[0], po_tag)
        per_op_ovl_e2e_us = (
            # Clamp after rounding: pure_rounded may exceed unrounded pure_diff_us.
            min(
                round(max(0.0, base_gain_us), ROUND_US_DECIMALS),
                round(per_op_ovl_us * scale, ROUND_US_DECIMALS),
            )
            if per_op_ovl_us > 0.0
            else 0.0
        )
    else:
        per_op_view = _ScopeTotalsView.from_estimate(per_op_estimate, 1, gap_floor)
        fastest_view = _ScopeTotalsView.from_estimate(fastest, 1, gap_floor)
        d_ops, base_gain_us, scale = (
            max(0, per_op_view.ops - fastest_view.ops),
            raw_diff_us,
            float(lat_mult),
        )
        per_op_band_input = (per_op_baseline.raw_1stg_us, po_tag)
        per_op_ovl_e2e_us = (
            round(per_op_ovl_us * float(max(1, lat_mult)), ROUND_US_DECIMALS)
            if per_op_ovl_us > 0.0
            else 0.0
        )
    hd = per_op_view.host_head_us - fastest_view.host_head_us
    bnd_mult = 1.0 if pp_totals is not None else float(lat_mult)
    ar_s = ar_extra_us * scale if pp_totals is not None else ar_extra_us
    boundary_band: tuple[float, float, float] = (
        _round2(max(0.0, d_ops * lp.value_us + base_gain_us + hd) * bnd_mult),
        _round2(max(0.0, d_ops * lp.lo_us + base_gain_us + hd) * bnd_mult),
        _round2(max(0.0, d_ops * lp.hi_us + base_gain_us + hd + ar_s) * bnd_mult),
    )
    single_stage_boundary_band = (
        boundary_band
        if (pp_totals is not None or lat_mult == 1)
        else (
            _round2(max(0.0, d_ops * lp.value_us + base_gain_us + hd)),
            _round2(max(0.0, d_ops * lp.lo_us + base_gain_us + hd)),
            _round2(max(0.0, d_ops * lp.hi_us + base_gain_us + hd + ar_extra_us)),
        )
    )
    fusion_gain_band = _compute_fusion_gain_band(
        per_op_view,
        fastest_view,
        fastest.scope,
        per_op_band_input,
        single_stage_boundary_band,
        lp.value_us,
    )
    cov = priors.step_coverage
    expected_gain_band = (
        round(fusion_gain_band[0] * cov.value, ROUND_RATIO_DECIMALS),
        round(fusion_gain_band[1] * cov.band[0], ROUND_RATIO_DECIMALS),
        round(fusion_gain_band[2] * cov.band[1], ROUND_RATIO_DECIMALS),
    )
    gain_basis: GainBasis = (
        GAIN_BASIS_CALIBRATED_E2E
        if (
            po_tag == "MEASURED"
            and cov.tag == "MEASURED"
            and not (lat_mult > 1 and per_op_baseline.is_per_stage_trace)
        )
        else GAIN_BASIS_DEVICE_ONLY
    )
    mesh_ok = selection.hbm_fits and not selection.divisibility_reasons
    tp_lo, tp_hi, rec_upper_us = _compute_throughput_band(
        inputs, fastest, hbm_fits=mesh_ok, pp_totals=pp_totals
    )
    return _GainSummary(
        base_po,
        pure_diff_us,
        fact_diff_us,
        assumed_diff_us,
        per_op_ovl_us,
        per_op_ovl_e2e_us,
        ar_extra_us,
        total_hops > 0 and coll_settled,
        coll_settled,
        ar_measured,
        device_tag,
        boundary_band,
        "MEASURED" if lp.tag == "MEASURED" and coll_settled else "ASSUMED",
        per_op_band,
        po_tag,
        per_op_baseline.source,
        per_op_baseline.is_per_stage_trace,
        pp_totals,
        fusion_gain_band,
        expected_gain_band,
        gain_basis,
        _compute_break_even_host_head(inputs, selection),
        tp_lo,
        tp_hi,
        rec_upper_us,
    )


@dataclass(frozen=True, slots=True)
class _E2EProvenanceTerms:
    """Scaled end-to-end provenance terms shared across gain and floor rows."""

    e2e_delta_ops: int
    e2e_step_floor_us: float
    e2e_step_upper_us: float
    step_floor_src: str
    fact_gain_us: float
    assumed_gain_us: float
    assumed_gain_high_us: float
    break_even_host_head_us: float
    pure_gain_low_us: float
    pure_gain_high_us: float
    proof_pct_low: float
    proof_pct_high: float
    achievable_gain_pct: float
    assumed_tag: ProvenanceTag


def _build_e2e_provenance_terms(
    inputs: _EvalInputs, fastest: ScopeEstimate, gains: _GainSummary
) -> _E2EProvenanceTerms:
    """Resolve E2E step floor, upper bound, gain splits, and percentage bands."""
    per_op_estimate, workload, pp_totals = (
        inputs.estimates[0],
        inputs.effective_workload,
        gains.pp_totals,
    )
    lat_mult, _ = _pp_e2e_factors(workload)
    gap_floor = (
        0.0
        if inputs.eval_workload.op_overhead_us is None
        else inputs.eval_workload.op_overhead_us
    )
    is_scaled = pp_totals is not None or lat_mult > 1
    if pp_totals is not None:
        per_op_view = _ScopeTotalsView.from_totals(pp_totals["per_op"], gap_floor)
        fastest_view = _ScopeTotalsView.from_totals(pp_totals[fastest.scope], gap_floor)
        e2e_delta_ops, base_po, e2e_pure_diff, e2e_scale = _pp_pure_and_scale(
            per_op_view, fastest_view, fastest, gains.pure_diff_us
        )
        pct_num, pct_extra = e2e_pure_diff, gains.ar_band_extra_us * e2e_scale
        base_denom, po_ach, f_ach = (
            max(STEP_DENOM_FLOOR_US, base_po),
            per_op_view.achievable_us,
            fastest_view.achievable_us,
        )
        e2e_floor_us = round(fastest_view.bound_us, ROUND_US_DECIMALS)
        e2e_upper_us = round(fastest_view.upper_us, ROUND_US_DECIMALS)
        mb = (
            max(1, workload.microbatches)
            if workload.phase == "prefill" and workload.chunk_size == 0
            else 1
        )
        extra = f" + {mb - 1} slowest-stage slots" if mb > 1 else ""
        step_floor_src = (
            f"end-to-end PP={workload.pp} roofline floor "
            f"({inputs.profile.num_layers} layers + {workload.pp - 1} handoffs"
            f"{extra}, equal-count stage partition, scope={fastest.scope})"
        )
    else:
        per_op_view = _ScopeTotalsView.from_estimate(
            per_op_estimate, lat_mult, gap_floor
        )
        fastest_view = _ScopeTotalsView.from_estimate(
            fastest, lat_mult, gap_floor, upper_override_us=gains.recommended_upper_us
        )
        e2e_delta_ops = max(0, per_op_view.ops - fastest_view.ops)
        e2e_pure_diff, e2e_scale = gains.pure_diff_us * lat_mult, float(lat_mult)
        pct_num, pct_extra = gains.pure_diff_us, gains.ar_band_extra_us
        base_denom = max(STEP_DENOM_FLOOR_US, gains.base_per_op_us)
        po_ach, f_ach = per_op_estimate.step_achievable_us, fastest.step_achievable_us
        e2e_floor_us = (
            round(fastest_view.bound_us, ROUND_US_DECIMALS)
            if lat_mult > 1
            else fastest.step_bound_us
        )
        e2e_upper_us = (
            round(fastest_view.upper_us, ROUND_US_DECIMALS)
            if lat_mult > 1
            else gains.recommended_upper_us
        )
        step_floor_src = (
            f"end-to-end {lat_mult}-microbatch roofline floor "
            f"({lat_mult}x 1-microbatch scope={fastest.scope})"
            if lat_mult > 1
            else f"roofline floor for scope={fastest.scope}"
        )
    e2e_ar_extra = gains.ar_band_extra_us * e2e_scale
    fact_frac = (
        gains.fact_diff_us / gains.pure_diff_us if gains.pure_diff_us > 0.0 else 0.0
    )
    fact_gain_us = (
        round(e2e_pure_diff * fact_frac, ROUND_US_DECIMALS)
        if is_scaled
        else gains.fact_diff_us
    )
    assumed_gain_us = (
        round(max(0.0, e2e_pure_diff - fact_gain_us), ROUND_US_DECIMALS)
        if is_scaled
        else gains.assumed_diff_us
    )
    break_even_us = (
        round(gains.break_even_host_head_us * e2e_scale, ROUND_US_DECIMALS)
        if is_scaled
        else gains.break_even_host_head_us
    )
    assumed_high_us = (
        round(max(0.0, e2e_pure_diff - fact_gain_us + e2e_ar_extra), ROUND_US_DECIMALS)
        if pp_totals is not None
        else round(
            (gains.assumed_diff_us + gains.ar_band_extra_us) * lat_mult,
            ROUND_US_DECIMALS,
        )
    )
    assumed_tag: ProvenanceTag = (
        "MEASURED"
        if (gains.collectives_measured and gains.per_op_overlap_us == 0.0)
        else (
            "ASSUMED"
            if (gains.assumed_diff_us > 0.0 or gains.per_op_overlap_us > 0.0)
            else "DERIVED"
        )
    )
    return _E2EProvenanceTerms(
        e2e_delta_ops=e2e_delta_ops,
        e2e_step_floor_us=e2e_floor_us,
        e2e_step_upper_us=e2e_upper_us,
        step_floor_src=step_floor_src,
        fact_gain_us=fact_gain_us,
        assumed_gain_us=assumed_gain_us,
        assumed_gain_high_us=assumed_high_us,
        break_even_host_head_us=break_even_us,
        pure_gain_low_us=round(e2e_pure_diff, ROUND_US_DECIMALS),
        pure_gain_high_us=round(e2e_pure_diff + e2e_ar_extra, ROUND_US_DECIMALS),
        proof_pct_low=round(PERCENT_SCALE * pct_num / base_denom, ROUND_US_DECIMALS),
        proof_pct_high=round(
            PERCENT_SCALE * (pct_num + pct_extra) / base_denom, ROUND_US_DECIMALS
        ),
        achievable_gain_pct=round(
            PERCENT_SCALE * (po_ach - f_ach) / max(STEP_DENOM_FLOOR_US, po_ach),
            ROUND_US_DECIMALS,
        ),
        assumed_tag=assumed_tag,
    )


def _append_calibrated_host_head_metric(
    out: dict[str, ProvenanceMetric], measurements_data: MeasurementsData | None
) -> None:
    """Populate `calibrated_host_head_us` when measurements include host head timing."""
    if measurements_data is None or measurements_data.host_head_p50_us is None:
        return
    host_head_low_us = _round2(measurements_data.host_head_p50_us)
    host_head_high_us = _round2(
        max(host_head_low_us, measurements_data.host_head_p90_us or host_head_low_us)
    )
    measured_source = (
        f"{measurements_data.source_desc} XLA Modules pre-first-op head "
        f"(n={measurements_data.host_head_n})"
    )
    measured_tag: ProvenanceTag = (
        "MEASURED" if is_calibrated_trace(measurements_data) else "ASSUMED"
    )
    out["calibrated_host_head_us"] = _metric(
        "us",
        measured_tag,
        measured_source,
        (host_head_low_us, host_head_high_us),
        value=host_head_low_us,
    )


def _weakest_provenance_tag(*tags: ProvenanceTag) -> ProvenanceTag:
    """Combine provenance tags keeping weakest (`ASSUMED < DERIVED < MEASURED`)."""
    if "ASSUMED" in tags:
        return "ASSUMED"
    return "DERIVED" if "DERIVED" in tags else "MEASURED"


def _build_provenance_metrics(
    inputs: _EvalInputs,
    selection: _ScopeSelection,
    ridge_tokens: int,
    gains: _GainSummary,
) -> dict[str, ProvenanceMetric]:
    """Build the full metric provenance map across geometry, priors, and gains."""
    priors = inputs.priors
    fastest, per_op_estimate = selection.fastest, inputs.estimates[0]
    launch_prior, collective_prior, step_coverage_prior = (
        priors.launch_gap,
        priors.collective_latency,
        priors.step_coverage,
    )
    workload = inputs.effective_workload
    efficiency = workload.efficiency
    terms = _build_e2e_provenance_terms(inputs, fastest, gains)
    is_e2e = gains.gain_basis == GAIN_BASIS_CALIBRATED_E2E
    out: dict[str, ProvenanceMetric] = {}
    for name, val in (
        ("fits_hbm", selection.hbm_fits),
        ("tokens_per_core", inputs.scope_context.active_tokens),
        ("onchip_ceiling", fastest.max_vmem_tokens),
        ("compute_bound_at", ridge_tokens),
        ("gain_fact_us", terms.fact_gain_us),
        ("break_even_host_head_delta_us", terms.break_even_host_head_us),
    ):
        unit, src = PROVENANCE_METRIC_META[name]
        fval = float(val)
        out[name] = _metric(unit, "DERIVED", src, (fval, fval), value=val)
    for name, unit, interval in (
        ("launch_gap_us", "us", launch_prior),
        ("collective_latency_us", "us/hop", collective_prior),
        ("collective_call_us_xla", "us", priors.xla_all_reduce),
        ("collective_call_us_in_kernel", "us", priors.in_kernel_all_reduce),
    ):
        out[name] = _metric(
            unit,
            interval.tag,
            interval.source,
            (interval.lo_us, interval.hi_us),
            value=interval.value_us,
        )
    boundary_band, fusion_gain_band, expected_gain_band = (
        gains.boundary_band,
        gains.fusion_gain_band,
        gains.expected_gain_band,
    )
    dispatch_low_us = round(terms.e2e_delta_ops * launch_prior.lo_us, ROUND_US_DECIMALS)
    dispatch_high_us = round(
        terms.e2e_delta_ops * launch_prior.hi_us, ROUND_US_DECIMALS
    )
    dispatch_val_us = round(
        terms.e2e_delta_ops * launch_prior.value_us, ROUND_US_DECIMALS
    )
    gain_tag = gains.device_gain_tag
    ar_factor = float(PER_OP_COLLECTIVE_CALL_FACTOR)
    bs_factor = float(BOUNDARY_SYNC_HOP_FACTOR)
    fusion_tag = _weakest_provenance_tag(gains.boundary_tag, gains.per_op_tag)
    expected_tag = _weakest_provenance_tag(fusion_tag, step_coverage_prior.tag)
    e2e_tag: ProvenanceTag = "MEASURED" if is_e2e else "ASSUMED"
    e2e_band = (1.0, 1.0) if is_e2e else (0.0, 0.0)
    for name, tag, band, val in (
        (
            "throughput_tok_s_per_chip",
            "DERIVED",
            (gains.throughput_low, gains.throughput_high),
            gains.throughput_high,
        ),
        ("boundary_cost_us", gains.boundary_tag, boundary_band[1:], boundary_band[0]),
        (
            "gain_assumed_us",
            terms.assumed_tag,
            (terms.assumed_gain_us, terms.assumed_gain_high_us),
            terms.assumed_gain_us,
        ),
        (
            "compiler_proof_gain_us",
            gain_tag,
            (terms.pure_gain_low_us, terms.pure_gain_high_us),
            terms.pure_gain_low_us,
        ),
        (
            "compiler_proof_gain_pct",
            gain_tag,
            (terms.proof_pct_low, terms.proof_pct_high),
            terms.proof_pct_low,
        ),
        (
            "achievable_gain_pct",
            "ASSUMED",
            (terms.achievable_gain_pct, terms.achievable_gain_pct),
            terms.achievable_gain_pct,
        ),
        (
            "dispatch_bubble_gain_us",
            launch_prior.tag,
            (dispatch_low_us, dispatch_high_us),
            dispatch_val_us,
        ),
        ("fusion_gain_max", fusion_tag, fusion_gain_band[1:], fusion_gain_band[0]),
        (
            "expected_gain_max",
            expected_tag,
            expected_gain_band[1:],
            expected_gain_band[0],
        ),
        ("gain_basis", e2e_tag, e2e_band, gains.gain_basis),
        ("per_op_collective_call_factor", "ASSUMED", (1.0, ar_factor), ar_factor),
        ("boundary_sync_hop_factor", "ASSUMED", (0.0, bs_factor), bs_factor),
    ):
        unit, src = PROVENANCE_METRIC_META[name]
        out[name] = _metric(unit, tag, src, (float(band[0]), float(band[1])), value=val)
    head_src = (
        "WorkloadSpec explicit host dispatch head (per_op; band spans "
        "[min, max] across per_op and fastest scope)"
        if workload.host_head_explicit
        else "default 0.0 us host dispatch head"
    )
    per_op_host_us, fastest_host_us, per_op_band = (
        per_op_estimate.host_head_us,
        fastest.host_head_us,
        gains.per_op_band,
    )
    host_band = (
        _round2(min(per_op_host_us, fastest_host_us)),
        _round2(max(per_op_host_us, fastest_host_us)),
    )
    host_tag: ProvenanceTag = "MEASURED" if workload.host_head_explicit else "ASSUMED"
    for name, unit, tag, src, band, val in (
        (
            "step_floor_us",
            "us",
            "DERIVED",
            terms.step_floor_src,
            (terms.e2e_step_floor_us, terms.e2e_step_upper_us),
            terms.e2e_step_floor_us,
        ),
        (
            "step_coverage",
            "ratio",
            step_coverage_prior.tag,
            step_coverage_prior.source,
            step_coverage_prior.band,
            step_coverage_prior.value,
        ),
        (
            "per_op_step_us",
            "us",
            gains.per_op_tag,
            gains.per_op_source,
            (per_op_band[1], per_op_band[2]),
            per_op_band[0],
        ),
        ("host_head_us", "us", host_tag, head_src, host_band, _round2(per_op_host_us)),
    ):
        out[name] = _metric(unit, tag, src, band, value=val)
    for eta_name in ("eta_hbm", "eta_dense", "eta_moe_grouped", "eta_ici"):
        eta_val = float(getattr(efficiency, eta_name))
        eta_lo, eta_hi = efficiency.BRACKETS[eta_name]
        out[eta_name] = _metric(
            "ratio",
            "ASSUMED",
            f"WorkloadSpec.efficiency.{eta_name}",
            (min(eta_lo, eta_val), max(eta_hi, eta_val)),
            value=eta_val,
        )
    _append_calibrated_host_head_metric(out, inputs.measurements_data)
    return out


def _scope_sync_boundaries(
    estimate: ScopeEstimate,
    scope_context: ScopeContext,
) -> int:
    """Return total boundary/tile sync events matching roofline upper fill/drain."""
    if not scope_context.collective_schedule.has_any_collectives:
        return 0
    if (
        estimate.scope in MULTI_LAYER_FUSED_SCOPES
        and 0 < scope_context.single_call_rows < scope_context.active_tokens
    ):
        num_calls = ceil(scope_context.active_tokens / scope_context.single_call_rows)
        base_boundaries = max(0, estimate.ops_per_step - num_calls)
        tiled_sync = (
            max(0, estimate.num_vmem_splits - num_calls)
            * SUBLAYER_BOUNDARIES_PER_LAYER
            * scope_context.layers_local
        )
        return base_boundaries + tiled_sync
    tiled_sync = (
        (estimate.num_vmem_splits - 1)
        * SUBLAYER_BOUNDARIES_PER_LAYER
        * scope_context.layers_local
        if estimate.scope in MULTI_LAYER_FUSED_SCOPES and estimate.num_vmem_splits > 1
        else 0
    )
    return max(0, estimate.ops_per_step - 1) + tiled_sync


def _build_scope_assumptions(
    inputs: _EvalInputs,
    selection: _ScopeSelection,
    gains: _GainSummary,
) -> list[dict[str, object]]:
    """Build unresolved ASSUMED inputs that can flip fastest scope choice."""
    workload, scope_context, fastest = (
        inputs.effective_workload,
        inputs.scope_context,
        selection.fastest,
    )
    challenger = (
        selection.upper_winner
        if selection.upper_winner.scope != fastest.scope
        else selection.runner_up
    )
    compare_est = challenger if challenger is not None else inputs.estimates[0]
    delta_ops = abs(compare_est.ops_per_step - fastest.ops_per_step)
    launch_prior, collective_prior = (
        inputs.priors.launch_gap,
        inputs.priors.collective_latency,
    )
    entries: list[dict[str, object]] = []
    if launch_prior.tag == "ASSUMED":
        launch_sens = round(
            delta_ops * max(0.0, launch_prior.hi_us - launch_prior.lo_us),
            ROUND_US_DECIMALS,
        )
        entries.append(
            _make_assumption(
                "launch_gap_us",
                launch_prior.value_us,
                [launch_prior.lo_us, launch_prior.hi_us],
                launch_sens,
            )
        )
    total_hops = scope_context.collective_schedule.total_hops
    factor_hops = scope_context.collective_schedule.factor_hops
    unmeasured_hops = max(
        0,
        total_hops
        - (scope_context.num_ar * scope_context.ar_hops if gains.ar_measured else 0),
    )
    if (
        not gains.collectives_settled
        and collective_prior.tag == "ASSUMED"
        and unmeasured_hops > 0
    ):
        coll_sens = round(
            unmeasured_hops * max(0.0, collective_prior.hi_us - collective_prior.lo_us),
            ROUND_US_DECIMALS,
        )
        entries.append(
            _make_assumption(
                "collective_latency_us",
                collective_prior.value_us,
                [collective_prior.lo_us, collective_prior.hi_us],
                coll_sens,
            )
        )
    if (
        not scope_context.attn_is_bf16
        and workload.phase in ("prefill", "mixed")
        and inputs.chip_spec.native_ocp_fp8
        and scope_context.flops_kv > 0
    ):
        attn_sens = max(
            0.0,
            (
                scope_context.flops_kv / scope_context.bf16_peak
                - scope_context.flops_kv / scope_context.peak_w
            )
            * MICROSECONDS_PER_SECOND,
        )
        bf16_tf = round(scope_context.bf16_peak / TFLOPS_DIVISOR, 1)
        peak_tf = round(scope_context.peak_w / TFLOPS_DIVISOR, 1)
        entries.append(
            _make_assumption(
                "prefill_attn_dot_dtype",
                bf16_tf,
                [bf16_tf, peak_tf],
                round(attn_sens, ROUND_US_DECIMALS),
            )
        )
    bs_factor = float(BOUNDARY_SYNC_HOP_FACTOR)
    sync_delta = abs(
        _scope_sync_boundaries(compare_est, scope_context)
        - _scope_sync_boundaries(fastest, scope_context)
    )
    entries.append(
        _make_assumption(
            "boundary_sync_hop_factor",
            bs_factor,
            [0.0, bs_factor],
            round(
                sync_delta * bs_factor * collective_prior.value_us, ROUND_US_DECIMALS
            ),
        )
    )
    ar_factor = float(PER_OP_COLLECTIVE_CALL_FACTOR)
    call_sens = round(
        max(0.0, ar_factor - 1.0) * factor_hops * collective_prior.hi_us,
        ROUND_US_DECIMALS,
    )
    if call_sens > 0.0:
        entries.append(
            _make_assumption(
                "per_op_collective_call_factor", ar_factor, [1.0, ar_factor], call_sens
            )
        )
    return entries


def _build_eta_and_context_assumptions(inputs: _EvalInputs) -> list[dict[str, object]]:
    """Build utilization-efficiency, batch, context, dtype, and row assumptions."""
    workload, scope_context = inputs.effective_workload, inputs.scope_context
    efficiency = workload.efficiency
    eta_items: list[tuple[str, float]] = [
        ("eta_hbm", efficiency.eta_hbm),
        ("eta_dense", efficiency.eta_dense),
    ]
    if scope_context.local_moe_layers > 0:
        eta_items.append(("eta_moe_grouped", efficiency.eta_moe_grouped))
    if (
        scope_context.eff_tp
        * workload.ep
        * effective_dcp(workload)
        * workload.pp
        * effective_pcp(workload)
        > 1
    ):
        eta_items.append(("eta_ici", efficiency.eta_ici))
    entries: list[dict[str, object]] = []
    for eta_name, eta_val in eta_items:
        eta_lo, eta_hi = efficiency.BRACKETS[eta_name]
        entries.append(
            _make_assumption(
                eta_name,
                eta_val,
                [min(eta_lo, eta_val), max(eta_hi, eta_val)],
                0.0,
            )
        )
    bucket_top = (
        CORE_LIMITS.default_verify_bucket_top
        if workload.phase == "verify"
        else CORE_LIMITS.default_decode_bucket_top
    )
    row_oom = any(
        estimate.scope == "whole_step" and "row_limit_not_stated" in estimate.blockers
        for estimate in inputs.estimates
    )
    optional_rows: tuple[tuple[bool, str, float | str, list[float | str]], ...] = (
        (
            not workload.batch_explicit and workload.phase in FUSED_ELIGIBLE_PHASES,
            "decoding_sequences",
            workload.batch,
            [1.0, float(max(workload.batch, CORE_LIMITS.max_batch_rows))],
        ),
        (
            workload.context == 0,
            "context",
            scope_context.eff_ctx,
            [
                float(workload.isl),
                float(
                    workload.isl
                    if workload.phase == "prefill"
                    else workload.isl + workload.osl
                ),
            ],
        ),
        (
            inputs.profile.dtype_source.startswith("default"),
            "weight_dtype",
            inputs.profile.weight_dtype,
            [inputs.profile.weight_dtype, "bf16"],
        ),
        (
            row_oom,
            "max_rows_per_call",
            0,
            [float(bucket_top), float(CORE_LIMITS.max_batch_rows)],
        ),
    )
    entries.extend(
        _make_assumption(name, val, band, 0.0)
        for cond, name, val, band in optional_rows
        if cond
    )
    return entries


def _build_gain_assumptions(
    inputs: _EvalInputs,
    gains: _GainSummary,
    rec_scope: FusionScope = "per_op",
) -> list[dict[str, object]]:
    """Build unresolved ASSUMED inputs affecting step gain and host head."""
    workload, step_coverage_prior = (
        inputs.effective_workload,
        inputs.priors.step_coverage,
    )
    lat_mult, _ = _pp_e2e_factors(workload)
    e2e_scale = (
        gains.pp_totals["per_op"].e2e_bound_us
        / max(STEP_DENOM_FLOOR_US, inputs.estimates[0].step_bound_us)
        if gains.pp_totals is not None
        else float(max(1, lat_mult))
    )
    entries: list[dict[str, object]] = []
    if gains.per_op_overlap_e2e_us > 0.0:
        ovl_e2e = gains.per_op_overlap_e2e_us
        entries.append(
            _make_assumption(
                "per_op_collective_overlap", ovl_e2e, [0.0, ovl_e2e], ovl_e2e
            )
        )
    if step_coverage_prior.tag == "ASSUMED":
        entries.append(
            _make_assumption(
                "step_coverage",
                step_coverage_prior.value,
                [0.0, 1.0],
                round(gains.boundary_band[0], ROUND_US_DECIMALS),
            )
        )
    if gains.per_op_tag == "ASSUMED":
        pval, plo, phi = gains.per_op_band
        entries.append(
            _make_assumption(
                "per_op_step_us",
                pval,
                [plo, phi],
                round(abs(phi - plo), ROUND_US_DECIMALS),
            )
        )
    if not workload.host_head_explicit:
        md = inputs.measurements_data
        be_e2e = round(gains.break_even_host_head_us * e2e_scale, ROUND_US_DECIMALS)
        head_hi = (
            round(md.host_head_p90_us, ROUND_US_DECIMALS)
            if md is not None and md.host_head_p90_us is not None
            else be_e2e
        )
        entries.append(
            _make_assumption("host_head_us", 0.0, [0.0, max(0.0, head_hi)], be_e2e)
        )
    host_h2d_bytes = (
        gains.pp_totals[rec_scope].e2e_host_h2d_bytes
        if gains.pp_totals is not None and rec_scope in gains.pp_totals
        else inputs.scope_context.host_h2d_bytes * float(max(1, lat_mult))
    )
    if host_h2d_bytes > 0.0:
        c = inputs.chip_spec
        nom_bps = c.pcie_h2d_bw_bytes_per_s
        lo_bps, hi_bps = (
            min(nom_bps, c.pcie_h2d_bw_bracket[0]),
            max(nom_bps, c.pcie_h2d_bw_bracket[1]),
        )
        pcie_sens_us = round(
            max(0.0, host_h2d_bytes / lo_bps - host_h2d_bytes / nom_bps)
            * MICROSECONDS_PER_SECOND,
            ROUND_US_DECIMALS,
        )
        entries.append(
            _make_assumption(
                "pcie_h2d_bw_bytes_per_s",
                round(nom_bps / BYTES_PER_GB, 1),
                [round(lo_bps / BYTES_PER_GB, 1), round(hi_bps / BYTES_PER_GB, 1)],
                pcie_sens_us,
            )
        )
    return entries


def _build_assumptions(
    inputs: _EvalInputs,
    selection: _ScopeSelection,
    gains: _GainSummary,
) -> list[dict[str, object]]:
    """Build sorted ASSUMED input table across scope, gain, and support."""
    entries = _build_scope_assumptions(inputs, selection, gains)
    entries.extend(
        _build_gain_assumptions(inputs, gains, rec_scope=selection.fastest.scope)
    )
    entries.extend(_build_eta_and_context_assumptions(inputs))
    lat_mult, _ = _pp_e2e_factors(inputs.effective_workload)
    scope_e2e_mult = (
        gains.pp_totals[selection.fastest.scope].e2e_bound_us
        / max(STEP_DENOM_FLOOR_US, selection.fastest.step_bound_us)
        if gains.pp_totals is not None
        else float(max(1, lat_mult))
    )
    entries.sort(
        key=lambda item: (
            float(str(item["sensitivity_us"]))
            * (scope_e2e_mult if item.get("affects") == "scope" else 1.0)
        ),
        reverse=True,
    )
    return entries


def _resolve_flags(inputs: _EvalInputs, selection: _ScopeSelection) -> tuple[str, ...]:
    """Resolve diagnostic warning flags from HBM limits, microbatching, and dtypes."""
    scope_context = inputs.scope_context
    workload = inputs.effective_workload
    microbatched = 0 < scope_context.single_call_rows < scope_context.active_tokens
    rows_per_call = min(
        scope_context.active_tokens,
        scope_context.single_call_rows or scope_context.active_tokens,
    )
    summed_calls = (
        ceil(scope_context.active_tokens / scope_context.single_call_rows)
        if selection.fastest.scope in MULTI_LAYER_FUSED_SCOPES and microbatched
        else 1
    )
    has_feasible_multi_layer_scope = any(
        estimate.scope in MULTI_LAYER_FUSED_SCOPES and estimate.feasible
        for estimate in inputs.estimates
    )
    default_fit_mib = max(
        0, inputs.chip_spec.vmem_usable_bytes - inputs.chip_spec.vmem_fit_headroom_bytes
    ) / (1 << MIB_BIT_SHIFT)
    effective_fit_mib = scope_context.vmem_budget / (1 << MIB_BIT_SHIFT)
    effective_or_requested_mib = max(workload.vmem_budget_mib or 0.0, effective_fit_mib)
    candidates = (
        (selection.fastest.num_vmem_splits > summed_calls, "multi_call_unmodeled"),
        (microbatched and has_feasible_multi_layer_scope, "microbatch_rerun"),
        (
            has_feasible_multi_layer_scope
            and exceeds_default_buckets(workload, rows_per_call),
            "above_default_buckets",
        ),
        (
            effective_or_requested_mib > default_fit_mib + 1e-6,
            "vmem_budget_above_core_fit",
        ),
        (selection.hbm_pool_overflow, "hbm_pool_overflow"),
        (
            inputs.profile.dtype_source.startswith("default"),
            "unquantized_default_dtype",
        ),
        (True, "core_limits_pinned"),
    )
    active = [flag for condition, flag in candidates if condition]
    if inputs.measurements_data is not None:
        active.extend(
            f for f in inputs.measurements_data.workload_scope_flags if f not in active
        )
    return tuple(active)


def _bound_us(
    est: ScopeEstimate,
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None,
) -> float:
    """Return StagePlan E2E bound latency when `pp_totals` is set, else 1-stage."""
    return (
        pp_totals[est.scope].e2e_bound_us
        if pp_totals is not None
        else est.step_bound_us
    )


def _achievable_us(
    est: ScopeEstimate,
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None,
) -> float:
    """Return StagePlan E2E achievable latency when `pp_totals` is set, else 1-stage."""
    return (
        pp_totals[est.scope].e2e_achievable_us
        if pp_totals is not None
        else est.step_achievable_us
    )


def _upper_us(
    est: ScopeEstimate,
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None,
) -> float:
    """Return StagePlan E2E upper latency when `pp_totals` is set, else 1-stage."""
    return (
        pp_totals[est.scope].e2e_upper_us
        if pp_totals is not None
        else est.step_upper_us
    )


def _slower_baseline_clause(
    excluded: ScopeEstimate,
    modeled_us: float,
    measured_us: float | None,
    *,
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None = None,
) -> str:
    """Describe which per_op baseline caused `excluded` to be filtered out."""
    excl_floor = _bound_us(excluded, pp_totals)
    excl_ach = _achievable_us(excluded, pp_totals)
    lost_modeled = excl_ach > modeled_us
    lost_measured = measured_us is not None and excl_ach > measured_us
    reasons = [
        label
        for lost, label in (
            (lost_modeled, f"modeled per_op estimate ({modeled_us:.1f} us)"),
            (
                lost_measured and measured_us is not None,
                f"measured per_op step ({measured_us or 0.0:.1f} us)",
            ),
        )
        if lost
    ]
    baseline = " and ".join(reasons) or f"modeled per_op estimate ({modeled_us:.1f} us)"
    return (
        f"; {excluded.scope} skipped despite lower floor ({excl_floor:.1f} us) "
        f"because estimate ({excl_ach:.1f} us) is slower than {baseline}"
    )


def _append_rationale_detail_clauses(
    parts: list[str],
    inputs: _EvalInputs,
    selection: _ScopeSelection,
    ridge_tokens: int,
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None,
) -> None:
    """Append compute-bound, upper-flip, skipped-scope, and core-limit clauses."""
    fastest = selection.fastest
    if (
        fastest.scope == "per_op"
        and fastest.binding_unit in ("matmul", "vector")
        and inputs.scope_context.active_tokens >= ridge_tokens
    ):
        parts.append(f"; compute-bound at T={ridge_tokens}")
    if selection.upper_winner.scope != fastest.scope:
        upper_bound = _upper_us(selection.upper_winner, pp_totals)
        parts.append(
            f"; {selection.upper_winner.scope} wins at upper bound "
            f"({upper_bound:.1f} us)"
        )
    if selection.filtered_lower_floor is not None:
        modeled_ach = _achievable_us(inputs.estimates[0], pp_totals)
        parts.append(
            _slower_baseline_clause(
                selection.filtered_lower_floor,
                modeled_ach,
                selection.measured_per_op_us,
                pp_totals=pp_totals,
            )
        )
    if fastest.support == "outside_core_limits":
        blocker_text = ", ".join(fastest.blockers) or "none"
        parts.append(
            f"; core_support={fastest.support} "
            f"(core_ready_scope={selection.core_ready.scope}; "
            f"blockers={blocker_text})"
        )


def _format_advise_rationale(
    inputs: _EvalInputs,
    selection: _ScopeSelection,
    ridge_tokens: int,
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None = None,
) -> str:
    """Format concise rationale comparing best scope, runner-up, and upper flip."""
    used_gb = inputs.scope_context.hbm_used / BYTES_PER_GB
    cap_gb = inputs.chip_spec.hbm_capacity_bytes / BYTES_PER_GB
    oom_msg = f"Model+cache ({used_gb:.2f} GB) > HBM ({cap_gb:.2f} GB)"
    if selection.divisibility_reasons:
        base_msg = (
            f"Invalid mesh configuration: {', '.join(selection.divisibility_reasons)}"
        )
        return base_msg if selection.hbm_fits else f"{base_msg}; {oom_msg}"
    if not selection.hbm_fits:
        return oom_msg
    if not selection.fastest.feasible and not inputs.estimates[0].feasible:
        per_op_estimate = inputs.estimates[0]
        vmem_mib = inputs.scope_context.vmem_budget / (1 << MIB_BIT_SHIFT)
        po_bound = _bound_us(per_op_estimate, pp_totals)
        return (
            f"VMEM capacity ({vmem_mib:.1f} MiB) exhausted across all scopes "
            f"(per_op static {per_op_estimate.vmem_static_mib:.1f} MiB); "
            f"per_op ({po_bound:.1f} us)"
        )
    fastest = selection.fastest
    fastest_bound = _bound_us(fastest, pp_totals)
    parts = [f"{fastest.scope} ({fastest_bound:.1f} us)"]
    if (runner_up := selection.runner_up) is not None:
        runner_bound = _bound_us(runner_up, pp_totals)
        delta_us = runner_bound - fastest_bound
        pct = PERCENT_SCALE * delta_us / max(TIME_DENOM_FLOOR_S, fastest_bound)
        parts.append(
            f" vs runner-up {runner_up.scope} ({runner_bound:.1f} us, "
            f"+{delta_us:.1f} us, {pct:.1f}%)"
        )
        if fastest.scope != "per_op" and runner_up.scope != "per_op":
            po_bound = _bound_us(inputs.estimates[0], pp_totals)
            parts.append(f"; per_op {po_bound:.1f} us")
    _append_rationale_detail_clauses(parts, inputs, selection, ridge_tokens, pp_totals)
    return "".join(parts)


def _apply_saturation_comparison(
    inputs: _EvalInputs,
    outcome: _SaturationOutcome,
) -> _SaturationOutcome:
    """Append throughput rationale and decode saturation layout comparison."""
    verdict_str = outcome.verdict
    flags = outcome.flags
    rationale = outcome.rationale
    workload = inputs.effective_workload
    preset = models.get_deployment_preset(inputs.profile.name)
    if preset is None or preset.saturation is None or workload.phase != "decode":
        return outcome
    current_layout = ParallelLayout(
        tp=effective_tp(workload),
        ep=workload.ep,
        dp=workload.dp,
        pp=workload.pp,
        dcp=effective_dcp(workload),
        pcp=effective_pcp(workload),
        layer_groups=workload.layer_groups,
        execution=workload.effective_execution,
        host_table_hbm_overrides=workload.effective_host_table_hbm_overrides,
    )
    if current_layout.label() == preset.saturation.label():
        return outcome
    comparison = compare_parallelism_candidates(
        inputs.profile,
        (current_layout, preset.saturation),
        chip=inputs.chip_spec,
        base_workload=replace(
            workload,
            batch=max(1, ceil(workload.batch / max(1, workload.dp))),
            context=inputs.scope_context.eff_ctx,
            per_op_step_us=None,
        ),
        measurements=inputs.measurements_data,
        priors=inputs.scope_context.priors,
    )
    comp_verdict = str(comparison["verdict"])
    if workload.objective == "both" and comp_verdict.startswith("tie(objective_split:"):
        flags = (*flags, "objective_split")
        rationale += f"; {comp_verdict}"
    elif workload.objective == "both" and comp_verdict == "not comparable":
        flags = (*flags, "layout_not_comparable")
        candidates = comparison["candidates"]
        if isinstance(candidates, list) and len(candidates) == PAIR_COUNT:
            cur_row, preset_row = candidates
            best_layout = str(comparison["best_throughput_layout"])
            best_suffix = (
                f"; best_throughput_layout={best_layout}" if best_layout else ""
            )
            rationale += (
                f"; step not comparable: {cur_row['layout']} uses "
                f"{cur_row['chips']} chips, {preset_row['layout']} uses "
                f"{preset_row['chips']} chips{best_suffix}"
            )
    elif workload.objective == "throughput":
        best_layout = str(comparison["best_throughput_layout"])
        if best_layout:
            rationale += f"; best_throughput_layout={best_layout}"
    return _SaturationOutcome(
        verdict=verdict_str,
        flags=flags,
        rationale=rationale,
    )


def _apply_throughput_and_divisibility(
    inputs: _EvalInputs,
    selection: _ScopeSelection,
    gains: _GainSummary,
    ridge_tokens: int,
) -> _VerdictBundle:
    """Apply mesh divisibility check, endpoint tie check, and objective splits."""
    metrics = _build_provenance_metrics(inputs, selection, ridge_tokens, gains)
    unresolved = _build_assumptions(inputs, selection, gains)
    flags = _resolve_flags(inputs, selection)
    measurements_data = inputs.measurements_data
    is_cal = is_calibrated_trace(measurements_data)
    lat_mult, _ = _pp_e2e_factors(inputs.effective_workload)
    per_stage_scaled = lat_mult > 1 or inputs.effective_workload.pp > 1
    has_measured_e2e_per_op = (
        is_cal
        and gains.per_op_tag == "MEASURED"
        and inputs.effective_workload.per_op_step_us is None
        and not (per_stage_scaled and gains.per_op_is_per_stage)
    )
    has_e2e = (
        measurements_data is not None
        and is_cal
        and measurements_data.step_time_us is not None
        and _is_per_op_source_scope(measurements_data)
        and not (per_stage_scaled and _is_per_stage_measurements(measurements_data))
    )
    confidence = (
        "validated_end_to_end"
        if has_measured_e2e_per_op or has_e2e
        else ("bounded" if is_cal else "prior_only")
    )
    rationale = _format_advise_rationale(
        inputs, selection, ridge_tokens, pp_totals=gains.pp_totals
    )

    divisibility_reasons = selection.divisibility_reasons
    if divisibility_reasons:
        invalid_verdict = f"invalid_config({','.join(divisibility_reasons)})"
        return _VerdictBundle(
            invalid_verdict,
            confidence,
            "per_op",
            inputs.estimates[0],
            "per_op",
            (*flags, *divisibility_reasons),
            metrics,
            tuple(unresolved),
            rationale,
            divisibility_reasons,
        )

    recommended_scope: FusionScope = (
        selection.fastest.scope if selection.hbm_fits else "per_op"
    )
    recommended = selection.fastest if selection.hbm_fits else inputs.estimates[0]
    core_ready_scope: FusionScope = (
        selection.core_ready.scope if selection.hbm_fits else "per_op"
    )
    scope_assumptions = [item for item in unresolved if item["affects"] == "scope"]
    has_upper_flip = (
        selection.hbm_fits
        and selection.fastest.feasible
        and selection.upper_winner.scope != selection.fastest.scope
        and bool(scope_assumptions)
    )
    if not selection.hbm_fits:
        verdict_str = "hbm_oom"
    elif not selection.fastest.feasible and not inputs.estimates[0].feasible:
        verdict_str = "vmem_oom"
    elif has_upper_flip:
        verdict_str = f"tie(measure: {scope_assumptions[0]['name']})"
    else:
        verdict_str = SCOPE_VERDICT_MAP[
            recommended_scope if selection.fastest.feasible else "per_op"
        ]
    if selection.hbm_fits and inputs.effective_workload.objective in (
        "throughput",
        "both",
    ):
        tp_val = float(metrics["throughput_tok_s_per_chip"]["value"])
        rationale = f"{rationale}; throughput={tp_val:.1f} tok/s/chip"
        outcome = _apply_saturation_comparison(
            inputs,
            _SaturationOutcome(
                verdict=verdict_str,
                flags=flags,
                rationale=rationale,
            ),
        )
        verdict_str = outcome.verdict
        flags = outcome.flags
        rationale = outcome.rationale
    return _VerdictBundle(
        verdict_str,
        confidence,
        recommended_scope,
        recommended,
        core_ready_scope,
        flags,
        metrics,
        tuple(unresolved),
        rationale,
        (),
    )


def _recommended_rank_key(
    report: AdvisorReport,
    pp_totals: dict[FusionScope, PipelineScopeTotals] | None = None,
) -> tuple[float, float]:
    """Return E2E `(step_floor_us, step_achievable_us)` for the recommended scope."""
    recommended_estimate = find_scope_estimate(
        report.scopes, report.recommended_scope, default=report.scopes[0]
    )
    floor_metric = report.metrics.get("step_floor_us")
    e2e_floor_us = (
        float(str(floor_metric["value"]))
        if floor_metric is not None
        else recommended_estimate.step_bound_us
    )
    if pp_totals is not None and recommended_estimate.scope in pp_totals:
        return (e2e_floor_us, pp_totals[recommended_estimate.scope].e2e_achievable_us)
    scale = (
        e2e_floor_us / recommended_estimate.step_bound_us
        if recommended_estimate.step_bound_us > STEP_DENOM_FLOOR_US
        else 1.0
    )
    return (
        e2e_floor_us,
        round(recommended_estimate.step_achievable_us * scale, ROUND_US_DECIMALS),
    )


def _attach_core_legality(
    estimates: Sequence[ScopeEstimate],
    scope_context: ScopeContext,
    profile_obj: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
) -> tuple[ScopeEstimate, ...]:
    """Attach hardware core-limit support status and blockers to each estimate."""
    is_microbatched = 0 < scope_context.single_call_rows < scope_context.active_tokens
    updated: list[ScopeEstimate] = []
    for est in estimates:
        rows = (
            min(scope_context.active_tokens, scope_context.single_call_rows)
            if est.scope in MULTI_LAYER_FUSED_SCOPES and is_microbatched
            else scope_context.active_tokens
        )
        ctx = CoreLegalityContext(
            active_tokens=rows,
            eff_tp=scope_context.eff_tp,
            ep_dp=scope_context.ep_dp,
            plan_error=scope_context.plan_error,
        )
        support_status, blockers = evaluate_core_legality(
            est.scope, profile_obj, workload, chip_spec, ctx
        )
        updated.append(replace(est, support=support_status, blockers=blockers))
    return tuple(updated)


def evaluate_scopes(
    profile: ModelProfile | str | Mapping[str, object],
    workload: WorkloadSpec,
    chip_spec: ChipSpec | str,
    measurements: MeasurementsData | str | Path | Mapping[str, object] | None = None,
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> tuple[ScopeEstimate, ...]:
    """Evaluate all four fusion scopes with hardware core-limit legality attached."""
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
    evaluated = evaluate_scopes_with_context(
        resolved_profile,
        workload,
        resolved_chip,
        options=ScopeEvalOptions(measurements=scoped_measurements, priors=priors),
    )
    return _attach_core_legality(
        evaluated.estimates,
        evaluated.scope_context,
        resolved_profile,
        evaluated.eval_workload,
        resolved_chip,
    )


def _build_eval_inputs(
    profile_obj: ModelProfile,
    chip_spec: ChipSpec,
    evaluated: EvaluatedScopes,
    resolved_opts: ScopeEvalOptions,
) -> _EvalInputs:
    """Attach core legality and calibrated priors onto evaluated scopes."""
    m = resolved_opts.measurements
    cal = _build_calibrated_priors(evaluated, chip_spec, m, priors=resolved_opts.priors)
    est = _attach_core_legality(
        evaluated.estimates,
        evaluated.scope_context,
        profile_obj,
        evaluated.eval_workload,
        chip_spec,
    )
    return _EvalInputs(
        profile_obj,
        evaluated.effective_workload,
        evaluated.eval_workload,
        chip_spec,
        evaluated.scope_context,
        m,
        cal,
        est,
        evaluated.raw_step_map,
    )


def _advise_single_with_totals(
    profile_obj: ModelProfile,
    workload: WorkloadSpec,
    chip_spec: ChipSpec,
    *,
    options: ScopeEvalOptions | None = None,
) -> tuple[AdvisorReport, dict[FusionScope, PipelineScopeTotals] | None]:
    """Evaluate fusion scopes and assemble one report plus optional PP totals."""
    resolved_opts = options or ScopeEvalOptions()
    evaluated = evaluate_scopes_with_context(
        profile_obj, workload, chip_spec, options=resolved_opts
    )
    return _assemble_advisor_report_with_totals(
        _build_eval_inputs(profile_obj, chip_spec, evaluated, resolved_opts)
    )


def _prefers_grouped_moe_tie(
    profile_obj: ModelProfile,
    chip_spec: ChipSpec,
    workload: WorkloadSpec,
    tie_scope: FusionScope,
    split_counts: tuple[int, int],
) -> bool:
    """Return whether exact MoE ties should select `grouped_on_chip`."""
    active_tokens, num_vmem_splits = split_counts
    eff_tp_ranks = effective_tp(workload)
    ep_ranks = max(1, workload.ep)
    ep_dp_ranks = max(1, ep_ranks // gcd(ep_ranks, eff_tp_ranks))
    if not can_group_moe_in_scope(
        tie_scope, eff_tp_ranks, ep_dp_ranks, max_ici_slice_cores(chip_spec)
    ):
        return False
    tokens_per_ep_group = ceil(active_tokens / max(1, num_vmem_splits)) * ep_dp_ranks
    return tokens_per_ep_group >= chip_spec.matmul_row_tile(
        profile_obj.expert_dtype or profile_obj.weight_dtype
    )


def advise(
    profile: ModelProfile | str | Mapping[str, object],
    workload: WorkloadSpec,
    chip: ChipSpec | str = DEFAULT_CHIP,
    plan_error: str = "",
    measurements: MeasurementsData | str | Path | Mapping[str, object] | None = None,
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> AdvisorReport:
    """Evaluate fusion scopes from first-principles hardware and model bounds.

    Returns:
        Completed `AdvisorReport` with scope bounds, provenance, and verdict.
    """
    profile_obj, chip_spec = resolve_model_profile(profile), resolve_chip_spec(chip)
    scoped_measurements = resolve_scoped_measurements(
        measurements,
        workload,
        MeasurementScopeTarget(
            chip_spec.name, profile_obj.name, profile_obj, canonicalize_model_name
        ),
    )
    eval_opts = ScopeEvalOptions(
        plan_error=plan_error, measurements=scoped_measurements, priors=priors
    )
    first, first_totals = _advise_single_with_totals(
        profile_obj, workload, chip_spec, options=eval_opts
    )
    if (
        not workload.moe_mode_explicit
        and profile_obj.num_moe_layers > 0
        and profile_obj.num_experts > 0
        and workload.moe_mode in SEARCHED_MOE_MODES
    ):
        other_mode: MoEMode = (
            "grouped_on_chip"
            if workload.moe_mode == "masked_on_chip"
            else "masked_on_chip"
        )
        second, second_totals = _advise_single_with_totals(
            profile_obj,
            replace(workload, moe_mode=other_mode),
            chip_spec,
            options=eval_opts,
        )
        first_key, second_key = (
            _recommended_rank_key(first, first_totals),
            _recommended_rank_key(second, second_totals),
        )
        grouped_report = second if other_mode == "grouped_on_chip" else first
        tie_scope: FusionScope = (
            grouped_report.recommended_scope
            if grouped_report.recommended_scope != "per_op"
            else "single_layer"
        )
        tie_est = find_scope_estimate(grouped_report.scopes, tie_scope, default=None)
        prefer_grouped = _prefers_grouped_moe_tie(
            profile_obj,
            chip_spec,
            workload,
            tie_scope,
            (grouped_report.active_tokens, tie_est.num_vmem_splits if tie_est else 1),
        )
        preferred_mode: MoEMode = (
            "grouped_on_chip" if prefer_grouped else "masked_on_chip"
        )
        if second_key < first_key or (
            second_key == first_key and other_mode == preferred_mode
        ):
            return second
    return first


def _build_host_table_summary(inputs: _EvalInputs) -> tuple[str, ...]:
    """Summarize active host/HBM table residency and PCIe bandwidth bounds."""
    if not inputs.profile.host_tables:
        return ()
    c = inputs.chip_spec
    nom, (b0, b1) = c.pcie_h2d_bw_bytes_per_s, c.pcie_h2d_bw_bracket
    lo_g, hi_g = (
        round(min(nom, b0) / BYTES_PER_GB, 1),
        round(max(nom, b1) / BYTES_PER_GB, 1),
    )
    return tuple(
        f"{t.name}: residency=hbm, layers=[{','.join(map(str, t.layers))}], "
        f"axis={t.shard_axis}, table={t.table_bytes_total / BYTES_PER_GB:.2f} GB"
        if effective_host_table_hbm_resident(t, inputs.effective_workload)
        else f"{t.name}: residency=cpu, layers=[{','.join(map(str, t.layers))}], "
        f"h2d={t.h2d_bytes_per_token:.0f} B/tok, pcie_bw=[{lo_g}..{hi_g}] GB/s"
        for t in inputs.profile.host_tables
    )


def _resolve_measured_per_op(
    inputs: _EvalInputs, pp_totals: dict[FusionScope, PipelineScopeTotals] | None
) -> tuple[_ResolvedPerOpBaseline, float | None]:
    """Return resolved `per_op` baseline and measured step time (us) if active."""
    base = _resolve_per_op_baseline(inputs, pp_totals=pp_totals)
    measured = (
        (base.raw_e2e_us if pp_totals is not None else base.raw_1stg_us)
        if base.tag == "MEASURED"
        else None
    )
    return base, measured


def _assemble_advisor_report_with_totals(
    inputs: _EvalInputs,
) -> tuple[AdvisorReport, dict[FusionScope, PipelineScopeTotals] | None]:
    """Assemble final `AdvisorReport` plus optional PP totals from scope bounds."""
    pp_totals = _resolve_pp_totals(inputs)
    per_op_baseline, measured_per_op_us = _resolve_measured_per_op(inputs, pp_totals)
    selection = _select_scopes(
        inputs,
        measured_per_op_us=measured_per_op_us,
        pp_totals=pp_totals,
    )
    scope_context = inputs.scope_context
    fastest = selection.fastest
    ridge_flop_per_byte = scope_context.peak_w / scope_context.bw_hbm
    weight_and_act_bytes = (
        fastest.step_weight_gb * BYTES_PER_GB + fastest.act_hbm_mb * BYTES_PER_MB
    )
    state_bytes = (
        scope_context.kv_cache_read_bytes + scope_context.recurrent_state_rw_bytes
    )
    total_flops = (
        scope_context.flops_dense + fastest.moe_flop_factor * scope_context.flops_moe
    )
    step_intensity = round(
        total_flops / max(1.0, weight_and_act_bytes + state_bytes), ROUND_US_DECIMALS
    )
    asymptotic_intensity = _compute_asymptotic_intensity(
        inputs.effective_workload, scope_context, state_bytes
    )
    full_weight_bytes = (
        scope_context.w_static
        + scope_context.local_moe_layers
        * scope_context.experts_local
        * scope_context.exp_bytes
    )
    dense_compute_s_per_tok = (
        scope_context.step_flops.weight_dense_flops_per_tok / scope_context.peak_w
        if scope_context.peak_w > 0
        else 0.0
    )
    moe_compute_s_per_tok = (
        scope_context.step_flops.weight_moe_flops_per_tok / scope_context.peak_e
        if scope_context.peak_e > 0
        else 0.0
    )
    ridge_tokens = max(
        1,
        ceil(
            (full_weight_bytes / max(1.0, scope_context.bw_hbm))
            / max(1e-18, dense_compute_s_per_tok + moe_compute_s_per_tok)
        ),
    )
    recommended_moe_mode = _select_recommended_moe_mode(inputs, fastest)
    eval_moe_mode = (
        inputs.eval_workload.moe_mode
        if scope_context.local_moe_layers > 0
        else "dense_mlp"
    )

    gains = _compute_gains_and_throughput(
        inputs, selection, per_op_baseline, pp_totals=pp_totals
    )
    bundle = _apply_throughput_and_divisibility(inputs, selection, gains, ridge_tokens)
    core_support = bundle.recommended.support
    core_blockers = bundle.recommended.blockers
    core_ready = core_support == "within_core_limits"
    lat_mult, _ = _pp_e2e_factors(inputs.effective_workload)
    step_floor_kind = _step_floor_kind(inputs.effective_workload, lat_mult)
    report = AdvisorReport(
        model=inputs.profile.name,
        chip=inputs.chip_spec.name,
        phase=inputs.effective_workload.phase,
        active_tokens=scope_context.active_tokens,
        effective_context=scope_context.eff_ctx,
        vmem_budget_mib=round(
            scope_context.vmem_budget / (1 << MIB_BIT_SHIFT), ROUND_GB_DECIMALS
        ),
        hbm_fits=selection.hbm_fits,
        hbm_pool_overflow=selection.hbm_pool_overflow,
        hbm_utilization_cap=inputs.effective_workload.hbm_utilization_cap,
        hbm_used_gb=round(scope_context.hbm_used / BYTES_PER_GB, ROUND_GB_DECIMALS),
        hbm_capacity_gb=round(
            inputs.chip_spec.hbm_capacity_bytes / BYTES_PER_GB, ROUND_GB_DECIMALS
        ),
        ridge_dense_flop_per_byte=round(ridge_flop_per_byte, ROUND_US_DECIMALS),
        step_arithmetic_intensity=step_intensity,
        asymptotic_decode_intensity=asymptotic_intensity,
        recommended_scope=bundle.recommended_scope,
        build_megakernel=(
            selection.hbm_fits
            and (not bundle.divisibility_reasons)
            and bundle.verdict == "megakernel_likely"
        ),
        rationale=bundle.rationale,
        scopes=inputs.estimates,
        layout=format_effective_layout_label(inputs.effective_workload),
        per_token_vmem_bytes=scope_per_token_vmem_bytes(
            "whole_step"
            if bundle.recommended_scope == "per_op"
            else bundle.recommended_scope,
            scope_context,
            inputs.effective_workload,
        ),
        ridge_tokens=ridge_tokens,
        recommended_moe_mode=recommended_moe_mode,
        dma_buffers=inputs.effective_workload.dma_buffers,
        verdict=bundle.verdict,
        confidence=bundle.confidence,
        flags=bundle.flags,
        metrics=bundle.metrics,
        unresolved_assumptions=bundle.unresolved_assumptions,
        gain_basis=gains.gain_basis,
        coverage=DECODER_COVERAGE_STATEMENT,
        ranking_metric=bundle.recommended.ranking_metric or "step_bound_us",
        binding_unit=bundle.recommended.binding_unit or "hbm",
        core_support=core_support,
        core_blockers=core_blockers,
        core_ready=core_ready,
        core_ready_scope=bundle.core_ready_scope,
        step_floor_kind=step_floor_kind,
        microbatches=inputs.effective_workload.microbatches,
        execution=inputs.effective_workload.effective_execution,
        host_table_hbm_overrides=(
            inputs.effective_workload.effective_host_table_hbm_overrides
        ),
        kv_page_size=(
            inputs.effective_workload.kv_page_size
            if canonical_kv_dtype(inputs.profile.kv_dtype) == "turboquant_4bit_nc"
            else None
        ),
        host_table_summary=_build_host_table_summary(inputs),
        measurements_source=format_measurements_source(inputs.measurements_data),
        eval_moe_mode=eval_moe_mode,
        pp=inputs.effective_workload.pp,
    )
    return report, pp_totals


def _evaluate_layout_row(
    profile_obj: ModelProfile,
    chip_spec: ChipSpec,
    layout: ParallelLayout,
    template: WorkloadSpec,
    measurements_data: MeasurementsData | None,
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> ParallelismComparisonRow:
    """Evaluate one `ParallelLayout` for `compare_parallelism_candidates`."""
    per_replica_batch = max(1, template.batch)
    workload = replace(
        template.with_layout(layout, override_layer_groups=True),
        batch=per_replica_batch * layout.dp,
        isl=template.isl or template.context or WorkloadSpec().isl,
        objective="step",
    )
    report = advise(
        profile_obj,
        workload,
        chip_spec,
        measurements=measurements_data,
        priors=priors,
    )
    valid = not mesh_divisibility_reasons(profile_obj, workload, chip_spec)
    eff_tp = effective_tp(workload)
    eff_pcp = effective_pcp(workload)
    mesh_cores = eff_tp * layout.dp * layout.pp * eff_pcp
    return {
        "layout": format_effective_layout_label(workload),
        "chips": max(1, ceil(mesh_cores / chip_spec.devices_per_chip)),
        "step_floor_us": float(report.metrics["step_floor_us"]["value"]),
        "throughput_tok_s_per_chip": float(
            report.metrics["throughput_tok_s_per_chip"]["value"]
        ),
        "recommended_scope": report.recommended_scope,
        "hbm_fits": report.hbm_fits,
        "valid": valid,
    }


def _comparison_dict(
    profile_name: str,
    chip_name: str,
    objective: str,
    summary: tuple[str, str, str],
    candidates: list[ParallelismComparisonRow],
) -> dict[str, object]:
    """Build uniform return dictionary for `compare_parallelism_candidates`."""
    step_label, tp_label, verdict_str = summary
    return {
        "model": profile_name,
        "chip": chip_name,
        "objective": objective,
        "best_step_layout": step_label,
        "best_throughput_layout": tp_label,
        "verdict": verdict_str,
        "candidates": candidates,
    }


def compare_parallelism_candidates(
    profile: ModelProfile | str | Mapping[str, object],
    layouts: Sequence[ParallelLayout],
    *,
    chip: ChipSpec | str = DEFAULT_CHIP,
    base_workload: WorkloadSpec | None = None,
    measurements: MeasurementsData | str | Path | Mapping[str, object] | None = None,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> dict[str, object]:
    """Compare candidate `ParallelLayout` meshes on step latency and throughput.

    `base_workload.batch` is interpreted as the per-replica batch size, so each
    candidate `layout` is evaluated at global `batch = base_workload.batch * layout.dp`.

    Returns:
        Dictionary summarizing per-layout rows and winning objective labels.
    """
    profile_obj, chip_spec = resolve_model_profile(profile), resolve_chip_spec(chip)
    template = base_workload or WorkloadSpec(
        phase="decode", batch=16, context=4096, objective="both"
    )
    measurements_data = (
        load_measurements(
            measurements,
            chip_name=chip_spec.name,
            model_name=profile_obj.name,
            phase_name=template.phase,
            model_canonicalizer=canonicalize_model_name,
        )
        if measurements is not None
        else None
    )
    objective = template.objective
    if not layouts:
        return _comparison_dict(
            profile_obj.name,
            chip_spec.name,
            objective,
            ("", "", "no_layouts_provided"),
            [],
        )
    rows = [
        _evaluate_layout_row(
            profile_obj, chip_spec, layout, template, measurements_data, priors=priors
        )
        for layout in layouts
    ]
    feasible = [row for row in rows if row["hbm_fits"] and row["valid"]]
    if not feasible:
        all_oom = all(row["valid"] for row in rows) and not any(
            row["hbm_fits"] for row in rows
        )
        verdict = (
            "no_feasible_layout_hbm_oom" if all_oom else "no_valid_feasible_layout"
        )
        return _comparison_dict(
            profile_obj.name, chip_spec.name, objective, ("", "", verdict), rows
        )
    best_step = min(
        feasible,
        key=lambda row: (row["step_floor_us"], row["chips"], str(row["layout"])),
    )
    best_tp = min(
        feasible,
        key=lambda row: (
            -float(row["throughput_tok_s_per_chip"]),
            row["chips"],
            str(row["layout"]),
        ),
    )
    equal_chips = len({row["chips"] for row in feasible}) == 1
    step_label, tp_label = (
        (best_step["layout"] if equal_chips else ""),
        best_tp["layout"],
    )
    if objective == "throughput":
        verdict_str = tp_label
    elif not equal_chips:
        verdict_str = "not comparable"
    elif objective == "step" or step_label == tp_label:
        verdict_str = step_label
    else:
        verdict_str = f"tie(objective_split: step={step_label}, throughput={tp_label})"
    return _comparison_dict(
        profile_obj.name,
        chip_spec.name,
        objective,
        (step_label, tp_label, verdict_str),
        rows,
    )


def _format_partition_runs(groups: tuple[int, ...]) -> str:
    """Compress contiguous equal group sizes as `4 + 8x11 + 1`."""
    if not groups:
        return "none"
    return " + ".join(
        f"{size}x{count}" if count > 1 else str(size)
        for size, group in groupby(groups)
        for count in (sum(1 for _ in group),)
    )


def preset_layer_groups(model_name: str, workload: WorkloadSpec) -> tuple[int, ...]:
    """Return explicit `workload.layer_groups` or matching preset layer partition."""
    if workload.layer_groups:
        return workload.layer_groups
    preset = models.get_deployment_preset(model_name)
    if preset is None:
        return ()
    return models.preset_layout_for(
        preset, phase=workload.phase, dp=workload.dp
    ).layer_groups


def _pp_equal_group_candidates(
    num_layers: int,
    pp: int,
    group_counts: tuple[int, ...] = DEFAULT_SEARCH_POLICY.equal_split_group_counts,
) -> list[tuple[str, tuple[int, ...]]]:
    """Generate stage-respecting equal layer-group partitions for `pp` stages."""
    sizes = equal_layer_partition(num_layers, max(1, pp))
    out: list[tuple[str, tuple[int, ...]]] = []
    for k in group_counts:
        if all(sz >= k for sz in sizes):
            gs = tuple(g for sz in sizes for g in equal_layer_partition(sz, k))
            out.append((f"{len(gs)} {'group' if len(gs) == 1 else 'groups'}", gs))
    return out


def _candidate_layer_partitions(
    model_name: str,
    num_layers: int,
    workload: WorkloadSpec,
    *,
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY,
    break_layers: tuple[int, ...] = (),
) -> tuple[tuple[int, ...], list[tuple[str, tuple[int, ...], bool]]]:
    """Return `(listed_groups, [(label, groups, is_listed), ...])` for `num_layers`."""
    listed_groups = preset_layer_groups(model_name, workload)
    raw = _pp_equal_group_candidates(
        num_layers, workload.pp, policy.equal_split_group_counts
    )
    if break_layers:
        all_cuts = tuple(
            sorted({*stage_layer_cuts(num_layers, workload.pp), *break_layers})
        )
        if break_groups := fusion_break_layer_groups(num_layers, all_cuts):
            raw.append((f"fusion-break {len(break_groups)} groups", break_groups))
    if sum(listed_groups) == num_layers:
        raw.append((f"listed {len(listed_groups)} groups", listed_groups))
    raw.append(("1 per layer", (1,) * num_layers))
    partitions: list[tuple[str, tuple[int, ...], bool]] = []
    seen: set[tuple[int, ...]] = set()
    for label_prefix, groups in raw:
        if groups and groups not in seen:
            seen.add(groups)
            partitions.append(
                (
                    f"{label_prefix} ({_format_partition_runs(groups)})",
                    groups,
                    groups == listed_groups,
                )
            )
    return listed_groups, partitions


def _pct_gap(ref: float, candidate: float) -> float:
    """Compute rounded relative percentage savings vs `ref`."""
    return (
        0.0
        if ref <= 0.0
        else round(PERCENT_SCALE * (ref - candidate) / ref, ROUND_US_DECIMALS)
    )


def _scale_pp_lg_est(
    model_profile: ModelProfile,
    eval_res: EvaluatedScopes,
    chip_spec: ChipSpec,
    scope: FusionScope,
    opts: ScopeEvalOptions,
) -> ScopeEstimate:
    """Return `scope` estimate scaled to StagePlan E2E latency when `pp > 1`."""
    est = next(e for e in eval_res.estimates if e.scope == scope)
    if eval_res.eval_workload.pp <= 1:
        return est
    pp_tot = evaluate_pipeline_stage_totals(
        model_profile,
        eval_res.eval_workload,
        chip_spec,
        eval_res.estimates,
        (eval_res.scope_context.launch_gap_upper_us, opts.measurements),
        priors=opts.priors,
    )[scope]
    return replace(
        est,
        step_bound_us=_round2(pp_tot.e2e_bound_us),
        step_achievable_us=_round2(pp_tot.e2e_achievable_us),
        step_upper_us=_round2(pp_tot.e2e_upper_us),
    )


def _evaluate_layer_group_partition(
    model_profile: ModelProfile,
    chip_spec: ChipSpec,
    effective_workload: WorkloadSpec,
    opts: ScopeEvalOptions,
    part_cfg: tuple[tuple[int, ...], bool, bool],
) -> tuple[ScopeEstimate, bool, MoEMode]:
    """Evaluate one layer partition across admissible MoE modes and break exact ties."""
    groups, mesh_valid, search_modes = part_cfg
    eff_tp_ranks = effective_tp(effective_workload)
    ep_ranks = max(1, effective_workload.ep)
    ep_dp_ranks = max(1, ep_ranks // gcd(ep_ranks, eff_tp_ranks))
    max_ici_cores = max_ici_slice_cores(chip_spec)
    has_moe = model_profile.num_moe_layers > 0 and model_profile.num_experts > 0
    modes_to_try: tuple[MoEMode, ...] = (
        (effective_workload.moe_mode,)
        if not search_modes
        else SEARCHED_MOE_MODES
        if can_group_moe_in_scope(
            "layer_group", eff_tp_ranks, ep_dp_ranks, max_ici_cores
        )
        else ("masked_on_chip",)
    )
    best_choice: tuple[ScopeEstimate, bool, MoEMode] | None = None
    best_rank: tuple[int, float, float] | None = None
    for idx, cand_mode in enumerate(modes_to_try):
        cand_wl = replace(
            effective_workload,
            layer_groups=groups,
            objective="step",
            moe_mode=cand_mode,
        )
        cand_eval = evaluate_scopes_with_context(
            model_profile, cand_wl, chip_spec, options=opts
        )
        lg_est = _scale_pp_lg_est(
            model_profile, cand_eval, chip_spec, "layer_group", opts
        )
        cand_mode_out: MoEMode = (
            effective_moe_mode_for_scope(
                "layer_group", cand_wl, eff_tp_ranks, ep_dp_ranks, max_ici_cores
            )
            if has_moe
            else "dense_mlp"
        )
        cand_ok = (
            mesh_valid
            and cand_eval.scope_context.hbm_used <= chip_spec.hbm_capacity_bytes
            and lg_est.feasible
        )
        cand_rank = (
            0 if cand_ok else 1,
            lg_est.step_bound_us,
            lg_est.step_achievable_us,
        )
        prefer_grouped = (
            idx > 0
            and cand_mode == "grouped_on_chip"
            and _prefers_grouped_moe_tie(
                model_profile,
                chip_spec,
                cand_wl,
                "layer_group",
                (cand_eval.scope_context.active_tokens, lg_est.num_vmem_splits),
            )
        )
        if (
            best_rank is None
            or cand_rank < best_rank
            or (cand_rank == best_rank and prefer_grouped)
        ):
            best_rank, best_choice = cand_rank, (lg_est, cand_ok, cand_mode_out)
    if best_choice is None:
        msg = "No layer-group partition evaluated"
        raise ValueError(msg)
    return best_choice


def _layer_group_note(
    best: LayerGroupCandidate | None, po: ScopeEstimate, meas_us: float | None
) -> str:
    """Return pricing note, or explain which `per_op` gate rejected `best`."""
    if best is None:
        return LAYER_GROUP_PRICING_NOTE
    checks = (
        (best.step_bound_us, po.step_bound_us, "per_op", ""),
        (best.step_achievable_us, po.step_achievable_us, "modeled per_op", "estimate "),
        (best.step_achievable_us, meas_us, "measured per_op", "estimate "),
    )
    for val, ref, lbl, pfx in checks:
        if ref is not None and val > ref:
            return (
                f"{LAYER_GROUP_PRICING_NOTE} Best feasible partition "
                f"{pfx}({val:.1f} us) is slower than {lbl} ({ref:.1f} us); "
                "fall back to per_op."
            )
    return LAYER_GROUP_PRICING_NOTE


def search_layer_groups(
    profile: ModelProfile | str | Mapping[str, object],
    workload: WorkloadSpec,
    chip: ChipSpec | str = DEFAULT_CHIP,
    *,
    measurements: MeasurementsData | Mapping[str, object] | Path | str | None = None,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY,
) -> LayerGroupSearchReport:
    """Price `layer_group` across equal splits, 1-per-layer, and listed partitions.

    Returns:
        `LayerGroupSearchReport` comparing candidate layer-group schedules.
    """
    model_profile, chip_spec = resolve_model_profile(profile), resolve_chip_spec(chip)
    measurements_data = resolve_scoped_measurements(
        measurements,
        workload,
        MeasurementScopeTarget(
            chip_spec.name, model_profile.name, model_profile, canonicalize_model_name
        ),
    )
    effective_workload = workload
    if (
        measurements_data is not None
        and measurements_data.ring_plan is not None
        and effective_workload.ring_plan is None
    ):
        effective_workload = replace(
            effective_workload, ring_plan=measurements_data.ring_plan
        )
    validate_advise_inputs(model_profile, effective_workload, chip_spec)
    mesh_valid = not mesh_divisibility_reasons(
        model_profile, effective_workload, chip_spec
    )
    break_layers = active_fusion_break_layers(model_profile, effective_workload)
    listed_groups, partitions = _candidate_layer_partitions(
        model_profile.name,
        model_profile.num_layers,
        effective_workload,
        policy=policy,
        break_layers=break_layers,
    )
    base_opts = ScopeEvalOptions(measurements=measurements_data, priors=priors)
    base_eval = evaluate_scopes_with_context(
        model_profile,
        replace(effective_workload, layer_groups=(), objective="step"),
        chip_spec,
        options=base_opts,
    )
    base_inputs = _build_eval_inputs(model_profile, chip_spec, base_eval, base_opts)
    _, measured_per_op_us = _resolve_measured_per_op(
        base_inputs, _resolve_pp_totals(base_inputs)
    )
    per_op_estimate = _scale_pp_lg_est(
        model_profile, base_eval, chip_spec, "per_op", base_opts
    )
    layout_label = format_effective_layout_label(effective_workload)
    search_modes = (
        not effective_workload.moe_mode_explicit
        and model_profile.num_moe_layers > 0
        and model_profile.num_experts > 0
        and effective_workload.moe_mode in SEARCHED_MOE_MODES
    )
    candidates: list[LayerGroupCandidate] = []
    for label, groups, is_listed in partitions:
        lg_est, cand_ok, cand_moe = _evaluate_layer_group_partition(
            model_profile,
            chip_spec,
            effective_workload,
            base_opts,
            (groups, mesh_valid, search_modes),
        )
        candidates.append(
            LayerGroupCandidate(
                label,
                groups,
                len(groups),
                cand_ok,
                lg_est.max_vmem_tokens,
                lg_est.num_vmem_splits,
                lg_est.step_bound_us,
                lg_est.step_achievable_us,
                lg_est.step_upper_us,
                is_listed,
                cand_moe,
            )
        )
    ordered = tuple(
        sorted(
            candidates,
            key=lambda c: (c.num_groups, c.step_bound_us, not c.is_listed, c.label),
        )
    )
    feasible = [item for item in ordered if item.feasible]
    best = (
        min(
            feasible,
            key=lambda c: (
                not (
                    c.step_bound_us <= per_op_estimate.step_bound_us
                    and c.step_achievable_us <= per_op_estimate.step_achievable_us
                    and (
                        measured_per_op_us is None
                        or c.step_achievable_us <= measured_per_op_us
                    )
                ),
                c.step_bound_us,
                c.step_achievable_us,
                c.num_groups,
                not c.is_listed,
                c.label,
            ),
        )
        if feasible
        else None
    )
    note = _layer_group_note(best, per_op_estimate, measured_per_op_us)
    beats_per_op = best is not None and note == LAYER_GROUP_PRICING_NOTE
    listed_match = next((item for item in ordered if item.is_listed), None)
    listed_bound = (
        listed_match.step_bound_us
        if (listed_match is not None and listed_match.feasible)
        else None
    )
    return LayerGroupSearchReport(
        model=model_profile.name,
        chip=chip_spec.name,
        phase=workload.phase,
        layout=layout_label,
        active_tokens=base_eval.scope_context.active_tokens,
        per_op_step_bound_us=per_op_estimate.step_bound_us,
        per_op_step_achievable_us=per_op_estimate.step_achievable_us,
        per_op_step_upper_us=per_op_estimate.step_upper_us,
        listed_layer_groups=listed_groups if listed_match is not None else (),
        listed_step_bound_us=listed_bound,
        best=best,
        gap_vs_per_op_us=_round2(per_op_estimate.step_bound_us - best.step_bound_us)
        if best is not None
        else 0.0,
        gap_vs_per_op_pct=_pct_gap(per_op_estimate.step_bound_us, best.step_bound_us)
        if best is not None
        else 0.0,
        gap_vs_listed_us=_round2(listed_bound - best.step_bound_us)
        if best is not None and listed_bound is not None
        else None,
        gap_vs_listed_pct=_pct_gap(listed_bound, best.step_bound_us)
        if best is not None and listed_bound is not None
        else None,
        candidates=ordered,
        note=note,
        beats_per_op=beats_per_op,
        measurements_source=format_measurements_source(measurements_data),
    )


@dataclass(frozen=True)
class WaterfallBars:
    """5-bar signed attribution decomposition matching the UI waterfall."""

    target_scope: FusionScope
    baseline_scope: FusionScope
    compute_delta: float
    hbm_delta: float
    comm_delta: float
    host_head_delta: float
    overlap_delta: float
    net_delta: float


class _MissingScope:
    """Sentinel type distinguishing omitted `find_scope_estimate` default."""


@overload
def find_scope_estimate(
    scopes: AdvisorReport | Sequence[ScopeEstimate],
    scope_name: FusionScope,
) -> ScopeEstimate: ...


@overload
def find_scope_estimate[DefaultT](
    scopes: AdvisorReport | Sequence[ScopeEstimate],
    scope_name: FusionScope,
    *,
    default: DefaultT,
) -> ScopeEstimate | DefaultT: ...


def find_scope_estimate(
    scopes: AdvisorReport | Sequence[ScopeEstimate],
    scope_name: FusionScope,
    *,
    default: object = _MissingScope,
) -> object:
    """Return the `ScopeEstimate` matching `scope_name`, or `default` if given."""
    items = scopes.scopes if isinstance(scopes, AdvisorReport) else scopes
    for sc in items:
        if sc.scope == scope_name:
            return sc
    if default is not _MissingScope:
        return default
    msg = f"Scope {scope_name!r} missing from AdvisorReport.scopes"
    raise errors.MegakernelConfigError(msg)


def _report_unit_key(report: AdvisorReport) -> tuple[StepFloorKind, int, int]:
    """Return `(step_floor_kind, pp, microbatches)` matching JS unit checks."""
    mb = 1 if report.step_floor_kind == "single" else max(1, report.microbatches)
    return (report.step_floor_kind, report.pp, mb)


def compute_waterfall_bars(
    report: AdvisorReport, baseline_report: AdvisorReport | None = None
) -> WaterfallBars:
    """Compute 5-bar signed attribution deltas matching the UI waterfall.

    Compares `report.recommended_scope` against `per_op` within `report`, or
    against `baseline_report.recommended_scope` when comparing two runs.
    """
    if baseline_report is not None:
        t_unit, b_unit = _report_unit_key(report), _report_unit_key(baseline_report)
        if t_unit != b_unit:
            msg = (
                "Cannot compare reports with incompatible step-floor units: "
                f"{t_unit!r} vs {b_unit!r}"
            )
            raise errors.MegakernelConfigError(msg)
    t_est = find_scope_estimate(report, report.recommended_scope)
    b_est = (
        find_scope_estimate(report, "per_op")
        if baseline_report is None
        else find_scope_estimate(baseline_report, baseline_report.recommended_scope)
    )
    c_d = round(t_est.compute_us - b_est.compute_us, ROUND_US_DECIMALS)
    h_d = round(t_est.hbm_us - b_est.hbm_us, ROUND_US_DECIMALS)
    m_d = round(t_est.comm_us - b_est.comm_us, ROUND_US_DECIMALS)
    hh_d = round(
        (t_est.launch_us + t_est.fill_drain_us + t_est.host_head_us)
        - (b_est.launch_us + b_est.fill_drain_us + b_est.host_head_us),
        ROUND_US_DECIMALS,
    )
    net = round(t_est.step_bound_us - b_est.step_bound_us, ROUND_US_DECIMALS)
    ov_d = round(net - (c_d + h_d + m_d + hh_d), ROUND_US_DECIMALS)
    return WaterfallBars(t_est.scope, b_est.scope, c_d, h_d, m_d, hh_d, ov_d, net)

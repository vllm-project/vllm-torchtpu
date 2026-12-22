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
"""Regime sweep, auto-parallelism recommendation, and cross-regime advisor matrix."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from math import ceil, gcd
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, cast, get_args

from vllm_torchtpu.megakernel.core import errors

from . import models
from .chips import ChipSpec, resolve_chip_spec
from .constants import (
    CORE_LIMITS,
    DEFAULT_CHIP,
    DEFAULT_DECODE_OSL,
    DEFAULT_PHASE,
    DEFAULT_PREFILL_ISL,
    DEFAULT_PREFILL_OSL,
    DEFAULT_SPEC_TOKENS,
    PHASE_SORT_ORDER,
    RECOMMEND_DEFAULT_BATCH,
    SATURATION_BATCH_CAP,
    TURBOQUANT_DEFAULT_PAGE_SIZE,
    VMEM_TOKEN_TICKS,
    ExecutionMode,
)
from .models import (
    DeploymentPreset,
    ModelProfile,
    ParallelLayout,
    canonicalize_model_name,
    resolve_model_profile,
)
from .roofline import (
    compute_dcn_transfer_ms,
    compute_disagg_wire_payload_bytes,
    evaluate_scopes,
)
from .specs import (
    BUCKET_CONSUMER_STATUS,
    BUCKET_SCHEDULE_SCHEMA,
    DEFAULT_COST_MODEL_PRIORS,
    DEFAULT_SEARCH_POLICY,
    AdvisorReport,
    AdvisorSweepReport,
    BucketScheduleEntry,
    BucketScheduleReport,
    CostModelPriors,
    DisaggHandoffSpec,
    LayerGroupSearchReport,
    MeasurementsData,
    MoEMode,
    ObjectiveMode,
    ParallelismRecommendation,
    Phase,
    RegimeEntry,
    SearchPolicy,
    VmemTickBar,
    WorkloadSpec,
    align_batch_to_dp,
    checked_int,
    default_ep_degree,
    find_reference_regime,
    format_measurements_source,
    is_invalid_config_verdict,
    load_measurements,
    measurements_for_phase,
    measurements_for_workload,
    recommended_scope_dict,
    validate_table_overrides_tuple,
    workload_spec_from_serialized,
)
from .verdict import advise, find_scope_estimate, search_layer_groups
from .vmem import (
    can_group_moe_in_scope,
    compute_per_token_vmem_bytes,
    compute_step_token_counts,
    effective_host_table_hbm_resident,
    effective_moe_mode_for_scope,
    effective_pcp,
    effective_tp,
    is_slice_topology_supported,
    max_ici_slice_cores,
    mesh_divisibility_reasons,
    validate_advise_inputs,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .specs import FusionScope, ScopeEstimate

__all__ = [
    "BUCKET_COALESCE_FIELDS",
    "MIN_MIXED_PHASE_TOKENS",
    "PHASE_CONTEXT_GRID",
    "PHASE_MIXED_TOKEN_GRID",
    "PHASE_PREFILL_TOKEN_GRID",
    "PHASE_SORT_ORDER",
    "PHASE_TOKEN_GRID",
    "ParallelismSearchOptions",
    "PhaseMapOptions",
    "RegimeSweepOptions",
    "advise_regimes",
    "build_bucket_schedule",
    "build_phase_map_payload",
    "mesh_tuple",
    "recommend_parallelism",
    "resolve_unoverridden_phase_layout",
    "sweep_reference_workload",
    "write_bucket_schedule",
]

UNKNOWN_PHASE_SORT_ORDER = 99
MIN_MIXED_PHASE_TOKENS = 2
PHASE_TOKEN_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
PHASE_MIXED_TOKEN_GRID: tuple[int, ...] = tuple(
    tok for tok in PHASE_TOKEN_GRID if tok >= MIN_MIXED_PHASE_TOKENS
)
PHASE_PREFILL_TOKEN_GRID: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384)
PHASE_CONTEXT_GRID: tuple[int, ...] = (1024, 4096, 16384, 65536, 262144)
BUCKET_COALESCE_FIELDS: tuple[str, ...] = (
    "phase",
    "layout",
    "step_floor_kind",
    "recommended_scope",
    "recommended_moe_mode",
    "num_vmem_splits",
    "hbm_pool_overflow",
    "verdict",
    "core_support",
    "core_ready_scope",
    "core_blockers",
)


@dataclass(frozen=True, slots=True)
class ParallelismSearchOptions:
    """Typed search constraints for `recommend_parallelism` and layout selection."""

    dp: int = 1
    pp: int = 1
    dcp: int = 0
    pcp: int = 1
    ep: int | None = None
    phase: Phase = DEFAULT_PHASE
    tp: int | None = None
    base_workload: WorkloadSpec | None = None
    execution: ExecutionMode | None = None
    host_table_hbm_overrides: tuple[tuple[str, bool], ...] | None = None
    kv_page_size: int | None = None
    measurements: MeasurementsData | Mapping[str, object] | Path | str | None = None
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS

    def _validate_override_fields(self) -> None:
        """Validate execution mode, host-table HBM overrides, and KV page size."""
        allowed_execution_modes = get_args(ExecutionMode)
        if self.execution is not None and (
            type(self.execution) is not str
            or self.execution not in allowed_execution_modes
        ):
            msg = (
                "ParallelismSearchOptions.execution must be one of "
                f"{list(allowed_execution_modes)}, got {self.execution!r}"
            )
            raise errors.MegakernelConfigError(msg)
        if self.host_table_hbm_overrides is not None:
            validate_table_overrides_tuple(
                self.host_table_hbm_overrides,
                "ParallelismSearchOptions.host_table_hbm_overrides",
            )
        checked_int(self.dp, "ParallelismSearchOptions.dp", lo=1)
        checked_int(self.pp, "ParallelismSearchOptions.pp", lo=1)
        checked_int(self.dcp, "ParallelismSearchOptions.dcp", lo=0)
        checked_int(self.pcp, "ParallelismSearchOptions.pcp", lo=1)
        for name, val in (
            ("ep", self.ep),
            ("tp", self.tp),
            ("kv_page_size", self.kv_page_size),
        ):
            if val is not None:
                checked_int(val, f"ParallelismSearchOptions.{name}", lo=1)

    def __post_init__(self) -> None:
        """Validate phase, axis bounds, execution mode, and KV page size."""
        if self.phase not in get_args(Phase):
            msg = f"Unsupported phase {self.phase!r}; expected {get_args(Phase)}"
            raise errors.MegakernelConfigError(msg)
        self._validate_override_fields()


@dataclass(frozen=True)
class RegimeSweepOptions:
    """Typed options for multi-regime advisor sweeps without dynamic `**opts`."""

    base_workload: WorkloadSpec | None = None
    layout: ParallelLayout | None = None
    tp: int | None = None
    ep: int | None = None
    dp: int = 1
    pp: int = 1
    dcp: int | None = None
    pcp: int = 1
    measurements: MeasurementsData | Mapping[str, object] | Path | str | None = None
    deployment_preset: bool = True
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS


@dataclass(frozen=True, slots=True)
class _SelectedLayouts:
    """Resolved decode, prefill, and saturation recommendations for a sweep."""

    decode: ParallelismRecommendation
    prefill: ParallelismRecommendation | None = None
    saturation: ParallelismRecommendation | None = None


@dataclass(frozen=True, slots=True)
class _RegimeSpec:
    """Declarative specification for one canonical sweep regime."""

    template: str
    raw_batch: int
    phase: Phase
    isl: int
    osl: int | None = None
    context: int | None = None
    use_spec_tokens: bool = False
    chunk_size: int | None = None
    prefix_hit_rate: float | None = None
    moe_mode: MoEMode | None = None


def _reference_regime_specs(
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY,
) -> tuple[_RegimeSpec, ...]:
    """Return the canonical 12-regime matrix definitions."""
    high_ctx, prefill_isl = policy.recommend_high_ctx, DEFAULT_PREFILL_ISL
    grouped_moe: MoEMode = "grouped_on_chip"
    regime_spec = _RegimeSpec
    spec_kwargs = {"use_spec_tokens": True}
    return (
        regime_spec("Decode Small (B={batch}, T=1, 4K)", 4, "decode", 3072, 2048),
        regime_spec("Decode Low (B={batch}, T=1, 4K)", 8, "decode", 3072, 2048),
        regime_spec("Decode Med (B={batch}, T=1, 4K)", 16, "decode", 3072, 2048),
        regime_spec(
            "Decode High (B={batch}, T=1, 32K)",
            64,
            "decode",
            high_ctx,
            2048,
            high_ctx,
            moe_mode=grouped_moe,
        ),
        regime_spec(
            "Decode Saturated (B={batch}, T=1, 32K)",
            policy.saturation_base_batch,
            "decode",
            high_ctx,
            2048,
            high_ctx,
            moe_mode=grouped_moe,
        ),
        regime_spec(
            "Spec Verify Small (B={batch}, K={spec})",
            4,
            "verify",
            3072,
            2048,
            **spec_kwargs,
        ),
        regime_spec(
            "Spec Verify Low (B={batch}, K={spec})",
            8,
            "verify",
            3072,
            2048,
            **spec_kwargs,
            moe_mode=grouped_moe,
        ),
        regime_spec(
            "Spec Verify Med (B={batch}, K={spec})",
            16,
            "verify",
            3072,
            2048,
            **spec_kwargs,
            moe_mode=grouped_moe,
        ),
        regime_spec(
            "Spec Verify High (B={batch}, K={spec})",
            32,
            "verify",
            high_ctx,
            2048,
            high_ctx,
            **spec_kwargs,
            moe_mode=grouped_moe,
        ),
        regime_spec(
            "Mixed Decode+Prefill (B={batch}, C=256)",
            16,
            "mixed",
            prefill_isl,
            2048,
            chunk_size=256,
            prefix_hit_rate=0.90,
            moe_mode=grouped_moe,
        ),
        regime_spec(
            "Chunked Prefill (B={batch}, T=256)",
            1,
            "prefill",
            prefill_isl,
            osl=DEFAULT_PREFILL_OSL,
            chunk_size=256,
            prefix_hit_rate=0.9375,
            moe_mode=grouped_moe,
        ),
        regime_spec(
            "Long Prefill (B={batch}, T=4096)",
            1,
            "prefill",
            prefill_isl,
            osl=DEFAULT_PREFILL_OSL,
            chunk_size=0,
            moe_mode=grouped_moe,
        ),
    )


def _saturation_batch(
    raw_batch: int,
    dp_degree: int,
    *,
    cap: int = SATURATION_BATCH_CAP,
) -> int:
    """Return largest `dp_degree` multiple within `min(raw_batch, cap)`.

    Floored at `dp_degree`.
    """
    return max(dp_degree, (min(cap, raw_batch) // dp_degree) * dp_degree)


def resolve_ep(
    profile: ModelProfile,
    tp_degree: int,
    dp_degree: int,
    pcp: int,
    explicit_ep: int | None,
) -> int:
    """Resolve expert-parallel degree from explicit override or mesh/expert gcd."""
    if explicit_ep is not None:
        return explicit_ep
    return default_ep_degree(profile, tp_degree, dp_degree, pcp)


def _slice_topology(
    chip_spec: ChipSpec, layout: ParallelLayout | WorkloadSpec, pcp_ranks: int
) -> str:
    """Return topology description for active slice cores."""
    tp_ranks = effective_tp(layout) if isinstance(layout, WorkloadSpec) else layout.tp
    total_cores = tp_ranks * layout.dp * pcp_ranks * layout.pp
    return chip_spec.topologies.get(total_cores, f"{total_cores} cores")


def _build_parallelism_recommendation(
    layout: ParallelLayout | WorkloadSpec,
    advisor_report: AdvisorReport,
    topology: str,
    *,
    auto_selected: bool,
    source: str,
) -> ParallelismRecommendation:
    """Build a `ParallelismRecommendation` from a layout and evaluated report."""
    return ParallelismRecommendation(
        tp=layout.tp,
        ep=layout.ep,
        dp=layout.dp,
        pp=layout.pp,
        dcp=layout.dcp,
        pcp=layout.pcp,
        topology=topology,
        hbm_used_gb=advisor_report.hbm_used_gb,
        hbm_capacity_gb=advisor_report.hbm_capacity_gb,
        step_weight_gb=advisor_report.scopes[0].step_weight_gb,
        auto_selected=auto_selected,
        source=source,
        layer_groups=layout.layer_groups,
        execution=layout.effective_execution,
        host_table_hbm_overrides=layout.effective_host_table_hbm_overrides,
        spec_tokens=layout.spec_tokens,
    )


@dataclass(frozen=True, slots=True)
class _EvalTarget:
    """Resolved model, chip, measurements, and optional layout overrides."""

    profile: ModelProfile
    chip_spec: ChipSpec
    measurements: MeasurementsData | None = None
    explicit_layout: ParallelLayout | None = None


@dataclass(frozen=True, slots=True)
class _CandidateScore:
    """Scored mesh candidate with HBM, preference, and objective metrics."""

    recommendation: ParallelismRecommendation | None = None
    meets_pref: bool = False
    high_hbm_fits: bool = False
    throughput_tok_s: float = 0.0
    step_floor_us: float = 0.0
    invalid_reasons: tuple[str, ...] = ()
    is_oom: bool = False


@dataclass(frozen=True, slots=True)
class _SearchEvalOpts:
    """Optional calibration measurements, search policy, and priors bundle."""

    measurements_data: MeasurementsData | None = None
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS
    require_source_dims: bool = False


def _advise_scoped(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    workload: WorkloadSpec,
    opts: _SearchEvalOpts | None = None,
) -> AdvisorReport:
    """Run `advise` after slicing `measurements_data` to `workload`."""
    resolved = opts or _SearchEvalOpts()
    scoped = measurements_for_workload(
        resolved.measurements_data,
        workload,
        require_source_dims=resolved.require_source_dims,
        profile=profile,
        chip_name=chip_spec.name,
        model_canonicalizer=canonicalize_model_name,
    )
    return advise(
        profile, workload, chip_spec, measurements=scoped, priors=resolved.priors
    )


def score_parallelism_candidate(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    workload: WorkloadSpec,
    *,
    opts: _SearchEvalOpts | None = None,
) -> _CandidateScore:
    """Evaluate HBM, 32K HBM, VMEM preference, and throughput for one mesh."""
    resolved = opts or _SearchEvalOpts()
    reasons = mesh_divisibility_reasons(profile, workload, chip_spec)
    if reasons:
        return _CandidateScore(invalid_reasons=tuple(reasons))
    step_workload = replace(workload, objective="step")
    advisor_report = _advise_scoped(profile, chip_spec, step_workload, resolved)
    if not advisor_report.hbm_fits:
        return _CandidateScore(is_oom=True)
    candidate_layout = _build_parallelism_recommendation(
        workload,
        advisor_report,
        _slice_topology(chip_spec, workload, effective_pcp(workload)),
        auto_selected=True,
        source="",
    )
    high_batch = (
        align_batch_to_dp(1, workload.dp)
        if workload.phase == "prefill"
        else align_batch_to_dp(resolved.policy.recommend_high_batch, workload.dp)
    )
    high_report = _advise_scoped(
        profile,
        chip_spec,
        replace(
            step_workload,
            batch=high_batch,
            isl=resolved.policy.recommend_high_ctx,
            context=resolved.policy.recommend_high_ctx,
        ),
        resolved,
    )
    throughput = float(advisor_report.metrics["throughput_tok_s_per_chip"]["value"])
    step_floor_us = float(advisor_report.metrics["step_floor_us"]["value"])
    if workload.phase == "prefill":
        return _CandidateScore(
            candidate_layout,
            high_report.hbm_fits,
            high_report.hbm_fits,
            throughput,
            step_floor_us,
        )
    by_scope = {scope_est.scope: scope_est for scope_est in advisor_report.scopes}
    whole_step, layer_group = by_scope["whole_step"], by_scope["layer_group"]
    preferred_scope = (
        whole_step
        if whole_step.feasible
        else (
            layer_group
            if (resolved.policy.allow_layer_group_fallback and layer_group.feasible)
            else None
        )
    )
    meets_pref = bool(
        high_report.hbm_fits
        and preferred_scope is not None
        and preferred_scope.num_vmem_splits == 1
    )
    return _CandidateScore(
        candidate_layout, meets_pref, high_report.hbm_fits, throughput, step_floor_us
    )


def _search_spec_tokens(search: ParallelismSearchOptions, base: WorkloadSpec) -> int:
    """Return draft tokens per request for the layout candidates of `search`."""
    if search.phase not in ("verify", "mixed"):
        return 0
    if search.phase == "mixed" and search.base_workload is not None:
        return base.spec_tokens
    return base.spec_tokens or DEFAULT_SPEC_TOKENS


def build_candidate_workload(
    base: WorkloadSpec,
    search: ParallelismSearchOptions,
    mesh: tuple[int, int, int, int],
    spec_tokens: int,
) -> WorkloadSpec:
    """Construct candidate `WorkloadSpec` from `(tp_degree, eff_tp, dcp_degree, ep)`."""
    _, eff_tp, dcp_degree, ep_degree = mesh
    is_prefill = search.phase == "prefill"
    candidate_batch = (
        base.batch
        if base.batch_explicit
        else align_batch_to_dp(1 if is_prefill else base.batch, search.dp)
    )
    kv_split = (
        max(1, base.kv_split)
        if is_prefill
        else (dcp_degree if dcp_degree > 1 else base.kv_split)
    )
    s_ovr = search.host_table_hbm_overrides
    return replace(
        base,
        phase=search.phase,
        batch=candidate_batch,
        spec_tokens=spec_tokens,
        tp=eff_tp,
        ep=ep_degree,
        dp=search.dp,
        pp=search.pp,
        dcp=dcp_degree,
        pcp=search.pcp,
        kv_split=kv_split,
        kv_page_size=(
            base.kv_page_size if search.kv_page_size is None else search.kv_page_size
        ),
        execution=(base.execution if search.execution is None else search.execution),
        host_table_hbm_overrides=(
            base.host_table_hbm_overrides if s_ovr is None else s_ovr
        ),
    )


def _dcp_candidates_for_tp(
    search: ParallelismSearchOptions,
    tp_degree: int,
    eff_pcp: int,
    *,
    base_kv_split: int = 1,
) -> tuple[int, ...]:
    """Return candidate DCP degrees for `tp_degree` under `search`."""
    if search.phase == "prefill":
        return (1,)
    if search.dcp != 0:
        return (search.dcp,)
    if base_kv_split > 1:
        return (base_kv_split,)
    return tuple(
        1 << bit
        for bit in range(search.policy.max_dcp_power_bits)
        if (1 << bit) <= tp_degree * eff_pcp
    )


def _iter_tp_dcp_workloads(
    target: _EvalTarget,
    base: WorkloadSpec,
    search: ParallelismSearchOptions,
    spec_tokens: int,
    eff_pcp: int,
) -> tuple[list[tuple[int, WorkloadSpec]], set[str]]:
    """Collect valid mesh `(total_cores, workload)` candidates and invalid reasons."""
    profile, chip_spec = target.profile, target.chip_spec
    candidates: list[tuple[int, WorkloadSpec]] = []
    invalid_reasons: set[str] = set()
    tp_grid = (search.tp,) if search.tp is not None else search.policy.tp_candidates
    for tp_degree in tp_grid:
        for dcp_degree in _dcp_candidates_for_tp(
            search, tp_degree, eff_pcp, base_kv_split=base.kv_split
        ):
            probe = WorkloadSpec(
                phase=search.phase, tp=tp_degree, dcp=dcp_degree, pcp=search.pcp
            )
            eff_tp = effective_tp(probe)
            total_cores = eff_tp * search.dp * eff_pcp * search.pp
            if not is_slice_topology_supported(total_cores, chip_spec):
                invalid_reasons.add("slice_topology_unsupported")
                continue
            if search.phase != "prefill" and dcp_degree > eff_tp * eff_pcp:
                invalid_reasons.add("dcp_exceeds_tp_x_pcp")
                continue
            ep_degree = resolve_ep(profile, eff_tp, search.dp, eff_pcp, search.ep)
            mesh = (tp_degree, eff_tp, dcp_degree, ep_degree)
            candidates.append(
                (total_cores, build_candidate_workload(base, search, mesh, spec_tokens))
            )
    return candidates, invalid_reasons


def _evaluate_mesh_candidate_item(
    target: _EvalTarget,
    workload: WorkloadSpec,
    invalid_reasons: set[str],
    *,
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> _CandidateScore | None:
    """Evaluate one valid workload candidate, recording invalid reasons or OOM."""
    score = score_parallelism_candidate(
        target.profile,
        target.chip_spec,
        workload,
        opts=_SearchEvalOpts(
            measurements_data=target.measurements,
            policy=policy,
            priors=priors,
        ),
    )
    if score.invalid_reasons:
        invalid_reasons.update(score.invalid_reasons)
        return None
    return score


def _raise_no_balanced_layout(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    search: ParallelismSearchOptions,
    *,
    oom_count: int,
    invalid_reasons: set[str],
) -> NoReturn:
    """Raise cause-accurate `MegakernelConfigError` after empty mesh search."""
    ctx = f"for {profile.name} on {chip_spec.name} (dp={search.dp}, pp={search.pp})"
    if oom_count == 0:
        reason_list = ", ".join(sorted(invalid_reasons)) or "no_supported_topology"
        msg = f"No valid balanced parallelism layout {ctx}: {reason_list}"
        raise errors.MegakernelConfigError(msg)
    msg = f"No balanced parallelism layout fits in HBM {ctx}"
    raise errors.MegakernelConfigError(msg)


def _search_tp_dcp_mesh(
    target: _EvalTarget,
    base: WorkloadSpec,
    search: ParallelismSearchOptions,
    spec_tokens: int,
    eff_pcp: int,
) -> ParallelismRecommendation:
    """Scan `(tp_degree, dcp_degree)` honoring step/throughput and 32K fallback."""
    profile, chip_spec = target.profile, target.chip_spec
    prefer_tput = base.objective in ("throughput", "both")
    best_pref: ParallelismRecommendation | None = None
    best_pref_key: tuple[int, float, float] | None = None
    fallback_32k: ParallelismRecommendation | None = None
    fallback_32k_key: tuple[int, float, float] | None = None
    fallback_default: ParallelismRecommendation | None = None
    fallback_default_key: tuple[int, float, float] | None = None
    candidates, invalid_reasons = _iter_tp_dcp_workloads(
        target, base, search, spec_tokens, eff_pcp
    )
    oom_count = 0
    for total_cores, workload in candidates:
        if best_pref_key is not None and total_cores > best_pref_key[0]:
            continue
        score = _evaluate_mesh_candidate_item(
            target,
            workload,
            invalid_reasons,
            policy=search.policy,
            priors=search.priors,
        )
        if score is None:
            continue
        if score.is_oom or score.recommendation is None:
            oom_count += 1
            continue
        cand = score.recommendation
        rank_key = (
            (total_cores, -score.throughput_tok_s, score.step_floor_us)
            if prefer_tput
            else (total_cores, score.step_floor_us, -score.throughput_tok_s)
        )
        if fallback_default_key is None or rank_key < fallback_default_key:
            fallback_default, fallback_default_key = cand, rank_key
        if score.high_hbm_fits and (
            fallback_32k_key is None or rank_key < fallback_32k_key
        ):
            fallback_32k, fallback_32k_key = cand, rank_key
        if score.meets_pref and (best_pref_key is None or rank_key < best_pref_key):
            best_pref, best_pref_key = cand, rank_key
    winner = best_pref or fallback_32k or fallback_default
    if winner is not None:
        return winner
    _raise_no_balanced_layout(
        profile, chip_spec, search, oom_count=oom_count, invalid_reasons=invalid_reasons
    )


def recommend_parallelism(
    profile: ModelProfile,
    chip: ChipSpec | str = DEFAULT_CHIP,
    *,
    options: ParallelismSearchOptions | None = None,
    measurements: MeasurementsData | Mapping[str, object] | Path | str | None = None,
) -> ParallelismRecommendation:
    """Auto-derive the minimum balanced TPU parallelism mesh for a model and chip.

    Returns:
        Lowest-core valid `ParallelismRecommendation` fitting HBM.

    Raises:
        errors.MegakernelConfigError: If no supported topology fits in HBM or no
            valid mesh satisfies the topology and sharding constraints.
    """
    search = options or ParallelismSearchOptions()
    chip_spec = resolve_chip_spec(chip)
    meas_input = measurements if measurements is not None else search.measurements
    if meas_input is None:
        meas_data = None
    elif isinstance(meas_input, MeasurementsData):
        meas_data = measurements_for_phase(meas_input, search.phase)
    else:
        meas_data = load_measurements(
            meas_input,
            chip_name=chip_spec.name,
            model_name=profile.name,
            model_canonicalizer=canonicalize_model_name,
        )
    base = search.base_workload or WorkloadSpec(
        phase=search.phase,
        batch=align_batch_to_dp(
            1 if search.phase == "prefill" else RECOMMEND_DEFAULT_BATCH,
            search.dp,
        ),
    )
    spec_tokens = _search_spec_tokens(search, base)
    eff_pcp = effective_pcp(replace(base, phase=search.phase, pcp=search.pcp))
    if search.tp == 1 and search.dcp > 1 and eff_pcp > 1:
        msg = "tp=1 shorthand with dcp > 1 is invalid when pcp > 1"
        raise errors.MegakernelConfigError(msg)
    return _search_tp_dcp_mesh(
        _EvalTarget(profile, chip_spec, meas_data), base, search, spec_tokens, eff_pcp
    )


def _layout_recommendation(
    target: _EvalTarget,
    layout: ParallelLayout,
    base: WorkloadSpec,
    source: str = "deployment preset",
    *,
    role_phase: Phase = "decode",
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> ParallelismRecommendation:
    """Evaluate a fixed layout HBM fit at the role's reference workload."""
    switched = (
        replace(base, phase=role_phase, dcp=1 if role_phase == "prefill" else base.dcp)
        if role_phase != base.phase
        else base
    )
    moved = switched.with_layout(layout)
    eval_workload = replace(
        moved,
        dcp=1 if role_phase == "prefill" else moved.dcp,
        batch=align_batch_to_dp(
            1 if role_phase == "prefill" else RECOMMEND_DEFAULT_BATCH, layout.dp
        ),
    )
    base_report = _advise_scoped(
        target.profile,
        target.chip_spec,
        eval_workload,
        _SearchEvalOpts(measurements_data=target.measurements, priors=priors),
    )
    effective_layout = replace(
        layout,
        execution=eval_workload.effective_execution,
        host_table_hbm_overrides=eval_workload.effective_host_table_hbm_overrides,
    )
    return _build_parallelism_recommendation(
        effective_layout,
        base_report,
        _slice_topology(target.chip_spec, layout, effective_pcp(eval_workload)),
        auto_selected=False,
        source=source,
    )


def _select_layouts_for_target(
    target: _EvalTarget,
    base: WorkloadSpec,
    requested: ParallelismSearchOptions,
    layout_preset: DeploymentPreset | None = None,
) -> _SelectedLayouts:
    """Return decode, prefill, and saturation layouts for `_EvalTarget`."""
    profile, chip_spec, explicit_layout = (
        target.profile,
        target.chip_spec,
        target.explicit_layout,
    )
    if layout_preset is not None:
        sat_rec = (
            _layout_recommendation(
                target, layout_preset.saturation, base, priors=requested.priors
            )
            if layout_preset.saturation is not None
            else None
        )
        decode_rec = (
            sat_rec
            if base.objective == "throughput" and sat_rec is not None
            else _layout_recommendation(
                target, layout_preset.decode, base, priors=requested.priors
            )
        )
        return _SelectedLayouts(
            decode=decode_rec,
            prefill=_layout_recommendation(
                target,
                layout_preset.prefill,
                base,
                role_phase="prefill",
                priors=requested.priors,
            ),
            saturation=sat_rec,
        )
    if requested.tp is not None:
        req_dcp = requested.dcp or 1
        requested_wl = WorkloadSpec(
            phase=requested.phase, tp=requested.tp, dcp=req_dcp, pcp=requested.pcp
        )
        eff_pcp = effective_pcp(requested_wl)
        if requested.tp == 1 and req_dcp > 1 and eff_pcp > 1:
            msg = "tp=1 shorthand with dcp > 1 is invalid when pcp > 1"
            raise errors.MegakernelConfigError(msg)
        eff_tp = effective_tp(requested_wl)
        ep_deg = resolve_ep(profile, eff_tp, requested.dp, eff_pcp, requested.ep)
        layout = ParallelLayout(
            tp=eff_tp,
            ep=ep_deg,
            dp=requested.dp,
            pp=requested.pp,
            dcp=req_dcp,
            pcp=requested.pcp,
            spec_tokens=explicit_layout.spec_tokens if explicit_layout else 0,
            layer_groups=explicit_layout.layer_groups if explicit_layout else (),
            host_table_hbm_overrides=(
                explicit_layout.host_table_hbm_overrides if explicit_layout else ()
            ),
        )
        eval_base = replace(
            base,
            kv_page_size=(
                base.kv_page_size
                if requested.kv_page_size is None
                else requested.kv_page_size
            ),
            execution=(
                base.execution if requested.execution is None else requested.execution
            ),
            host_table_hbm_overrides=(
                base.host_table_hbm_overrides
                if requested.host_table_hbm_overrides is None
                else requested.host_table_hbm_overrides
            ),
        )
        return _SelectedLayouts(
            decode=_layout_recommendation(
                target,
                layout,
                eval_base,
                source="",
                role_phase=eval_base.phase,
                priors=requested.priors,
            )
        )
    kv_page = (
        base.kv_page_size if requested.kv_page_size is None else requested.kv_page_size
    )
    return _SelectedLayouts(
        decode=recommend_parallelism(
            profile,
            chip_spec,
            options=replace(
                requested,
                base_workload=replace(base, batch_explicit=False),
                execution=(
                    requested.execution
                    if requested.execution is not None
                    else base.execution
                ),
                host_table_hbm_overrides=(
                    requested.host_table_hbm_overrides
                    if requested.host_table_hbm_overrides is not None
                    else base.host_table_hbm_overrides
                ),
                kv_page_size=kv_page,
                measurements=target.measurements,
            ),
        )
    )


def _build_disagg_handoff(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    measurements_data: MeasurementsData | None,
    isl: int = DEFAULT_PREFILL_ISL,
    *,
    kv_page_size: int = TURBOQUANT_DEFAULT_PAGE_SIZE,
) -> DisaggHandoffSpec:
    """Build per-request KV + recurrent state wire bytes and DCN transfer floor."""
    kv_wire, state_wire = compute_disagg_wire_payload_bytes(
        profile, isl, kv_page_size=kv_page_size
    )
    total_wire = kv_wire + state_wire
    if measurements_data is not None and measurements_data.dcn_bw_gbps is not None:
        dcn_gbps = measurements_data.dcn_bw_gbps
        dcn_bracket = (dcn_gbps, dcn_gbps)
        provenance: Literal["ASSUMED", "MEASURED"] = "MEASURED"
    else:
        dcn_gbps, dcn_bracket = chip_spec.dcn_bw_gbps, chip_spec.dcn_bw_gbps_bracket
        provenance = "ASSUMED"
    return DisaggHandoffSpec(
        isl=isl,
        kv_wire_mb=round(kv_wire / 1e6, 2),
        state_wire_mb=round(state_wire / 1e6, 2),
        total_wire_mb=round(total_wire / 1e6, 2),
        dcn_bw_gbps=dcn_gbps,
        dcn_bw_gbps_bracket=dcn_bracket,
        dcn_xfer_ms=compute_dcn_transfer_ms(total_wire, dcn_gbps),
        dcn_xfer_bracket_ms=(
            compute_dcn_transfer_ms(total_wire, dcn_bracket[1]),
            compute_dcn_transfer_ms(total_wire, dcn_bracket[0]),
        ),
        dcn_provenance=provenance,
    )


def _apply_preset_layout(
    workload: WorkloadSpec,
    layout: ParallelLayout,
    *,
    align_batch: bool = False,
    batch: int | None = None,
) -> WorkloadSpec:
    """Apply `layout` (including `layer_groups`) with an optional batch override."""
    moved = replace(
        workload.with_layout(layout, align_batch=align_batch),
        layer_groups=layout.layer_groups,
        dcp=1 if workload.phase == "prefill" else layout.dcp,
    )
    return moved if batch is None else replace(moved, batch=batch)


def _remap_preset_regime(
    label: str,
    workload: WorkloadSpec,
    layout_preset: DeploymentPreset,
    saturation_params: tuple[int, int] | None,
    *,
    base_moe_explicit: bool = False,
) -> tuple[tuple[str, WorkloadSpec, bool], ...]:
    """Map one reference workload onto prefill or saturation preset layouts."""
    if workload.phase == "prefill":
        mapped = _apply_preset_layout(
            replace(workload, dcp=1), layout_preset.prefill, align_batch=True
        )
        return ((label, mapped, False),)
    sat_layout = layout_preset.saturation
    if sat_layout is not None and saturation_params is not None:
        sat_batch, sat_spec = saturation_params
        if label.startswith("Decode Saturated"):
            entry = f"Decode Saturated (B={sat_batch} over DP{sat_layout.dp}, T=1, 32K)"
            return (
                (
                    entry,
                    _apply_preset_layout(workload, sat_layout, batch=sat_batch),
                    False,
                ),
            )
        if label.startswith("Spec Verify High"):
            entry = (
                f"Spec Verify Saturated (B={sat_batch} over "
                f"DP{sat_layout.dp}, K={sat_spec})"
            )
            sat_verify = replace(
                _apply_preset_layout(workload, sat_layout, batch=sat_batch),
                phase="verify",
                spec_tokens=sat_spec,
                moe_mode=workload.moe_mode
                if workload.moe_mode_explicit
                else "grouped_on_chip",
                moe_mode_explicit=True,
            )
            return (
                (label, workload, False),
                (entry, sat_verify, not base_moe_explicit),
            )
    return ((label, workload, False),)


def _regime_dedup_key(
    workload: WorkloadSpec, *, moe_mode_explicit: bool
) -> tuple[object, ...]:
    """Build deduplication key across layout axes, workload dims, and MoE pin."""
    return (
        workload.phase,
        workload.mesh,
        workload.batch,
        workload.context,
        workload.isl,
        workload.osl,
        workload.chunk_size,
        workload.prefix_hit_rate,
        workload.spec_tokens,
        *((workload.moe_mode,) if moe_mode_explicit else ()),
    )


def _with_preset_prefill_tagged(
    workloads: tuple[tuple[str, WorkloadSpec], ...],
    layout_preset: DeploymentPreset | None,
    *,
    base_moe_explicit: bool = False,
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY,
) -> tuple[tuple[str, WorkloadSpec, bool], ...]:
    """Move prefill/saturation regimes onto preset layouts and tag preset MoE pins."""
    if layout_preset is None:
        return tuple((label, workload, False) for label, workload in workloads)
    prefill_layout, saturation_layout = layout_preset.prefill, layout_preset.saturation
    prefill_seed = replace(workloads[0][1], phase="prefill", dcp=1)
    decode_base = _apply_preset_layout(prefill_seed, prefill_layout)
    windows = tuple(
        (
            f"Preset Prefill Window (W={window_tokens})",
            replace(
                decode_base,
                phase="prefill",
                batch=decode_base.dp,
                isl=window_tokens,
                osl=DEFAULT_PREFILL_OSL,
                # Override non-zero caller context without altering default assumptions.
                context=window_tokens if decode_base.context else 0,
                chunk_size=window_tokens,
                layer_groups=prefill_layout.layer_groups,
                moe_mode="grouped_on_chip",
                moe_mode_explicit=True,
            ),
            True,
        )
        for window_tokens in layout_preset.prefill_windows
    )
    saturation_params: tuple[int, int] | None = None
    if saturation_layout is not None:
        saturation_params = (
            _saturation_batch(
                policy.saturation_base_batch * saturation_layout.dp,
                saturation_layout.dp,
                cap=policy.saturation_batch_cap,
            ),
            saturation_layout.spec_tokens
            or layout_preset.decode.spec_tokens
            or DEFAULT_SPEC_TOKENS,
        )
    moved = tuple(
        entry
        for label, workload in workloads
        for entry in _remap_preset_regime(
            label,
            workload,
            layout_preset,
            saturation_params,
            base_moe_explicit=base_moe_explicit,
        )
    )
    deduped: list[tuple[str, WorkloadSpec, bool]] = []
    seen_keys: set[tuple[object, ...]] = set()
    for label, workload, preset_moe_pinned in moved:
        key = _regime_dedup_key(workload, moe_mode_explicit=base_moe_explicit)
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append((label, workload, preset_moe_pinned))
    return tuple(deduped) + windows


def _build_reference_workloads(
    base: WorkloadSpec,
    spec_tokens: int,
    *,
    preserve_saturation_role: bool = False,
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY,
) -> tuple[tuple[str, WorkloadSpec], ...]:
    """Build up to 12 deduplicated reference regimes with DP-divisible batches."""
    built: list[tuple[str, WorkloadSpec]] = []
    seen_keys: set[tuple[object, ...]] = set()
    for spec in _reference_regime_specs(policy):
        raw_aligned = align_batch_to_dp(spec.raw_batch, base.dp)
        batch_size = (
            _saturation_batch(raw_aligned, base.dp, cap=policy.saturation_batch_cap)
            if spec.template.startswith("Decode Saturated")
            else raw_aligned
        )
        label = spec.template.format(batch=batch_size, spec=spec_tokens)
        dcp_val = 1 if spec.phase == "prefill" else base.dcp
        kv_split_val = (
            1 if (spec.phase == "prefill" and base.dcp > 1) else base.kv_split
        )
        workload = replace(
            base,
            phase=spec.phase,
            batch=batch_size,
            isl=spec.isl,
            osl=base.osl if spec.osl is None else spec.osl,
            context=base.context if spec.context is None else spec.context,
            spec_tokens=(
                spec_tokens
                if spec.use_spec_tokens
                else (base.spec_tokens if spec.phase == "mixed" else 0)
            ),
            chunk_size=base.chunk_size if spec.chunk_size is None else spec.chunk_size,
            prefix_hit_rate=(
                base.prefix_hit_rate
                if spec.prefix_hit_rate is None
                else spec.prefix_hit_rate
            ),
            dcp=dcp_val,
            kv_split=kv_split_val,
            moe_mode=(
                spec.moe_mode
                if (not base.moe_mode_explicit and spec.moe_mode is not None)
                else base.moe_mode
            ),
            batch_explicit=True,
            moe_mode_explicit=(
                True
                if (not base.moe_mode_explicit and spec.moe_mode is not None)
                else base.moe_mode_explicit
            ),
        )
        dedup_key: tuple[object, ...] = (
            *_regime_dedup_key(workload, moe_mode_explicit=base.moe_mode_explicit),
            *(
                ("saturation_role",)
                if (
                    preserve_saturation_role
                    and spec.template.startswith("Decode Saturated")
                )
                else ()
            ),
        )
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        built.append((label, workload))
    return tuple(built)


def _evaluate_sweep_workloads(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    workloads: tuple[tuple[str, WorkloadSpec, bool], ...],
    measurements_data: MeasurementsData | None,
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
) -> tuple[list[RegimeEntry], list[AdvisorReport]]:
    """Evaluate workloads across all regimes and assemble report entries."""
    entries: list[RegimeEntry] = []
    reports: list[AdvisorReport] = []
    eval_opts = _SearchEvalOpts(
        measurements_data=measurements_data, priors=priors, require_source_dims=True
    )
    for label, workload, preset_moe_pinned in workloads:
        advisor_report = _advise_scoped(profile, chip_spec, workload, eval_opts)
        reports.append(advisor_report)
        recommended_scope = next(
            scope_est
            for scope_est in advisor_report.scopes
            if scope_est.scope == advisor_report.recommended_scope
        )
        workload_dict = _serialize_sweep_workload(
            workload, advisor_report.effective_context
        )
        entries.append(
            RegimeEntry(
                label=label,
                phase=workload.phase,
                active_tokens=advisor_report.active_tokens,
                effective_context=advisor_report.effective_context,
                step_arithmetic_intensity=advisor_report.step_arithmetic_intensity,
                max_vmem_tokens=recommended_scope.max_vmem_tokens,
                num_vmem_splits=0
                if not advisor_report.hbm_fits
                else recommended_scope.num_vmem_splits,
                recommended_scope=advisor_report.recommended_scope,
                recommended_moe_mode=advisor_report.recommended_moe_mode,
                step_bound_us=recommended_scope.step_bound_us,
                rationale=advisor_report.rationale,
                layout=advisor_report.layout,
                step_upper_us=recommended_scope.step_upper_us,
                verdict=advisor_report.verdict,
                confidence=advisor_report.confidence,
                hbm_fits=advisor_report.hbm_fits,
                hbm_pool_overflow=advisor_report.hbm_pool_overflow,
                flags=advisor_report.flags,
                metrics=advisor_report.metrics,
                unresolved_assumptions=advisor_report.unresolved_assumptions,
                scopes=tuple(
                    {
                        key: val
                        for key, val in asdict(scope_est).items()
                        if key != "vmem_min_static_mib"
                    }
                    for scope_est in advisor_report.scopes
                ),
                workload=workload_dict,
                step_achievable_us=recommended_scope.step_achievable_us,
                step_achievable_upper_us=recommended_scope.step_achievable_upper_us,
                step_floor_strict_us=recommended_scope.step_floor_strict_us,
                gain_basis=advisor_report.gain_basis,
                ranking_metric=advisor_report.ranking_metric,
                binding_unit=advisor_report.binding_unit,
                core_support=advisor_report.core_support,
                core_blockers=advisor_report.core_blockers,
                core_ready=advisor_report.core_ready,
                core_ready_scope=advisor_report.core_ready_scope,
                step_floor_kind=advisor_report.step_floor_kind,
                preset_moe_pinned=preset_moe_pinned,
            )
        )
    return entries, reports


def _select_vmem_reference_scope(decode_report: AdvisorReport) -> ScopeEstimate:
    """Return deepest feasible scope among whole_step, layer_group, single_layer."""
    scopes = {s.scope: s for s in decode_report.scopes}
    return next(
        (scopes[k] for k in ("whole_step", "layer_group") if scopes[k].feasible),
        scopes["single_layer"],
    )


def _serialize_sweep_workload(
    workload: WorkloadSpec, effective_context: int
) -> dict[str, object]:
    """Serialize a sweep `WorkloadSpec` with sorted host-table overrides and keys."""
    raw = asdict(replace(workload, context=effective_context, tiles=None))
    raw["layer_groups"] = list(workload.layer_groups)
    ov = workload.host_table_hbm_overrides
    raw["host_table_hbm_overrides"] = (
        None if ov is None else [list(pair) for pair in sorted(ov)]
    )
    raw["layout_host_table_hbm_overrides"] = [
        list(pair) for pair in sorted(workload.layout_host_table_hbm_overrides)
    ]
    return {key: raw[key] for key in sorted(raw)}


def build_rule_two_guide(
    reference_scope: FusionScope,
    max_tokens: int,
    ridge_tokens: int,
    single_layer_max: int,
    *,
    layer_group_flags: tuple[bool, bool],
) -> str:
    """Format Rule 2 guidance without claiming unbacked single-pass capacity."""
    layer_group_larger, lg_feasible = layer_group_flags
    band = (
        f"({max_tokens} < T <= {ridge_tokens} tokens)"
        if max_tokens < ridge_tokens
        else f"(T > {max_tokens} tokens, past T_ridge={ridge_tokens})"
    )
    saturated_clause = (
        ""
        if max_tokens < ridge_tokens
        else " compute saturates before the on-chip scratchpad fills;"
    )
    if single_layer_max > max_tokens:
        mid_scopes = (
            "scope='single_layer' or 'layer_group'"
            if layer_group_larger
            else "scope='single_layer'"
        )
        if max_tokens >= ridge_tokens:
            return (
                f"High-Batch Decode & Chunked Prefill {band}:{saturated_clause} "
                f"use scope='per_op', or {mid_scopes} (single-layer single-pass "
                f"ceiling max_vmem_tokens={single_layer_max})."
            )
        if single_layer_max < ridge_tokens:
            return (
                f"High-Batch Decode & Chunked Prefill {band}: use {mid_scopes} "
                f"for {max_tokens} < T <= {single_layer_max} so activations fit "
                f"a single pass; for T > {single_layer_max}, use multi-pass tiling "
                "or scope='per_op'."
            )
        return (
            f"High-Batch Decode & Chunked Prefill {band}: use {mid_scopes} "
            f"(single-layer VMEM ceiling max_vmem_tokens={single_layer_max}) "
            f"so activations fit a single pass for {max_tokens} < T <= "
            f"{ridge_tokens} without multi-layer weight staging."
        )
    if reference_scope == "single_layer":
        ceiling_scope_note = "for single_layer"
    elif single_layer_max == max_tokens:
        ceiling_scope_note = f"for both {reference_scope} and single_layer"
    else:
        ceiling_scope_note = (
            f"for {reference_scope}; single_layer max_vmem_tokens={single_layer_max}"
        )
    multipass_target = (
        "scope='single_layer' or 'layer_group'"
        if lg_feasible and reference_scope != "layer_group"
        else "scope='single_layer'"
    )
    return (
        f"High-Batch Decode & Chunked Prefill {band}:{saturated_clause} "
        f"T > {max_tokens} exceeds the single-pass on-chip scratchpad ceiling "
        f"(max_vmem_tokens={max_tokens} {ceiling_scope_note}), requiring "
        f"multi-pass tiling with {multipass_target}, or falling back to "
        "scope='per_op'."
    )


def _build_tailoring_guide(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    decode_report: AdvisorReport,
    vmem_parts: Mapping[str, int],
    base: WorkloadSpec,
) -> tuple[str, ...]:
    """Assemble the three-regime tailoring guidance rules for the sweep."""
    scopes = {
        scope_estimate.scope: scope_estimate for scope_estimate in decode_report.scopes
    }
    single_layer_scope = scopes["single_layer"]
    layer_group_scope = scopes["layer_group"]
    reference_scope = _select_vmem_reference_scope(decode_report)
    max_tokens, ridge_tokens = (
        reference_scope.max_vmem_tokens,
        decode_report.ridge_tokens,
    )
    per_token_kib = vmem_parts["total_per_token_bytes"] / 1024
    core_limits_note = (
        " (currently outside_core_limits)"
        if reference_scope.support != "within_core_limits"
        else ""
    )
    if profile.num_experts > 0:
        eff_tp_base = effective_tp(base)
        ep_per_dp_group = max(1, base.ep // gcd(base.ep, eff_tp_base))
        expert_dtype = profile.expert_dtype or profile.weight_dtype
        row_tile_threshold = max(
            1, ceil(chip_spec.matmul_row_tile(expert_dtype) / ep_per_dp_group)
        )
        if can_group_moe_in_scope(
            reference_scope.scope,
            eff_tp_base,
            ep_per_dp_group,
            max_ici_slice_cores(chip_spec),
        ):
            low_batch_moe_hint = (
                f"moe_mode='masked_on_chip' (T < {row_tile_threshold}) or "
                f"'grouped_on_chip' (T >= {row_tile_threshold})"
            )
        else:
            low_batch_moe_hint = (
                "moe_mode='masked_on_chip' "
                "(cross-slice EP forbids grouped_on_chip in multi-layer scopes)"
            )
        saturated_moe_hint = (
            "moe_mode='grouped_in_hbm': tokens are grouped by expert in HBM"
        )
    else:
        low_batch_moe_hint = saturated_moe_hint = "moe_mode='dense_mlp'"
    min_static_mib = reference_scope.vmem_min_static_mib
    if (
        min_static_mib is not None
        and reference_scope.vmem_static_mib > min_static_mib + 1e-6
    ):
        weight_staging_note = (
            f"adaptive weight ring: {reference_scope.vmem_static_mib:.1f} MiB "
            f"low-batch ring, shrinking to {min_static_mib:.1f} MiB "
            f"at {base.dma_buffers}-slot floor"
        )
    else:
        weight_staging_note = (
            f"{reference_scope.vmem_static_mib:.1f} MiB "
            f"{base.dma_buffers}-slot weight staging"
        )
    single_layer_max = single_layer_scope.max_vmem_tokens
    rule_two = build_rule_two_guide(
        reference_scope.scope,
        max_tokens,
        ridge_tokens,
        single_layer_max,
        layer_group_flags=(
            layer_group_scope.feasible
            and layer_group_scope.max_vmem_tokens > max_tokens,
            layer_group_scope.feasible,
        ),
    )
    ridge_intensity = decode_report.ridge_dense_flop_per_byte
    oom_prefix = (
        ""
        if decode_report.hbm_fits
        else (
            f"WARNING: Model+cache ({decode_report.hbm_used_gb:.2f} GB) > HBM "
            f"({decode_report.hbm_capacity_gb:.2f} GB) — physical HBM OOM; increase "
            "tensor/pipeline parallelism before applying fusion rules. "
        )
    )
    rule1_max = min(max_tokens, ridge_tokens)
    bucket_note = (
        f"The megakernel core's default buckets stop at "
        f"{CORE_LIMITS.default_decode_bucket_top} decode rows and "
        f"{CORE_LIMITS.default_verify_bucket_top} verify rows; "
        "a larger call needs a custom bucket list."
    )
    if max_tokens <= 0:
        rule_one = (
            f"{oom_prefix}Small/Med Decode & Spec Verify (0-token scratchpad fit; "
            f"VMEM exhausted for single-pass '{reference_scope.scope}'): reduce "
            f"batch/rows or increase --vmem-budget-mib, or use scope='per_op'"
            f"{core_limits_note} with {low_batch_moe_hint} "
            f"({weight_staging_note} + {per_token_kib:.1f} KiB/tok). {bucket_note}"
        )
    else:
        rule_one = (
            f"{oom_prefix}Small/Med Decode & Spec Verify (T <= {rule1_max} active "
            f"tokens): use scope='{reference_scope.scope}'{core_limits_note} with "
            f"{low_batch_moe_hint} to keep [T, H] in VMEM ({weight_staging_note} + "
            f"{per_token_kib:.1f} KiB/tok). {bucket_note}"
        )
    return (
        rule_one,
        rule_two,
        f"Saturated Decode & Compute-Bound Prefill (T > {ridge_tokens} tokens, "
        f"Arithmetic Intensity >= {ridge_intensity:.0f} FLOP/B): use scope='per_op' "
        f"with {saturated_moe_hint} and each operator is its own call, so no VMEM "
        "is held for multi-layer weight staging.",
    )


def _sublayer_labels(
    layouts: Mapping[str, ParallelismRecommendation | None],
) -> dict[str, str]:
    """Build pure physics attention/MoE sublayer labels per active role."""
    labels = {
        role: ParallelLayout(
            tp=recommendation.tp,
            ep=recommendation.ep,
            dp=recommendation.dp,
            pp=recommendation.pp,
            dcp=1 if role == "prefill" else recommendation.dcp,
            pcp=recommendation.pcp if role == "prefill" else 1,
        ).submodule_label()
        for role, recommendation in layouts.items()
        if recommendation is not None
    }
    if (
        "prefill" not in labels
        and (decode := layouts.get("decode")) is not None
        and decode.pcp > 1
    ):
        labels["prefill"] = ParallelLayout(
            tp=decode.tp,
            ep=decode.ep,
            dp=decode.dp,
            pp=decode.pp,
            dcp=1,
            pcp=decode.pcp,
        ).submodule_label()
    return labels


def _resolve_requested_layout(
    sweep_options: RegimeSweepOptions,
    phase: Phase,
    base_execution: ExecutionMode | None = None,
    base_host_overrides: tuple[tuple[str, bool], ...] | None = None,
) -> ParallelismSearchOptions:
    """Extract requested 6-axis mesh options from `RegimeSweepOptions`."""
    layout_source = (
        sweep_options.layout if sweep_options.layout is not None else sweep_options
    )
    return ParallelismSearchOptions(
        tp=layout_source.tp,
        ep=layout_source.ep,
        dp=layout_source.dp,
        pp=layout_source.pp,
        dcp=0 if layout_source.dcp is None else layout_source.dcp,
        pcp=layout_source.pcp,
        phase=phase,
        execution=(
            sweep_options.layout.execution
            if sweep_options.layout is not None and base_execution is None
            else None
        ),
        host_table_hbm_overrides=(
            sweep_options.layout.host_table_hbm_overrides
            if sweep_options.layout is not None and base_host_overrides is None
            else None
        ),
        policy=sweep_options.policy,
        priors=sweep_options.priors,
    )


def _resolve_ref_moe_mode(
    target: _EvalTarget,
    ref_workload: WorkloadSpec,
    decode_report: AdvisorReport,
    reference_scope: FusionScope,
) -> MoEMode | None:
    """Resolve the active MoE execution mode matching `decode_report`'s VMEM scope."""
    if target.profile.num_moe_layers <= 0 or target.profile.num_experts <= 0:
        return None
    eff_tp_ref = effective_tp(ref_workload)
    ep_dp_ref = max(1, ref_workload.ep // gcd(ref_workload.ep, eff_tp_ref))
    candidate_moe_mode: object = ref_workload.moe_mode
    if decode_report.eval_moe_mode in ("grouped_on_chip", "masked_on_chip"):
        candidate_moe_mode = decode_report.eval_moe_mode
    elif not ref_workload.moe_mode_explicit and decode_report.recommended_moe_mode in (
        "grouped_on_chip",
        "masked_on_chip",
    ):
        candidate_moe_mode = decode_report.recommended_moe_mode
    return effective_moe_mode_for_scope(
        reference_scope,
        replace(ref_workload, moe_mode=cast("MoEMode", candidate_moe_mode)),
        eff_tp_ref,
        ep_dp_ref,
        max_ici_slice_cores(target.chip_spec),
    )


def _compute_vmem_tick_bars(
    target: _EvalTarget,
    ref_workload: WorkloadSpec,
    layout: ParallelismRecommendation,
    reference_scope: FusionScope,
    ref_moe_mode: MoEMode | None,
) -> tuple[VmemTickBar, ...]:
    """Precompute Chart 1 static VMEM and ring slot ticks in L2 once per sweep."""
    has_moe = target.profile.num_moe_layers > 0 and target.profile.num_experts > 0
    moe_mode: MoEMode = ref_moe_mode or ref_workload.moe_mode
    moe_explicit = (
        ref_moe_mode is not None and has_moe
    ) or ref_workload.moe_mode_explicit
    base_tick = replace(
        ref_workload,
        phase="decode",
        batch=VMEM_TOKEN_TICKS[0] * layout.dp,
        isl=DEFAULT_PREFILL_ISL,
        osl=DEFAULT_DECODE_OSL,
        context=0,
        chunk_size=0,
        spec_tokens=0,
        max_rows_per_call=0,
        batch_explicit=True,
        moe_mode=moe_mode,
        moe_mode_explicit=moe_explicit,
    ).with_layout(layout, override_layer_groups=True)
    bars: list[VmemTickBar] = []
    for tok in VMEM_TOKEN_TICKS:
        est = evaluate_scopes(
            target.profile, replace(base_tick, batch=tok * layout.dp), target.chip_spec
        )
        ref = find_scope_estimate(est, reference_scope)
        use_min_floor = (
            tok > ref.max_vmem_tokens
            and ref.vmem_min_static_mib is not None
            and base_tick.tiles is None
            and base_tick.ring_plan is None
        )
        static_mib = (
            ref.vmem_min_static_mib
            if use_min_floor and ref.vmem_min_static_mib is not None
            else ref.vmem_static_mib
        )
        dense_slots = (
            base_tick.dma_buffers if use_min_floor else ref.selected_dense_slots
        )
        expert_slots = (
            (base_tick.dma_buffers if has_moe and ref.selected_expert_slots > 0 else 0)
            if use_min_floor
            else ref.selected_expert_slots
        )
        bars.append(
            VmemTickBar(
                tok,
                static_mib,
                dense_slots,
                expert_slots,
                ref.max_vmem_tokens,
            )
        )
    return tuple(bars)


def mesh_tuple(
    layout: ParallelismRecommendation | WorkloadSpec,
) -> tuple[int, int, int, int, int, int, tuple[int, ...]]:
    """Return the 6-axis parallelism and layer-group tuple for equality checks."""
    return (
        layout.tp,
        layout.ep,
        layout.dp,
        layout.pp,
        layout.dcp,
        layout.pcp,
        layout.layer_groups,
    )


def _copy_ovr(
    dst: ParallelismRecommendation, src: ParallelLayout | ParallelismRecommendation
) -> ParallelismRecommendation:
    """Copy `execution` and `host_table_hbm_overrides` from `src` onto `dst`."""
    return replace(
        dst,
        execution=src.execution,
        host_table_hbm_overrides=src.host_table_hbm_overrides,
    )


def _has_execution_override(sweep: AdvisorSweepReport, bw: WorkloadSpec | None) -> bool:
    """Return True when `bw` or `sweep` carries an explicit `execution` override."""
    if bw is not None:
        return bw.execution is not None
    return sweep.base_execution is not None or any(
        e.workload.get("execution") is not None for e in sweep.regimes
    )


def _has_host_table_override(
    sweep: AdvisorSweepReport, bw: WorkloadSpec | None
) -> bool:
    """Return True when `bw` or `sweep` carries host-table HBM overrides."""
    if bw is not None:
        return bw.host_table_hbm_overrides is not None
    return sweep.base_host_table_hbm_overrides is not None or any(
        e.workload.get("host_table_hbm_overrides") is not None for e in sweep.regimes
    )


def _preset_phase_layout(
    sat: ParallelismRecommendation | None,
    chosen: ParallelismRecommendation,
    *,
    model_name: str,
    is_prefill: bool,
) -> ParallelismRecommendation | None:
    """Recover un-overridden preset layout fields when `chosen` is preset-sourced."""
    if (
        chosen.source != "deployment preset"
        or (preset := models.get_deployment_preset(model_name)) is None
    ):
        return None
    src = (
        preset.saturation
        if (
            not is_prefill
            and sat is not None
            and preset.saturation is not None
            and mesh_tuple(chosen) == mesh_tuple(sat)
        )
        else models.preset_layout_for(
            preset, phase="prefill" if is_prefill else "decode"
        )
    )
    return _copy_ovr(chosen, src)


def resolve_unoverridden_phase_layout(
    sweep: AdvisorSweepReport,
    phase: str | None,
    *,
    profile: ModelProfile | None = None,
    base_workload: WorkloadSpec | None = None,
) -> ParallelismRecommendation:
    """Return the un-overridden sweep layout matching `phase`."""
    is_pre = type(phase) is str and phase.strip().lower() == "prefill"
    chosen = (
        sweep.prefill_parallelism
        if is_pre and sweep.prefill_parallelism is not None
        else sweep.parallelism
    )
    if profile is None:
        return chosen
    if sweep.unoverridden_phase_layouts:
        pre = dict(sweep.unoverridden_phase_layouts)
        if (match := pre.get("prefill" if is_pre else "decode")) is not None:
            sat = pre.get("saturation")
            return (
                sat
                if (
                    not is_pre
                    and sat is not None
                    and mesh_tuple(chosen) != mesh_tuple(match)
                    and mesh_tuple(chosen) == mesh_tuple(sat)
                )
                else match
            )
    if (
        preset_lay := _preset_phase_layout(
            sweep.saturation_parallelism,
            chosen,
            model_name=profile.name,
            is_prefill=is_pre,
        )
    ) is not None:
        return preset_lay
    has_exec = _has_execution_override(sweep, base_workload)
    has_tbl = _has_host_table_override(sweep, base_workload)
    if not has_exec and not has_tbl:
        return chosen
    return replace(
        chosen,
        execution="full" if has_exec else chosen.execution,
        host_table_hbm_overrides=() if has_tbl else chosen.host_table_hbm_overrides,
    )


def _unoverridden_phase_layouts(
    preset: DeploymentPreset | None,
    raw_base: WorkloadSpec | None,
    explicit_layout: ParallelLayout | None,
    base_objective: ObjectiveMode,
    selected: _SelectedLayouts,
) -> tuple[tuple[str, ParallelismRecommendation], ...]:
    """Record un-overridden decode/prefill/saturation layouts prior to overrides."""
    if preset is not None:
        dec_src = (
            preset.saturation
            if base_objective == "throughput" and preset.saturation is not None
            else preset.decode
        )
        dec = _copy_ovr(selected.decode, dec_src)
        pre = (
            dec
            if selected.prefill is None
            else _copy_ovr(selected.prefill, preset.prefill)
        )
        pairs: list[tuple[str, ParallelismRecommendation]] = [
            ("decode", dec),
            ("prefill", pre),
        ]
        if selected.saturation is not None and preset.saturation is not None:
            pairs.append(
                ("saturation", _copy_ovr(selected.saturation, preset.saturation))
            )
        return tuple(pairs)
    dec = (
        _copy_ovr(selected.decode, explicit_layout)
        if explicit_layout is not None
        else replace(
            selected.decode,
            execution="full"
            if (raw_base is not None and raw_base.execution is not None)
            else selected.decode.execution,
            host_table_hbm_overrides=()
            if (raw_base is not None and raw_base.host_table_hbm_overrides is not None)
            else selected.decode.host_table_hbm_overrides,
        )
    )
    return (("decode", dec), ("prefill", dec))


def advise_regimes(
    profile: ModelProfile | str | Mapping[str, object],
    chip: ChipSpec | str = DEFAULT_CHIP,
    *,
    options: RegimeSweepOptions | None = None,
    measurements: MeasurementsData | Mapping[str, object] | Path | str | None = None,
) -> AdvisorSweepReport:
    """Evaluate the Batch Size x Phase & Context matrix across a model's layouts."""
    sweep_options = options or RegimeSweepOptions()
    measurements_input = (
        measurements if measurements is not None else sweep_options.measurements
    )
    raw_base = sweep_options.base_workload
    base_workload = raw_base or WorkloadSpec()
    model_profile = resolve_model_profile(profile)
    chip_spec = resolve_chip_spec(chip)
    requested_layout = _resolve_requested_layout(
        sweep_options,
        base_workload.phase,
        base_workload.execution,
        base_workload.host_table_hbm_overrides,
    )
    if (
        requested_layout.tp == 1
        and requested_layout.dcp > 1
        and requested_layout.pcp > 1
    ):
        msg = "tp=1 shorthand with dcp > 1 cannot be combined with pcp > 1"
        raise errors.MegakernelConfigError(msg)
    explicit = sweep_options.layout is not None or (
        requested_layout
        != ParallelismSearchOptions(
            dcp=0,
            phase=base_workload.phase,
            policy=sweep_options.policy,
            priors=sweep_options.priors,
        )
    )
    preset = (
        models.get_deployment_preset(model_profile.name)
        if sweep_options.deployment_preset and not explicit
        else None
    )
    measurements_data = (
        load_measurements(
            measurements_input,
            chip_name=chip_spec.name,
            model_name=model_profile.name,
            model_canonicalizer=canonicalize_model_name,
        )
        if measurements_input is not None
        else None
    )
    target = _EvalTarget(
        model_profile,
        chip_spec,
        measurements_data,
        explicit_layout=sweep_options.layout,
    )
    selected_layouts = _select_layouts_for_target(
        replace(target, measurements=None),
        base_workload,
        requested_layout,
        preset,
    )
    orig_phase = base_workload.phase
    base_workload = replace(
        replace(base_workload, phase="decode").with_layout(selected_layouts.decode),
        phase=orig_phase,
        batch_explicit=True,
    )
    spec_tokens = (
        base_workload.spec_tokens
        or selected_layouts.decode.spec_tokens
        or (preset.decode.spec_tokens if preset is not None else 0)
        or DEFAULT_SPEC_TOKENS
    )
    tagged_workloads = _with_preset_prefill_tagged(
        _build_reference_workloads(
            base_workload,
            spec_tokens,
            preserve_saturation_role=(
                preset is not None and preset.saturation is not None
            ),
            policy=sweep_options.policy,
        ),
        preset,
        base_moe_explicit=base_workload.moe_mode_explicit,
        policy=sweep_options.policy,
    )
    workloads = tuple((lbl, wl) for lbl, wl, _ in tagged_workloads)
    entries, reports = _evaluate_sweep_workloads(
        model_profile,
        chip_spec,
        tagged_workloads,
        measurements_data,
        priors=sweep_options.priors,
    )
    ref_idx = next(
        (i for i, (label, _) in enumerate(workloads) if label.startswith("Decode Med")),
        0,
    )
    decode_report = reports[ref_idx]
    ref_workload = workloads[ref_idx][1]
    reference_scope = _select_vmem_reference_scope(decode_report)
    ref_moe_mode = _resolve_ref_moe_mode(
        target, ref_workload, decode_report, reference_scope.scope
    )
    vmem_parts = compute_per_token_vmem_bytes(
        model_profile, ref_workload, moe_mode_override=ref_moe_mode
    )
    tick_bars = _compute_vmem_tick_bars(
        target,
        ref_workload,
        selected_layouts.decode,
        reference_scope.scope,
        ref_moe_mode,
    )
    residency = tuple(
        (tbl.name, effective_host_table_hbm_resident(tbl, ref_workload))
        for tbl in model_profile.host_tables
    )
    un_layouts = _unoverridden_phase_layouts(
        preset,
        raw_base,
        sweep_options.layout,
        base_workload.objective,
        selected_layouts,
    )
    return AdvisorSweepReport(
        model=model_profile.name,
        chip=chip_spec.name,
        parallelism=selected_layouts.decode,
        vmem_budget_mib=decode_report.vmem_budget_mib,
        vmem_static_mib=reference_scope.vmem_static_mib,
        per_token_vmem_bytes=vmem_parts["total_per_token_bytes"],
        vmem_breakdown_bytes=vmem_parts,
        max_vmem_tokens=reference_scope.max_vmem_tokens,
        ridge_dense_flop_per_byte=decode_report.ridge_dense_flop_per_byte,
        ridge_tokens=decode_report.ridge_tokens,
        regimes=tuple(entries),
        tailoring_guide=_build_tailoring_guide(
            model_profile, chip_spec, decode_report, vmem_parts, base_workload
        ),
        dma_buffers=base_workload.dma_buffers,
        vmem_reference_scope=reference_scope.scope,
        prefill_parallelism=selected_layouts.prefill,
        saturation_parallelism=selected_layouts.saturation,
        disagg_handoff=(
            None
            if preset is None
            else _build_disagg_handoff(
                model_profile,
                chip_spec,
                measurements_data,
                isl=base_workload.isl,
                kv_page_size=base_workload.kv_page_size,
            )
        ),
        chip_sources=chip_spec.sources if chip_spec.sources is not None else {},
        model_sources=_build_model_sources(model_profile),
        chip_spec=chip_spec,
        layer_group_search=_sweep_layer_group_search(
            model_profile,
            chip_spec,
            preset,
            selected_layouts,
            (base_workload, measurements_data),
            priors=sweep_options.priors,
            policy=sweep_options.policy,
        ),
        model_profile=model_profile,
        submodule_labels=_sublayer_labels(
            {
                "decode": selected_layouts.decode,
                "prefill": selected_layouts.prefill,
                "saturation": selected_layouts.saturation,
            }
        ),
        vmem_min_static_mib=reference_scope.vmem_min_static_mib,
        measurements_source=format_measurements_source(measurements_data),
        vmem_tick_bars=tick_bars,
        vmem_reference_moe_mode=ref_moe_mode,
        host_table_residency=residency,
        base_execution=raw_base.execution if raw_base is not None else None,
        base_host_table_hbm_overrides=(
            raw_base.host_table_hbm_overrides if raw_base is not None else None
        ),
        unoverridden_phase_layouts=un_layouts,
    )


def _build_model_sources(profile: ModelProfile) -> dict[str, str]:
    """Extract provenance sources for model architecture facts."""
    base_source = models.MODEL_PRESET_SOURCES.get(
        profile.name, f"Model config: {profile.name}"
    )
    dtype_source = profile.dtype_source or "preset"
    extra_dtypes = "".join(
        f", {key}={val}"
        for key, val, keep in (
            ("act", profile.act_dtype, bool(profile.act_dtype)),
            (
                "expert_act",
                profile.expert_act_dtype,
                bool(profile.expert_act_dtype),
            ),
            ("kv", profile.kv_dtype, True),
            ("state", profile.state_dtype, profile.num_linear_layers > 0),
            ("block_k", profile.weight_block_k, profile.weight_block_k > 0),
            (
                "expert_block_k",
                profile.expert_weight_block_k,
                profile.expert_weight_block_k is not None
                and profile.expert_weight_block_k > 0,
            ),
        )
        if keep
    )
    source_tag = (
        f"[source: {dtype_source} - WARNING: no quantization_config block; "
        "using default dtype]"
        if dtype_source.startswith("default")
        else f"(source: {dtype_source})"
    )
    dtype_summary = (
        f"weight={profile.weight_dtype}, expert={profile.expert_dtype}"
        f"{extra_dtypes} {source_tag}"
    )
    sources = {
        "config": base_source,
        "num_layers": f"{profile.num_layers} layers ({base_source})",
        "hidden_size": f"hidden={profile.hidden_size} ({base_source})",
        "attention_heads": (
            f"attn_heads={profile.num_attention_heads}, "
            f"kv_heads={profile.num_kv_heads}, head_dim={profile.head_dim}"
        ),
        "dtypes": dtype_summary,
    }
    if profile.num_experts > 0:
        sources["moe"] = (
            f"experts={profile.num_experts}, top_k={profile.top_k}, "
            f"moe_intermediate={profile.moe_intermediate_size} ({base_source})"
        )
    return sources


def _sweep_layer_group_search(
    model_profile: ModelProfile,
    chip_spec: ChipSpec,
    layout_preset: DeploymentPreset | None,
    selected: _SelectedLayouts,
    workload_and_measurements: tuple[WorkloadSpec, MeasurementsData | None],
    *,
    priors: CostModelPriors = DEFAULT_COST_MODEL_PRIORS,
    policy: SearchPolicy = DEFAULT_SEARCH_POLICY,
) -> LayerGroupSearchReport:
    """Evaluate `search_layer_groups` on the sweep's prefill role (or decode role)."""
    base_workload, measurements_data = workload_and_measurements
    prefill_layout, decode_layout = selected.prefill, selected.decode
    if prefill_layout is not None:
        window_tokens = (
            layout_preset.prefill_windows[0]
            if layout_preset is not None and layout_preset.prefill_windows
            else DEFAULT_PREFILL_ISL
        )
        search_workload = replace(
            base_workload.with_layout(prefill_layout),
            phase="prefill",
            batch=align_batch_to_dp(1, prefill_layout.dp),
            isl=window_tokens,
            osl=DEFAULT_PREFILL_OSL,
            context=window_tokens,
            layer_groups=prefill_layout.layer_groups,
        )
    else:
        search_workload = replace(
            base_workload.with_layout(decode_layout),
            phase=base_workload.phase,
            batch=align_batch_to_dp(max(1, base_workload.batch), decode_layout.dp),
            dcp=1 if base_workload.phase == "prefill" else decode_layout.dcp,
        )
    return search_layer_groups(
        model_profile,
        search_workload,
        chip_spec,
        measurements=measurements_for_workload(
            measurements_data,
            search_workload,
            profile=model_profile,
            chip_name=chip_spec.name,
            model_canonicalizer=canonicalize_model_name,
        ),
        priors=priors,
        policy=policy,
    )


def _bucket_sort_key(regime_entry: RegimeEntry) -> tuple[int, str, int, int]:
    """Return deterministic sort key ordering regimes for bucket coalescing."""
    return (
        PHASE_SORT_ORDER.get(regime_entry.phase, UNKNOWN_PHASE_SORT_ORDER),
        regime_entry.layout,
        regime_entry.active_tokens,
        regime_entry.effective_context,
    )


def _entry_is_bucket_eligible(entry: RegimeEntry) -> bool:
    """Return True when a regime fits HBM/scratchpad and has a feasible scope."""
    if (
        not entry.hbm_fits
        or is_invalid_config_verdict(entry.verdict)
        or entry.max_vmem_tokens <= 0
    ):
        return False
    return bool(recommended_scope_dict(entry).get("feasible", True))


def _multi_context_token_boundaries(
    entries: Sequence[RegimeEntry],
) -> set[tuple[str, str, int]]:
    """Return `(phase, layout, active_tokens)` pairs spanning multiple contexts."""
    contexts_by_token: dict[tuple[str, str, int], set[int]] = {}
    for entry in entries:
        key = (entry.phase, entry.layout, entry.active_tokens)
        contexts_by_token.setdefault(key, set()).add(entry.effective_context)
    return {key for key, contexts in contexts_by_token.items() if len(contexts) > 1}


def _can_coalesce_bucket(
    prev: BucketScheduleEntry,
    entry: RegimeEntry,
    *,
    split_from_earlier: bool,
    entry_has_context_split: bool,
) -> bool:
    """Return True when `entry` merges into `prev` without overlapping intervals."""
    prev_key = tuple(getattr(prev, field_name) for field_name in BUCKET_COALESCE_FIELDS)
    entry_key = tuple(
        getattr(entry, field_name) for field_name in BUCKET_COALESCE_FIELDS
    )
    if prev_key != entry_key:
        return False
    if entry.active_tokens > prev.max_active_tokens and entry_has_context_split:
        return False
    return not (
        split_from_earlier
        and entry.active_tokens > prev.max_active_tokens
        and prev.effective_context != entry.effective_context
    )


def build_bucket_schedule(sweep: AdvisorSweepReport) -> BucketScheduleReport:
    """Coalesce valid, HBM/scratchpad-fitting regimes into an offline bucket schedule.

    Rows sharing `(phase, layout, active_tokens)` with distinct scopes,
    verdicts, or core-readiness status across `effective_context` remain
    separate intervals distinguished by their `effective_context`, and later
    larger-token rows only merge onto an earlier split interval when their
    `effective_context` matches and the larger token count does not cross a
    multi-context boundary. Non-fitting or invalid rows break coalescing
    without being emitted so buckets never span an OOM gap.
    """
    sorted_e = sorted(sweep.regimes, key=_bucket_sort_key)
    eligible = [e for e in sorted_e if _entry_is_bucket_eligible(e)]
    multi_ctx = _multi_context_token_boundaries(eligible)
    entries: list[BucketScheduleEntry] = []
    coalesce = split_prev = False
    for e in sorted_e:
        if not _entry_is_bucket_eligible(e):
            coalesce = split_prev = False
            continue
        prev = entries[-1] if entries else None
        ctx_split = (e.phase, e.layout, e.active_tokens) in multi_ctx
        if (
            coalesce
            and prev is not None
            and _can_coalesce_bucket(
                prev,
                e,
                split_from_earlier=split_prev,
                entry_has_context_split=ctx_split,
            )
        ):
            entries[-1] = replace(
                prev,
                max_active_tokens=max(prev.max_active_tokens, e.active_tokens),
                effective_context=max(prev.effective_context, e.effective_context),
                max_vmem_tokens=min(prev.max_vmem_tokens, e.max_vmem_tokens),
                num_vmem_splits=max(prev.num_vmem_splits, e.num_vmem_splits),
                step_bound_us=max(prev.step_bound_us, e.step_bound_us),
            )
            continue
        split_prev = (
            prev is not None
            and prev.phase == e.phase
            and prev.layout == e.layout
            and e.active_tokens <= prev.max_active_tokens
        )
        entries.append(
            BucketScheduleEntry(
                **{f: getattr(e, f) for f in BUCKET_COALESCE_FIELDS},
                min_active_tokens=e.active_tokens,
                max_active_tokens=e.active_tokens,
                effective_context=e.effective_context,
                max_vmem_tokens=e.max_vmem_tokens,
                step_bound_us=e.step_bound_us,
            )
        )
        coalesce = True
    return BucketScheduleReport(
        schema=BUCKET_SCHEDULE_SCHEMA,
        consumer_status=BUCKET_CONSUMER_STATUS,
        model=sweep.model,
        chip=sweep.chip,
        default_layout=sweep.parallelism.label(),
        vmem_budget_mib=sweep.vmem_budget_mib,
        max_vmem_tokens=sweep.max_vmem_tokens,
        ridge_tokens=sweep.ridge_tokens,
        buckets=tuple(entries),
    )


def write_bucket_schedule(sweep: AdvisorSweepReport, path: str | Path) -> Path:
    """Write an `advisor.bucket_schedule.v1` JSON schedule to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(
            build_bucket_schedule(sweep).to_dict(),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    out.write_text(text, encoding="utf-8")
    return out


@dataclass(frozen=True, slots=True)
class PhaseMapOptions:
    """Optional overrides for 2D phase-map evaluation."""

    phase: Phase = DEFAULT_PHASE
    base_workload: WorkloadSpec | None = None
    measurements: MeasurementsData | None = None
    include_bucket_schedule: bool = True


def _sweep_ref_spec_tokens(
    sweep: AdvisorSweepReport, ref_spec: WorkloadSpec, phase: Phase
) -> int:
    """Resolve phase-matched `spec_tokens` for `sweep_reference_workload`."""
    if phase in ("mixed", "prefill"):
        return 0
    if phase != "verify":
        return ref_spec.spec_tokens
    v_entry = next((e for e in sweep.regimes if e.phase == "verify"), None)
    spec_tok = (
        workload_spec_from_serialized(v_entry.workload).spec_tokens if v_entry else 0
    )
    if spec_tok <= 0 and ref_spec.spec_tokens > 0:
        spec_tok = ref_spec.spec_tokens
    if spec_tok <= 0 and sweep.parallelism.source == "deployment preset":
        preset = models.get_deployment_preset(sweep.model)
        if preset is not None:
            dec_layout = models.preset_layout_for(preset, phase="decode")
            if dec_layout.spec_tokens > 0:
                spec_tok = dec_layout.spec_tokens
    return spec_tok if spec_tok > 0 else DEFAULT_SPEC_TOKENS


def sweep_reference_workload(
    sweep: AdvisorSweepReport, *, phase: Phase = DEFAULT_PHASE
) -> WorkloadSpec:
    """Reconstruct the `WorkloadSpec` matching `sweep`'s phase and layout."""
    is_pre = phase == "prefill"
    layout = (
        sweep.prefill_parallelism
        if is_pre and sweep.prefill_parallelism is not None
        else sweep.parallelism
    )
    ref_entry = find_reference_regime(sweep.regimes)
    ref_spec = (
        WorkloadSpec(
            phase=phase,
            vmem_budget_mib=sweep.vmem_budget_mib,
            dma_buffers=sweep.dma_buffers,
        )
        if ref_entry is None
        else workload_spec_from_serialized(ref_entry.workload)
    )
    if ref_spec.execution is None:
        ref_spec = replace(ref_spec, execution=layout.execution)
    if ref_spec.host_table_hbm_overrides is None:
        ref_spec = replace(
            ref_spec, host_table_hbm_overrides=layout.host_table_hbm_overrides
        )
    default_batch = 1 if is_pre else RECOMMEND_DEFAULT_BATCH
    resolved = replace(
        ref_spec,
        phase=phase,
        batch=align_batch_to_dp(default_batch, max(1, layout.dp)),
        isl=DEFAULT_PREFILL_ISL,
        osl=DEFAULT_PREFILL_OSL if is_pre else DEFAULT_DECODE_OSL,
        context=0,
        chunk_size=0,
        prefix_hit_rate=0.0,
        spec_tokens=_sweep_ref_spec_tokens(sweep, ref_spec, phase),
        batch_explicit=not is_pre,
    ).with_layout(layout, override_layer_groups=True)
    return (
        replace(resolved, spec_tokens=0)
        if phase in ("mixed", "prefill") and resolved.spec_tokens != 0
        else resolved
    )


def _phase_map_token_grid(phase: Phase) -> tuple[int, ...]:
    """Return the 2D phase-map token grid axis matching `phase`."""
    return (
        PHASE_PREFILL_TOKEN_GRID
        if phase == "prefill"
        else (PHASE_MIXED_TOKEN_GRID if phase == "mixed" else PHASE_TOKEN_GRID)
    )


def _phase_map_cell_workload(
    phase_ref: WorkloadSpec, ctx: int, tok: int, eff_pcp: int
) -> WorkloadSpec:
    """Build the `WorkloadSpec` for one `(context_tokens, token_count)` grid cell."""
    phase, dp = phase_ref.phase, max(1, phase_ref.dp)
    if phase == "prefill":
        batch, chunk, isl, spec = dp, tok * eff_pcp, max(tok * eff_pcp, ctx), 0
    elif phase == "verify":
        spec = max(1, phase_ref.spec_tokens)
        batch, isl, chunk = (
            max(1, (tok + spec) // (spec + 1)) * dp,
            min(DEFAULT_PREFILL_ISL, ctx),
            0,
        )
    elif phase == "mixed":
        spec = max(0, phase_ref.spec_tokens)
        per_req = spec + 1 if spec > 0 else 1
        d_seqs = max(1, (max(1, tok // 2) + per_req - 1) // per_req)
        batch, chunk = d_seqs * dp, max(1, tok - d_seqs * per_req) * eff_pcp
        isl = max(DEFAULT_PREFILL_ISL, ctx, chunk)
    else:
        batch, isl, chunk, spec = tok * dp, min(DEFAULT_PREFILL_ISL, ctx), 0, 0
    return replace(
        phase_ref,
        batch=batch,
        isl=isl,
        context=max(ctx, chunk),
        chunk_size=chunk,
        spec_tokens=spec,
    )


def build_phase_map_payload(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    sweep: AdvisorSweepReport,
    *,
    options: PhaseMapOptions | None = None,
) -> dict[str, object]:
    """Evaluate the 2D (tokens x context) winning-scope grid and schedule."""
    opts = options or PhaseMapOptions()
    phase = opts.phase
    phase_ref = replace(
        opts.base_workload or sweep_reference_workload(sweep, phase=phase), phase=phase
    )
    # Fail closed once on globally invalid configs before cell-level grid errors.
    validate_advise_inputs(
        profile,
        replace(
            phase_ref,
            batch=max(1, phase_ref.dp),
            isl=max(PHASE_CONTEXT_GRID),
            context=max(PHASE_CONTEXT_GRID),
            chunk_size=0,
            prefix_hit_rate=0.0,
            spec_tokens=(
                max(1, phase_ref.spec_tokens)
                if phase_ref.phase == "verify"
                else phase_ref.spec_tokens
            ),
        ),
        chip_spec,
    )
    eff_pcp, token_grid = effective_pcp(phase_ref), _phase_map_token_grid(phase)
    cells: list[dict[str, object]] = []
    for ctx in PHASE_CONTEXT_GRID:
        for tok in token_grid:
            cw = _phase_map_cell_workload(phase_ref, ctx, tok, eff_pcp)
            c_meas = measurements_for_workload(
                opts.measurements,
                cw,
                require_source_dims=True,
                profile=profile,
                chip_name=chip_spec.name,
                model_canonicalizer=canonicalize_model_name,
            )
            try:
                rep = advise(profile, cw, chip_spec, measurements=c_meas)
            except errors.MegakernelConfigError as exc:
                cells.append(
                    {
                        "tokens": tok,
                        "context": ctx,
                        "effective_context": cw.context,
                        "active_tokens": compute_step_token_counts(cw, eff_pcp)[-1],
                        "batch": cw.batch,
                        "isl": cw.isl,
                        "chunk_size": cw.chunk_size,
                        "spec_tokens": cw.spec_tokens,
                        "recommended_scope": "invalid",
                        "core_ready_scope": "per_op",
                        "core_support": "baseline",
                        "core_blockers": [],
                        "hbm_fits": False,
                        "valid": False,
                        "error": str(exc),
                        "verdict": f"invalid_config({exc})",
                    }
                )
                continue
            cells.append(
                {
                    "tokens": tok,
                    "context": ctx,
                    "effective_context": cw.context,
                    "active_tokens": rep.active_tokens,
                    "batch": cw.batch,
                    "isl": cw.isl,
                    "chunk_size": cw.chunk_size,
                    "spec_tokens": cw.spec_tokens,
                    "recommended_scope": rep.recommended_scope,
                    "core_ready_scope": rep.core_ready_scope,
                    "core_support": rep.core_support,
                    "core_blockers": list(rep.core_blockers),
                    "hbm_fits": rep.hbm_fits,
                    "valid": True,
                    "error": None,
                    "verdict": rep.verdict,
                }
            )
    payload: dict[str, object] = {
        "phase": phase,
        "token_grid": list(token_grid),
        "context_grid": list(PHASE_CONTEXT_GRID),
        "cells": cells,
    }
    if opts.include_bucket_schedule:
        payload["bucket_schedule"] = build_bucket_schedule(sweep).to_dict()
    return payload

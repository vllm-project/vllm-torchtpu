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

from dataclasses import asdict, dataclass, replace
from math import ceil, gcd
from typing import TYPE_CHECKING, Literal, get_args

from vllm_torchtpu.megakernel.core import errors

from .chips import ChipSpec, resolve_chip_spec
from .constants import (
    CORE_LIMITS,
    DEFAULT_CHIP,
    DEFAULT_PHASE,
    DEFAULT_PREFILL_ISL,
    DEFAULT_PREFILL_OSL,
    DEFAULT_SPEC_TOKENS,
    DTYPE_BYTES,
    MAX_DCP_POWER_BITS,
    RECOMMEND_DEFAULT_BATCH,
    RECOMMEND_HIGH_BATCH,
    RECOMMEND_HIGH_CTX,
    SATURATION_BASE_BATCH,
    SATURATION_BATCH_CAP,
    TP_CANDIDATE_DEGREES,
    TURBOQUANT_DEFAULT_PAGE_SIZE,
    ExecutionMode,
    canonical_kv_dtype,
)
from .models import (
    DEPLOYMENT_PRESETS,
    MODEL_PRESET_SOURCES,
    DeploymentPreset,
    ModelProfile,
    ParallelLayout,
    has_dsa_profile,
    indexer_record_bytes,
    resolve_model_profile,
)
from .roofline import (
    kv_bytes_per_token,
    owner_record_bytes,
)
from .specs import (
    AdvisorReport,
    AdvisorSweepReport,
    DisaggHandoffSpec,
    LayerGroupSearchReport,
    MeasurementsData,
    MoEMode,
    ParallelismRecommendation,
    Phase,
    RegimeEntry,
    ScopeEstimate,
    WorkloadSpec,
    align_batch_to_dp,
    format_measurements_source,
    load_measurements,
    measurements_for_workload,
    validate_table_overrides_tuple,
)
from .verdict import advise, search_layer_groups
from .vmem import (
    _mesh_divisibility_reasons,
    can_group_moe_in_scope,
    compute_per_token_vmem_bytes,
    default_ep_degree,
    effective_moe_mode_for_scope,
    effective_pcp,
    effective_tp,
    is_slice_topology_supported,
    max_ici_slice_cores,
    synthesize_homogeneous_owners,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from .specs import FusionScope, ScopeEstimate

__all__ = [
    "ParallelismSearchOptions",
    "RegimeSweepOptions",
    "advise_regimes",
    "recommend_parallelism",
]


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
        if self.kv_page_size is not None and (
            type(self.kv_page_size) is not int or self.kv_page_size < 1
        ):
            msg = (
                "ParallelismSearchOptions.kv_page_size must be an integer >= 1, "
                f"got {self.kv_page_size!r}"
            )
            raise errors.MegakernelConfigError(msg)

    def __post_init__(self) -> None:
        """Validate phase and axis lower bounds."""
        if self.phase not in get_args(Phase):
            msg = f"Unsupported phase {self.phase!r}; expected {get_args(Phase)}"
            raise errors.MegakernelConfigError(msg)
        if self.dcp < 0 or self.dp < 1 or self.pp < 1 or self.pcp < 1:
            msg = (
                f"Invalid search degrees: dp={self.dp}, pp={self.pp}, "
                f"dcp={self.dcp}, pcp={self.pcp}"
            )
            raise errors.MegakernelConfigError(msg)
        if self.ep is not None and self.ep < 1:
            msg = f"ep must be >= 1, got {self.ep}"
            raise errors.MegakernelConfigError(msg)
        if self.tp is not None and self.tp < 1:
            msg = f"tp must be >= 1, got {self.tp}"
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


def _reference_regime_specs() -> tuple[_RegimeSpec, ...]:
    """Return the canonical 12-regime matrix definitions."""
    high_ctx, prefill_isl = RECOMMEND_HIGH_CTX, DEFAULT_PREFILL_ISL
    grouped_moe: MoEMode = "grouped_on_chip"
    saturation_batch = SATURATION_BASE_BATCH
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
            saturation_batch,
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
            moe_mode=grouped_moe,
        ),
    )


def _saturation_batch(raw_batch: int, dp_degree: int) -> int:
    """Return largest `dp_degree` multiple within `min(raw_batch, cap)`.

    Floored at `dp_degree`; uses `cap = SATURATION_BATCH_CAP`.
    """
    return max(
        dp_degree, (min(SATURATION_BATCH_CAP, raw_batch) // dp_degree) * dp_degree
    )


def _resolve_ep(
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


def _evaluate_parallelism_candidate(
    profile: ModelProfile, chip_spec: ChipSpec, workload: WorkloadSpec
) -> tuple[ParallelismRecommendation, bool] | None:
    """Evaluate default/32K HBM fit and default-batch whole-step single-pass fit."""
    if _mesh_divisibility_reasons(profile, workload, chip_spec):
        return None
    advisor_report = advise(profile, workload, chip_spec)
    if not advisor_report.hbm_fits:
        return None
    candidate_layout = _build_parallelism_recommendation(
        workload,
        advisor_report,
        _slice_topology(chip_spec, workload, effective_pcp(workload)),
        auto_selected=True,
        source="",
    )
    high_report = advise(
        profile,
        replace(
            workload,
            batch=align_batch_to_dp(RECOMMEND_HIGH_BATCH, workload.dp),
            isl=RECOMMEND_HIGH_CTX,
            context=RECOMMEND_HIGH_CTX,
        ),
        chip_spec,
    )
    if workload.phase == "prefill":
        return candidate_layout, high_report.hbm_fits
    whole_step = next(
        scope_est
        for scope_est in advisor_report.scopes
        if scope_est.scope == "whole_step"
    )
    return candidate_layout, (high_report.hbm_fits and whole_step.num_vmem_splits == 1)


def _search_spec_tokens(search: ParallelismSearchOptions, base: WorkloadSpec) -> int:
    """Return draft tokens per request for the layout candidates of `search`."""
    if search.phase not in ("verify", "mixed"):
        return 0
    if search.phase == "mixed" and search.base_workload is not None:
        return base.spec_tokens
    return base.spec_tokens or DEFAULT_SPEC_TOKENS


def recommend_parallelism(
    profile: ModelProfile,
    chip: ChipSpec | str = DEFAULT_CHIP,
    *,
    options: ParallelismSearchOptions | None = None,
) -> ParallelismRecommendation:
    """Auto-derive the minimum balanced TPU parallelism mesh for a model and chip.

    Returns:
        Lowest-core valid `ParallelismRecommendation` fitting HBM.

    Raises:
        errors.MegakernelConfigError: If no supported topology fits in HBM.
    """
    search = options or ParallelismSearchOptions()
    chip_spec = resolve_chip_spec(chip)
    fallback: ParallelismRecommendation | None = None
    default_batch = (
        1
        if search.phase == "prefill"
        else align_batch_to_dp(RECOMMEND_DEFAULT_BATCH, search.dp)
    )
    base = search.base_workload or WorkloadSpec(phase=search.phase, batch=default_batch)
    spec_tokens = _search_spec_tokens(search, base)
    eff_pcp = effective_pcp(replace(base, phase=search.phase, pcp=search.pcp))
    if search.tp == 1 and search.dcp > 1 and eff_pcp > 1:
        msg = "tp=1 shorthand with dcp > 1 is invalid when pcp > 1"
        raise errors.MegakernelConfigError(msg)
    candidate_batch = (
        base.batch
        if base.batch_explicit
        else (
            1 if search.phase == "prefill" else align_batch_to_dp(base.batch, search.dp)
        )
    )
    tp_degrees = (search.tp,) if search.tp is not None else TP_CANDIDATE_DEGREES
    for tp_degree in tp_degrees:
        dcp_candidates = (
            (1,)
            if search.phase == "prefill"
            else (
                tuple(
                    1 << bit
                    for bit in range(MAX_DCP_POWER_BITS)
                    if (1 << bit) <= tp_degree * eff_pcp
                )
                if search.dcp == 0
                else (search.dcp,)
            )
        )
        for dcp_degree in dcp_candidates:
            eff_tp = effective_tp(
                WorkloadSpec(
                    phase=search.phase,
                    tp=tp_degree,
                    dcp=dcp_degree,
                    pcp=search.pcp,
                )
            )
            if not is_slice_topology_supported(
                eff_tp * search.dp * eff_pcp * search.pp, chip_spec
            ):
                continue
            if search.phase != "prefill" and dcp_degree > eff_tp * eff_pcp:
                continue
            ep_degree = _resolve_ep(profile, eff_tp, search.dp, eff_pcp, search.ep)
            kv_split = (
                1
                if search.phase == "prefill"
                else (dcp_degree if dcp_degree > 1 else base.kv_split)
            )
            if search.phase == "prefill" and base.kv_split > 1:
                kv_split = base.kv_split
            workload = replace(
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
                    base.kv_page_size
                    if search.kv_page_size is None
                    else search.kv_page_size
                ),
                execution=(
                    base.execution if search.execution is None else search.execution
                ),
                host_table_hbm_overrides=(
                    base.host_table_hbm_overrides
                    if search.host_table_hbm_overrides is None
                    else search.host_table_hbm_overrides
                ),
            )
            evaluated = _evaluate_parallelism_candidate(profile, chip_spec, workload)
            if evaluated is None:
                continue
            candidate_layout, meets_preferred = evaluated
            if fallback is None:
                fallback = candidate_layout
            if meets_preferred:
                return candidate_layout
    if fallback is not None:
        return fallback
    msg = (
        f"No balanced parallelism layout fits in HBM for {profile.name} "
        f"on {chip_spec.name} (dp={search.dp}, pp={search.pp})"
    )
    raise errors.MegakernelConfigError(msg)


def _layout_recommendation(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    layout: ParallelLayout,
    base: WorkloadSpec,
    source: str = "deployment preset",
    *,
    role_phase: Phase = "decode",
) -> ParallelismRecommendation:
    """Evaluate a fixed layout HBM fit at the role's reference workload."""
    eval_workload = replace(
        base.with_layout(layout),
        phase=role_phase,
        batch=align_batch_to_dp(
            1 if role_phase == "prefill" else RECOMMEND_DEFAULT_BATCH, layout.dp
        ),
    )
    base_report = advise(profile, eval_workload, chip_spec)
    effective_layout = replace(
        layout,
        execution=eval_workload.effective_execution,
        host_table_hbm_overrides=eval_workload.effective_host_table_hbm_overrides,
    )
    return _build_parallelism_recommendation(
        effective_layout,
        base_report,
        _slice_topology(chip_spec, layout, effective_pcp(eval_workload)),
        auto_selected=False,
        source=source,
    )


def _select_layouts(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    base: WorkloadSpec,
    requested: ParallelismSearchOptions,
    layout_preset: DeploymentPreset | None,
    *,
    explicit_layout: ParallelLayout | None = None,
) -> _SelectedLayouts:
    """Return decode, prefill, and saturation layouts: preset, user, or auto-pick."""
    if layout_preset is not None:
        sat_rec = (
            _layout_recommendation(profile, chip_spec, layout_preset.saturation, base)
            if layout_preset.saturation is not None
            else None
        )
        decode_rec = (
            sat_rec
            if base.objective == "throughput" and sat_rec is not None
            else _layout_recommendation(profile, chip_spec, layout_preset.decode, base)
        )
        return _SelectedLayouts(
            decode=decode_rec,
            prefill=_layout_recommendation(
                profile,
                chip_spec,
                layout_preset.prefill,
                base,
                role_phase="prefill",
            ),
            saturation=sat_rec,
        )
    if requested.tp is not None:
        requested_wl = WorkloadSpec(
            phase=requested.phase,
            tp=requested.tp,
            dcp=requested.dcp or 1,
            pcp=requested.pcp,
        )
        eff_pcp = effective_pcp(requested_wl)
        if requested.tp == 1 and (requested.dcp or 1) > 1 and eff_pcp > 1:
            msg = "tp=1 shorthand with dcp > 1 is invalid when pcp > 1"
            raise errors.MegakernelConfigError(msg)
        eff_tp = effective_tp(requested_wl)
        ep_deg = _resolve_ep(profile, eff_tp, requested.dp, eff_pcp, requested.ep)
        layout = (
            replace(
                explicit_layout,
                tp=eff_tp,
                ep=ep_deg,
                dp=requested.dp,
                pp=requested.pp,
                dcp=requested.dcp or 1,
                pcp=requested.pcp,
            )
            if explicit_layout is not None
            else ParallelLayout(
                tp=eff_tp,
                ep=ep_deg,
                dp=requested.dp,
                pp=requested.pp,
                dcp=requested.dcp or 1,
                pcp=requested.pcp,
            )
        )
        return _SelectedLayouts(
            decode=_layout_recommendation(
                profile,
                chip_spec,
                layout,
                base,
                source="",
                role_phase=base.phase,
            )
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
                kv_page_size=base.kv_page_size,
            ),
        )
    )


def _sparse_wire_payload_bytes(
    profile: ModelProfile,
    workload: WorkloadSpec,
    isl: int,
    kv_dtype: str,
    kv_bytes: float,
) -> tuple[bool, float]:
    """Compute `(replaces_dense_kv, sparse_kv_wire_bytes)` for `SparseAttnSpec`."""
    sparse_attn = profile.sparse_attn
    if sparse_attn is None:
        return False, 0.0
    kv_owners, index_owners = synthesize_homogeneous_owners(
        sparse_attn, profile, profile.num_attention_layers
    )
    kv_cache_config = (kv_dtype, kv_bytes, 1, profile.num_kv_heads, False)
    index_cache_config = (kv_dtype, kv_bytes, 1, profile.num_kv_heads, True)
    sparse_kv = 0.0
    for owner in kv_owners:
        record_tokens = max(1.0, owner.record_tokens)
        record_bytes = owner_record_bytes(owner, profile, workload, kv_cache_config)
        sparse_kv += (isl / record_tokens) * record_bytes
    for owner in index_owners:
        record_tokens = max(1.0, owner.record_tokens)
        record_bytes = owner_record_bytes(owner, profile, workload, index_cache_config)
        sparse_kv += (isl / record_tokens) * record_bytes
    window_layer_count = (
        len(sparse_attn.window_layers)
        if sparse_attn.window_layers
        else (profile.num_attention_layers if sparse_attn.has_separate_window else 0)
    )
    sparse_kv += (
        window_layer_count
        * min(isl, sparse_attn.window_tokens)
        * sparse_attn.window_bytes_per_token
    )
    sparse_kv += float(sparse_attn.kv_owner_ring_bytes_per_req)
    return bool(kv_owners or sparse_attn.has_separate_window), sparse_kv


def _disagg_wire_payload_bytes(
    profile: ModelProfile,
    isl: int,
    *,
    kv_page_size: int = TURBOQUANT_DEFAULT_PAGE_SIZE,
) -> tuple[float, float]:
    """Return `(kv_wire_bytes, state_wire_bytes)` per request for P/D handoff."""
    kv_dtype = canonical_kv_dtype(profile.kv_dtype)
    kv_bytes = DTYPE_BYTES[kv_dtype]
    state_bytes = DTYPE_BYTES[profile.state_dtype.lower()]
    workload = WorkloadSpec(kv_page_size=kv_page_size)
    _, kv_bytes_per_tok = kv_bytes_per_token(
        profile, workload, profile.num_kv_heads, kv_bytes, 1
    )
    kv_wire = profile.num_attention_layers * isl * kv_bytes_per_tok
    if has_dsa_profile(profile):
        kv_wire += (
            profile.num_indexer_layers
            * isl
            * indexer_record_bytes(profile.index_head_dim)
        )
    replaces_dense, sparse_kv_wire = _sparse_wire_payload_bytes(
        profile, workload, isl, kv_dtype, kv_bytes
    )
    if replaces_dense:
        kv_wire = sparse_kv_wire
    else:
        kv_wire += sparse_kv_wire
    z_dim = profile.linear_value_heads * profile.linear_value_dim
    qkv_linear = 2 * profile.linear_key_heads * profile.linear_key_dim + z_dim
    state_wire = (
        profile.num_linear_layers
        * (z_dim * profile.linear_key_dim + qkv_linear * profile.linear_conv_kernel)
        * state_bytes
    ) + sum(table.state_bytes_per_request for table in profile.host_tables)
    return kv_wire, state_wire


def _gbps_to_ms(total_bytes: float, bw_gbps: float) -> float:
    """Compute link transfer latency in milliseconds for `total_bytes`."""
    return round((total_bytes / max(1.0, (bw_gbps / 8.0) * 1e9)) * 1e3, 2)


def _build_disagg_handoff(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    measurements_data: MeasurementsData | None,
    isl: int = DEFAULT_PREFILL_ISL,
    *,
    kv_page_size: int = TURBOQUANT_DEFAULT_PAGE_SIZE,
) -> DisaggHandoffSpec:
    """Build per-request KV + recurrent state wire bytes and DCN transfer floor."""
    kv_wire, state_wire = _disagg_wire_payload_bytes(
        profile, isl, kv_page_size=kv_page_size
    )
    total_wire = kv_wire + state_wire
    if measurements_data is not None and measurements_data.dcn_bw_gbps is not None:
        dcn_gbps = measurements_data.dcn_bw_gbps
        dcn_bracket, dcn_prov = (dcn_gbps, dcn_gbps), "MEASURED"
    else:
        dcn_gbps = chip_spec.dcn_bw_gbps
        dcn_bracket, dcn_prov = chip_spec.dcn_bw_gbps_bracket, "ASSUMED"
    provenance: Literal["ASSUMED", "MEASURED"] = dcn_prov
    return DisaggHandoffSpec(
        isl=isl,
        kv_wire_mb=round(kv_wire / 1e6, 2),
        state_wire_mb=round(state_wire / 1e6, 2),
        total_wire_mb=round(total_wire / 1e6, 2),
        dcn_bw_gbps=dcn_gbps,
        dcn_bw_gbps_bracket=dcn_bracket,
        dcn_xfer_ms=_gbps_to_ms(total_wire, dcn_gbps),
        dcn_xfer_bracket_ms=(
            _gbps_to_ms(total_wire, dcn_bracket[1]),
            _gbps_to_ms(total_wire, dcn_bracket[0]),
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
    )
    return moved if batch is None else replace(moved, batch=batch)


def _remap_preset_regime(
    label: str,
    workload: WorkloadSpec,
    layout_preset: DeploymentPreset,
    saturation_params: tuple[int, int] | None,
) -> tuple[tuple[str, WorkloadSpec], ...]:
    """Map one reference workload onto prefill or saturation preset layouts."""
    prefill_layout = layout_preset.prefill
    saturation_layout = layout_preset.saturation
    if workload.phase == "prefill":
        return (
            (
                label,
                _apply_preset_layout(workload, prefill_layout, align_batch=True),
            ),
        )
    if saturation_layout is not None and saturation_params is not None:
        saturation_batch, saturation_spec_tokens = saturation_params
        if label.startswith("Decode Saturated"):
            entry_label = (
                f"Decode Saturated (B={saturation_batch} over "
                f"DP{saturation_layout.dp}, T=1, 32K)"
            )
            return (
                (
                    entry_label,
                    _apply_preset_layout(
                        workload, saturation_layout, batch=saturation_batch
                    ),
                ),
            )
        if label.startswith("Spec Verify High"):
            entry_label = (
                f"Spec Verify Saturated (B={saturation_batch} over "
                f"DP{saturation_layout.dp}, K={saturation_spec_tokens})"
            )
            saturated_verify = replace(
                _apply_preset_layout(
                    workload, saturation_layout, batch=saturation_batch
                ),
                phase="verify",
                spec_tokens=saturation_spec_tokens,
                moe_mode=(
                    workload.moe_mode
                    if workload.moe_mode_explicit
                    else "grouped_on_chip"
                ),
                moe_mode_explicit=True,
            )
            return ((label, workload), (entry_label, saturated_verify))
    return ((label, workload),)


def _with_preset_prefill(
    workloads: tuple[tuple[str, WorkloadSpec], ...],
    layout_preset: DeploymentPreset | None,
) -> tuple[tuple[str, WorkloadSpec], ...]:
    """Move prefill and saturated decode regimes onto preset layouts and windows."""
    if layout_preset is None:
        return workloads
    prefill_layout, saturation_layout = layout_preset.prefill, layout_preset.saturation
    decode_base = _apply_preset_layout(workloads[0][1], prefill_layout)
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
        )
        for window_tokens in layout_preset.prefill_windows
    )
    saturation_params: tuple[int, int] | None = None
    if saturation_layout is not None:
        saturation_batch = _saturation_batch(
            SATURATION_BASE_BATCH * saturation_layout.dp, saturation_layout.dp
        )
        saturation_spec_tokens = (
            saturation_layout.spec_tokens
            or layout_preset.decode.spec_tokens
            or DEFAULT_SPEC_TOKENS
        )
        saturation_params = (saturation_batch, saturation_spec_tokens)
    moved = tuple(
        entry
        for label, workload in workloads
        for entry in _remap_preset_regime(
            label, workload, layout_preset, saturation_params
        )
    )
    return moved + windows


def _build_reference_workloads(
    base: WorkloadSpec, spec_tokens: int
) -> tuple[tuple[str, WorkloadSpec], ...]:
    """Build the standard 12 reference request regimes with DP-divisible batches."""
    built: list[tuple[str, WorkloadSpec]] = []
    seen_keys: set[tuple[object, ...]] = set()
    for spec in _reference_regime_specs():
        batch_size = align_batch_to_dp(spec.raw_batch, base.dp)
        label = spec.template.format(batch=batch_size, spec=spec_tokens)
        workload = replace(
            base,
            phase=spec.phase,
            batch=batch_size,
            isl=spec.isl,
            osl=base.osl if spec.osl is None else spec.osl,
            context=base.context if spec.context is None else spec.context,
            spec_tokens=spec_tokens if spec.use_spec_tokens else base.spec_tokens,
            chunk_size=base.chunk_size if spec.chunk_size is None else spec.chunk_size,
            prefix_hit_rate=(
                base.prefix_hit_rate
                if spec.prefix_hit_rate is None
                else spec.prefix_hit_rate
            ),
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
        dedup_key = (
            workload.phase,
            workload.batch,
            workload.context,
            workload.isl,
            workload.chunk_size,
            workload.spec_tokens,
            workload.moe_mode,
        )
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        built.append((label, workload))
    return tuple(built)


def _evaluate_sweep_workloads(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    workloads: tuple[tuple[str, WorkloadSpec], ...],
    measurements_data: MeasurementsData | None,
) -> tuple[list[RegimeEntry], list[AdvisorReport]]:
    """Evaluate workloads across all regimes and assemble report entries."""
    entries: list[RegimeEntry] = []
    reports: list[AdvisorReport] = []
    for label, workload in workloads:
        advisor_report = advise(
            profile,
            workload,
            chip_spec,
            measurements=measurements_for_workload(
                measurements_data,
                workload,
                profile=profile,
                chip_name=chip_spec.name,
            ),
        )
        reports.append(advisor_report)
        recommended_scope = next(
            scope_est
            for scope_est in advisor_report.scopes
            if scope_est.scope == advisor_report.recommended_scope
        )
        sorted_overrides = (
            None
            if workload.host_table_hbm_overrides is None
            else tuple(sorted(workload.host_table_hbm_overrides))
        )
        sorted_layout_overrides = tuple(
            sorted(workload.layout_host_table_hbm_overrides)
        )
        raw_workload_dict = asdict(
            replace(
                workload,
                context=advisor_report.effective_context,
                tiles=None,
                host_table_hbm_overrides=sorted_overrides,
                layout_host_table_hbm_overrides=sorted_layout_overrides,
            )
        )
        raw_workload_dict["layer_groups"] = list(workload.layer_groups)
        raw_workload_dict["host_table_hbm_overrides"] = (
            None
            if sorted_overrides is None
            else [[name, resident] for name, resident in sorted_overrides]
        )
        raw_workload_dict["layout_host_table_hbm_overrides"] = [
            [name, resident] for name, resident in sorted_layout_overrides
        ]
        workload_dict = {
            key: raw_workload_dict[key] for key in sorted(raw_workload_dict)
        }
        entries.append(
            RegimeEntry(
                label=label,
                phase=workload.phase,
                active_tokens=advisor_report.active_tokens,
                effective_context=advisor_report.effective_context,
                step_arithmetic_intensity=advisor_report.step_arithmetic_intensity,
                max_vmem_tokens=recommended_scope.max_vmem_tokens,
                num_vmem_splits=recommended_scope.num_vmem_splits,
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
            )
        )
    return entries, reports


def _select_vmem_reference_scope(decode_report: AdvisorReport) -> ScopeEstimate:
    """Return deepest feasible scope among whole_step, layer_group, single_layer."""
    scopes = {
        scope_estimate.scope: scope_estimate for scope_estimate in decode_report.scopes
    }
    if scopes["whole_step"].feasible:
        return scopes["whole_step"]
    if scopes["layer_group"].feasible:
        return scopes["layer_group"]
    return scopes["single_layer"]


def _build_rule_two_guide(
    reference_scope: FusionScope,
    max_tokens: int,
    ridge_tokens: int,
    single_layer_max: int,
    *,
    layer_group_larger: bool,
) -> str:
    """Format Rule 2 guidance without claiming unbacked single-pass capacity."""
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
    mid_scopes = (
        "scope='single_layer'"
        if reference_scope == "layer_group"
        else "scope='single_layer' or 'layer_group'"
    )
    return (
        f"High-Batch Decode & Chunked Prefill {band}:{saturated_clause} "
        f"T > {max_tokens} exceeds the single-pass on-chip scratchpad ceiling "
        f"(max_vmem_tokens={max_tokens} {ceiling_scope_note}), requiring "
        f"multi-pass tiling with {mid_scopes}, or falling back to scope='per_op'."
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
    rule_two = _build_rule_two_guide(
        reference_scope.scope,
        max_tokens,
        ridge_tokens,
        single_layer_max,
        layer_group_larger=(
            layer_group_scope.feasible
            and layer_group_scope.max_vmem_tokens > max_tokens
        ),
    )
    ridge_intensity = decode_report.ridge_dense_flop_per_byte
    return (
        f"Small/Med Decode & Spec Verify (T <= {max_tokens} active tokens): use "
        f"scope='{reference_scope.scope}'{core_limits_note} with {low_batch_moe_hint} "
        f"to keep [T, H] in VMEM ({weight_staging_note} + "
        f"{per_token_kib:.1f} KiB/tok). "
        f"The megakernel core's default buckets stop at "
        f"{CORE_LIMITS.default_decode_bucket_top} decode rows and "
        f"{CORE_LIMITS.default_verify_bucket_top} verify rows; "
        "a larger call needs a custom bucket list.",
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
    return {
        role: ParallelLayout(
            tp=recommendation.tp,
            ep=recommendation.ep,
            dp=recommendation.dp,
            pp=recommendation.pp,
            dcp=recommendation.dcp,
            pcp=recommendation.pcp,
        ).submodule_label()
        for role, recommendation in layouts.items()
        if recommendation is not None
    }


def _resolve_requested_layout(
    sweep_options: RegimeSweepOptions, phase: Phase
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
    )


def advise_regimes(
    profile: ModelProfile | str | Mapping[str, object],
    chip: ChipSpec | str = DEFAULT_CHIP,
    *,
    options: RegimeSweepOptions | None = None,
    measurements: MeasurementsData | Mapping[str, object] | Path | str | None = None,
) -> AdvisorSweepReport:
    """Evaluate the Batch Size x Phase & Context matrix across a model's layouts.

    Returns:
        Populated `AdvisorSweepReport` covering all evaluated request regimes.
    """
    sweep_options = options or RegimeSweepOptions()
    measurements_input = (
        measurements if measurements is not None else sweep_options.measurements
    )
    base_workload = sweep_options.base_workload or WorkloadSpec()
    model_profile = resolve_model_profile(profile)
    chip_spec = resolve_chip_spec(chip)
    requested_layout = _resolve_requested_layout(sweep_options, base_workload.phase)
    if (
        requested_layout.tp == 1
        and requested_layout.dcp > 1
        and requested_layout.pcp > 1
    ):
        msg = "tp=1 shorthand with dcp > 1 cannot be combined with pcp > 1"
        raise errors.MegakernelConfigError(msg)
    explicit = sweep_options.layout is not None or (
        requested_layout != ParallelismSearchOptions(dcp=0, phase=base_workload.phase)
    )
    preset = (
        DEPLOYMENT_PRESETS.get(model_profile.name)
        if sweep_options.deployment_preset and not explicit
        else None
    )
    selected_layouts = _select_layouts(
        model_profile,
        chip_spec,
        base_workload,
        requested_layout,
        preset,
        explicit_layout=sweep_options.layout,
    )
    measurements_data = (
        load_measurements(
            measurements_input,
            chip_name=chip_spec.name,
            model_name=model_profile.name,
        )
        if measurements_input is not None
        else None
    )
    base_workload = replace(
        base_workload.with_layout(selected_layouts.decode), batch_explicit=True
    )
    spec_tokens = selected_layouts.decode.spec_tokens or DEFAULT_SPEC_TOKENS
    workloads = _with_preset_prefill(
        _build_reference_workloads(base_workload, spec_tokens), preset
    )
    entries, reports = _evaluate_sweep_workloads(
        model_profile, chip_spec, workloads, measurements_data
    )
    ref_idx = next(
        (i for i, (label, _) in enumerate(workloads) if label.startswith("Decode Med")),
        0,
    )
    decode_report = reports[ref_idx]
    ref_workload = workloads[ref_idx][1]
    reference_scope = _select_vmem_reference_scope(decode_report)
    eff_tp_ref = effective_tp(ref_workload)
    ep_dp_ref = max(1, ref_workload.ep // gcd(ref_workload.ep, eff_tp_ref))
    if model_profile.num_moe_layers <= 0 or model_profile.num_experts <= 0:
        ref_moe_mode: MoEMode | None = None
    elif not ref_workload.moe_mode_explicit and decode_report.recommended_moe_mode in (
        "grouped_on_chip",
        "masked_on_chip",
    ):
        ref_moe_mode = (
            "grouped_on_chip"
            if decode_report.recommended_moe_mode == "grouped_on_chip"
            else "masked_on_chip"
        )
    else:
        ref_moe_mode = effective_moe_mode_for_scope(
            reference_scope.scope,
            ref_workload,
            eff_tp_ref,
            ep_dp_ref,
            max_ici_slice_cores(chip_spec),
        )
    vmem_parts = compute_per_token_vmem_bytes(
        model_profile, ref_workload, moe_mode_override=ref_moe_mode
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
    )


def _build_model_sources(profile: ModelProfile) -> dict[str, str]:
    """Extract provenance sources for model architecture facts."""
    base_source = MODEL_PRESET_SOURCES.get(
        profile.name, f"Model config: {profile.name}"
    )
    dtype_source = profile.dtype_source or "preset"
    act_clause = f", act={profile.act_dtype}" if profile.act_dtype else ""
    expert_act_clause = (
        f", expert_act={profile.expert_act_dtype}" if profile.expert_act_dtype else ""
    )
    state_clause = (
        f", state={profile.state_dtype}" if profile.num_linear_layers > 0 else ""
    )
    block_clause = (
        f", block_k={profile.weight_block_k}" if profile.weight_block_k > 0 else ""
    )
    expert_block_clause = (
        f", expert_block_k={profile.expert_weight_block_k}"
        if profile.expert_weight_block_k is not None
        and profile.expert_weight_block_k > 0
        else ""
    )
    source_tag = (
        f"[source: {dtype_source} - WARNING: no quantization_config block; "
        "using default dtype]"
        if dtype_source.startswith("default")
        else f"(source: {dtype_source})"
    )
    dtype_summary = (
        f"weight={profile.weight_dtype}, expert={profile.expert_dtype}"
        f"{act_clause}{expert_act_clause}, kv={profile.kv_dtype}{state_clause}"
        f"{block_clause}{expert_block_clause} {source_tag}"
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
            phase="decode",
            batch=align_batch_to_dp(max(1, base_workload.batch), decode_layout.dp),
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
        ),
    )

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
"""Thin Python-backed HTML shell and seed builder for the Fusion Workbench."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from vllm_torchtpu.megakernel.core import errors

from .assets import load_report_css, load_workbench_css, load_workbench_js
from .constants import (
    BYTES_PER_MIB,
    DEFAULT_DECODE_OSL,
    DEFAULT_PHASE,
    DEFAULT_PREFILL_ISL,
    DEFAULT_PREFILL_OSL,
    DEFAULT_SPEC_TOKENS,
    MIN_VMEM_MIB,
    RECOMMEND_DEFAULT_BATCH,
    TP_CANDIDATE_DEGREES,
    TURBOQUANT_DEFAULT_PAGE_SIZE,
    TURBOQUANT_SUPPORTED_PAGE_SIZES,
    ExecutionMode,
)
from .models import DEPLOYMENT_PRESETS
from .report import build_bucket_schedule, render_advisor_html
from .specs import (
    ALLOWED_WORKLOAD_MAPPING_KEYS,
    EfficiencySpec,
    Phase,
    WorkloadSpec,
    as_mapping,
    as_scalar_number,
    as_sequence,
    format_measurements_source,
    measurements_for_workload,
    workload_spec_from_mapping,
    workload_spec_from_serialized,
)
from .text_format import (
    escape_html,
    find_reference_regime,
    format_step_floor_suffix,
)
from .verdict import ROUND_US_DECIMALS, advise
from .vmem import effective_pcp

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .chips import ChipSpec
    from .models import ModelProfile
    from .specs import (
        AdvisorReport,
        AdvisorSweepReport,
        FusionScope,
        HostTableBreakSpec,
        MeasurementsData,
        ScopeEstimate,
    )

__all__ = [
    "MIN_MIXED_PHASE_TOKENS",
    "PHASE_CONTEXT_GRID",
    "PHASE_MIXED_TOKEN_GRID",
    "PHASE_PREFILL_TOKEN_GRID",
    "PHASE_TOKEN_GRID",
    "WORKBENCH_PHASE_DEFAULTS",
    "PhaseMapOptions",
    "WaterfallBars",
    "build_phase_map_payload",
    "build_workbench_seed",
    "compute_waterfall_bars",
    "evaluate_workbench_payload",
    "extract_advisor_body_html",
    "render_workbench_html",
    "sweep_reference_workload",
    "write_workbench_html",
]

WorkbenchMode = Literal["live", "static"]
VMEM_SLIDER_STEP_MIB = 0.5
MIN_MIXED_PHASE_TOKENS = 2
PHASE_TOKEN_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
PHASE_MIXED_TOKEN_GRID: tuple[int, ...] = tuple(
    tok for tok in PHASE_TOKEN_GRID if tok >= MIN_MIXED_PHASE_TOKENS
)
PHASE_PREFILL_TOKEN_GRID: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384)
PHASE_CONTEXT_GRID: tuple[int, ...] = (1024, 4096, 16384, 65536, 262144)
WORKBENCH_PHASE_DEFAULTS: dict[str, dict[str, int]] = {
    "decode": {
        "batch": RECOMMEND_DEFAULT_BATCH,
        "seq_tokens": 1,
        "min_seq_tokens": 1,
        "isl": DEFAULT_PREFILL_ISL,
        "osl": DEFAULT_DECODE_OSL,
        "spec_tokens": 0,
    },
    "verify": {
        "batch": RECOMMEND_DEFAULT_BATCH,
        "seq_tokens": DEFAULT_SPEC_TOKENS + 1,
        "min_seq_tokens": 2,
        "isl": DEFAULT_PREFILL_ISL,
        "osl": DEFAULT_DECODE_OSL,
        "spec_tokens": DEFAULT_SPEC_TOKENS,
    },
    "prefill": {
        "batch": 1,
        "seq_tokens": 2048,
        "min_seq_tokens": 1,
        "isl": 2048,
        "osl": DEFAULT_PREFILL_OSL,
        "spec_tokens": 0,
    },
    "mixed": {
        "batch": RECOMMEND_DEFAULT_BATCH,
        "seq_tokens": 256,
        "min_seq_tokens": 1,
        "isl": DEFAULT_PREFILL_ISL,
        "osl": DEFAULT_DECODE_OSL,
        "spec_tokens": 0,
    },
}


@dataclass(frozen=True)
class PhaseMapOptions:
    """Optional overrides for 2D phase-map evaluation."""

    phase: Phase = DEFAULT_PHASE
    base_workload: WorkloadSpec | None = None
    measurements: MeasurementsData | None = None
    include_bucket_schedule: bool = True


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


def _range_knob(
    key: str, title: str, init_label: str, bounds: tuple[float, float, float, float]
) -> str:
    """Render one range slider control row bound to `wbOnControl()`."""
    low, high, step, initial = bounds
    return (
        f'<div class="wb-knob-row"><div class="wb-knob-head"><span>{title}</span>'
        f'<span class="tabular" id="lbl-{key}">{init_label}</span></div>'
        f'<input id="ctl-{key}" type="range" min="{low}" max="{high}" '
        f'step="{step}" value="{initial}" oninput="wbOnControl()"/></div>'
    )


def _select_knob(
    key: str,
    title: str,
    init_label: str,
    options: tuple[tuple[str, str], ...],
    *,
    onchange: str = "wbOnControl()",
) -> str:
    """Render one select dropdown control row bound to `onchange`."""
    options_html = "".join(
        f'<option value="{option_value}">{option_label}</option>'
        for option_value, option_label in options
    )
    return (
        f'<div class="wb-knob-row"><div class="wb-knob-head"><span>{title}</span>'
        f'<span class="tabular" id="lbl-{key}">{init_label}</span></div>'
        f'<select id="ctl-{key}" onchange="{onchange}">{options_html}</select></div>'
    )


def _find_scope_estimate(
    report: AdvisorReport, scope_name: FusionScope
) -> ScopeEstimate:
    """Return the `ScopeEstimate` matching `scope_name`, failing closed if absent."""
    for scope_est in report.scopes:
        if scope_est.scope == scope_name:
            return scope_est
    msg = f"Scope {scope_name!r} missing from AdvisorReport.scopes"
    raise errors.MegakernelConfigError(msg)


def _layout_pp(layout: str) -> int:
    """Return pipeline-parallel stage count parsed from `layout`, defaulting to 1."""
    match = re.search(r"\bPP(\d+)\b", layout)
    return int(match.group(1)) if match is not None else 1


def compute_waterfall_bars(
    report: AdvisorReport,
    baseline_report: AdvisorReport | None = None,
) -> WaterfallBars:
    """Compute 5-bar signed attribution deltas matching the UI waterfall.

    Compares `report.recommended_scope` against `per_op` within `report`, or
    against `baseline_report.recommended_scope` when comparing two runs.
    """
    if baseline_report is not None:
        target_unit = (report.step_floor_kind, _layout_pp(report.layout))
        baseline_unit = (
            baseline_report.step_floor_kind,
            _layout_pp(baseline_report.layout),
        )
        if target_unit != baseline_unit:
            msg = (
                "Cannot compare reports with incompatible step-floor units: "
                f"{target_unit!r} vs {baseline_unit!r}"
            )
            raise errors.MegakernelConfigError(msg)
    target_est = _find_scope_estimate(report, report.recommended_scope)
    baseline_est = (
        _find_scope_estimate(report, "per_op")
        if baseline_report is None
        else _find_scope_estimate(baseline_report, baseline_report.recommended_scope)
    )
    compute_delta = round(
        target_est.compute_us - baseline_est.compute_us, ROUND_US_DECIMALS
    )
    hbm_delta = round(target_est.hbm_us - baseline_est.hbm_us, ROUND_US_DECIMALS)
    comm_delta = round(target_est.comm_us - baseline_est.comm_us, ROUND_US_DECIMALS)
    host_head_delta = round(
        (target_est.launch_us + target_est.fill_drain_us + target_est.host_head_us)
        - (
            baseline_est.launch_us
            + baseline_est.fill_drain_us
            + baseline_est.host_head_us
        ),
        ROUND_US_DECIMALS,
    )
    net_delta = round(
        target_est.step_bound_us - baseline_est.step_bound_us, ROUND_US_DECIMALS
    )
    raw_sum = compute_delta + hbm_delta + comm_delta + host_head_delta
    overlap_delta = round(net_delta - raw_sum, ROUND_US_DECIMALS)
    return WaterfallBars(
        target_scope=target_est.scope,
        baseline_scope=baseline_est.scope,
        compute_delta=compute_delta,
        hbm_delta=hbm_delta,
        comm_delta=comm_delta,
        host_head_delta=host_head_delta,
        overlap_delta=overlap_delta,
        net_delta=net_delta,
    )


def evaluate_workbench_payload(
    profile: ModelProfile,
    workload: WorkloadSpec | Mapping[str, object],
    chip_spec: ChipSpec,
    *,
    measurements: MeasurementsData | None = None,
) -> dict[str, object]:
    """Evaluate `advise()` in Python and return serialized report and waterfall."""
    workload_map = as_mapping(workload)
    if workload_map is not None:
        resolved_workload = workload_spec_from_mapping(workload_map)
    elif type(workload) is WorkloadSpec:
        resolved_workload = workload
    else:
        msg = f"Expected WorkloadSpec or Mapping, got {type(workload).__name__}"
        raise TypeError(msg)
    scoped_measurements = measurements_for_workload(
        measurements,
        resolved_workload,
        require_source_dims=True,
        profile=profile,
        chip_name=chip_spec.name,
    )
    report = advise(
        profile, resolved_workload, chip_spec, measurements=scoped_measurements
    )
    waterfall = compute_waterfall_bars(report)
    return {
        "report": report.to_dict(),
        "waterfall": asdict(waterfall),
    }


def sweep_reference_workload(
    sweep: AdvisorSweepReport, *, phase: Phase = DEFAULT_PHASE
) -> WorkloadSpec:
    """Derive a default workload preserving sweep tuning flags and phase mesh."""
    ref_entry = find_reference_regime(sweep.regimes)
    ref_spec = (
        workload_spec_from_serialized(ref_entry.workload)
        if ref_entry is not None
        else WorkloadSpec(phase=phase, vmem_budget_mib=sweep.vmem_budget_mib)
    )
    layout = (
        sweep.prefill_parallelism
        if phase == "prefill" and sweep.prefill_parallelism is not None
        else sweep.parallelism
    )
    dp_size = max(1, layout.dp)
    default_batch = 1 if phase == "prefill" else RECOMMEND_DEFAULT_BATCH
    aligned_batch = ((default_batch + dp_size - 1) // dp_size) * dp_size
    if phase in ("mixed", "prefill"):
        resolved_spec_tokens = 0
    elif phase == "verify":
        resolved_spec_tokens = 0
        verify_entry = next(
            (entry for entry in sweep.regimes if entry.phase == "verify"), None
        )
        if verify_entry is not None:
            resolved_spec_tokens = workload_spec_from_serialized(
                verify_entry.workload
            ).spec_tokens
        if resolved_spec_tokens <= 0 and ref_spec.spec_tokens > 0:
            resolved_spec_tokens = ref_spec.spec_tokens
        if (
            resolved_spec_tokens <= 0
            and sweep.parallelism.source == "deployment preset"
        ):
            preset = DEPLOYMENT_PRESETS.get(sweep.model)
            if preset is not None and preset.decode.spec_tokens > 0:
                resolved_spec_tokens = preset.decode.spec_tokens
        if resolved_spec_tokens <= 0:
            resolved_spec_tokens = DEFAULT_SPEC_TOKENS
    else:
        resolved_spec_tokens = ref_spec.spec_tokens
    resolved = replace(
        ref_spec,
        phase=phase,
        batch=aligned_batch,
        isl=DEFAULT_PREFILL_ISL,
        osl=DEFAULT_PREFILL_OSL if phase == "prefill" else DEFAULT_DECODE_OSL,
        context=0,
        chunk_size=0,
        spec_tokens=resolved_spec_tokens,
        batch_explicit=phase != "prefill",
    ).with_layout(layout, override_layer_groups=True)
    if phase in ("mixed", "prefill") and resolved.spec_tokens != 0:
        return replace(resolved, spec_tokens=0)
    return resolved


def build_phase_map_payload(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    sweep: AdvisorSweepReport,
    *,
    options: PhaseMapOptions | None = None,
) -> dict[str, object]:
    """Evaluate the 2D (tokens x context) winning-scope grid and schedule."""
    map_options = options or PhaseMapOptions()
    phase = map_options.phase
    reference_workload = map_options.base_workload or sweep_reference_workload(
        sweep, phase=phase
    )
    dp_size = max(1, reference_workload.dp)
    eff_pcp = effective_pcp(replace(reference_workload, phase=phase))
    if phase == "prefill":
        token_grid = PHASE_PREFILL_TOKEN_GRID
    elif phase == "mixed":
        token_grid = PHASE_MIXED_TOKEN_GRID
    else:
        token_grid = PHASE_TOKEN_GRID
    cells: list[dict[str, object]] = []
    for context_tokens in PHASE_CONTEXT_GRID:
        for token_count in token_grid:
            if phase == "prefill":
                cell_batch = dp_size
                cell_chunk = token_count * eff_pcp
                cell_isl = max(cell_chunk, context_tokens)
                cell_spec = 0
            elif phase == "verify":
                cell_spec = max(1, reference_workload.spec_tokens)
                group_width = cell_spec + 1
                seqs_per_dp = max(1, (token_count + group_width - 1) // group_width)
                cell_batch = seqs_per_dp * dp_size
                cell_isl = DEFAULT_PREFILL_ISL
                cell_chunk = 0
            elif phase == "mixed":
                cell_spec = max(0, reference_workload.spec_tokens)
                decode_per_req = cell_spec + 1 if cell_spec > 0 else 1
                decode_seqs_per_dp = max(
                    1,
                    (max(1, token_count // 2) + decode_per_req - 1) // decode_per_req,
                )
                cell_batch = decode_seqs_per_dp * dp_size
                cell_chunk = (
                    max(1, token_count - decode_seqs_per_dp * decode_per_req) * eff_pcp
                )
                cell_isl = max(DEFAULT_PREFILL_ISL, context_tokens, cell_chunk)
            else:
                cell_batch = token_count * dp_size
                cell_isl = DEFAULT_PREFILL_ISL
                cell_chunk = 0
                cell_spec = 0
            cell_context = max(context_tokens, cell_chunk)
            cell_workload = replace(
                reference_workload,
                phase=phase,
                batch=cell_batch,
                isl=cell_isl,
                context=cell_context,
                chunk_size=cell_chunk,
                spec_tokens=cell_spec,
            )
            cell_measurements = measurements_for_workload(
                map_options.measurements,
                cell_workload,
                require_source_dims=True,
                profile=profile,
                chip_name=chip_spec.name,
            )
            report = advise(
                profile,
                cell_workload,
                chip_spec,
                measurements=cell_measurements,
            )
            cells.append(
                {
                    "tokens": token_count,
                    "context": context_tokens,
                    "effective_context": cell_context,
                    "active_tokens": report.active_tokens,
                    "batch": cell_batch,
                    "isl": cell_isl,
                    "chunk_size": cell_chunk,
                    "spec_tokens": cell_spec,
                    "recommended_scope": report.recommended_scope,
                    "core_ready_scope": report.core_ready_scope,
                    "core_support": report.core_support,
                    "core_blockers": list(report.core_blockers),
                    "hbm_fits": report.hbm_fits,
                    "verdict": report.verdict,
                }
            )
    payload: dict[str, object] = {
        "phase": phase,
        "token_grid": list(token_grid),
        "context_grid": list(PHASE_CONTEXT_GRID),
        "cells": cells,
    }
    if map_options.include_bucket_schedule:
        payload["bucket_schedule"] = build_bucket_schedule(sweep).to_dict()
    return payload


def _calibrated_source_label(
    measurements: MeasurementsData | None,
) -> str | None:
    """Return formatted trace calibration label, or `None` for priors."""
    if measurements is None or measurements.source_kind == "architectural_prior":
        return None
    label = format_measurements_source(measurements)
    return label or None


def _build_regime_evals(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    sweep: AdvisorSweepReport,
    measurements: MeasurementsData | None = None,
) -> list[dict[str, object]]:
    """Evaluate all regimes in `sweep` for workbench serialization."""
    return [
        evaluate_workbench_payload(
            profile, entry.workload, chip_spec, measurements=measurements
        )
        for entry in sweep.regimes
    ]


def build_workbench_seed(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    sweep: AdvisorSweepReport,
    *,
    mode: WorkbenchMode = "static",
    measurements: MeasurementsData | None = None,
) -> dict[str, object]:
    """Assemble serialized JSON seed embedded inside `advisor-data`."""
    parallelism = sweep.parallelism
    regime_evals = _build_regime_evals(profile, chip_spec, sweep, measurements)
    if regime_evals:
        default_eval = regime_evals[0]
    else:
        fallback_workload = sweep_reference_workload(sweep, phase=DEFAULT_PHASE)
        default_eval = evaluate_workbench_payload(
            profile, fallback_workload, chip_spec, measurements=measurements
        )
    phase_map = build_phase_map_payload(
        profile,
        chip_spec,
        sweep,
        options=PhaseMapOptions(
            measurements=measurements, include_bucket_schedule=False
        ),
    )
    return {
        "mode": mode,
        "model": sweep.model,
        "chip": sweep.chip,
        "layout": parallelism.label(),
        "layout_axes": {
            "tp": parallelism.tp,
            "ep": parallelism.ep,
            "dp": parallelism.dp,
            "pp": parallelism.pp,
            "dcp": parallelism.dcp,
            "pcp": parallelism.pcp,
            "execution": parallelism.execution,
            "host_table_hbm_overrides": dict(
                sorted(parallelism.host_table_hbm_overrides)
            ),
        },
        "host_tables": [
            {"name": tbl.name, "hbm_resident": tbl.hbm_resident}
            for tbl in profile.host_tables
        ],
        "kv_page_sizes": list(TURBOQUANT_SUPPORTED_PAGE_SIZES),
        "default_kv_page_size": TURBOQUANT_DEFAULT_PAGE_SIZE,
        "execution_modes": list(get_args(ExecutionMode)),
        "vmem_budget_mib": sweep.vmem_budget_mib,
        "measurements_source": _calibrated_source_label(measurements),
        "default_efficiency": asdict(EfficiencySpec()),
        "workload_defaults": asdict(WorkloadSpec()),
        "workload_fields": sorted(ALLOWED_WORKLOAD_MAPPING_KEYS),
        "phase_defaults": WORKBENCH_PHASE_DEFAULTS,
        "phase_layouts": {
            "decode": asdict(parallelism),
            "prefill": asdict(sweep.prefill_parallelism or parallelism),
        },
        "regimes": [entry.to_dict() for entry in sweep.regimes],
        "regime_evals": regime_evals,
        "default_eval": default_eval,
        "phase_map": phase_map,
        "bucket_schedule": build_bucket_schedule(sweep).to_dict(),
    }


def _render_host_table_controls(
    host_tables: Sequence[HostTableBreakSpec],
) -> str:
    """Render per-table HBM residency override dropdown controls."""
    if not host_tables:
        return ""
    rows: list[str] = []
    for table in host_tables:
        t_esc = escape_html(table.name)
        default_place = "hbm" if table.hbm_resident else "cpu"
        rows.append(
            f'<div class="wb-knob-row"><div class="wb-knob-head">'
            f"<span>{t_esc}</span>"
            f'<span class="tabular" data-host-table-lbl="{t_esc}">'
            f"default ({default_place})</span></div>"
            f'<select id="ctl-host-table-{t_esc}" data-host-table="{t_esc}" '
            'class="wb-host-table-sel" onchange="wbOnControl()">'
            f'<option value="">default ({default_place})</option>'
            '<option value="true">hbm</option>'
            '<option value="false">cpu</option>'
            "</select></div>"
        )
    return (
        '<details class="wb-eta-details" open><summary>Host Tables (HBM)</summary>'
        f"{''.join(rows)}</details>"
    )


def _render_sidebar_controls(
    sweep: AdvisorSweepReport,
    vmem_max_mib: float,
    *,
    calibrated_source: str | None = None,
    host_tables: Sequence[HostTableBreakSpec] = (),
) -> str:
    """Render sidebar scratchpad, efficiency, workload, mesh, and upload controls."""
    mesh_options = tuple((str(val), str(val)) for val in TP_CANDIDATE_DEGREES)
    mesh_grid = "".join(
        _select_knob(axis_name, axis_name.upper(), "1", mesh_options)
        for axis_name in ("tp", "ep", "dp", "pp", "dcp", "pcp")
    )
    kv_page_options = tuple(
        (str(sz), f"{sz} tok") for sz in TURBOQUANT_SUPPORTED_PAGE_SIZES
    )
    default_efficiency = EfficiencySpec()
    eta_rows = "".join(
        _range_knob(
            knob_key,
            knob_label,
            f"{initial_value:.2f}",
            (0.10, 1.0, 0.02, initial_value),
        )
        for knob_key, knob_label, initial_value in (
            ("eta-dense", "Dense eta", default_efficiency.eta_dense),
            ("eta-moe", "MoE eta", default_efficiency.eta_moe_grouped),
            ("eta-hbm", "HBM eta", default_efficiency.eta_hbm),
            ("eta-ici", "ICI eta", default_efficiency.eta_ici),
        )
    )
    hardware_knobs_html = (
        '<div class="wb-knob-head"><span>Dispatch Regime</span>'
        '<span class="tabular" id="lbl-dispatch-regime">auto</span></div>'
        '<div class="wb-dr-group">'
        '<button class="wb-mini-btn active-a" type="button" data-regime="auto" '
        "onclick=\"wbSetDispatchRegime('auto')\">Auto</button>"
        '<button class="wb-mini-btn" type="button" data-regime="zero_floor" '
        "onclick=\"wbSetDispatchRegime('zero_floor')\">Zero-Gap</button>"
        '<button class="wb-mini-btn" type="button" '
        'data-regime="compiled_xla" '
        "onclick=\"wbSetDispatchRegime('compiled_xla')\">Compiled XLA</button>"
        '<button class="wb-mini-btn" type="button" data-regime="unfused_eager" '
        "onclick=\"wbSetDispatchRegime('unfused_eager')\">Exposed</button></div>"
        + _range_knob(
            "vmem",
            "Scratchpad Budget",
            f"{sweep.vmem_budget_mib:.1f} MiB",
            (
                float(MIN_VMEM_MIB),
                vmem_max_mib,
                VMEM_SLIDER_STEP_MIB,
                sweep.vmem_budget_mib,
            ),
        )
        + '<div class="wb-knob-pair">'
        + _select_knob(
            "dma",
            "DMA Buffers",
            "2 buffers",
            (("2", "2 buffers"), ("3", "3 buffers")),
        )
        + _select_knob("alias", "Scratch Alias", "on", (("1", "on"), ("0", "off")))
        + "</div>"
        + '<div class="wb-knob-pair">'
        + _select_knob(
            "execution",
            "Execution Mode",
            "auto",
            (("", "auto (layout)"), ("full", "full"), ("ced", "ced")),
        )
        + _select_knob(
            "kv-page-size",
            "KV Page Size",
            f"{TURBOQUANT_DEFAULT_PAGE_SIZE} tok",
            kv_page_options,
        )
        + "</div>"
        + _render_host_table_controls(host_tables)
        + f'<details class="wb-eta-details"><summary>Efficiency (&eta;)</summary>'
        f"{eta_rows}</details>"
    )
    workload_knobs_html = (
        _select_knob(
            "phase",
            "Phase",
            DEFAULT_PHASE,
            (
                ("decode", "decode"),
                ("verify", "verify"),
                ("prefill", "prefill"),
                ("mixed", "mixed"),
            ),
            onchange="wbOnPhaseChange()",
        )
        + _range_knob(
            "batch",
            "Decoding Seqs (B)",
            str(RECOMMEND_DEFAULT_BATCH),
            (1, 1024, 1, RECOMMEND_DEFAULT_BATCH),
        )
        + '<details class="wb-eta-details"><summary>Little\'s Law</summary>'
        '<div class="wb-knob-pair">'
        '<input id="ctl-out-tps" type="number" min="0.1" step="1" '
        'placeholder="Out tok/s"/>'
        '<input id="ctl-mean-tpot" type="number" min="0.1" step="0.1" '
        'placeholder="TPOT ms"/></div>'
        '<button class="wb-mini-btn" type="button" '
        'onclick="wbApplyLittlesLaw()">Apply</button></details>'
        + _range_knob("seq-tokens", "Tokens/Seq", "1", (1, 16384, 1, 1))
        + _range_knob("context", "Context (S)", "4K", (512, 1048576, 1, 4096))
        + '<details class="wb-eta-details"><summary>6-Axis Mesh</summary>'
        f'<div class="wb-mesh-grid">{mesh_grid}</div></details>'
    )
    cal_status_html = (
        f"Status: calibrated ({escape_html(calibrated_source)})"
        if calibrated_source
        else "Status: hardware priors"
    )
    return (
        '<div class="wb-sec-title">2. Scratchpad &amp; Runtime Priors</div>'
        f'<div class="wb-knob-group">{hardware_knobs_html}</div>'
        '<div class="wb-sec-title">3. Workload &amp; Mesh</div>'
        f'<div class="wb-knob-group">{workload_knobs_html}</div>'
        '<div class="wb-sec-title">4. Trace Calibration (.xplane.pb / .json)</div>'
        '<div class="wb-knob-group" id="wb-cal-dropzone" '
        'ondragover="event.preventDefault()" ondrop="wbOnDropCalibration(event)">'
        '<input id="cal-file-input" type="file" accept=".json,.gz,.pb" '
        'onchange="wbOnPickCalibration(event)"/>'
        f'<div id="wb-cal-status" class="wb-sub">{cal_status_html}</div></div>'
    )


def _initial_shell_fields(
    init_report: Mapping[str, object] | None,
) -> tuple[dict[str, str], str, str]:
    """Build initial top-bar KPIs, pill text, and summary HTML from `init_report`."""
    if init_report is None:
        empty_kpis = {
            "scope": "-",
            "core": "-",
            "floor": "-",
            "tmax": "-",
            "tps": "-",
            "bind": "-",
        }
        return empty_kpis, "-", "-"
    rec_scope = str(init_report.get("recommended_scope") or "-")
    verdict_text = str(init_report.get("verdict") or "")
    pill_text = (
        "INVALID CONFIG"
        if verdict_text.startswith("invalid_config(")
        else escape_html(rec_scope.upper())
    )
    scope_dicts = [
        item
        for raw in (as_sequence(init_report.get("scopes")) or ())
        if (item := as_mapping(raw)) is not None
    ]
    rec_dict = next(
        (item for item in scope_dicts if item.get("scope") == rec_scope),
        scope_dicts[0] if scope_dicts else None,
    )
    floor_val = (
        as_scalar_number(rec_dict.get("step_bound_us"))
        if rec_dict is not None
        else as_scalar_number(init_report.get("step_bound_us"))
    )
    tmax_val = (
        as_scalar_number(rec_dict.get("max_vmem_tokens"))
        if rec_dict is not None
        else as_scalar_number(init_report.get("max_vmem_tokens"))
    )
    metrics_map = as_mapping(init_report.get("metrics")) or {}
    step_floor_map = as_mapping(metrics_map.get("step_floor_us"))
    step_floor_val = (
        as_scalar_number(step_floor_map.get("value"))
        if step_floor_map is not None
        else None
    )
    step_floor_kind = str(init_report.get("step_floor_kind") or "single")
    floor_suffix = (
        format_step_floor_suffix(step_floor_kind)
        if floor_val is not None
        and step_floor_val is not None
        and step_floor_val > floor_val + 0.01
        else ""
    )
    floor_label = f"{floor_val:.1f} us{floor_suffix}" if floor_val is not None else "-"
    tps_map = as_mapping(metrics_map.get("throughput_tok_s_per_chip"))
    tps_val = as_scalar_number(tps_map.get("value")) if tps_map is not None else None
    bind_raw = init_report.get("binding_unit") or (
        rec_dict.get("binding_unit") if rec_dict is not None else ""
    )
    core_support = str(
        init_report.get("core_support")
        or (rec_dict.get("support") if rec_dict is not None else "")
        or "baseline"
    )
    core_ready_scope = str(init_report.get("core_ready_scope") or "per_op")
    blocker_items = [
        str(item)
        for item in (as_sequence(init_report.get("core_blockers")) or ())
        if str(item)
    ]
    blk_html = (
        f" &middot; Blocked: <code>{escape_html(', '.join(blocker_items))}</code>"
        if blocker_items
        else ""
    )
    init_summary = (
        f"Core: <code>{escape_html(core_support)}</code> "
        f"(ready: <code>{escape_html(core_ready_scope)}</code>)"
        f"{blk_html}"
    )
    init_kpis = {
        "scope": escape_html(rec_scope),
        "core": escape_html(core_support),
        "floor": floor_label,
        "tmax": f"{int(tmax_val)} tok" if tmax_val is not None else "-",
        "tps": f"{tps_val:.1f}" if tps_val is not None else "-",
        "bind": escape_html(str(bind_raw or "-")),
    }
    return init_kpis, pill_text, init_summary


def _render_workbench_shell(
    sweep: AdvisorSweepReport,
    vmem_max_mib: float,
    *,
    default_eval: Mapping[str, object] | None = None,
    calibrated_source: str | None = None,
    host_tables: Sequence[HostTableBreakSpec] = (),
) -> str:
    """Render the 3-pane Fusion Workbench HTML layout shell."""
    model_esc = escape_html(sweep.model)
    chip_esc = escape_html(sweep.chip)
    layout_esc = escape_html(sweep.parallelism.label())
    controls_html = _render_sidebar_controls(
        sweep,
        vmem_max_mib,
        calibrated_source=calibrated_source,
        host_tables=host_tables,
    )
    init_report = as_mapping((default_eval or {}).get("report"))
    if init_report is None and sweep.regimes:
        init_report = sweep.regimes[0].to_dict()
    init_kpis, init_pill, init_summary = _initial_shell_fields(init_report)
    kpi_rows: list[str] = []
    for kpi_key, kpi_label in (
        ("scope", "SCOPE"),
        ("core", "CORE"),
        ("floor", "FLOOR"),
        ("tmax", "MAX TOKENS"),
        ("tps", "TOKENS/S/CHIP"),
        ("bind", "BIND"),
    ):
        is_pcie_bind = kpi_key == "bind" and init_kpis[kpi_key] == "pcie"
        kpi_cls = "tabular badge badge-bind-pcie" if is_pcie_bind else "tabular"
        kpi_attrs = (
            ' data-binding-unit="pcie" title="PCIe Host-to-Device (pcie)"'
            if is_pcie_bind
            else ""
        )
        kpi_rows.append(
            f'<div class="wb-pill-kpi">{kpi_label}: '
            f'<strong class="{kpi_cls}" id="wb-kpi-{kpi_key}"{kpi_attrs}>'
            f"{init_kpis[kpi_key]}</strong></div>"
        )
    kpis = "".join(kpi_rows)
    scope_options_html = "".join(
        f'<option value="{scope_name}">{scope_name}</option>'
        for scope_name in ("whole_step", "layer_group", "single_layer", "per_op")
    )
    return (
        f'<header class="wb-topbar"><div class="wb-brand">'
        f"<h1>Megakernel Fusion Workbench &middot; {model_esc}</h1>"
        f'<div class="wb-sub">Chip: <strong>{chip_esc}</strong> &middot; '
        f"Mesh: <strong>{layout_esc}</strong></div></div>"
        '<div class="wb-verdict-wrap">'
        f'<span class="wb-verdict-pill" id="wb-verdict-pill">{init_pill}</span>'
        f'<div class="wb-verdict-meta tabular" id="wb-verdict-summary">'
        f"{init_summary}</div></div>"
        f'<div class="wb-top-kpis">{kpis}</div><div class="wb-actions">'
        '<button class="wb-tab-btn active" id="btn-view-workbench" type="button" '
        "onclick=\"wbSetView('workbench')\">Workbench</button>"
        '<button class="wb-tab-btn" id="btn-view-audit" type="button" '
        "onclick=\"wbSetView('audit')\">Audit Report</button>"
        '<button class="wb-tab-btn" type="button" '
        'onclick="toggleTheme()">Theme</button></div></header>'
        '<div id="wb-static-banner" class="wb-static-banner view-hidden"></div>'
        '<div id="wb-invalid-banner" class="wb-invalid-banner view-hidden" '
        'role="alert"></div>'
        '<main class="wb-grid" id="view-workbench"><aside class="wb-rail">'
        '<div class="wb-sec-title">1. Request Regimes ([A] vs [B])</div>'
        '<div style="display:flex;gap:5px;margin-bottom:4px;">'
        '<button class="wb-mini-btn" type="button" '
        'onclick="wbSwapAB()">Swap</button>'
        '<button class="wb-mini-btn" type="button" '
        'onclick="wbClearB()">vs per_op</button>'
        '<button class="wb-mini-btn" type="button" '
        'onclick="wbResetSliders()">Reset</button></div>'
        f'<div class="wb-regime-list" id="wb-regime-list"></div>'
        f"{controls_html}</aside>"
        '<section class="wb-stage"><div style="display:flex;gap:8px;flex-wrap:wrap;">'
        '<button class="wb-tab-btn active" id="btn-stage-arena" type="button" '
        "onclick=\"wbSetStageTab('arena')\">"
        "Scratchpad Floorplan &amp; Waterfall</button>"
        '<button class="wb-tab-btn" id="btn-stage-phase" type="button" '
        "onclick=\"wbSetStageTab('phase')\">2D Phase Map &amp; Buckets</button></div>"
        '<div id="wb-stage-arena" '
        'style="display:flex;flex-direction:column;gap:12px;">'
        '<div class="wb-panel"><div class="wb-panel-head">'
        "<h2>On-Chip Scratchpad Floorplan</h2>"
        '<select class="wb-inline-sel" id="ctl-arena-scope" '
        f'onchange="wbOnArenaScope()">{scope_options_html}</select></div>'
        '<div id="wb-vmem-arena-svg"></div></div>'
        '<div class="wb-panel"><div class="wb-panel-head">'
        "<h2>4-Scope Step Timeline</h2></div>"
        '<div id="wb-scope-timeline-svg"></div></div>'
        '<div class="wb-panel"><div class="wb-panel-head">'
        '<h2 id="wb-waterfall-title">Attribution</h2>'
        '<span class="kpi-sub" id="wb-waterfall-summary"></span></div>'
        '<div id="wb-waterfall-svg"></div></div></div>'
        '<div id="wb-stage-phase" '
        'style="display:none;flex-direction:column;gap:12px;">'
        '<div class="wb-panel"><div class="wb-panel-head">'
        "<h2>2D Winning-Scope Phase Map</h2>"
        '<select class="wb-inline-sel" id="wb-phase-map-mode" '
        'onchange="wbSetPhaseMapMode(this.value)">'
        '<option value="recommended">Physics Winner</option>'
        '<option value="core_ready">Core-Ready Today</option></select></div>'
        '<div id="wb-phase-map-svg"></div></div>'
        '<div class="wb-panel"><div class="wb-panel-head">'
        "<h2>Bucket Schedule JSON</h2>"
        '<button class="wb-mini-btn" type="button" '
        'onclick="wbCopyBucketSchedule()">Copy JSON</button></div>'
        '<pre class="wb-formula" id="wb-bucket-schedule-pre"></pre>'
        "</div></div></section>"
        '<aside class="wb-inspector">'
        '<div class="wb-sec-title">Provenance Inspector</div>'
        '<div id="wb-deriv-drawer"></div></aside></main>'
    )


def extract_advisor_body_html(sweep: AdvisorSweepReport) -> str:
    """Extract the inner `<body>` HTML fragment from `render_advisor_html(sweep)`."""
    audit_full = render_advisor_html(sweep)
    body_start, body_end = audit_full.find("<body>"), audit_full.rfind("</body>")
    return (
        audit_full[body_start + len("<body>") : body_end]
        if body_start >= 0 and body_end > body_start
        else ""
    )


def render_workbench_html(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    sweep: AdvisorSweepReport,
    *,
    mode: WorkbenchMode = "static",
    measurements: MeasurementsData | None = None,
) -> str:
    """Render the Python-backed workbench HTML embedding the zero-JS audit view."""
    seed = build_workbench_seed(
        profile, chip_spec, sweep, mode=mode, measurements=measurements
    )
    safe_seed_json = (
        json.dumps(seed, sort_keys=True, allow_nan=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    audit_inner = extract_advisor_body_html(sweep)
    vmem_max_mib = round(chip_spec.vmem_usable_bytes / BYTES_PER_MIB, 1)
    shell_html = _render_workbench_shell(
        sweep,
        max(vmem_max_mib, sweep.vmem_budget_mib),
        default_eval=as_mapping(seed.get("default_eval")),
        calibrated_source=_calibrated_source_label(measurements),
        host_tables=profile.host_tables,
    )
    title = escape_html(f"Megakernel Fusion Workbench - {sweep.model} ({sweep.chip})")
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        f'<head><meta charset="utf-8"/><title>{title}</title>\n'
        f"<style>\n{load_report_css()}\n{load_workbench_css()}\n</style></head>\n"
        f'<body class="wb-mode-active">\n{shell_html}\n'
        '<div id="view-audit" class="audit-scroll-wrap view-hidden">'
        f"{audit_inner}</div>\n"
        f'<script id="advisor-data" type="application/json">{safe_seed_json}</script>\n'
        f"<script>\n{load_workbench_js()}\n</script>\n</body></html>\n"
    )


def write_workbench_html(
    profile: ModelProfile,
    chip_spec: ChipSpec,
    sweep: AdvisorSweepReport,
    path: str | Path,
    *,
    measurements: MeasurementsData | None = None,
) -> Path:
    """Write a static-snapshot Python-backed HTML workbench to `path`."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        render_workbench_html(
            profile, chip_spec, sweep, mode="static", measurements=measurements
        ),
        encoding="utf-8",
    )
    return dest

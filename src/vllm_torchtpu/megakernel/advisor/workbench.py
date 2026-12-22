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
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, get_args

from .assets import load_report_css, load_workbench_css, load_workbench_js
from .constants import (
    BYTES_PER_MIB,
    DEFAULT_DECODE_OSL,
    DEFAULT_PHASE,
    DEFAULT_PREFILL_ISL,
    DEFAULT_PREFILL_OSL,
    DEFAULT_SPEC_TOKENS,
    HBM_UTILIZATION_CAP,
    MIN_VMEM_MIB,
    RECOMMEND_DEFAULT_BATCH,
    SCOPE_MARKS,
    TP_CANDIDATE_DEGREES,
    TURBOQUANT_DEFAULT_PAGE_SIZE,
    TURBOQUANT_SUPPORTED_PAGE_SIZES,
    ExecutionMode,
)
from .models import canonicalize_model_name
from .regimes import (
    MIN_MIXED_PHASE_TOKENS,
    PHASE_CONTEXT_GRID,
    PHASE_MIXED_TOKEN_GRID,
    PHASE_PREFILL_TOKEN_GRID,
    PHASE_TOKEN_GRID,
    PhaseMapOptions,
    build_bucket_schedule,
    build_phase_map_payload,
    mesh_tuple,
    resolve_unoverridden_phase_layout,
    sweep_reference_workload,
)
from .report import (
    HIDDEN_TABLE_FLAGS,
    MEGA_ONLY_FLAGS,
    render_advisor_html,
)
from .specs import (
    WORKLOAD_MESH_AXES,
    EfficiencySpec,
    Phase,
    WorkloadSpec,
    as_mapping,
    as_scalar_number,
    as_sequence,
    find_reference_regime,
    format_measurements_source,
    is_invalid_config_verdict,
    measurements_for_workload,
    parse_host_table_hbm_overrides,
    workload_control_schema,
    workload_spec_from_mapping,
    workload_spec_from_serialized,
)
from .text_format import (
    e2e_step_floor_info,
    escape_html,
)
from .verdict import WaterfallBars, advise, compute_waterfall_bars

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .chips import ChipSpec
    from .models import ModelProfile
    from .specs import (
        AdvisorSweepReport,
        HostTableBreakSpec,
        MeasurementsData,
        ParallelismRecommendation,
        StepFloorKind,
    )

__all__ = [
    "CONFIDENCE_PROV_TAG",
    "MIN_MIXED_PHASE_TOKENS",
    "PHASE_CONTEXT_GRID",
    "PHASE_MIXED_TOKEN_GRID",
    "PHASE_POLICIES",
    "PHASE_PREFILL_TOKEN_GRID",
    "PHASE_TOKEN_GRID",
    "WORKBENCH_PHASE_DEFAULTS",
    "PhaseMapOptions",
    "PhasePolicy",
    "WaterfallBars",
    "build_phase_map_payload",
    "build_regime_evals",
    "build_workbench_seed",
    "calibrated_source_label",
    "compute_waterfall_bars",
    "evaluate_workbench_payload",
    "extract_advisor_body_html",
    "find_reference_regime",
    "mesh_tuple",
    "render_workbench_html",
    "resolve_unoverridden_phase_layout",
    "serialize_workbench_regimes",
    "sweep_reference_workload",
    "write_workbench_html",
]

WorkbenchMode = Literal["live", "static"]
CONFIDENCE_PROV_TAG: Mapping[str, str] = MappingProxyType(
    {
        "validated_end_to_end": "MEASURED",
        "bounded": "DERIVED",
        "prior_only": "ASSUMED",
    }
)
VMEM_SLIDER_STEP_MIB = 0.5


@dataclass(frozen=True, slots=True)
class PhasePolicy:
    """Declarative workbench phase defaults for UI sliders and inputs."""

    batch: int
    seq_tokens: int
    min_seq_tokens: int
    isl: int
    osl: int
    spec_tokens: int = 0


PHASE_POLICIES: Mapping[Phase, PhasePolicy] = MappingProxyType(
    {
        "decode": PhasePolicy(
            RECOMMEND_DEFAULT_BATCH, 1, 1, DEFAULT_PREFILL_ISL, DEFAULT_DECODE_OSL
        ),
        "verify": PhasePolicy(
            RECOMMEND_DEFAULT_BATCH,
            DEFAULT_SPEC_TOKENS + 1,
            2,
            DEFAULT_PREFILL_ISL,
            DEFAULT_DECODE_OSL,
            DEFAULT_SPEC_TOKENS,
        ),
        "prefill": PhasePolicy(1, 2048, 1, 2048, DEFAULT_PREFILL_OSL),
        "mixed": PhasePolicy(
            RECOMMEND_DEFAULT_BATCH, 256, 1, DEFAULT_PREFILL_ISL, DEFAULT_DECODE_OSL
        ),
    }
)
WORKBENCH_PHASE_DEFAULTS: Mapping[str, Mapping[str, int]] = MappingProxyType(
    {k: MappingProxyType(asdict(v)) for k, v in PHASE_POLICIES.items()}
)


def _range_knob(
    key: str,
    title: str,
    init_label: str,
    bounds: tuple[float, float, float, float],
    *,
    tooltip: str = "",
) -> str:
    """Render one range slider control row bound to `wbOnControl()`."""
    low, high, step, initial = bounds
    tip = f' title="{escape_html(tooltip)}"' if tooltip else ""
    return (
        f'<div class="wb-knob-row"{tip}><div class="wb-knob-head"><span>{title}</span>'
        f'<span class="tabular" id="lbl-{key}">{init_label}</span></div>'
        f'<input id="ctl-{key}" type="range" min="{low}" max="{high}" '
        f'step="{step}" value="{initial}" oninput="wbOnControl()"/></div>'
    )


def _with_knob_tooltip(knob_html: str, tooltip: str) -> str:
    """Attach a `title` tooltip onto a rendered `.wb-knob-row` element."""
    if not tooltip:
        return knob_html
    return knob_html.replace(
        '<div class="wb-knob-row">',
        f'<div class="wb-knob-row" title="{escape_html(tooltip)}">',
        1,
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
        model_canonicalizer=canonicalize_model_name,
    )
    report = advise(
        profile, resolved_workload, chip_spec, measurements=scoped_measurements
    )
    waterfall = compute_waterfall_bars(report)
    return {
        "report": report.to_dict(),
        "waterfall": asdict(waterfall),
    }


def calibrated_source_label(
    measurements: MeasurementsData | None,
) -> str | None:
    """Return formatted trace calibration label, or `None` for priors."""
    if measurements is None or measurements.source_kind == "architectural_prior":
        return None
    label = format_measurements_source(measurements)
    return label or None


def build_regime_evals(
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


def _extract_explicit_base_overrides(
    sweep: AdvisorSweepReport,
    un_dec: ParallelismRecommendation,
    un_pre: ParallelismRecommendation,
) -> tuple[str | None, dict[str, bool] | None]:
    """Read explicit base execution and host-table overrides or tombstones."""
    pairs = ((sweep.parallelism, un_dec),) + (
        ((sweep.prefill_parallelism, un_pre),)
        if not sweep.regimes and sweep.prefill_parallelism is not None
        else ()
    )
    ex = sweep.base_execution or next(
        (v for e in sweep.regimes if type(v := e.workload.get("execution")) is str),
        next((lay.execution for lay, b in pairs if lay.execution != b.execution), None),
    )
    t_map: dict[str, bool] | None = None
    if sweep.base_host_table_hbm_overrides is not None:
        t_map = dict(sorted(sweep.base_host_table_hbm_overrides))
    elif (
        rt := next(
            (
                v
                for e in sweep.regimes
                if (v := e.workload.get("host_table_hbm_overrides")) is not None
            ),
            None,
        )
    ) is not None:
        t_map = dict(sorted(parse_host_table_hbm_overrides(rt)))
    elif (
        ov := next(
            (
                lay.host_table_hbm_overrides
                for lay, b in pairs
                if sorted(lay.host_table_hbm_overrides)
                != sorted(b.host_table_hbm_overrides)
            ),
            None,
        )
    ) is not None:
        t_map = dict(sorted(ov))
    return ex, t_map


def _extract_base_moe_mode(sweep: AdvisorSweepReport) -> tuple[str | None, bool]:
    """Return sweep-level explicit MoE override, ignoring preset-only pins."""
    ref_entry = find_reference_regime(sweep.regimes)
    if ref_entry is None or ref_entry.preset_moe_pinned:
        return None, False
    if any(not bool(e.workload.get("moe_mode_explicit")) for e in sweep.regimes):
        return None, False
    ref_wl = workload_spec_from_serialized(ref_entry.workload)
    return ref_wl.moe_mode, True


def serialize_workbench_regimes(
    profile: ModelProfile,
    sweep: AdvisorSweepReport,
    un_dec: ParallelismRecommendation,
    un_pre: ParallelismRecommendation,
) -> list[dict[str, object]]:
    """Serialize sweep regimes with un-overridden phase layout defaults."""
    sat = sweep.saturation_parallelism
    un_sat = dict(sweep.unoverridden_phase_layouts).get("saturation")
    if un_sat is None and sat is not None:
        un_sat = (
            resolve_unoverridden_phase_layout(
                replace(sweep, parallelism=sat, prefill_parallelism=None, regimes=()),
                DEFAULT_PHASE,
                profile=profile,
            )
            if sat.source == "deployment preset"
            else replace(
                sat,
                execution=un_dec.execution,
                host_table_hbm_overrides=un_dec.host_table_hbm_overrides,
            )
        )
    sat_mesh = mesh_tuple(un_sat) if un_sat is not None else None
    serialized: list[dict[str, object]] = []
    for entry in sweep.regimes:
        ed = entry.to_dict()
        if (wm := as_mapping(ed.get("workload"))) is not None:
            is_sat = (
                sat_mesh is not None
                and mesh_tuple(workload_spec_from_serialized(wm)) == sat_mesh
            )
            lay = (
                un_pre
                if entry.phase == "prefill"
                else (un_sat if is_sat and un_sat is not None else un_dec)
            )
            ed["workload"] = {
                **wm,
                "layout_execution": lay.execution,
                "layout_host_table_hbm_overrides": [
                    list(p) for p in sorted(lay.host_table_hbm_overrides)
                ],
            }
        serialized.append(ed)
    return serialized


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
    un_dec = resolve_unoverridden_phase_layout(sweep, DEFAULT_PHASE, profile=profile)
    un_pre = resolve_unoverridden_phase_layout(sweep, "prefill", profile=profile)
    base_exec, base_tbl = _extract_explicit_base_overrides(sweep, un_dec, un_pre)
    base_moe_mode, base_moe_explicit = _extract_base_moe_mode(sweep)
    regime_evals = build_regime_evals(profile, chip_spec, sweep, measurements)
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
    schema = workload_control_schema()
    return {
        "mode": mode,
        "model": sweep.model,
        "chip": sweep.chip,
        "layout": parallelism.label(),
        "base_moe_mode": base_moe_mode,
        "base_moe_mode_explicit": base_moe_explicit,
        "layout_axes": {
            **{ax: getattr(parallelism, ax) for ax in WORKLOAD_MESH_AXES},
            "execution": parallelism.execution,
            "host_table_hbm_overrides": (
                dict(sorted(parallelism.host_table_hbm_overrides))
                if parallelism.host_table_hbm_overrides
                else None
            ),
            "layout_execution": un_dec.execution,
            "layout_host_table_hbm_overrides": (
                dict(sorted(un_dec.host_table_hbm_overrides))
                if un_dec.host_table_hbm_overrides
                else None
            ),
            "base_execution": base_exec,
            "base_host_table_hbm_overrides": base_tbl,
        },
        "host_tables": [
            {"name": t.name, "hbm_resident": t.hbm_resident}
            for t in profile.host_tables
        ],
        "kv_page_sizes": list(TURBOQUANT_SUPPORTED_PAGE_SIZES),
        "default_kv_page_size": TURBOQUANT_DEFAULT_PAGE_SIZE,
        "hbm_utilization_cap": HBM_UTILIZATION_CAP,
        "colors": {s: pair[0] for s, pair in SCOPE_MARKS.items()},
        "vmem_budget_mib": sweep.vmem_budget_mib,
        "vmem_usable_mib": round(chip_spec.vmem_usable_bytes / BYTES_PER_MIB, 1),
        "vmem_fit_budget_mib": round(
            max(0, chip_spec.vmem_usable_bytes - chip_spec.vmem_fit_headroom_bytes)
            / BYTES_PER_MIB,
            1,
        ),
        "measurements_source": calibrated_source_label(measurements),
        "default_efficiency": asdict(EfficiencySpec()),
        "workload_defaults": asdict(WorkloadSpec()),
        "control_schema": schema,
        "workload_fields": schema["fields"],
        "hidden_table_flags": sorted(HIDDEN_TABLE_FLAGS),
        "mega_only_flags": sorted(MEGA_ONLY_FLAGS),
        "confidence_prov_tags": dict(CONFIDENCE_PROV_TAG),
        "phase_defaults": {k: dict(v) for k, v in WORKBENCH_PHASE_DEFAULTS.items()},
        "phase_layouts": {"decode": asdict(un_dec), "prefill": asdict(un_pre)},
        "regimes": serialize_workbench_regimes(profile, sweep, un_dec, un_pre),
        "regime_evals": regime_evals,
        "default_eval": default_eval,
        "phase_map": phase_map,
        "bucket_schedule": build_bucket_schedule(sweep).to_dict(),
    }


def _render_host_table_controls(host_tables: Sequence[HostTableBreakSpec]) -> str:
    """Render per-table HBM residency override dropdown controls."""
    if not host_tables:
        return ""
    opts = (
        '<option value="">auto (layout)</option>'
        '<option value="true">hbm</option><option value="false">cpu</option>'
    )
    rows = "".join(
        f'<div class="wb-knob-row"><div class="wb-knob-head"><span>{te}</span>'
        f'<span class="tabular" data-host-table-lbl="{te}">default ({pl})</span></div>'
        f'<select id="ctl-host-table-{te}" data-host-table="{te}" '
        f'class="wb-host-table-sel" onchange="wbOnControl()">{opts}</select></div>'
        for t in host_tables
        for te, pl in ((escape_html(t.name), "hbm" if t.hbm_resident else "cpu"),)
    )
    return (
        '<details class="wb-eta-details" open>'
        '<summary title="Host lookup table HBM vs CPU residency overrides '
        '(e.g., Per-Layer Embeddings PLE)">Host Tables (HBM)</summary>'
        f"{rows}</details>"
    )


@lru_cache(maxsize=1)
def _mesh_axis_titles() -> Mapping[str, str]:
    """Return tooltip descriptions for each 6-axis parallelism selector."""
    return MappingProxyType(
        {
            "tp": "Tensor Parallelism (TP)",
            "ep": "Expert Parallelism (EP)",
            "dp": "Data Parallelism (DP)",
            "pp": "Pipeline Parallelism (PP)",
            "dcp": "Decode Context Parallelism (DCP)",
            "pcp": "Prefill Context Parallelism (PCP)",
        }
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
    mesh_titles = _mesh_axis_titles()
    mesh_grid = "".join(
        _with_knob_tooltip(
            _select_knob(axis_name, axis_name.upper(), "1", mesh_options),
            mesh_titles[axis_name],
        )
        for axis_name in ("tp", "ep", "dp", "pp", "dcp", "pcp")
    )
    kv_opts = tuple((str(s), f"{s} tok") for s in TURBOQUANT_SUPPORTED_PAGE_SIZES)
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
    exec_opts = (
        ("", "auto (layout)"),
        *(
            (m, "ced (Chunked Encoder-Decoder)" if m == "ced" else m)
            for m in get_args(ExecutionMode)
        ),
    )
    hardware_knobs_html = (
        '<div class="wb-knob-head"><span>Dispatch Regime</span>'
        '<span class="tabular" id="lbl-dispatch-regime">auto</span></div>'
        '<div class="wb-dr-group">'
        '<button class="wb-mini-btn active-a" data-regime="auto" type="button" '
        "onclick=\"wbSetDispatchRegime('auto')\">Auto</button>"
        '<button class="wb-mini-btn" data-regime="zero_floor" type="button" '
        "onclick=\"wbSetDispatchRegime('zero_floor')\">Zero-Gap</button>"
        '<button class="wb-mini-btn" data-regime="compiled_xla" type="button" '
        "onclick=\"wbSetDispatchRegime('compiled_xla')\">Compiled XLA</button>"
        '<button class="wb-mini-btn" data-regime="unfused_eager" type="button" '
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
        + _with_knob_tooltip(
            _select_knob("execution", "Execution Mode", "auto", exec_opts),
            "full decoder or Chunked Encoder-Decoder (CED)",
        )
        + _select_knob(
            "kv-page-size",
            "KV Page Size",
            f"{TURBOQUANT_DEFAULT_PAGE_SIZE} tok",
            kv_opts,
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
        + '<details class="wb-eta-details"><summary '
        'title="Derive active decoding sequences B = output_tok_s * (TPOT ms / 1000)" >'
        "Little's Law</summary>"
        '<div class="wb-knob-pair">'
        '<input id="ctl-out-tps" type="number" min="0.1" step="1" '
        'title="Output throughput (tok/s)" placeholder="Out tok/s"/>'
        '<input id="ctl-mean-tpot" type="number" min="0.1" step="0.1" '
        'title="Mean Time Per Output Token (TPOT, ms)" '
        'placeholder="Time/tok (TPOT ms)"/></div>'
        '<button class="wb-mini-btn" type="button" '
        'onclick="wbApplyLittlesLaw()">Apply</button></details>'
        + _range_knob("seq-tokens", "Tokens/Seq", "1", (1, 16384, 1, 1))
        + _range_knob(
            "context",
            "Context (S)",
            "4K",
            (512, 1048576, 1, 4096),
            tooltip="Full KV cache context length S in tokens",
        )
        + '<details class="wb-eta-details"><summary '
        'title="TP=Tensor, EP=Expert, DP=Data, PP=Pipeline, DCP=Decode, PCP=Prefill" >'
        "6-Axis Mesh</summary>"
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
        '<label class="wb-cal-stamp-row">'
        '<input id="ctl-cal-stamp-workload" type="checkbox" checked '
        'onchange="wbOnCalStampChange()"/>'
        "<span>Tag raw trace with active workload</span></label>"
        '<div id="wb-cal-source-preview" class="wb-sub"></div>'
        f'<div id="wb-cal-status" class="wb-sub">{cal_status_html}</div></div>'
    )


def _confidence_badge_html(confidence: str) -> str:
    """Render a provenance-styled confidence badge matching `report.css`."""
    label = confidence or "prior_only"
    prov_tag = CONFIDENCE_PROV_TAG.get(label, "ASSUMED")
    return f'<span class="prov-tag prov-tag-{prov_tag}">{escape_html(label)}</span>'


def _visible_report_flags(init_report: Mapping[str, object] | None) -> list[str]:
    """Filter diagnostic warning flags using the static report visibility rules."""
    if init_report is None:
        return []
    rec_scope = str(init_report.get("recommended_scope") or "")
    hbm_fits = init_report.get("hbm_fits") is not False
    visible: list[str] = []
    for raw_flag in as_sequence(init_report.get("flags")) or ():
        flag = str(raw_flag)
        if not flag or flag in HIDDEN_TABLE_FLAGS:
            continue
        if rec_scope == "per_op" and flag in MEGA_ONLY_FLAGS:
            continue
        if flag == "hbm_pool_overflow" and not hbm_fits:
            visible.append("Physical HBM OOM")
        else:
            visible.append(flag)
    return visible


def _initial_warn_banner_text(init_report: Mapping[str, object] | None) -> str:
    """Return initial SSR warning banner text for visible diagnostic report flags."""
    flags = _visible_report_flags(init_report)
    return f"Warnings: {' | '.join(flags)}" if flags else ""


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
        if is_invalid_config_verdict(verdict_text)
        else (
            "HBM OOM" if verdict_text == "hbm_oom" else escape_html(rec_scope.upper())
        )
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
    metrics_map = {
        k: m
        for k, v in (as_mapping(init_report.get("metrics")) or {}).items()
        if (m := as_mapping(v)) is not None
    }
    raw_kind = str(init_report.get("step_floor_kind") or "single")
    step_floor_kind: StepFloorKind = (
        "pipeline"
        if raw_kind == "pipeline"
        else ("microbatch" if raw_kind == "microbatch" else "single")
    )
    floor_suffix = (
        e2e_step_floor_info(floor_val, step_floor_kind, metrics_map)[3]
        if floor_val is not None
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
    confidence = str(init_report.get("confidence") or "prior_only")
    init_summary = (
        f"Core: <code>{escape_html(core_support)}</code> "
        f"(ready: <code>{escape_html(core_ready_scope)}</code>)"
        f"{blk_html} &middot; Confidence: {_confidence_badge_html(confidence)}"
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


def _render_kpi_pill_row(init_kpis: Mapping[str, str]) -> str:
    """Render top-bar SSR KPI pills with special styling for `pcie` bind unit."""
    pills = (
        ("scope", "SCOPE"),
        ("core", "CORE"),
        ("floor", "FLOOR"),
        ("tmax", "MAX TOKENS"),
        ("tps", "TOKENS/S/CHIP"),
        ("bind", "BIND"),
    )
    return "".join(
        f'<div class="wb-pill-kpi">{lbl}: <strong class="'
        f'{"tabular badge badge-bind-pcie" if pcie else "tabular"}" '
        f'id="wb-kpi-{k}"{attr}>{init_kpis[k]}</strong></div>'
        for k, lbl in pills
        for pcie in (k == "bind" and init_kpis[k] == "pcie",)
        for attr in (
            ' data-binding-unit="pcie" title="PCIe Host-to-Device (pcie)"'
            if pcie
            else "",
        )
    )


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
    init_warn_text = _initial_warn_banner_text(init_report)
    warn_banner_cls = (
        "wb-warn-banner" if init_warn_text else "wb-warn-banner view-hidden"
    )
    kpis = _render_kpi_pill_row(init_kpis)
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
        f'<div id="wb-warn-banner" class="{warn_banner_cls}" '
        f'role="status">{escape_html(init_warn_text)}</div>'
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
        calibrated_source=calibrated_source_label(measurements),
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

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
"""Self-contained static HTML/SVG audit report and offline bucket-schedule export."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from .assets import load_report_css
from .constants import (
    BYTES_PER_GB,
    BYTES_PER_MIB,
    DECISION_TABLE_COLS,
    GAIN_BASIS_CALIBRATED_E2E,
    HBM_UTILIZATION_CAP,
    INFEASIBLE_DIMMED_COLOR,
    INVALID_STATUS_COLOR,
    INVALID_STATUS_TEXT_COLOR,
    MEGAKERNEL_LABELS,
    MIN_PROVENANCE_BAND_LEN,
    MIN_VMEM_MIB,
    MOE_MODE_SHORT_HINTS,
    OVERFLOW_STATUS_COLOR,
    PERCENT_SCALE,
    PHASE_SORT_ORDER,
    PROVENANCE_TAGS,
    SCOPE_HINTS,
    SCOPE_MARKS,
    SVG_GLYPH_EM,
    SVG_MIN_FONT_PX,
    SVG_TICKS,
    TFLOPS_DIVISOR,
)
from .models import has_dsa_profile
from .roofline import evaluate_scopes
from .specs import (
    BUCKET_CONSUMER_STATUS,
    BUCKET_SCHEDULE_SCHEMA,
    AdvisorReport,
    AdvisorSweepReport,
    BucketScheduleEntry,
    BucketScheduleReport,
    MoEMode,
    ScopeUiStatus,
    WorkloadSpec,
    as_scalar_number,
    scope_ui_status,
)
from .text_format import (
    derated_gain_pct,
    escape_html,
    find_reference_regime,
    format_ring_slots,
    format_step_floor_suffix,
    gain_basis_label,
    recommended_scope_dict,
    report_derated_gain_pct,
    step_floor_e2e_label,
    step_floor_unit_label,
    vector_register_load_cap_line,
)
from .vmem import (
    compute_per_token_vmem_bytes,
    effective_moe_mode_for_scope,
    resolve_effective_mesh,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from . import chips
    from .models import ModelProfile
    from .specs import LayerGroupSearchReport, ProvenanceMetric, RegimeEntry

__all__ = [
    "build_bucket_schedule",
    "render_advisor_html",
    "render_regime_dot_plot_svg",
    "render_step_band_svg",
    "svg_text_width",
    "write_advisor_html",
    "write_bucket_schedule",
]

US_PER_MS = 1000.0
HEADROOM_EPS_MIB = 1e-6
UNKNOWN_PHASE_SORT_ORDER = 99
MIN_PLOT_TOKENS = 4096
VMEM_TOKEN_TICKS: tuple[int, ...] = (4, 8, 16, 64, 128, 256, 512)
DECADE_MULTS: tuple[float, ...] = (1.0, 2.0, 5.0)
SVG_PAD_PX = 16.0
SVG_GAP_PX = 16.0
SVG_TITLE_FONT_PX = 15
SVG_BADGE_FONT_PX = 11
MOE_MODE_MAP: dict[object, MoEMode] = {
    "masked_on_chip": "masked_on_chip",
    "grouped_on_chip": "grouped_on_chip",
    "grouped_in_hbm": "grouped_in_hbm",
    "dense_mlp": "dense_mlp",
}
MEGA_ONLY_FLAGS: frozenset[str] = frozenset(
    {"multi_call_unmodeled", "microbatch_rerun", "above_default_buckets"}
)
HIDDEN_TABLE_FLAGS: frozenset[str] = frozenset({"core_limits_pinned"})
SCOPE_LABELS_HTML: Mapping[str, str] = {
    **MEGAKERNEL_LABELS,
    "single_layer": "PER-LAYER FUSED KERNEL",
    "per_op": "SEPARATE OPS",
}
DOT_PLOT_MARKS: tuple[tuple[str, str], ...] = (
    ("whole_step scratchpad ceiling", "#009E73"),
    ("single_layer scratchpad ceiling", "#E69F00"),
    ("compute-bound point", "#38BDF8"),
)
DISPLAY_SCOPE_HINTS: Mapping[str, str] = {
    scope_name: hint.replace("in VMEM", "in scratchpad").replace(
        "VMEM ceiling", "scratchpad ceiling"
    )
    for scope_name, hint in SCOPE_HINTS.items()
}
ROLE_DISPLAY_ORDER: tuple[str, ...] = ("decode", "prefill", "saturation")
CALIBRATED_PRIOR_KEYS: tuple[str, ...] = (
    "launch_gap_us",
    "collective_latency_us",
    "collective_call_us_xla",
    "collective_call_us_in_kernel",
    "step_coverage",
    "per_op_step_us",
    "host_head_us",
    "calibrated_host_head_us",
)
CHART_GRID = "var(--chart-grid, #2D3150)"
CHART_BG = "var(--chart-bg, #181A2B)"
MUTED = "var(--muted, #9D9EC4)"
TEXT_COLOR = "var(--text, #E4E4F7)"
CALIBRATE_CMD = "python -m vllm_torchtpu.megakernel.advisor calibrate"
E2E_DELTA_THRESHOLD_US = 0.01


def _regime_ui_status(regime_entry: RegimeEntry) -> ScopeUiStatus:
    """Return canonical UI status for a `RegimeEntry`'s recommended scope."""
    rec_scope = recommended_scope_dict(regime_entry)
    return scope_ui_status(
        feasible=bool(rec_scope.get("feasible", True)),
        verdict=regime_entry.verdict,
        hbm_fits=regime_entry.hbm_fits,
        hbm_pool_overflow=regime_entry.hbm_pool_overflow,
        max_vmem_tokens=regime_entry.max_vmem_tokens,
    )


def _overflow_note(*, hbm_fits: bool, hbm_pool_overflow: bool = False) -> str:
    """Return concise overflow suffix for HBM OOM, pool cap, or scratchpad OOM."""
    if not hbm_fits:
        return " [HBM OOM]"
    if hbm_pool_overflow:
        return " [pool cap]"
    return " [Scratchpad OOM]"


def svg_text_width(text: str, font_px: float = SVG_MIN_FONT_PX) -> float:
    """Return an upper-bound pixel width estimate for `text` at `font_px`."""
    return len(text) * font_px * SVG_GLYPH_EM


def _scalar_float(raw: object, default: float = 0.0) -> float:
    """Extract a finite float from `raw`, falling back to `default`."""
    parsed = as_scalar_number(raw)
    return default if parsed is None else parsed


def _scalar_int(raw: object, default: int = 0) -> int:
    """Extract a rounded integer from `raw`, falling back to `default`."""
    parsed = as_scalar_number(raw)
    return default if parsed is None else round(parsed)


def _require_metric_float(metrics: Mapping[str, object], key: str) -> float:
    """Extract a required numeric value from `metrics[key]`, failing closed."""
    raw_entry = metrics[key]
    if type(raw_entry) is not dict or "value" not in raw_entry:
        msg = f"Metric {key!r} is missing a numeric value entry"
        raise KeyError(msg)
    numeric = as_scalar_number(raw_entry["value"])
    if numeric is None:
        msg = f"Metric {key!r} has non-numeric value: {raw_entry['value']!r}"
        raise KeyError(msg)
    return numeric


def _code(value: object, *, raw: bool = False) -> str:
    """Wrap text in an inline `<code>` element, escaping unless `raw=True`."""
    inner = str(value) if raw else escape_html(value)
    return f"<code>{inner}</code>"


def _badge(suffix: str, label_html: str, *, title: str = "") -> str:
    """Wrap escaped or structured text in a semantic `.badge` span."""
    title_attr = f' title="{escape_html(title)}"' if title else ""
    return (
        f'<span class="badge badge-{escape_html(suffix)}"{title_attr}>'
        f"{label_html}</span>"
    )


def _prov_tag(tag: object) -> str:
    """Render one `.prov-tag` provenance badge."""
    escaped_tag = escape_html(tag)
    return f'<span class="prov-tag prov-tag-{escaped_tag}">{escaped_tag}</span>'


def _sub(body_html: str) -> str:
    """Wrap secondary caption HTML inside a `.kpi-sub` container."""
    return f'<div class="kpi-sub">{body_html}</div>'


def _render_flags_pills(
    flags: Sequence[str], recommended_scope: str, *, hbm_fits: bool = True
) -> str:
    """Render pill badges for visible diagnostic warning flags."""
    visible: list[str] = []
    for flag in flags:
        if flag in HIDDEN_TABLE_FLAGS:
            continue
        if flag in MEGA_ONLY_FLAGS and recommended_scope == "per_op":
            continue
        label = (
            "Physical HBM OOM" if flag == "hbm_pool_overflow" and not hbm_fits else flag
        )
        visible.append(f'<span class="flag-pill">{escape_html(label)}</span>')
    return " ".join(visible) if visible else '<span class="kpi-sub">none</span>'


def _html_table(headers: Sequence[str], rows_html: str, *, css_class: str = "") -> str:
    """Build an HTML table from explicit header labels (`#` marks tabular)."""
    cls_attr = f' class="{escape_html(css_class)}"' if css_class else ""
    heads = "".join(
        f'<th class="tabular">{raw[:-1]}</th>'
        if raw.endswith("#")
        else f"<th>{raw}</th>"
        for raw in headers
    )
    return (
        f"<table{cls_attr}><thead><tr>{heads}</tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
    )


def _kpi_card(label_html: str, value_html: str, sub_html: str) -> str:
    """Build one KPI summary card block."""
    return (
        f'<div class="card"><div class="kpi-label">{label_html}</div>'
        f'<div class="kpi-val tabular">{value_html}</div>{_sub(sub_html)}</div>'
    )


def _section_card(title_html: str, body_html: str, *, lead_html: str = "") -> str:
    """Wrap section content inside a standard report card."""
    return (
        f'<div class="card section-card"><h2 class="section-title">{title_html}'
        f"</h2>{lead_html}{body_html}</div>"
    )


def _report_header(heading: str, subtitle_html: str) -> str:
    """Render top title banner for single or sweep HTML reports."""
    return (
        f'<div class="report-header"><div><h1>{heading}</h1>'
        f'<div class="report-subtitle">{subtitle_html}</div></div></div>'
    )


class _SvgCanvas:
    """Lightweight builder for self-contained, HTML-escaped inline SVGs."""

    def __init__(
        self, width: float, height: float, *, with_border: bool = True
    ) -> None:
        """Initialize an SVG canvas with explicit `viewBox` dimensions."""
        svg_open = (
            f'<svg viewBox="0 0 {width:.0f} {height:.0f}" class="chart-svg" '
            'xmlns="http://www.w3.org/2000/svg" role="img">'
        )
        self._parts = [svg_open]
        if with_border:
            self.rect(
                (0.0, 0.0, width, height),
                f'fill="{CHART_BG}" stroke="var(--border, #373B5E)" '
                'stroke-width="1" rx="6"',
            )

    def _elem(self, tag: str, attrs: str, body: str = "", title: str = "") -> None:
        """Append one XML element with optional inner text and tooltip."""
        title_xml = f"<title>{escape_html(title)}</title>" if title else ""
        self._parts.append(f"<{tag} {attrs}>{title_xml}{body}</{tag}>")

    def rect(
        self, bounds: tuple[float, float, float, float], attrs: str, title: str = ""
    ) -> None:
        """Append a `<rect>` element at `(x, y, width, height)`."""
        x_pos, y_pos, width, height = bounds
        geom = (
            f'x="{x_pos:.1f}" y="{y_pos:.1f}" '
            f'width="{width:.1f}" height="{height:.1f}" {attrs}'
        )
        self._elem("rect", geom, title=title)

    def line(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        attrs: str,
        title: str = "",
    ) -> None:
        """Append a `<line>` element connecting `start` and `end`."""
        geom = (
            f'x1="{start[0]:.1f}" y1="{start[1]:.1f}" '
            f'x2="{end[0]:.1f}" y2="{end[1]:.1f}" {attrs}'
        )
        self._elem("line", geom, title=title)

    def whisker(
        self,
        span: tuple[float, float, float],
        color: str,
        floor_us: float,
        hi_us: float,
    ) -> None:
        """Append a horizontal uncertainty whisker with floor/upper attributes."""
        x_lo, x_hi, y_mid = span
        self._parts.append(
            f'<line class="uncertainty-whisker" data-floor="{floor_us:.2f}" '
            f'data-upper="{hi_us:.2f}" x1="{x_lo:.2f}" y1="{y_mid:.2f}" '
            f'x2="{x_hi:.2f}" y2="{y_mid:.2f}" stroke="{escape_html(color)}" '
            'stroke-width="3"/>'
        )

    def circle(
        self, center: tuple[float, float], radius: float, attrs: str, title: str = ""
    ) -> None:
        """Append a `<circle>` element at `center` with `radius`."""
        geom = f'cx="{center[0]:.2f}" cy="{center[1]:.2f}" r="{radius:g}" {attrs}'
        self._elem("circle", geom, title=title)

    def text(
        self,
        pos: tuple[float, float],
        content: str,
        *,
        anchor: str = "start",
        font_size: int = SVG_MIN_FONT_PX,
        extra: str = "",
    ) -> None:
        """Append an escaped `<text>` element at `pos`."""
        fill = "" if "fill=" in extra else f' fill="{TEXT_COLOR}"'
        pad = f" {extra}" if extra else ""
        attrs = (
            f'x="{pos[0]:.1f}" y="{pos[1]:.1f}" '
            f'text-anchor="{anchor}" font-size="{font_size}"{fill}{pad}'
        )
        self._elem("text", attrs, body=escape_html(content))

    def marker(
        self, shape: str, center: tuple[float, float], color: str, title: str
    ) -> None:
        """Append a circle, square, triangle, or diamond scope marker."""
        center_x, center_y = center
        radius = 7.0
        attrs = f'fill="{escape_html(color)}" stroke="{CHART_BG}" stroke-width="2"'
        if shape == "circle":
            self.circle(center, radius, attrs, title)
            return
        if shape == "square":
            self.rect(
                (center_x - radius, center_y - radius, 2.0 * radius, 2.0 * radius),
                attrs,
                title,
            )
            return
        edge = radius + 1.0
        offsets = (
            ((0.0, -edge), (edge, radius), (-edge, radius))
            if shape == "triangle"
            else ((0.0, -edge), (edge, 0.0), (0.0, edge), (-edge, 0.0))
        )
        polygon_points = " ".join(
            f"{center_x + offset_x:.1f},{center_y + offset_y:.1f}"
            for offset_x, offset_y in offsets
        )
        self._elem("polygon", f'points="{polygon_points}" {attrs}', title=title)

    def render(self) -> str:
        """Finalize and return the complete inline `<svg>` document string."""
        return "\n".join([*self._parts, "</svg>"])


@dataclass(frozen=True, slots=True)
class _VmemTickBar:
    """Per-token-tick adaptive static VMEM and ring slot sizing for Chart 1."""

    token_count: int
    static_mib: float
    dense_slots: int
    expert_slots: int
    raw_max_vmem_tokens: int


def _resolve_tick_budget_and_headroom(
    sweep: AdvisorSweepReport,
    ref_workload: Mapping[str, object],
    usable_mib: float,
) -> tuple[float | None, bool]:
    """Resolve `vmem_budget_mib` and `vmem_fit_headroom` safely for Chart 1 ticks."""
    raw_budget = as_scalar_number(ref_workload.get("vmem_budget_mib"))
    fit_headroom = (
        bool(ref_workload["vmem_fit_headroom"])
        if "vmem_fit_headroom" in ref_workload
        else abs(usable_mib - sweep.vmem_budget_mib) > HEADROOM_EPS_MIB
    )
    if raw_budget is not None:
        return raw_budget, fit_headroom
    if not sweep.regimes and (
        sweep.vmem_budget_mib >= MIN_VMEM_MIB
        and abs(usable_mib - sweep.vmem_budget_mib) > HEADROOM_EPS_MIB
    ):
        return sweep.vmem_budget_mib, fit_headroom
    return None, fit_headroom


def _probe_grouped_or_masked_moe_mode(
    sweep: AdvisorSweepReport,
    profile: ModelProfile,
    chip_spec: chips.ChipSpec,
    base_tick_workload: WorkloadSpec,
    ref_mrpc: int,
) -> MoEMode | None:
    """Recover the fused MoE mode evaluated for `vmem_reference_scope`."""
    target_moe_scratch = sweep.vmem_breakdown_bytes.get("moe_scratch_bytes")
    mesh = resolve_effective_mesh(base_tick_workload, chip_spec)
    candidates: list[tuple[bool, bool, MoEMode]] = []
    for cand_mode in ("grouped_on_chip", "masked_on_chip"):
        cand_wl = replace(
            base_tick_workload, moe_mode=cand_mode, moe_mode_explicit=True
        )
        estimates = evaluate_scopes(profile, cand_wl, chip_spec)
        ref_est = next(
            (est for est in estimates if est.scope == sweep.vmem_reference_scope),
            estimates[-1],
        )
        capped = (
            min(ref_est.max_vmem_tokens, ref_mrpc)
            if ref_mrpc > 0
            else ref_est.max_vmem_tokens
        )
        eff_cand = effective_moe_mode_for_scope(
            sweep.vmem_reference_scope,
            cand_wl,
            mesh.eff_tp,
            mesh.ep_dp,
            mesh.max_ici_cores,
        )
        breakdown = compute_per_token_vmem_bytes(
            profile, cand_wl, moe_mode_override=eff_cand
        )
        candidates.append(
            (
                capped == sweep.max_vmem_tokens,
                breakdown["moe_scratch_bytes"] == target_moe_scratch,
                MOE_MODE_MAP[cand_mode],
            )
        )
    matched = [cand for cand in candidates if cand[0]]
    if len(matched) == 1:
        return matched[0][2]
    for _, scratch_ok, cand_mode in matched or candidates:
        if scratch_ok:
            return cand_mode
    return None


def _resolve_tick_moe_mode(
    sweep: AdvisorSweepReport,
    profile: ModelProfile,
    chip_spec: chips.ChipSpec,
    ref_entry: RegimeEntry | None,
    base_tick_workload: WorkloadSpec,
) -> tuple[MoEMode, bool]:
    """Return `(moe_mode, moe_mode_explicit)` matching `sweep`'s VMEM scope."""
    ref_workload = ref_entry.workload if ref_entry is not None else {}
    moe_mode_explicit = bool(ref_workload.get("moe_mode_explicit", False))
    fallback = MOE_MODE_MAP.get(ref_workload.get("moe_mode"), "masked_on_chip")
    if (
        moe_mode_explicit
        or ref_entry is None
        or profile.num_moe_layers <= 0
        or profile.num_experts <= 0
    ):
        return fallback, moe_mode_explicit
    if ref_entry.recommended_moe_mode in ("grouped_on_chip", "masked_on_chip"):
        return MOE_MODE_MAP[ref_entry.recommended_moe_mode], True
    probed = _probe_grouped_or_masked_moe_mode(
        sweep,
        profile,
        chip_spec,
        base_tick_workload,
        _scalar_int(ref_workload.get("max_rows_per_call"), 0),
    )
    if probed is not None:
        return probed, True
    return fallback, False


def _vmem_tick_series(
    sweep: AdvisorSweepReport,
    profile: ModelProfile,
    chip_spec: chips.ChipSpec,
) -> list[_VmemTickBar]:
    """Evaluate adaptive ring slots and static VMEM for each Chart 1 token tick."""
    ref_entry = find_reference_regime(sweep.regimes)
    ref_workload = ref_entry.workload if ref_entry is not None else {}
    recommended_layout = sweep.parallelism
    usable_mib = chip_spec.vmem_usable_bytes / BYTES_PER_MIB
    vmem_budget, fit_headroom = _resolve_tick_budget_and_headroom(
        sweep, ref_workload, usable_mib
    )
    kv_split = max(
        1, _scalar_int(ref_workload.get("kv_split"), max(1, recommended_layout.dcp))
    )
    base_tick_workload = WorkloadSpec(
        phase="decode",
        batch=VMEM_TOKEN_TICKS[0] * recommended_layout.dp,
        kv_split=kv_split,
        vmem_alias=bool(ref_workload.get("vmem_alias", True)),
        vmem_fit_headroom=fit_headroom,
        vmem_budget_mib=vmem_budget,
        dma_buffers=sweep.dma_buffers,
        max_rows_per_call=0,
        batch_explicit=True,
    ).with_layout(recommended_layout, override_layer_groups=True)
    moe_mode, moe_mode_explicit = _resolve_tick_moe_mode(
        sweep, profile, chip_spec, ref_entry, base_tick_workload
    )
    bars: list[_VmemTickBar] = []
    for token_count in VMEM_TOKEN_TICKS:
        tick_workload = replace(
            base_tick_workload,
            batch=token_count * recommended_layout.dp,
            moe_mode=moe_mode,
            moe_mode_explicit=moe_mode_explicit,
        )
        estimates = evaluate_scopes(profile, tick_workload, chip_spec)
        ref = next(
            (
                estimate
                for estimate in estimates
                if estimate.scope == sweep.vmem_reference_scope
            ),
            estimates[-1],
        )
        bars.append(
            _VmemTickBar(
                token_count,
                ref.vmem_static_mib,
                ref.selected_dense_slots,
                ref.selected_expert_slots,
                ref.max_vmem_tokens,
            )
        )
    return bars


def _vmem_cap_badge(
    sweep: AdvisorSweepReport, usable_mib: float, raw_max: int, *, row_capped: bool
) -> str:
    """Format the Chart 1 scratchpad ceiling badge text."""
    cap_suffix = f", row cap < {raw_max} scratchpad" if row_capped else ""
    fit_txt = f"{sweep.vmem_budget_mib:.1f} MiB"
    if abs(usable_mib - sweep.vmem_budget_mib) > HEADROOM_EPS_MIB:
        return (
            f"Usable Scratchpad Ceiling: {usable_mib:.1f} MiB | "
            f"Fit: {fit_txt} (T_max={sweep.max_vmem_tokens}{cap_suffix})"
        )
    return (
        f"Usable Scratchpad Ceiling: {fit_txt} "
        f"(T_max={sweep.max_vmem_tokens} tokens{cap_suffix})"
    )


def _vmem_bar_badge_and_color(
    tok: int,
    total_mib: float,
    sweep: AdvisorSweepReport,
    *,
    row_capped: bool,
) -> tuple[str, str]:
    """Compute Chart 1 bar badge text and accent color."""
    if sweep.max_vmem_tokens <= 0:
        return "Scratchpad OOM", "#EF4444"
    passes = max(1, math.ceil(tok / sweep.max_vmem_tokens))
    if passes == 1:
        return "1 pass", "#10B981"
    is_row_cap = row_capped and total_mib <= sweep.vmem_budget_mib + HEADROOM_EPS_MIB
    return (
        f"{passes}p cap" if is_row_cap else f"{passes} passes"
    ), OVERFLOW_STATUS_COLOR


@dataclass(frozen=True, slots=True)
class _VmemChartGeom:
    """Layout geometry and per-token slopes for Chart 1 stacked VMEM bars."""

    pad_l: float
    pad_t: float
    plot_h: float
    slot_w: float
    bar_w: float
    cap_mib: float
    res_per_tok: float
    op_per_tok: float
    row_capped: bool


def _render_vmem_bar(
    canvas: _SvgCanvas,
    bar_index: int,
    bar: _VmemTickBar,
    sweep: AdvisorSweepReport,
    geom: _VmemChartGeom,
) -> None:
    """Draw one stacked Chart 1 VMEM bar, pass badge, and token tick label."""
    y_bottom = geom.pad_t + geom.plot_h
    center_x = geom.pad_l + (bar_index + 0.5) * geom.slot_w
    tok = bar.token_count
    res_mib, op_mib = geom.res_per_tok * tok, geom.op_per_tok * tok
    total_mib = bar.static_mib + res_mib + op_mib
    static_height = (bar.static_mib / geom.cap_mib) * geom.plot_h
    residual_height = (res_mib / geom.cap_mib) * geom.plot_h
    op_height = (op_mib / geom.cap_mib) * geom.plot_h
    static_y = y_bottom - static_height
    residual_y = static_y - residual_height
    op_y = residual_y - op_height
    ring_txt = format_ring_slots(bar.dense_slots, bar.expert_slots)
    segments = (
        (
            static_y,
            static_height,
            "#3b82f6",
            f"T={tok}: Adaptive Weight Ring {ring_txt} & "
            f"Scratch = {bar.static_mib:.2f} MiB",
        ),
        (
            residual_y,
            residual_height,
            "#10b981",
            f"T={tok}: On-Chip Residual Buffer [T, H] = {res_mib:.2f} MiB",
        ),
        (
            op_y,
            op_height,
            "#f59e0b",
            f"T={tok}: Shared Operator Scratchpad = "
            f"{op_mib:.2f} MiB (Total={total_mib:.1f} MiB)",
        ),
    )
    for seg_y, seg_h, color, seg_title in segments:
        canvas.rect(
            (center_x - geom.bar_w / 2.0, seg_y, geom.bar_w, seg_h),
            f'fill="{color}"',
            seg_title,
        )
    badge, fill_col = _vmem_bar_badge_and_color(
        tok, total_mib, sweep, row_capped=geom.row_capped
    )
    bar_label = f"{total_mib:.1f}M ({badge})"
    label_y = max(geom.pad_t + SVG_PAD_PX, op_y - 6.0)
    if (
        bar_index % 2 == 1
        and svg_text_width(bar_label, SVG_BADGE_FONT_PX) > geom.slot_w - 8.0
    ):
        label_y = max(geom.pad_t + SVG_PAD_PX + 14.0, label_y + 14.0)
    pill_w = svg_text_width(bar_label, SVG_BADGE_FONT_PX) + 8.0
    canvas.rect(
        (center_x - pill_w / 2.0, label_y - 11.5, pill_w, 15.0),
        'fill="#131722" fill-opacity="0.88" rx="3"',
    )
    canvas.text(
        (center_x, label_y),
        bar_label,
        anchor="middle",
        font_size=SVG_BADGE_FONT_PX,
        extra=f'font-weight="600" fill="{fill_col}"',
    )
    canvas.text(
        (center_x, y_bottom + 20.0),
        f"T={tok}",
        anchor="middle",
        font_size=12,
        extra='font-weight="600"',
    )


def _render_vmem_svg(
    sweep: AdvisorSweepReport,
    profile: ModelProfile,
    chip_spec: chips.ChipSpec,
) -> str:
    """Render Chart 1 stacked VMEM token capacity vs usable VMEM budget."""
    chart_w, chart_h, pad_l, pad_t = 960.0, 310.0, 64.0, 42.0
    plot_w, plot_h = chart_w - pad_l - 32.0, chart_h - pad_t - 50.0
    slot_w = plot_w / len(VMEM_TOKEN_TICKS)
    res_bytes = sweep.vmem_breakdown_bytes["residual_buffer_bytes"]
    res_per_tok = res_bytes / BYTES_PER_MIB
    op_per_tok = (sweep.per_token_vmem_bytes - res_bytes) / BYTES_PER_MIB
    bars = _vmem_tick_series(sweep, profile, chip_spec)
    raw_max = bars[0].raw_max_vmem_tokens
    row_capped = 0 < sweep.max_vmem_tokens < raw_max
    usable_mib = chip_spec.vmem_usable_bytes / BYTES_PER_MIB
    max_total = max(
        bar.static_mib + (res_per_tok + op_per_tok) * bar.token_count for bar in bars
    )
    cap_mib = max(usable_mib * 1.15, sweep.vmem_budget_mib * 1.15, max_total * 1.08)
    geom = _VmemChartGeom(
        pad_l=pad_l,
        pad_t=pad_t,
        plot_h=plot_h,
        slot_w=slot_w,
        bar_w=slot_w / 1.8,
        cap_mib=cap_mib,
        res_per_tok=res_per_tok,
        op_per_tok=op_per_tok,
        row_capped=row_capped,
    )

    canvas = _SvgCanvas(chart_w, chart_h, with_border=False)
    canvas.rect(
        (pad_l, pad_t, plot_w, plot_h),
        f'fill="{CHART_BG}" stroke="{CHART_GRID}" rx="6"',
    )
    x_right = pad_l + plot_w
    if usable_mib > sweep.vmem_budget_mib:
        y_use = pad_t + plot_h - min(1.0, usable_mib / cap_mib) * plot_h
        canvas.line(
            (pad_l, y_use),
            (x_right, y_use),
            'fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="4,4"',
        )
    y_fit = pad_t + plot_h - min(1.0, sweep.vmem_budget_mib / cap_mib) * plot_h
    canvas.line(
        (pad_l, y_fit),
        (x_right, y_fit),
        'fill="none" stroke="#EF4444" stroke-width="2.5" stroke-dasharray="8,5"',
    )
    cap_label = _vmem_cap_badge(sweep, usable_mib, raw_max, row_capped=row_capped)
    box_w = svg_text_width(cap_label, SVG_BADGE_FONT_PX) + 16.0
    box_x = max(pad_l, x_right - box_w - 4.0)
    canvas.rect(
        (box_x, pad_t - 26.0, box_w, 22.0),
        'fill="var(--card-inner, #1C1E32)" stroke="#EF4444" stroke-width="1.5" rx="4"',
    )
    canvas.text(
        (box_x + box_w / 2.0, pad_t - 11.0),
        cap_label,
        anchor="middle",
        font_size=SVG_BADGE_FONT_PX,
        extra='font-weight="700" fill="#FCA5A5"',
    )

    for bar_index, bar in enumerate(bars):
        _render_vmem_bar(canvas, bar_index, bar, sweep, geom)
    canvas.text(
        (pad_l + plot_w / 2.0, chart_h - 10.0),
        "Active Tokens per Step (T) | Blue: Adaptive Weight Ring & Scratch | "
        "Green: [T, H] Residual | Amber: Operator Scratchpad",
        anchor="middle",
        font_size=12,
        extra=f'fill="{MUTED}"',
    )
    return canvas.render()


def _row_limits(regime_entry: RegimeEntry) -> tuple[int, int, int]:
    """Return `(whole_step_max_tokens, single_layer_max_tokens, ridge_tokens)`."""
    ceils = {
        str(scope_dict["scope"]): _scalar_int(scope_dict.get("max_vmem_tokens"))
        for scope_dict in regime_entry.scopes
        if scope_dict.get("feasible")
    }
    return (
        ceils.get("whole_step", 0),
        ceils.get("single_layer", 0),
        round(_require_metric_float(regime_entry.metrics, "compute_bound_at")),
    )


def _scope_floor_us(regime_entry: RegimeEntry, scope_name: str) -> float:
    """Return the peak floor latency of `scope_name` when feasible, else 0.0."""
    for scope_dict in regime_entry.scopes:
        if scope_dict.get("scope") == scope_name and scope_dict.get("feasible"):
            return _scalar_float(scope_dict.get("step_bound_us"))
    return 0.0


def _tokens_to_x(
    token_count: float, x_start: float, plot_width_px: float, log_hi: float
) -> float:
    """Map tokens per core onto a horizontal log2 pixel coordinate."""
    return x_start + math.log2(max(1.0, float(token_count))) / log_hi * plot_width_px


def _dot_plot_row_view(
    entry: RegimeEntry,
) -> tuple[str, str, str, str]:
    """Return `(right_label, marker_color, text_extra, status_note)` for Chart 2."""
    status = _regime_ui_status(entry)
    unit_suffix = format_step_floor_suffix(entry.step_floor_kind)
    base_label = (
        f"{entry.recommended_scope}, {entry.step_bound_us:,.0f} us{unit_suffix}"
    )
    if status == "invalid_config":
        return (
            f"INVALID CONFIG ({base_label})",
            INVALID_STATUS_COLOR,
            f'fill="{INVALID_STATUS_TEXT_COLOR}"',
            entry.verdict,
        )
    if status == "infeasible":
        return (
            f"Infeasible ({base_label})",
            INFEASIBLE_DIMMED_COLOR,
            f'fill="{MUTED}" opacity="0.6"',
            "infeasible",
        )
    if status == "overflow":
        ovf_note = _overflow_note(
            hbm_fits=entry.hbm_fits, hbm_pool_overflow=entry.hbm_pool_overflow
        )
        color = SCOPE_MARKS.get(entry.recommended_scope, ("#cbd5e1", "circle"))[0]
        return f"{base_label}{ovf_note}", color, f'fill="{MUTED}"', ovf_note.strip()
    color = SCOPE_MARKS.get(entry.recommended_scope, ("#cbd5e1", "circle"))[0]
    return base_label, color, f'fill="{MUTED}"', "ok"


@dataclass(frozen=True, slots=True)
class _DotPlotGeom:
    """Shared layout geometry and scale bounds for Chart 2 dot plots."""

    x_start: float
    x_end: float
    plot_w: float
    row_h: float
    top_y: float
    bottom_y: float
    legend_y: float
    width_px: float
    log_hi: float
    ticks: tuple[int, ...]


def _compute_dot_plot_geom(
    regimes: Sequence[RegimeEntry],
    row_limits: Sequence[tuple[int, int, int]],
    row_views: Sequence[tuple[str, str, str, str]],
    mark_labels: Sequence[str],
    title: str,
) -> _DotPlotGeom:
    """Compute bounding widths, vertical layout coordinates, and log2 ticks."""
    plot_w, row_h, top_base, mark_step = 520.0, 28.0, 34.0, 20.0
    right_labels = [view[0] for view in row_views]
    label_w = max((svg_text_width(entry.label) for entry in regimes), default=0.0)
    right_w = max((svg_text_width(text) for text in right_labels), default=0.0)
    x_start = SVG_PAD_PX + label_w + SVG_GAP_PX
    x_end = x_start + plot_w
    hi_tokens = max(
        [
            MIN_PLOT_TOKENS,
            *(entry.active_tokens for entry in regimes),
            *(tok for lims in row_limits for tok in lims if tok > 0),
        ]
    )
    ticks = tuple(tick for tick in SVG_TICKS if tick <= hi_tokens)
    log_hi = math.log2(max(hi_tokens, ticks[-1]))
    width_px = max(
        x_end + SVG_GAP_PX + right_w + SVG_PAD_PX,
        2.0 * SVG_PAD_PX + svg_text_width(title, SVG_TITLE_FONT_PX),
        *(
            x_start + 18.0 + svg_text_width(mark_label) + SVG_PAD_PX
            for mark_label in mark_labels
        ),
        *(
            2.0 * SVG_PAD_PX
            + 24.0
            + svg_text_width(f"{scope_name}: {DISPLAY_SCOPE_HINTS[scope_name]}")
            for scope_name in SCOPE_MARKS
        ),
    )
    top_y = top_base + mark_step * len(DOT_PLOT_MARKS) + 8.0
    bottom_y = top_y + row_h * len(regimes)
    return _DotPlotGeom(
        x_start=x_start,
        x_end=x_end,
        plot_w=plot_w,
        row_h=row_h,
        top_y=top_y,
        bottom_y=bottom_y,
        legend_y=bottom_y + 60.0,
        width_px=width_px,
        log_hi=log_hi,
        ticks=ticks,
    )


@dataclass(frozen=True, slots=True)
class _DotPlotRowSpec:
    """Normalized per-row data for Chart 2 dot-plot rendering."""

    entry: RegimeEntry
    limits: tuple[int, int, int]
    right_label: str
    color: str
    text_extra: str
    status_note: str


def _render_dot_plot_row(
    canvas: _SvgCanvas,
    idx: int,
    row: _DotPlotRowSpec,
    geom: _DotPlotGeom,
) -> None:
    """Render one regime row with limit markers, scope point, and tooltip."""
    entry = row.entry
    center_y = geom.top_y + geom.row_h * idx + geom.row_h / 2.0
    for (mark_name, mark_color), limit_tokens in zip(
        DOT_PLOT_MARKS, row.limits, strict=True
    ):
        if limit_tokens > 0:
            mark_x = _tokens_to_x(limit_tokens, geom.x_start, geom.plot_w, geom.log_hi)
            canvas.line(
                (mark_x, center_y - 9.0),
                (mark_x, center_y + 9.0),
                f'fill="none" stroke="{mark_color}" stroke-width="3"',
                title=f"{entry.label}: {mark_name} = {limit_tokens:,} tokens/core",
            )
    shape = SCOPE_MARKS.get(entry.recommended_scope, ("#cbd5e1", "circle"))[1]
    row_line_attr = (
        f'fill="none" stroke="{CHART_GRID}" stroke-width="1.5" stroke-dasharray="2,4"'
    )
    canvas.line((geom.x_start, center_y), (geom.x_end, center_y), row_line_attr)
    canvas.text(
        (geom.x_start - SVG_GAP_PX / 2.0, center_y + 4.5), entry.label, anchor="end"
    )
    core_note = f"core={entry.core_support}, core_ready={entry.core_ready_scope}"
    if entry.core_blockers:
        core_note = f"{core_note}, blocked by {', '.join(entry.core_blockers)}"
    tip = (
        f"{entry.label}: {entry.active_tokens} tokens/core, "
        f"AI {entry.step_arithmetic_intensity} FLOP/B, {entry.layout} -> "
        f"{entry.recommended_scope} ({entry.recommended_moe_mode}), "
        f"{entry.step_bound_us:.1f} us [{row.status_note}; {core_note}]"
    )
    x_tok = _tokens_to_x(entry.active_tokens, geom.x_start, geom.plot_w, geom.log_hi)
    canvas.marker(shape, (x_tok, center_y), row.color, tip)
    canvas.text(
        (geom.x_end + SVG_GAP_PX, center_y + 4.5),
        row.right_label,
        extra=row.text_extra,
    )


def _render_dot_plot_footer(canvas: _SvgCanvas, geom: _DotPlotGeom) -> None:
    """Render Chart 2 horizontal log2 tick axis and scope legend."""
    axis_attr = f'fill="none" stroke="{MUTED}" stroke-width="1.5"'
    muted_attr = f'fill="{MUTED}"'
    canvas.line((geom.x_start, geom.bottom_y), (geom.x_end, geom.bottom_y), axis_attr)
    for tick in geom.ticks:
        tick_x = _tokens_to_x(tick, geom.x_start, geom.plot_w, geom.log_hi)
        canvas.line((tick_x, geom.bottom_y), (tick_x, geom.bottom_y + 5.0), axis_attr)
        canvas.text(
            (tick_x, geom.bottom_y + 22.0),
            f"{tick:,}",
            anchor="middle",
            extra=muted_attr,
        )
    canvas.text(
        ((geom.x_start + geom.x_end) / 2.0, geom.bottom_y + 44.0),
        "Active tokens per core per step (log scale)",
        anchor="middle",
    )
    for idx, (scope_name, (color, shape)) in enumerate(SCOPE_MARKS.items()):
        legend_y_pos = geom.legend_y + 22.0 * idx
        canvas.marker(shape, (SVG_PAD_PX + 8.0, legend_y_pos - 4.5), color, scope_name)
        canvas.text(
            (SVG_PAD_PX + 24.0, legend_y_pos),
            f"{scope_name}: {DISPLAY_SCOPE_HINTS[scope_name]}",
        )


def render_regime_dot_plot_svg(sweep: AdvisorSweepReport) -> str:
    """Render Chart 2: active tokens per core vs on-chip limits on a log2 axis."""
    regimes = sweep.regimes
    top_base, mark_step = 34.0, 20.0
    row_limits = [_row_limits(entry) for entry in regimes]
    row_views = [_dot_plot_row_view(entry) for entry in regimes]
    mark_labels = [f"{name} (this row's layout)" for name, _ in DOT_PLOT_MARKS]
    title = "Where each workload lands: tokens per core vs on-chip limits"
    geom = _compute_dot_plot_geom(regimes, row_limits, row_views, mark_labels, title)
    canvas = _SvgCanvas(geom.width_px, geom.legend_y + 22.0 * len(SCOPE_MARKS) + 12.0)
    canvas.text(
        (SVG_PAD_PX, 24.0),
        title,
        font_size=SVG_TITLE_FONT_PX,
        extra='font-weight="700"',
    )
    for idx, ((_, mark_color), mark_label) in enumerate(
        zip(DOT_PLOT_MARKS, mark_labels, strict=True)
    ):
        label_y = top_base + mark_step * (idx + 1)
        canvas.line(
            (geom.x_start + 4.0, label_y - 11.0),
            (geom.x_start + 4.0, label_y + 3.0),
            f'fill="none" stroke="{mark_color}" stroke-width="3"',
        )
        canvas.text(
            (geom.x_start + 14.0, label_y), mark_label, extra=f'fill="{mark_color}"'
        )
    for idx, (entry, limits, view) in enumerate(
        zip(regimes, row_limits, row_views, strict=True)
    ):
        row_spec = _DotPlotRowSpec(
            entry=entry,
            limits=limits,
            right_label=view[0],
            color=view[1],
            text_extra=view[2],
            status_note=view[3],
        )
        _render_dot_plot_row(canvas, idx, row_spec, geom)
    _render_dot_plot_footer(canvas, geom)
    return canvas.render()


@dataclass(frozen=True, slots=True)
class _BandRow:
    """Normalized row payload for the shared latency-band whisker SVG renderer."""

    label: str
    floor_us: float
    upper_us: float
    color: str
    min_us_for_domain: float
    right_label: str
    per_op_us: float = 0.0
    achievable_us: float | None = None
    status: ScopeUiStatus = "ok"


@dataclass(frozen=True, slots=True)
class _BandAxisGeom:
    """Shared axis geometry passed into per-row latency-band rendering."""

    domain: tuple[float, float]
    x_start: float
    x_end: float
    plot_width_px: float
    row_attr: str
    muted_attr: str


def _latency_to_x(
    value_us: float, domain: tuple[float, float], x_start: float, plot_width_px: float
) -> float:
    """Map latency in microseconds onto a clamped horizontal log10 coordinate."""
    domain_min, domain_max = domain
    clamped = max(domain_min, min(domain_max, float(value_us)))
    log_min, log_max = math.log10(domain_min), math.log10(domain_max)
    frac = (math.log10(clamped) - log_min) / max(0.01, log_max - log_min)
    return x_start + max(0.0, min(1.0, frac)) * plot_width_px


def _decade_grid_ticks(domain_min: float, domain_max: float) -> list[float]:
    """Generate 1-2-5 decade grid ticks falling inside `[domain_min, domain_max]`."""
    ticks: list[float] = []
    decade = 10.0 ** math.floor(math.log10(max(1.0, domain_min)))
    while decade <= domain_max:
        ticks.extend(
            decade * mult
            for mult in DECADE_MULTS
            if domain_min <= decade * mult <= domain_max
        )
        decade *= 10.0
    if not ticks and domain_max >= domain_min:
        return [round((domain_min + domain_max) / 2.0, 1)]
    return ticks


def _render_band_row(
    canvas: _SvgCanvas,
    row: _BandRow,
    center_y: float,
    geom: _BandAxisGeom,
) -> None:
    """Render one row of a latency-band SVG, dimming infeasible or invalid entries."""
    canvas.line((geom.x_start, center_y), (geom.x_end, center_y), geom.row_attr)
    if row.status in ("infeasible", "invalid_config"):
        dim_extra = (
            f'fill="{INVALID_STATUS_TEXT_COLOR}" opacity="0.7"'
            if row.status == "invalid_config"
            else f'fill="{INFEASIBLE_DIMMED_COLOR}" opacity="0.55"'
        )
        canvas.text(
            (geom.x_start - SVG_GAP_PX / 2.0, center_y + 4.5),
            row.label,
            anchor="end",
            extra=dim_extra,
        )
        canvas.text(
            (geom.x_end + SVG_GAP_PX, center_y + 4.5),
            row.right_label,
            extra=dim_extra,
        )
        return
    canvas.text(
        (geom.x_start - SVG_GAP_PX / 2.0, center_y + 4.5),
        row.label,
        anchor="end",
    )
    x_lo = _latency_to_x(row.floor_us, geom.domain, geom.x_start, geom.plot_width_px)
    x_hi = max(
        x_lo,
        _latency_to_x(row.upper_us, geom.domain, geom.x_start, geom.plot_width_px),
    )
    canvas.whisker((x_lo, x_hi, center_y), row.color, row.floor_us, row.upper_us)
    if row.per_op_us > 0.0:
        per_op_x = _latency_to_x(
            row.per_op_us, geom.domain, geom.x_start, geom.plot_width_px
        )
        canvas.circle(
            (per_op_x, center_y),
            4.0,
            'fill="#EF4444" opacity="0.9"',
            title=(
                f"per_op floor: {row.per_op_us:,.1f} us "
                f"({row.per_op_us - row.floor_us:+,.1f} us)"
            ),
        )
    canvas.circle(
        (x_lo, center_y),
        5.0,
        f'fill="{escape_html(row.color)}" stroke="{CHART_BG}" stroke-width="1.5"',
        title=f"{row.label} floor: {row.floor_us:,.1f} us",
    )
    if row.achievable_us is not None:
        achievable_x = _latency_to_x(
            row.achievable_us, geom.domain, geom.x_start, geom.plot_width_px
        )
        canvas.marker(
            "diamond",
            (achievable_x, center_y),
            row.color,
            f"{row.label} achievable: {row.achievable_us:,.1f} us",
        )
    canvas.text(
        (geom.x_end + SVG_GAP_PX, center_y + 4.5),
        row.right_label,
        extra=geom.muted_attr,
    )


def _render_latency_band_svg(
    rows: Sequence[_BandRow], title: str, legend: str, plot_width_px: float
) -> str:
    """Render horizontal log10 latency uncertainty whiskers with dynamic gridlines."""
    row_h, top_y, bottom_pad = 28.0, 62.0, 38.0
    label_w = max((svg_text_width(row.label) for row in rows), default=80.0)
    right_w = max((svg_text_width(row.right_label) for row in rows), default=0.0)
    x_start = SVG_PAD_PX + label_w + SVG_GAP_PX
    x_end = x_start + plot_width_px
    active_rows = [row for row in rows if row.status in ("ok", "overflow")]
    min_us = min(
        (row.min_us_for_domain for row in active_rows if row.min_us_for_domain > 0.0),
        default=50.0,
    )
    max_us = max(
        [
            10.0,
            *(row.upper_us for row in active_rows),
            *(row.per_op_us for row in active_rows),
            *(row.achievable_us or 0.0 for row in active_rows),
        ]
    )
    domain_min = max(1.0, min_us * 0.75)
    domain = (domain_min, max(domain_min * 1.25, max_us * 1.15))
    width_px = max(
        x_end + SVG_GAP_PX + right_w + SVG_PAD_PX,
        2.0 * SVG_PAD_PX + svg_text_width(title, SVG_TITLE_FONT_PX),
        2.0 * SVG_PAD_PX + svg_text_width(legend),
    )
    bottom_y = top_y + row_h * len(rows)
    canvas = _SvgCanvas(width_px, bottom_y + bottom_pad)
    canvas.text(
        (SVG_PAD_PX, 24.0),
        title,
        font_size=SVG_TITLE_FONT_PX,
        extra='font-weight="700"',
    )
    muted_attr = f'fill="{MUTED}"'
    canvas.text((SVG_PAD_PX, 46.0), legend, extra=muted_attr)
    grid_attr = (
        f'fill="none" stroke="{CHART_GRID}" stroke-width="1.5" stroke-dasharray="3,3"'
    )
    for grid_us in _decade_grid_ticks(domain[0], domain[1]):
        grid_x = _latency_to_x(grid_us, domain, x_start, plot_width_px)
        canvas.line((grid_x, top_y), (grid_x, bottom_y), grid_attr)
        tick_label = (
            f"{grid_us / US_PER_MS:g}ms" if grid_us >= US_PER_MS else f"{grid_us:g}us"
        )
        canvas.text(
            (grid_x, bottom_y + 18.0), tick_label, anchor="middle", extra=muted_attr
        )

    geom = _BandAxisGeom(
        domain=domain,
        x_start=x_start,
        x_end=x_end,
        plot_width_px=plot_width_px,
        row_attr=(
            f'fill="none" stroke="{CHART_GRID}" '
            'stroke-width="1.5" stroke-dasharray="2,4"'
        ),
        muted_attr=muted_attr,
    )
    for idx, row in enumerate(rows):
        _render_band_row(canvas, row, top_y + row_h * idx + row_h / 2.0, geom)
    return canvas.render()


def render_step_band_svg(sweep: AdvisorSweepReport) -> str:
    """Render Chart 3 one-sided upward uncertainty whiskers across regimes."""
    rows: list[_BandRow] = []
    for entry in sweep.regimes:
        status = _regime_ui_status(entry)
        hi_us = max(float(entry.step_bound_us), float(entry.step_upper_us))
        unit_suffix = format_step_floor_suffix(entry.step_floor_kind)
        base_band = f"{entry.step_bound_us:,.1f} ~ {hi_us:,.1f} us{unit_suffix}"
        if status == "invalid_config":
            right_label = f"{base_band} (INVALID CONFIG)"
        elif status == "infeasible":
            rec_reason = str(
                recommended_scope_dict(entry).get("reason") or "infeasible"
            )
            right_label = f"Infeasible: {rec_reason}"
        elif status == "overflow":
            overflow_suffix = _overflow_note(
                hbm_fits=entry.hbm_fits,
                hbm_pool_overflow=entry.hbm_pool_overflow,
            )
            right_label = f"{base_band}{overflow_suffix}"
        else:
            right_label = base_band
        rows.append(
            _BandRow(
                label=entry.label,
                floor_us=float(entry.step_bound_us),
                upper_us=hi_us,
                color=SCOPE_MARKS.get(entry.recommended_scope, ("#38bdf8", "circle"))[
                    0
                ],
                min_us_for_domain=float(entry.step_bound_us),
                right_label=right_label,
                per_op_us=_scope_floor_us(entry, "per_op")
                if entry.recommended_scope != "per_op"
                else 0.0,
                status=status,
            )
        )
    return _render_latency_band_svg(
        rows,
        "One-sided upward step latency bands: Peak Floor to Peak Upper (us)",
        "dot: floor of the recommended scope | bar: up to the upper bound | "
        "red dot: per_op floor at the same inputs",
        520.0,
    )


def _render_single_scope_band_svg(advisor_report: AdvisorReport) -> str:
    """Render Chart 4 scope step latency comparison for a single `AdvisorReport`."""
    unit_suffix = format_step_floor_suffix(advisor_report.step_floor_kind)
    rows: list[_BandRow] = []
    for scope_est in advisor_report.scopes:
        status = scope_ui_status(
            feasible=scope_est.feasible,
            verdict=advisor_report.verdict,
            hbm_fits=advisor_report.hbm_fits,
            hbm_pool_overflow=advisor_report.hbm_pool_overflow,
            max_vmem_tokens=scope_est.max_vmem_tokens,
        )
        hi_us = max(scope_est.step_bound_us, scope_est.step_upper_us)
        min_dom = scope_est.step_bound_us
        base_band = f"{scope_est.step_bound_us:,.1f} ~ {hi_us:,.1f} us{unit_suffix}"
        if status == "invalid_config":
            right_label = f"{base_band} (INVALID CONFIG)"
        elif status == "infeasible":
            right_label = f"Infeasible: {scope_est.reason or 'infeasible'}"
        elif status == "overflow":
            overflow_suffix = _overflow_note(
                hbm_fits=advisor_report.hbm_fits,
                hbm_pool_overflow=advisor_report.hbm_pool_overflow,
            )
            right_label = f"{base_band}{overflow_suffix}"
        else:
            right_label = base_band
        rows.append(
            _BandRow(
                label=scope_est.scope,
                floor_us=scope_est.step_bound_us,
                upper_us=hi_us,
                color=SCOPE_MARKS.get(scope_est.scope, ("#38bdf8", "circle"))[0],
                min_us_for_domain=min_dom,
                right_label=right_label,
                achievable_us=scope_est.step_achievable_us
                if status in ("ok", "overflow")
                else None,
                status=status,
            )
        )
    return _render_latency_band_svg(
        rows,
        "Scope Step Latency Comparison: Peak Floor Band and Achievable Estimate (us)",
        "dot: peak floor | bar: peak upper | diamond: derated achievable",
        460.0,
    )


def _render_fact_table(rows: Sequence[tuple[str, str, str]]) -> str:
    """Render `(label, value_html, source_text)` rows into a `.facts-table`."""
    body = "".join(
        f"<tr><td>{escape_html(label)}</td><td>{val_html}</td>"
        f'<td><span class="fact-src">{escape_html(src)}</span></td></tr>'
        for label, val_html, src in rows
    )
    return f'<table class="facts-table">{body}</table>'


def _hardware_fact_rows(
    sweep: AdvisorSweepReport,
    chip_spec: chips.ChipSpec,
    chip_sources: Mapping[str, str],
) -> list[tuple[str, str, str]]:
    """Build `(label, value_html, source)` hardware rows for the top facts card."""
    vmem_mib = chip_spec.vmem_usable_bytes / BYTES_PER_MIB
    hbm_bw_gb_s = chip_spec.hbm_bw_bytes_per_s / BYTES_PER_GB
    fp8_tflops, bf16_tflops = (
        chip_spec.fp8_flops_per_s / TFLOPS_DIVISOR,
        chip_spec.bf16_flops_per_s / TFLOPS_DIVISOR,
    )
    ici_egress_gb_s = chip_spec.ici_egress_bw_bytes_per_s / BYTES_PER_GB
    ici_link_gb_s = chip_spec.ici_link_bw_bytes_per_s / BYTES_PER_GB
    spec_rows = [
        (
            "Usable Scratchpad / Core",
            f"<strong>{vmem_mib:.1f} MiB</strong>",
            "vmem_usable_bytes",
            "Hardware Spec",
        ),
        (
            "Scratchpad Fit Budget / Core",
            f"<strong>{sweep.vmem_budget_mib:.1f} MiB</strong>",
            "vmem_fit_headroom_bytes",
            "DERIVED: usable scratchpad minus fit headroom",
        ),
        (
            "HBM Capacity / Core",
            f"<strong>{sweep.parallelism.hbm_capacity_gb:.1f} GB</strong>",
            "hbm_capacity_bytes",
            "Hardware Spec",
        ),
        (
            "HBM Bandwidth / Core",
            f"<strong>{hbm_bw_gb_s:,.0f} GB/s</strong>",
            "hbm_bw_bytes_per_s",
            "Hardware Spec",
        ),
        (
            "Peak Compute / Core",
            (
                f"<strong>{fp8_tflops:,.0f} TFLOP/s (FP8) &middot; "
                f"{bf16_tflops:,.0f} TFLOP/s (BF16)</strong>"
                if chip_spec.native_ocp_fp8
                else (
                    f"<strong>{bf16_tflops:,.0f} TFLOP/s (BF16; no native FP8)</strong>"
                )
            ),
            "fp8_flops_per_s" if chip_spec.native_ocp_fp8 else "bf16_flops_per_s",
            "Hardware Spec",
        ),
        (
            "ICI Interconnect Egress",
            f"<strong>{ici_egress_gb_s:,.0f} GB/s/core</strong>",
            "ici_egress_bw_bytes_per_s",
            "Hardware Spec",
        ),
        (
            "ICI Link (all-reduce transfer)",
            f"<strong>{ici_link_gb_s:,.0f} GB/s/link</strong>",
            "ici_link_bw_bytes_per_s",
            "Hardware Spec",
        ),
    ]
    rows: list[tuple[str, str, str]] = []
    for label, value_html, key, default_source in spec_rows:
        source_val = chip_sources.get(key, default_source)
        if label == "Peak Compute / Core" and chip_spec.native_ocp_fp8:
            bf16_source = chip_sources.get("bf16_flops_per_s", "")
            if bf16_source and bf16_source != source_val:
                source_val = f"{source_val} / {bf16_source}"
        rows.append((label, value_html, source_val))
    if load_cap_line := vector_register_load_cap_line(chip_spec):
        rows.insert(
            4,
            (
                "Vector Register Load Cap",
                f'<span class="fact-src">{escape_html(load_cap_line)}</span>',
                "Vector register bandwidth check",
            ),
        )
    return rows


def _model_fact_rows(
    model_profile: ModelProfile, model_sources: Mapping[str, str]
) -> list[tuple[str, str, str]]:
    """Build `(label, value_html, source)` model geometry and dtype rows."""
    attention_desc = (
        f"attn_heads={model_profile.num_attention_heads}, "
        f"kv_heads={model_profile.num_kv_heads}, head_dim={model_profile.head_dim}"
    )
    if has_dsa_profile(model_profile):
        attention_desc += (
            f", top-k={model_profile.index_topk} "
            f"({model_profile.num_indexer_layers} indexer layers)"
        )
    has_moe = model_profile.num_experts > 0
    moe_desc = (
        f"experts={model_profile.num_experts} routed experts, "
        f"top_k={model_profile.top_k}, "
        f"intermediate={model_profile.moe_intermediate_size}"
        if has_moe
        else "Dense MLP"
    )
    dtype_warning = (
        f" {_badge('assumed', 'WARNING: default dtype (no quantization_config)')}"
        if model_profile.dtype_source.startswith("default")
        else ""
    )
    expert_part = (
        f"expert={escape_html(model_profile.expert_dtype)}, " if has_moe else ""
    )
    dtype_html = (
        f"<strong>weight={escape_html(model_profile.weight_dtype)}, {expert_part}"
        f"kv={escape_html(model_profile.kv_dtype)}, "
        f"state={escape_html(model_profile.state_dtype)}</strong>{dtype_warning}"
    )
    layers_html = (
        f"<strong>{model_profile.num_layers} layers &middot; "
        f"hidden={model_profile.hidden_size}</strong>"
    )
    spec_rows = (
        (
            "Source Configuration",
            f"<strong>{escape_html(model_profile.model_type)}</strong>",
            "config",
            "HF config.json",
        ),
        ("Layers & Hidden Size", layers_html, "num_layers", "HF config.json"),
        (
            "Attention Geometry",
            f"<strong>{escape_html(attention_desc)}</strong>",
            "attention_heads",
            "HF config.json",
        ),
        (
            "MoE / MLP Structure",
            f"<strong>{escape_html(moe_desc)}</strong>",
            "moe",
            "Dense MLP",
        ),
        ("Weight & KV Dtypes", dtype_html, "dtypes", "HF config.json"),
    )
    return [
        (label, value_html, model_sources.get(key, default_source))
        for label, value_html, key, default_source in spec_rows
    ]


def _select_prior_metric(regimes: Sequence[RegimeEntry], key: str) -> ProvenanceMetric:
    """Return the first `MEASURED` entry for `key`, else row 0's metric."""
    first_metrics = regimes[0].metrics
    _require_metric_float(first_metrics, key)
    for entry in regimes:
        if key in entry.metrics and entry.metrics[key]["tag"] == "MEASURED":
            _require_metric_float(entry.metrics, key)
            return entry.metrics[key]
    return first_metrics[key]


def _render_facts_ledger_card(
    sweep: AdvisorSweepReport,
    model_profile: ModelProfile,
    chip_spec: chips.ChipSpec,
) -> str:
    """Render the top Hardware & Model Specifications ledger HTML card."""
    chip_sources = sweep.chip_sources or (chip_spec.sources or {})
    measured = [
        entry.metrics[key]
        for entry in sweep.regimes
        for key in CALIBRATED_PRIOR_KEYS
        if key in entry.metrics
        and entry.metrics[key]["tag"] == "MEASURED"
        and not str(entry.metrics[key].get("source", "")).startswith(
            "caller WorkloadSpec."
        )
    ]
    dcn_provenance = (
        sweep.disagg_handoff.dcn_provenance
        if sweep.disagg_handoff is not None
        else "ASSUMED"
    )
    is_calibrated = bool(measured) or dcn_provenance == "MEASURED"
    if is_calibrated:
        source_label = measured[0]["source"] if measured else "dcn_bw_gbps"
        cal_badge = (
            f"{_badge('measured', 'CALIBRATED TRACE')} "
            f'<span class="cal-source">Source: {_code(source_label)}</span>'
        )
    else:
        hint = (
            f"{CALIBRATE_CMD} --trace &lt;trace.xplane.pb&gt; "
            f"--model {escape_html(sweep.model)} --out measurements.json"
        )
        cal_badge = (
            f"{_badge('assumed', 'UNCALIBRATED PRIORS')} "
            f'<span class="cal-hint">Calibrate via: {_code(hint, raw=True)}</span>'
        )
    measured_tail = (
        _prov_tag("MEASURED")
        if is_calibrated
        else f'<span class="kpi-sub">MEASURED: none yet (run {CALIBRATE_CMD})</span>'
    )
    legend = _prov_tag("DERIVED") + _prov_tag("ASSUMED") + measured_tail
    meshes = [
        f"{role}: {_code(sweep.submodule_labels[role])}"
        for role in ROLE_DISPLAY_ORDER
        if role in sweep.submodule_labels
    ]
    meshes_html = (
        _sub(f"Sublayer meshes: {' &middot; '.join(meshes)}") if meshes else ""
    )
    prior_items: list[tuple[str, str, object]] = []
    if sweep.regimes:
        launch_metric = _select_prior_metric(sweep.regimes, "launch_gap_us")
        collective_metric = _select_prior_metric(sweep.regimes, "collective_latency_us")
        coverage_metric = _select_prior_metric(sweep.regimes, "step_coverage")
        prior_items.extend(
            [
                (
                    "Launch Gap:",
                    escape_html(f"{launch_metric['value']} us"),
                    launch_metric["tag"],
                ),
                (
                    "Collective Latency:",
                    escape_html(f"{collective_metric['value']} us/hop"),
                    collective_metric["tag"],
                ),
                (
                    "Step Coverage:",
                    escape_html(f"{coverage_metric['value']}"),
                    coverage_metric["tag"],
                ),
            ]
        )
    if (handoff := sweep.disagg_handoff) is not None:
        handoff_low_ms, handoff_high_ms = handoff.dcn_xfer_bracket_ms
        handoff_desc = (
            f"{handoff.dcn_bw_gbps:.0f} Gbps/chip ({handoff.total_wire_mb:.1f} MB "
            f"&rarr; {handoff.dcn_xfer_ms:.2f} ms "
            f"[{handoff_low_ms:.2f}..{handoff_high_ms:.2f} ms])"
        )
        prior_items.append(
            (
                f"Host DCN Hand-Off ({handoff.isl} tok):",
                handoff_desc,
                handoff.dcn_provenance,
            )
        )
    empty_priors = (
        ""
        if sweep.regimes
        else '<div class="prior-item">'
        '<span class="prior-name">No regime rows evaluated.</span></div>'
    )
    priors_html = empty_priors + "".join(
        f'<div class="prior-item"><span class="prior-name">{label}</span>'
        f'<span class="prior-val">{_code(value_html, raw=True)}</span>'
        f"{_prov_tag(provenance_tag)}</div>"
        for label, value_html, provenance_tag in prior_items
    )
    hardware_table = _render_fact_table(
        _hardware_fact_rows(sweep, chip_spec, chip_sources)
    )
    model_table = _render_fact_table(
        _model_fact_rows(model_profile, sweep.model_sources)
    )
    ledger_sub = _sub(
        "Sourced specs below; values computed from them are tagged DERIVED "
        "in the KPI cards and in each row's number ledger"
    )
    return (
        '<div class="card facts-card"><div class="facts-header"><div>'
        '<h2 class="section-title">'
        "Hardware &amp; Model Architecture Specifications</h2>"
        f'{ledger_sub}</div><div class="prov-legend">{legend}</div></div>'
        f'{meshes_html}<div class="facts-grid">'
        f'<div class="facts-col"><h3>Hardware Specifications '
        f"({_code(sweep.chip)})</h3>{hardware_table}</div>"
        f'<div class="facts-col"><h3>Model Architecture Dimensions '
        f"({_code(sweep.model)})</h3>{model_table}</div></div>"
        '<div class="priors-bar"><div class="priors-header">'
        '<span class="priors-title">'
        "Runtime Priors &amp; Empirical Calibration Status</span>"
        f"<div>{cal_badge}</div></div>"
        f'<div class="priors-items">{priors_html}</div></div></div>'
    )


def _render_scope_verdict_tag(verdict_str: str, recommended_scope: str) -> str:
    """Render the primary verdict pill tag and optional tie/invalid subtitle."""
    if verdict_str.startswith("invalid_config("):
        reasons = verdict_str.removeprefix("invalid_config(").removesuffix(")").strip()
        return '<span class="verdict-tag verdict-invalid">INVALID CONFIG</span>' + _sub(
            _code(reasons)
        )
    if verdict_str.startswith("tie(measure:"):
        knob = verdict_str.removeprefix("tie(measure:").removesuffix(")").strip()
        return '<span class="verdict-tag verdict-tie">TIE</span>' + _sub(
            f"measure: {_code(knob)}"
        )
    scope_label = SCOPE_LABELS_HTML.get(recommended_scope, "SEPARATE OPS")
    tag_cls = (
        "verdict-fusion"
        if recommended_scope in MEGAKERNEL_LABELS
        else (
            "verdict-layer"
            if recommended_scope == "single_layer"
            else "verdict-separate"
        )
    )
    tag_html = f'<span class="verdict-tag {tag_cls}">{scope_label}</span>'
    if verdict_str.startswith("tie(objective_split:"):
        split = (
            verdict_str.removeprefix("tie(objective_split:").removesuffix(")").strip()
        )
        tag_html += _sub(f"layout split: {_code(split)}")
    return tag_html


def _core_readiness_badge_and_clause(
    core_support: str,
    core_ready_scope: str,
    core_blockers: Sequence[str],
) -> tuple[str, str]:
    """Build Core Readiness `.badge` span and optional `blocked by:` HTML clause."""
    blockers_text = ", ".join(core_blockers)
    if core_support == "outside_core_limits" or blockers_text:
        shown_blockers = blockers_text or "none"
        tooltip = f"core_ready_scope={core_ready_scope}; blocked by: {shown_blockers}"
        blocker_clause = f" &middot; blocked by: {_code(shown_blockers)}"
    else:
        tooltip = f"core_ready_scope={core_ready_scope}"
        blocker_clause = ""
    core_badge = _badge(core_support, escape_html(core_support), title=tooltip)
    return core_badge, blocker_clause


def _render_core_readiness_sub(
    core_support: str,
    core_ready_scope: str,
    core_blockers: Sequence[str],
) -> str:
    """Render Core Readiness badge, ready scope, and blocker diagnostics."""
    badge_html, blocker_clause = _core_readiness_badge_and_clause(
        core_support, core_ready_scope, core_blockers
    )
    return _sub(
        f"Core: {badge_html} &middot; core_ready_scope={_code(core_ready_scope)}"
        f"{blocker_clause}"
    )


def _render_decision_verdict_cell(regime_entry: RegimeEntry) -> str:
    """Render Verdict & Action cell HTML for one Decision Table row."""
    cell = _render_scope_verdict_tag(
        regime_entry.verdict, regime_entry.recommended_scope
    )
    status = _regime_ui_status(regime_entry)
    if not regime_entry.hbm_fits:
        cell += _sub('<span class="flag-pill">PHYSICAL OOM</span>')
    elif regime_entry.hbm_pool_overflow:
        pool_cap = _scalar_float(
            regime_entry.workload.get("hbm_utilization_cap"), HBM_UTILIZATION_CAP
        )
        cell += _sub(f"exceeds {round(pool_cap * PERCENT_SCALE)}% pool cap")
    if status == "infeasible":
        cell += _sub('<span class="flag-pill">INFEASIBLE</span>')
    if status != "invalid_config":
        cell += _render_core_readiness_sub(
            regime_entry.core_support,
            regime_entry.core_ready_scope,
            regime_entry.core_blockers,
        )
    return cell


def _scope_row_html(
    scope_dict: Mapping[str, object],
    *,
    single_mode: bool,
    context: AdvisorReport | RegimeEntry | None,
) -> str:
    """Render one evaluated scope row for single-report or sweep-ledger tables."""
    verdict = context.verdict if context is not None else ""
    hbm_fits = context.hbm_fits if context is not None else True
    hbm_pool_overflow = context.hbm_pool_overflow if context is not None else False
    raw_scope_obj = scope_dict.get("scope")
    raw_scope = "" if raw_scope_obj is None else str(raw_scope_obj)
    scope_name = escape_html(raw_scope)
    feasible = "yes" if scope_dict.get("feasible") else "no"
    raw_support_obj = scope_dict.get("support", "baseline")
    raw_support = "" if raw_support_obj is None else str(raw_support_obj)
    support = escape_html(raw_support)
    max_tok = _scalar_int(scope_dict.get("max_vmem_tokens"))
    status = scope_ui_status(
        feasible=bool(scope_dict.get("feasible")),
        verdict=verdict,
        hbm_fits=hbm_fits,
        hbm_pool_overflow=hbm_pool_overflow,
        max_vmem_tokens=None if raw_scope == "per_op" else max_tok,
    )
    row_cls = (
        ' class="row-infeasible"'
        if status == "infeasible"
        else (' class="row-invalid"' if status == "invalid_config" else "")
    )
    floor_us = _scalar_float(scope_dict.get("step_bound_us"))
    upper_us = max(floor_us, _scalar_float(scope_dict.get("step_upper_us"), floor_us))
    strict_us = _scalar_float(scope_dict.get("step_floor_strict_us"), floor_us)
    achievable_us = _scalar_float(scope_dict.get("step_achievable_us"), floor_us)
    achievable_upper_us = _scalar_float(
        scope_dict.get("step_achievable_upper_us"), achievable_us
    )
    ring_str = escape_html(
        format_ring_slots(
            _scalar_int(scope_dict.get("selected_dense_slots")),
            _scalar_int(scope_dict.get("selected_expert_slots")),
        )
    )
    launches, passes = (
        _scalar_int(scope_dict.get("ops_per_step")),
        _scalar_int(scope_dict.get("num_vmem_splits")),
    )
    lat_cells = "".join(
        f'<td class="tabular">{latency_us:,.1f}</td>'
        for latency_us in (floor_us, upper_us, strict_us, achievable_us)
    )
    if single_mode:
        bind = _code(str(scope_dict.get("binding_unit") or ""))
        return (
            f"<tr{row_cls}><td>{_badge(raw_scope, scope_name)}</td><td>{feasible}</td>"
            f"<td>{_badge(raw_support, support)}</td>{lat_cells}"
            f'<td class="tabular">{max_tok:,}</td>'
            f'<td class="tabular">{passes}</td>'
            f'<td class="tabular">{ring_str}</td>'
            f'<td class="tabular">{launches}</td><td>{bind}</td></tr>'
        )
    return (
        f"<tr{row_cls}><td>{_code(scope_name, raw=True)}</td><td>{feasible}</td>"
        f'{lat_cells}<td class="tabular">{achievable_upper_us:,.1f}</td>'
        f"<td>{_code(support, raw=True)}</td>"
        f'<td class="tabular">{ring_str}</td>'
        f'<td class="tabular">{launches}</td>'
        f'<td class="tabular">{passes}</td></tr>'
    )


def _render_scopes_table(
    scope_rows: Sequence[Mapping[str, object]],
    *,
    single_mode: bool,
    context: AdvisorReport | RegimeEntry | None = None,
) -> str:
    """Render evaluated scope rows for single-report or sweep-ledger tables."""
    if not scope_rows:
        return ""
    step_floor_kind = context.step_floor_kind if context is not None else "single"
    unit_suffix = format_step_floor_suffix(step_floor_kind)
    body_rows = "".join(
        _scope_row_html(scope_dict, single_mode=single_mode, context=context)
        for scope_dict in scope_rows
    )
    header_spec: tuple[str, ...] = (
        (
            "Scope",
            "Feasible",
            "Support",
            f"Peak Floor (us){unit_suffix}#",
            f"Peak Upper (us){unit_suffix}#",
            f"Strict Floor (us){unit_suffix}#",
            f"Derated Achievable (us){unit_suffix}#",
            "Max Scratchpad Tokens#",
            "Passes#",
            "Ring",
            "Launches#",
            "Binding Unit",
        )
        if single_mode
        else (
            "Scope",
            "Feasible",
            f"Peak Floor (us){unit_suffix}#",
            f"Peak Upper (us){unit_suffix}#",
            f"Strict floor (us){unit_suffix}#",
            f"Derated Achievable (us){unit_suffix}#",
            f"Derated Achievable upper (us){unit_suffix}#",
            "Support",
            "Ring",
            "Launches#",
            "Passes#",
        )
    )
    return _html_table(
        header_spec, body_rows, css_class="" if single_mode else "ledger-table"
    )


def _render_metrics_table(metrics: Mapping[str, ProvenanceMetric]) -> tuple[str, str]:
    """Render provenance metric table HTML and tag-count summary."""
    counts = dict.fromkeys(PROVENANCE_TAGS, 0)
    rows: list[str] = []
    for name, metric in metrics.items():
        tag = str(metric["tag"])
        counts[tag] = counts.get(tag, 0) + 1
        band = metric["band"]
        band_str = (
            f"[{band[0]}, {band[1]}]" if len(band) >= MIN_PROVENANCE_BAND_LEN else "[]"
        )
        rows.append(
            f"<tr><td>{_code(name)}</td><td>{_prov_tag(tag)}</td>"
            f'<td class="tabular">{escape_html(metric["value"])}</td>'
            f"<td>{escape_html(metric['unit'])}</td>"
            f'<td class="tabular">{escape_html(band_str)}</td>'
            f"<td>{escape_html(metric['source'])}</td></tr>"
        )
    summary = ", ".join(f"{counts[tag]} {tag.lower()}" for tag in PROVENANCE_TAGS)
    return _html_table(
        ("Metric", "Tag", "Value#", "Unit", "Band#", "Source"),
        "".join(rows),
        css_class="ledger-table",
    ), summary


def _decision_gain_cell_html(
    regime_entry: RegimeEntry,
    metrics: Mapping[str, ProvenanceMetric],
    *,
    has_e2e_scaling: bool = False,
) -> str:
    """Render the Gain vs per_op Decision Table cell with calibrated E2E note."""
    physics_gain_us = _require_metric_float(metrics, "compiler_proof_gain_us")
    dispatch_gain_us = _require_metric_float(metrics, "dispatch_bubble_gain_us")
    physics_gain_pct = _require_metric_float(metrics, "compiler_proof_gain_pct")
    break_even_us = _require_metric_float(metrics, "break_even_host_head_delta_us")
    gain_prefix = "E2E " if has_e2e_scaling else ""
    gain_info = (
        f"{gain_prefix}physics: {physics_gain_us:+.1f} us ({physics_gain_pct:+.1f}%) | "
        f"{gain_prefix}dispatch: {dispatch_gain_us:+.1f} us"
    )
    gain_pct = derated_gain_pct(regime_entry)
    gain_str = f"{gain_pct:+.1f}%"
    gain_cls = "text-gain" if gain_pct > 0.0 else "text-muted"
    break_even_html = (
        f"<br/>break-even host-head: +{break_even_us:,.1f} us"
        if regime_entry.recommended_scope == "per_op" and break_even_us > 0.0
        else ""
    )
    gain_basis_text = escape_html(gain_basis_label(regime_entry.gain_basis))
    e2e_gain_html = ""
    if (
        regime_entry.gain_basis == GAIN_BASIS_CALIBRATED_E2E
        and (exp_metric := metrics.get("expected_gain_max")) is not None
        and (exp_val := as_scalar_number(exp_metric.get("value"))) is not None
    ):
        e2e_gain_html = f"<br/>whole-server E2E: {exp_val * PERCENT_SCALE:+.1f}%"
    return (
        f'<td class="tabular {gain_cls}">{gain_str}<div class="kpi-sub tabular" '
        f'style="text-align: right;">{gain_info}<br/>basis: {gain_basis_text}'
        f"{e2e_gain_html}{break_even_html}</div></td>"
    )


def _render_decision_row(regime_entry: RegimeEntry) -> str:
    """Render one Decision Table row plus its collapsed provenance ledger row."""
    scope_esc = escape_html(regime_entry.recommended_scope)
    hi_us = max(regime_entry.step_bound_us, regime_entry.step_upper_us)
    metrics = regime_entry.metrics
    throughput = _require_metric_float(metrics, "throughput_tok_s_per_chip")
    e2e_floor_us = _require_metric_float(metrics, "step_floor_us")
    e2e_band = metrics["step_floor_us"]["band"]
    e2e_hi_us = (
        _scalar_float(e2e_band[1], e2e_floor_us)
        if len(e2e_band) >= MIN_PROVENANCE_BAND_LEN
        else max(e2e_floor_us, hi_us)
    )
    has_e2e_scaling = e2e_floor_us > regime_entry.step_bound_us + E2E_DELTA_THRESHOLD_US
    unit_label = step_floor_unit_label(regime_entry.step_floor_kind)
    unit_prefix = f"{unit_label} " if unit_label else ""
    unit_suffix = format_step_floor_suffix(regime_entry.step_floor_kind)
    e2e_label = step_floor_e2e_label(regime_entry.step_floor_kind)
    rec_scope_dict = recommended_scope_dict(regime_entry)
    achievable_us = _scalar_float(
        rec_scope_dict.get("step_achievable_us"),
        regime_entry.step_achievable_us,
    )
    achievable_upper_us = _scalar_float(
        rec_scope_dict.get("step_achievable_upper_us"),
        regime_entry.step_achievable_upper_us,
    )
    ring = format_ring_slots(
        _scalar_int(rec_scope_dict.get("selected_dense_slots")),
        _scalar_int(rec_scope_dict.get("selected_expert_slots")),
    )
    ring_sub = _sub(f"ring={_code(ring)}") if ring != "-" else ""
    flags_html = _render_flags_pills(
        regime_entry.flags,
        regime_entry.recommended_scope,
        hbm_fits=regime_entry.hbm_fits,
    )
    scope_cell = (
        f"{_badge(regime_entry.recommended_scope, scope_esc)}"
        f"{_sub(_code(regime_entry.recommended_moe_mode))}{ring_sub}"
    )
    latency_cell_html = (
        f'<td class="tabular"><strong>{unit_prefix}'
        f"{regime_entry.step_bound_us:,.1f} .. {hi_us:,.1f}</strong>"
        f'<div class="kpi-sub tabular" style="text-align: right;">'
        f"{e2e_label}: {e2e_floor_us:,.1f}..{e2e_hi_us:,.1f} us<br/>"
        f"derated achievable{unit_suffix}: {achievable_us:,.1f}.."
        f"{achievable_upper_us:,.1f} us</div></td>"
        if has_e2e_scaling
        else (
            f'<td class="tabular"><strong>{regime_entry.step_bound_us:,.1f} .. '
            f'{hi_us:,.1f}</strong><div class="kpi-sub tabular" '
            f'style="text-align: right;">derated achievable: '
            f"{achievable_us:,.1f}..{achievable_upper_us:,.1f} us</div></td>"
        )
    )
    gain_cell_html = _decision_gain_cell_html(
        regime_entry, metrics, has_e2e_scaling=has_e2e_scaling
    )
    main_row = (
        f"<tr><td><strong>{escape_html(regime_entry.label)}</strong></td>"
        f"<td>{_code(regime_entry.layout)}</td>"
        f'<td class="tabular">{regime_entry.active_tokens:,}</td>'
        f'<td class="tabular">{regime_entry.step_arithmetic_intensity:.2f}</td>'
        f'<td class="tabular">{regime_entry.num_vmem_splits}</td>'
        f"<td>{scope_cell}</td>"
        f"{latency_cell_html}"
        f'<td class="tabular">{throughput:,.1f}</td>'
        f"{gain_cell_html}"
        f"<td>{_render_decision_verdict_cell(regime_entry)}</td>"
        f"<td>{flags_html}</td><td>{escape_html(regime_entry.rationale)}</td></tr>"
    )
    scope_tbl = _render_scopes_table(
        regime_entry.scopes, single_mode=False, context=regime_entry
    )
    metric_tbl, summary = _render_metrics_table(metrics)
    ledger_row = (
        f'<tr class="ledger-row"><td colspan="{DECISION_TABLE_COLS}">'
        '<details class="prov-details">'
        f"<summary>Numbers behind this row: {escape_html(summary)}</summary>"
        f"{scope_tbl}{metric_tbl}</details></td></tr>"
    )
    return main_row + ledger_row


def _render_layer_group_search_card(search: LayerGroupSearchReport | None) -> str:
    """Render an HTML card for `LayerGroupSearchReport` when present."""
    if search is None or not search.candidates:
        return ""
    is_pp = any(tok.startswith("PP") for tok in search.layout.split(" x "))
    unit_suffix = " (E2E pipeline times)" if is_pp else ""
    rows: list[str] = []
    for candidate in search.candidates:
        best_mark = (
            " <strong>[best]</strong>"
            if search.best is not None
            and candidate.layer_groups == search.best.layer_groups
            else ""
        )
        rows.append(
            f"<tr><td>{escape_html(candidate.label)}{best_mark}</td>"
            f'<td class="tabular">{candidate.num_groups}</td>'
            f"<td>{_code(candidate.moe_mode)}</td>"
            f"<td>{'yes' if candidate.feasible else 'no'}</td>"
            f'<td class="tabular">{candidate.step_bound_us:.1f}</td>'
            f'<td class="tabular">{candidate.step_upper_us:.1f}</td>'
            f'<td class="tabular">{candidate.step_achievable_us:.1f}</td></tr>'
        )
    best_line = ""
    if (best := search.best) is not None:
        listed = (
            f"; gap vs listed grouping: {search.gap_vs_listed_us:+.1f} us "
            f"({search.gap_vs_listed_pct:+.2f}%)"
            if search.gap_vs_listed_us is not None
            and search.gap_vs_listed_pct is not None
            else ""
        )
        best_line = (
            '<p class="kpi-sub">Lowest-bound feasible partition: '
            f"<strong>{escape_html(best.label)}</strong> "
            f"({best.step_bound_us:.1f} us vs <code>per_op</code>{unit_suffix} "
            f"{search.per_op_step_bound_us:.1f} us, "
            f"{search.gap_vs_per_op_us:+.1f} us / "
            f"{search.gap_vs_per_op_pct:+.2f}%{listed}).</p>"
        )
    table_html = _html_table(
        (
            "Partition",
            "Calls#",
            "MoE Mode",
            "Feasible",
            "Peak Floor (us)#",
            "Peak Upper (us)#",
            "Derated Achievable (us)#",
        ),
        "".join(rows),
    )
    title = (
        f"7. Layer-Group Partition Search ({escape_html(search.phase)} on "
        f"{escape_html(search.layout)}, {search.active_tokens} active tokens)"
        f"{unit_suffix}"
    )
    return _section_card(
        title,
        table_html,
        lead_html=f'<p class="kpi-sub">{escape_html(search.note)}</p>{best_line}',
    )


def _sweep_executive_kpi_card(sweep: AdvisorSweepReport) -> tuple[str, str, str]:
    """Build the Executive Scope & Core Readiness KPI card for a regime sweep."""
    ref_entry = find_reference_regime(
        sweep.regimes, preferred_prefixes=("Decode Small", "Decode Med")
    )
    if ref_entry is None:
        return (
            "Executive Scope &amp; Core Readiness",
            "No regimes",
            "No regime rows evaluated.",
        )
    ref_status = _regime_ui_status(ref_entry)
    if ref_status == "invalid_config":
        return (
            "Executive Scope &amp; Core Readiness",
            '<span class="verdict-tag verdict-invalid">INVALID CONFIG</span>',
            _code(ref_entry.verdict),
        )
    if ref_status == "infeasible":
        reason = str(recommended_scope_dict(ref_entry).get("reason") or "infeasible")
        return (
            "Executive Scope &amp; Core Readiness",
            '<span class="verdict-tag verdict-invalid">INFEASIBLE</span>',
            _code(reason),
        )
    valid_regimes = [
        entry for entry in sweep.regimes if _regime_ui_status(entry) != "invalid_config"
    ]
    fused_count = sum(
        1 for entry in valid_regimes if entry.recommended_scope != "per_op"
    )
    baseline_count = len(valid_regimes) - fused_count
    ready_count = sum(
        1 for entry in valid_regimes if entry.core_support == "within_core_limits"
    )
    scope_badge = _badge(
        ref_entry.recommended_scope,
        escape_html(ref_entry.recommended_scope.upper()),
    )
    core_badge, blocker_clause = _core_readiness_badge_and_clause(
        ref_entry.core_support,
        ref_entry.core_ready_scope,
        ref_entry.core_blockers,
    )
    sub_html = (
        f"{escape_html(ref_entry.label)}: "
        f"core_ready_scope={_code(ref_entry.core_ready_scope)}"
        f"{blocker_clause}<br/>"
        f"Sweep: {ready_count}/{fused_count} fused core-ready &middot; "
        f"{baseline_count} baseline per_op"
    )
    return (
        "Executive Scope &amp; Core Readiness",
        f"{scope_badge} {core_badge}",
        sub_html,
    )


def _render_sweep_kpi_grid(sweep: AdvisorSweepReport) -> str:
    """Render the top KPI grid for a multi-regime sweep HTML report."""
    recommended_layout = sweep.parallelism
    rec_lbl = escape_html(recommended_layout.label())
    mode_src = escape_html(
        recommended_layout.source
        or ("auto-derived" if recommended_layout.auto_selected else "manual")
    )
    extra = (
        _sub(
            f"Prefill: {escape_html(prefill_layout.label())}"
            + (
                f" ({escape_html(prefill_layout.source)})"
                if prefill_layout.source
                else ""
            )
        )
        if (prefill_layout := sweep.prefill_parallelism) is not None
        else ""
    )
    if (saturation_layout := sweep.saturation_parallelism) is not None:
        extra += _sub(f"Saturated Decode: {escape_html(saturation_layout.label())}")
    res_kib = sweep.vmem_breakdown_bytes["residual_buffer_bytes"] // 1024
    min_static = sweep.vmem_min_static_mib
    if min_static is not None and sweep.vmem_static_mib > min_static + HEADROOM_EPS_MIB:
        static = (
            f"low-batch {sweep.vmem_static_mib:.1f} / "
            f"min {sweep.dma_buffers}-buffer {min_static:.1f} / "
            f"{sweep.vmem_budget_mib:.1f} MiB"
        )
    else:
        static = (
            f"{sweep.vmem_static_mib:.1f} / {sweep.vmem_budget_mib:.1f} MiB "
            f"({sweep.dma_buffers}-buffer DMA)"
        )
    ceiling_val = (
        "0 tokens/core (Scratchpad OOM)"
        if sweep.max_vmem_tokens <= 0
        else f"{sweep.max_vmem_tokens:,} tokens/core"
    )
    ceiling_sub = (
        "Scratchpad OOM: static allocations exceed budget; no fused tokens fit. "
        if sweep.max_vmem_tokens <= 0
        else "Upper bound on rows per call, capped by max_rows_per_call; "
        "not a served limit on its own. "
    ) + f"Static: {static}; decode layout {rec_lbl}"
    derived_tag = _prov_tag("DERIVED")
    card_specs = (
        _sweep_executive_kpi_card(sweep),
        (
            "Target Chip &amp; Mesh",
            f"{escape_html(sweep.chip)} &middot; {rec_lbl}",
            (
                f"Decode slice: {escape_html(recommended_layout.topology)} "
                f"({mode_src}){extra}"
            ),
        ),
        (
            f"Ideal-Kernel Scratchpad Ceiling {derived_tag}",
            ceiling_val,
            ceiling_sub,
        ),
        (
            f"Per-Token Scratchpad Slope {derived_tag}",
            f"{sweep.per_token_vmem_bytes / 1024.0:.1f} KiB/tok",
            f"[T, H] Residual {res_kib}K + Operator Scratchpad",
        ),
        (
            f"Compute-Bound Point {derived_tag}",
            f"{sweep.ridge_dense_flop_per_byte:.1f} FLOP/B",
            f"&asymp; {sweep.ridge_tokens} tokens/core/step on the decode layout; "
            "each row's own point is in Chart 2 and its ledger",
        ),
    )
    cards = "".join(_kpi_card(*spec) for spec in card_specs)
    return f'<div class="grid-kpi">{cards}</div>'


def _hint_list(hints: Mapping[str, str]) -> str:
    """Render an HTML unordered list of bold code keys and short descriptions."""
    items = "".join(
        f"<li><strong>{_code(key)}</strong>: {escape_html(hint)}.</li>"
        for key, hint in hints.items()
    )
    return f"<ul>{items}</ul>"


def _render_sweep_html(sweep: AdvisorSweepReport) -> str:
    """Render a self-contained static HTML/SVG report for `AdvisorSweepReport`."""
    if sweep.chip_spec is None or sweep.model_profile is None:
        missing = "chip_spec" if sweep.chip_spec is None else "model_profile"
        msg = f"sweep.{missing} is required to render the facts card"
        raise ValueError(msg)
    profile, chip_spec = sweep.model_profile, sweep.chip_spec
    recommended_layout = sweep.parallelism
    mode_src = recommended_layout.source or (
        "auto-derived" if recommended_layout.auto_selected else "manual"
    )
    sub = sweep.submodule_labels.get("decode", "")
    sub_inline = f" &middot; {_code(sub)}" if sub else ""
    rec_lbl = escape_html(recommended_layout.label())
    model_esc, chip_esc = escape_html(sweep.model), escape_html(sweep.chip)
    subtitle = (
        f"Model: <strong>{model_esc}</strong> &middot; "
        f"Chip: <strong>{chip_esc}</strong> &middot; "
        f"Slice: <strong>{escape_html(recommended_layout.topology)}</strong> &middot; "
        f"Parallelism: <strong>{rec_lbl}</strong>{sub_inline} "
        f"({escape_html(mode_src)})"
    )
    header_spec = _report_header(
        "Megakernel Architecture &amp; Regime Advisor", subtitle
    )
    ledger = _render_facts_ledger_card(sweep, profile, chip_spec)
    grid = _render_sweep_kpi_grid(sweep)
    decision_hdr: tuple[str, ...] = (
        "Request Regime",
        "Layout",
        "Tokens (T)#",
        "Arithmetic Intensity (FLOP/B)#",
        "Passes#",
        "Scope &amp; MoE",
        "Peak Floor Band (eta=1.0, us)#",
        "Throughput (tok/s/chip)#",
        "Gain vs per_op#",
        "Verdict &amp; Action",
        "Flags",
        "Mechanical Rationale",
    )
    decision_tbl = _html_table(
        decision_hdr, "".join(_render_decision_row(entry) for entry in sweep.regimes)
    )
    e2e_rows = [
        entry
        for entry in sweep.regimes
        if "step_floor_us" in entry.metrics
        and _require_metric_float(entry.metrics, "step_floor_us")
        > entry.step_bound_us + E2E_DELTA_THRESHOLD_US
    ]
    has_stage_e2e = any(entry.step_floor_kind == "pipeline" for entry in e2e_rows)
    has_mb_e2e = any(entry.step_floor_kind == "microbatch" for entry in e2e_rows)
    if has_stage_e2e and has_mb_e2e:
        decision_tbl += (
            '<p class="kpi-sub">Note: <code>PP &gt; 1</code> rows report '
            "1-stage latency and <code>microbatches &gt; 1</code> rows report "
            "1-microbatch latency in Peak Floor Band; E2E latency reflects all "
            "stages/microbatches and matches throughput.</p>"
        )
    elif has_stage_e2e:
        decision_tbl += (
            '<p class="kpi-sub">Note: <code>PP &gt; 1</code> rows report '
            "1-stage latency in Peak Floor Band; E2E pipeline latency reflects "
            "all stages and matches throughput.</p>"
        )
    elif has_mb_e2e:
        decision_tbl += (
            '<p class="kpi-sub">Note: <code>microbatches &gt; 1</code> rows report '
            "1-microbatch latency in Peak Floor Band; E2E microbatch latency "
            "reflects all microbatches and matches throughput.</p>"
        )
    rules_html = "".join(
        f"<li>{escape_html(rule)}</li>" for rule in sweep.tailoring_guide
    )
    glossary = (
        "<p><strong>Topology terms:</strong> <code>core</code> = 1 logical TPU core; "
        "<code>chip</code> = 1 physical TPU package (2 cores on tpu7x, 1 core on v6e); "
        "<code>host</code> = 1 CPU VM node attached to 4 chips (8 cores on tpu7x; "
        "single-host is <code>2x2x1</code>); <code>slice</code> = 1 ICI-connected "
        "multi-chip torus; <code>instance</code> = 1 model replica (<code>1x</code> "
        "counts instances).</p><p>Scope: where the kernel boundary falls.</p>"
        f"{_hint_list(DISPLAY_SCOPE_HINTS)}"
        "<p>MoE mode: where tokens are grouped by expert and "
        f"where the data lives.</p>{_hint_list(MOE_MODE_SHORT_HINTS)}"
    )
    step_lead = (
        '<p class="kpi-sub">Step bounds are hardware floors, not predictions: across '
        "analytical envelope fixtures they sit below derated achievable step "
        "estimates. eta is the efficiency factor applied to peak hardware rates; "
        "eta=1.0 means peak rates. A small margin to the runner-up is a close call; "
        "A/B the two scopes before building.</p>"
    )
    sections = "".join(
        (
            _section_card(
                f"1. On-Chip Scratchpad Capacity &amp; Single-Pass Token Ceiling "
                f"(decode layout {rec_lbl})",
                _render_vmem_svg(sweep, profile, chip_spec),
            ),
            _section_card(
                "2. Where Each Workload Lands (Tokens per Core vs On-Chip Limits)",
                render_regime_dot_plot_svg(sweep),
            ),
            _section_card(
                "3. Step Latency Floor vs Upper Uncertainty Band",
                render_step_band_svg(sweep),
            ),
            _section_card("4. How to Read the Scope and MoE Mode", glossary),
            _section_card(
                "5. Request Regime Recommendations", decision_tbl, lead_html=step_lead
            ),
            _section_card(
                f"6. How to Tailor to Your Request Mix "
                f"(thresholds from the decode layout {rec_lbl})",
                f"<ul>{rules_html}</ul>",
            ),
            _render_layer_group_search_card(sweep.layer_group_search),
        )
    )
    body = f'<div class="container">{header_spec}{ledger}{grid}{sections}</div>'
    return _wrap_html_document(
        f"Megakernel Advisor Report - {model_esc} ({chip_esc})", body
    )


def _single_report_scope_kpi(advisor_report: AdvisorReport) -> tuple[str, str, str]:
    """Build the Recommended Scope KPI card with unit suffix and status badge."""
    rec_scope = next(
        (
            scope_est
            for scope_est in advisor_report.scopes
            if scope_est.scope == advisor_report.recommended_scope
        ),
        None,
    )
    rep_status = scope_ui_status(
        feasible=True if rec_scope is None else rec_scope.feasible,
        verdict=advisor_report.verdict,
        hbm_fits=advisor_report.hbm_fits,
        hbm_pool_overflow=advisor_report.hbm_pool_overflow,
        max_vmem_tokens=(
            None
            if rec_scope is None or rec_scope.scope == "per_op"
            else rec_scope.max_vmem_tokens
        ),
    )
    if rep_status == "invalid_config":
        scope_kpi_val = (
            '<span class="verdict-tag verdict-invalid">INVALID CONFIG</span>'
        )
    elif rep_status == "infeasible":
        scope_kpi_val = '<span class="verdict-tag verdict-invalid">INFEASIBLE</span>'
    else:
        scope_kpi_val = _badge(
            advisor_report.recommended_scope,
            escape_html(advisor_report.recommended_scope.upper()),
        )
    unit_suffix = format_step_floor_suffix(advisor_report.step_floor_kind)
    floor_sub = f" &middot; step unit{unit_suffix}" if unit_suffix else ""
    if rec_scope is not None and rep_status != "invalid_config":
        floor_sub = f" &middot; floor={rec_scope.step_bound_us:,.1f} us{unit_suffix}"
        step_floor_metric = advisor_report.metrics.get("step_floor_us")
        e2e_us = (
            None
            if step_floor_metric is None
            else as_scalar_number(step_floor_metric.get("value"))
        )
        if (
            e2e_us is not None
            and e2e_us > rec_scope.step_bound_us + E2E_DELTA_THRESHOLD_US
        ):
            e2e_lbl = step_floor_e2e_label(advisor_report.step_floor_kind)
            floor_sub += f" ({e2e_lbl}: {e2e_us:,.1f} us)"
    return (
        "Recommended Scope",
        scope_kpi_val,
        f"MoE: {_code(advisor_report.recommended_moe_mode)} &middot; "
        f"build={advisor_report.build_megakernel} &middot; "
        f"rank={escape_html(advisor_report.ranking_metric)} "
        f"(bind={escape_html(advisor_report.binding_unit)}){floor_sub}",
    )


def _single_report_kpis(advisor_report: AdvisorReport) -> str:
    """Render the top 5 KPI cards for a single-workload `AdvisorReport`."""
    pool_pct = round(advisor_report.hbm_utilization_cap * PERCENT_SCALE)
    hbm_note = (
        "physical OOM (exceeds 1.00x HBM capacity)"
        if not advisor_report.hbm_fits
        else (
            f"hbm_pool_overflow (exceeds {pool_pct}% pool cap)"
            if advisor_report.hbm_pool_overflow
            else "fits physical HBM and pool cap"
        )
    )
    hbm_val = (
        f"{advisor_report.hbm_used_gb:.2f} / "
        f"{advisor_report.hbm_capacity_gb:.1f} GB/core"
    )
    core_kpi_val, core_blockers_sub = _core_readiness_badge_and_clause(
        advisor_report.core_support,
        advisor_report.core_ready_scope,
        advisor_report.core_blockers,
    )
    kpi_specs = (
        _single_report_scope_kpi(advisor_report),
        (
            "Core Readiness",
            core_kpi_val,
            f"core_ready={advisor_report.core_ready} &middot; "
            f"core_ready_scope={_code(advisor_report.core_ready_scope)}"
            f"{core_blockers_sub}",
        ),
        ("HBM Footprint", hbm_val, escape_html(hbm_note)),
        (
            "Scratchpad Budget &amp; Slope",
            f"{advisor_report.vmem_budget_mib:.1f} MiB",
            f"{advisor_report.dma_buffers}-buffer DMA &middot; "
            f"{advisor_report.per_token_vmem_bytes / 1024.0:.1f} KiB/tok",
        ),
        (
            "Roofline Ridge &amp; Intensity",
            f"{advisor_report.ridge_dense_flop_per_byte:.1f} FLOP/B",
            f"T_ridge={advisor_report.ridge_tokens} &middot; "
            "Arithmetic Intensity="
            f"{advisor_report.step_arithmetic_intensity:.2f} FLOP/B",
        ),
    )
    return "".join(_kpi_card(*spec) for spec in kpi_specs)


def _single_report_verdict_card(advisor_report: AdvisorReport) -> str:
    """Render Verdict & Rationale card HTML including calibrated E2E gain."""
    verdict_html = _render_scope_verdict_tag(
        advisor_report.verdict, advisor_report.recommended_scope
    )
    oom_pill = (
        ' <span class="flag-pill">PHYSICAL OOM</span>'
        if not advisor_report.hbm_fits
        else ""
    )
    flags_html = _render_flags_pills(
        advisor_report.flags,
        advisor_report.recommended_scope,
        hbm_fits=advisor_report.hbm_fits,
    )
    dev_gain_pct = report_derated_gain_pct(advisor_report)
    gain_sub = ""
    if (
        advisor_report.gain_basis == GAIN_BASIS_CALIBRATED_E2E
        and (exp_metric := advisor_report.metrics.get("expected_gain_max")) is not None
        and (exp_val := as_scalar_number(exp_metric.get("value"))) is not None
    ):
        gain_sub = _sub(
            "Whole-server E2E gain (calibrated): "
            f"<strong>{exp_val * PERCENT_SCALE:+.1f}%</strong> "
            f"&middot; Device derated gain: {dev_gain_pct:+.1f}%"
        )
    basis_sub = _sub(
        f"Coverage: {escape_html(advisor_report.coverage)} &middot; "
        f"Basis: {escape_html(gain_basis_label(advisor_report.gain_basis))}"
    )
    is_invalid = advisor_report.verdict.startswith("invalid_config(")
    core_sub = (
        ""
        if is_invalid
        else _render_core_readiness_sub(
            advisor_report.core_support,
            advisor_report.core_ready_scope,
            advisor_report.core_blockers,
        )
    )
    verdict_body = (
        f"<div>{verdict_html}{oom_pill}</div>{core_sub}"
        f"<p>{escape_html(advisor_report.rationale)}</p>{gain_sub}{basis_sub}"
        f'<div style="margin-top: 8px;">Flags: {flags_html}</div>'
    )
    return _section_card("Verdict &amp; Rationale", verdict_body)


def _render_single_report_html(advisor_report: AdvisorReport) -> str:
    """Render a self-contained static HTML/SVG audit report for `AdvisorReport`."""
    metric_tbl, summary = _render_metrics_table(advisor_report.metrics)
    scope_dicts = [asdict(scope_est) for scope_est in advisor_report.scopes]
    assumptions_card = ""
    if advisor_report.unresolved_assumptions:
        assumption_rows = "".join(
            f"<tr><td>{_code(assumption.get('name'))}</td>"
            f'<td class="tabular">{escape_html(assumption.get("value", "-"))}</td>'
            f'<td class="tabular">{escape_html(assumption.get("band", []))}</td>'
            f"<td>{escape_html(assumption.get('unit'))}</td>"
            f"<td>{escape_html(assumption.get('affects', 'gain'))}</td>"
            f"<td>{escape_html(assumption.get('how_to_settle'))}</td></tr>"
            for assumption in advisor_report.unresolved_assumptions
        )
        assumptions_card = _section_card(
            "Unresolved Assumptions",
            _html_table(
                ("Input", "Assumed#", "Band#", "Unit", "Affects", "How to Settle"),
                assumption_rows,
                css_class="ledger-table",
            ),
        )
    kpis = _single_report_kpis(advisor_report)
    model_esc, chip_esc = (
        escape_html(advisor_report.model),
        escape_html(advisor_report.chip),
    )
    layout_part = (
        f"Layout: <strong>{escape_html(advisor_report.layout)}</strong> &middot; "
        if advisor_report.layout
        else ""
    )
    subtitle = (
        f"Model: <strong>{model_esc}</strong> &middot; "
        f"Chip: <strong>{chip_esc}</strong> &middot; "
        f"{layout_part}"
        f"Phase: <strong>{escape_html(advisor_report.phase)}</strong> "
        f"(Tokens={advisor_report.active_tokens}, "
        f"Context={advisor_report.effective_context}) "
        f"&middot; Evidence: {_code(advisor_report.core_support)} "
        f"({escape_html(advisor_report.confidence)})"
    )
    sections = "".join(
        (
            _single_report_verdict_card(advisor_report),
            _section_card(
                "1. Scope Step Latency Comparison",
                _render_single_scope_band_svg(advisor_report),
            ),
            _section_card(
                "2. Evaluated Scope Breakdown",
                _render_scopes_table(
                    scope_dicts, single_mode=True, context=advisor_report
                ),
            ),
            _section_card(
                f"3. Provenance Metrics ({escape_html(summary)})", metric_tbl
            ),
            assumptions_card,
        )
    )
    header_spec = _report_header("Megakernel Architecture &amp; Scope Audit", subtitle)
    body = (
        f'<div class="container">{header_spec}'
        f'<div class="grid-kpi">{kpis}</div>{sections}</div>'
    )
    return _wrap_html_document(
        f"Megakernel Scope Audit - {model_esc} ({chip_esc})", body
    )


def _wrap_html_document(escaped_title: str, body_html: str) -> str:
    """Wrap body HTML in a standalone zero-script HTML5 document with CSS."""
    return (
        f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8"/>\n'
        f"<title>{escaped_title}</title>\n<style>\n{load_report_css()}\n</style>\n"
        f"</head>\n<body>\n{body_html}\n</body>\n</html>\n"
    )


def render_advisor_html(report_data: AdvisorReport | AdvisorSweepReport) -> str:
    """Render a self-contained, zero-script HTML/SVG audit report."""
    match report_data:
        case AdvisorSweepReport() as sweep:
            return _render_sweep_html(sweep)
        case AdvisorReport() as advisor_report:
            return _render_single_report_html(advisor_report)
        case _:
            msg = (
                "Expected AdvisorReport or AdvisorSweepReport, "
                f"got {type(report_data).__name__}"
            )
            raise TypeError(msg)


def write_advisor_html(
    report_data: AdvisorReport | AdvisorSweepReport, path: str | Path
) -> Path:
    """Write a self-contained static HTML/SVG audit report to disk."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_advisor_html(report_data), encoding="utf-8")
    return output_path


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
        or entry.verdict.startswith("invalid_config(")
        or entry.max_vmem_tokens <= 0
    ):
        return False
    rec_scope = recommended_scope_dict(entry)
    return bool(rec_scope.get("feasible", True))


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
    prev_hbm_pool_overflow: bool,
    split_from_earlier: bool,
    entry_has_context_split: bool,
) -> bool:
    """Return True when `entry` merges into `prev` without overlapping intervals."""
    prev_key = (
        prev.phase,
        prev.layout,
        prev.step_floor_kind,
        prev.recommended_scope,
        prev.recommended_moe_mode,
        prev.num_vmem_splits,
        prev_hbm_pool_overflow,
        prev.verdict,
        prev.core_support,
        prev.core_ready_scope,
        prev.core_blockers,
    )
    entry_key = (
        entry.phase,
        entry.layout,
        entry.step_floor_kind,
        entry.recommended_scope,
        entry.recommended_moe_mode,
        entry.num_vmem_splits,
        entry.hbm_pool_overflow,
        entry.verdict,
        entry.core_support,
        entry.core_ready_scope,
        entry.core_blockers,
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
    sorted_entries = sorted(sweep.regimes, key=_bucket_sort_key)
    eligible_entries = [
        entry for entry in sorted_entries if _entry_is_bucket_eligible(entry)
    ]
    multi_ctx_tokens = _multi_context_token_boundaries(eligible_entries)
    entries: list[BucketScheduleEntry] = []
    can_coalesce = False
    split_from_earlier = False
    prev_hbm_pool_overflow = False
    for entry in sorted_entries:
        if not _entry_is_bucket_eligible(entry):
            can_coalesce = False
            split_from_earlier = False
            continue
        prev = entries[-1] if entries else None
        has_ctx_split = (
            entry.phase,
            entry.layout,
            entry.active_tokens,
        ) in multi_ctx_tokens
        if (
            can_coalesce
            and prev is not None
            and _can_coalesce_bucket(
                prev,
                entry,
                prev_hbm_pool_overflow=prev_hbm_pool_overflow,
                split_from_earlier=split_from_earlier,
                entry_has_context_split=has_ctx_split,
            )
        ):
            entries[-1] = replace(
                prev,
                max_active_tokens=max(prev.max_active_tokens, entry.active_tokens),
                effective_context=max(prev.effective_context, entry.effective_context),
                max_vmem_tokens=min(prev.max_vmem_tokens, entry.max_vmem_tokens),
                num_vmem_splits=max(prev.num_vmem_splits, entry.num_vmem_splits),
                step_bound_us=max(prev.step_bound_us, entry.step_bound_us),
            )
        else:
            same_group = (
                prev is not None
                and prev.phase == entry.phase
                and prev.layout == entry.layout
            )
            split_from_earlier = (
                same_group
                and prev is not None
                and entry.active_tokens <= prev.max_active_tokens
            )
            prev_hbm_pool_overflow = entry.hbm_pool_overflow
            entries.append(
                BucketScheduleEntry(
                    phase=entry.phase,
                    layout=entry.layout,
                    min_active_tokens=entry.active_tokens,
                    max_active_tokens=entry.active_tokens,
                    effective_context=entry.effective_context,
                    recommended_scope=entry.recommended_scope,
                    recommended_moe_mode=entry.recommended_moe_mode,
                    max_vmem_tokens=entry.max_vmem_tokens,
                    num_vmem_splits=entry.num_vmem_splits,
                    step_bound_us=entry.step_bound_us,
                    verdict=entry.verdict,
                    core_support=entry.core_support,
                    core_ready_scope=entry.core_ready_scope,
                    core_blockers=entry.core_blockers,
                    step_floor_kind=entry.step_floor_kind,
                )
            )
            can_coalesce = True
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
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload_json = (
        json.dumps(build_bucket_schedule(sweep).to_dict(), indent=2, allow_nan=False)
        + "\n"
    )
    output_path.write_text(payload_json, encoding="utf-8")
    return output_path

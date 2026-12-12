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

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from .assets import load_report_css
from .constants import (
    BYTES_PER_GB,
    BYTES_PER_MIB,
    E2E_DELTA_THRESHOLD_US,
    GAIN_BASIS_CALIBRATED_E2E,
    HBM_UTILIZATION_CAP,
    MIN_PROVENANCE_BAND_LEN,
    MOE_MODE_SHORT_HINTS,
    PERCENT_SCALE,
    SCOPE_HINTS,
    TFLOPS_DIVISOR,
    TURBOQUANT_DEFAULT_PAGE_SIZE,
    VMEM_TOKEN_TICKS,
    canonical_kv_dtype,
)
from .models import has_dsa_profile
from .regimes import write_bucket_schedule
from .specs import (
    AdvisorReport,
    AdvisorSweepReport,
    WorkloadSpec,
    as_scalar_number,
    find_reference_regime,
    is_invalid_config_verdict,
    recommended_scope_dict,
    scope_ui_status,
    workload_spec_from_serialized,
)
from .text_format import (
    derated_gain_pct,
    e2e_step_floor_info,
    escape_html,
    format_host_table_overrides,
    format_ring_slots,
    format_step_floor_suffix,
    gain_basis_label,
    report_derated_gain_pct,
    step_floor_unit_label,
    vector_register_load_cap_line,
)
from .verdict import find_scope_estimate

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from . import chips
    from .models import ModelProfile
    from .specs import (
        LayerGroupSearchReport,
        ProvenanceMetric,
        RegimeEntry,
        ScopeUiStatus,
        VmemTickBar,
    )

__all__ = [
    "DECISION_TABLE_COLS",
    "DISPLAY_SCOPE_HINTS",
    "MEGAKERNEL_LABELS",
    "PROVENANCE_TAGS",
    "SCOPE_LABELS_HTML",
    "SCOPE_MARKS",
    "SCOPE_TABLE_COLUMNS",
    "SVG_GLYPH_EM",
    "SVG_MIN_FONT_PX",
    "SVG_TICKS",
    "VMEM_TOKEN_TICKS",
    "render_advisor_html",
    "render_regime_dot_plot_svg",
    "render_step_band_svg",
    "svg_text_width",
    "write_advisor_html",
    "write_bucket_schedule",
]

SVG_MIN_FONT_PX = 13
SVG_GLYPH_EM = 0.62
SVG_TICKS: tuple[int, ...] = (1, 8, 64, 512, 4096, 32768)
# Okabe-Ito colorblind-safe palette; each scope also has its own marker shape.
SCOPE_MARKS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "whole_step": ("#009E73", "circle"),
        "layer_group": ("#56B4E9", "diamond"),
        "single_layer": ("#E69F00", "triangle"),
        "per_op": ("#CC79A7", "square"),
    }
)
PROVENANCE_TAGS: tuple[str, ...] = ("DERIVED", "ASSUMED", "MEASURED")
MEGAKERNEL_LABELS: Mapping[str, str] = MappingProxyType(
    {"whole_step": "WHOLE-STEP MEGAKERNEL", "layer_group": "LAYER-GROUP MEGAKERNEL"}
)
DECISION_TABLE_COLS = 12
INFEASIBLE_DIMMED_COLOR = "#64748B"
INVALID_STATUS_COLOR = "#EF4444"
INVALID_STATUS_TEXT_COLOR = "#FCA5A5"
OVERFLOW_STATUS_COLOR = "#F59E0B"
US_PER_MS = 1000.0
HEADROOM_EPS_MIB = 1e-6
MIN_PLOT_TOKENS = 4096
DECADE_MULTS: tuple[float, ...] = (1.0, 2.0, 5.0)
SVG_PAD_PX = 16.0
SVG_GAP_PX = 16.0
SVG_TITLE_FONT_PX = 15
SVG_BADGE_FONT_PX = 11
MEGA_ONLY_FLAGS: frozenset[str] = frozenset(
    {"multi_call_unmodeled", "microbatch_rerun", "above_default_buckets"}
)
HIDDEN_TABLE_FLAGS: frozenset[str] = frozenset({"core_limits_pinned"})
SCOPE_LABELS_HTML: Mapping[str, str] = MappingProxyType(
    {
        **MEGAKERNEL_LABELS,
        "single_layer": "PER-LAYER FUSED KERNEL",
        "per_op": "SEPARATE OPS",
    }
)
DOT_PLOT_MARKS: tuple[tuple[str, str], ...] = (
    ("single_layer scratchpad ceiling", "#E69F00"),
    ("compute-bound point", "#38BDF8"),
)
DISPLAY_SCOPE_HINTS: Mapping[str, str] = MappingProxyType(
    {
        k: v.replace("in VMEM", "in scratchpad").replace(
            "VMEM ceiling", "scratchpad ceiling"
        )
        for k, v in SCOPE_HINTS.items()
    }
)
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


@dataclass(frozen=True, slots=True)
class _StatusStyle:
    """Unified visual status style across verdict pills, SVG charts, and rows."""

    pill_label: str
    verdict_cls: str
    dot_color: str
    dot_text_extra: str
    row_cls: str


@lru_cache(maxsize=1)
def _status_styles() -> Mapping[ScopeUiStatus, _StatusStyle]:
    """Return immutable visual status styles across verdict pills and charts."""
    return MappingProxyType(
        {
            "invalid_config": _StatusStyle(
                "INVALID CONFIG",
                "verdict-invalid",
                INVALID_STATUS_COLOR,
                f'fill="{INVALID_STATUS_TEXT_COLOR}"',
                ' class="row-invalid"',
            ),
            "infeasible": _StatusStyle(
                "INFEASIBLE",
                "verdict-invalid",
                INFEASIBLE_DIMMED_COLOR,
                f'fill="{MUTED}" opacity="0.6"',
                ' class="row-infeasible"',
            ),
            "overflow": _StatusStyle("", "", "", f'fill="{MUTED}"', ""),
            "ok": _StatusStyle("", "", "", f'fill="{MUTED}"', ""),
        }
    )


SCOPE_TABLE_COLUMNS: Mapping[bool, tuple[str, ...]] = MappingProxyType(
    {
        True: (
            "Scope",
            "Feasible",
            "Support",
            "Peak Floor (us){suffix}#",
            "Peak Upper (us){suffix}#",
            "Strict Floor (us){suffix}#",
            "Derated Achievable (us){suffix}#",
            "Max Scratchpad Tokens#",
            "Passes#",
            "Ring",
            "Launches#",
            "Binding Unit",
        ),
        False: (
            "Scope",
            "Feasible",
            "Peak Floor (us){suffix}#",
            "Peak Upper (us){suffix}#",
            "Strict floor (us){suffix}#",
            "Derated Achievable (us){suffix}#",
            "Derated Achievable upper (us){suffix}#",
            "Support",
            "Ring",
            "Launches#",
            "Passes#",
            "Binding Unit",
        ),
    }
)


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


def _binding_unit_html(raw_unit: object) -> str:
    """Render a binding hardware unit with distinct styling for PCIe H2D."""
    unit = "" if raw_unit is None else str(raw_unit)
    if unit == "pcie":
        return _badge(
            "bind-pcie",
            "pcie (PCIe H2D)",
            title="PCIe Host-to-Device (H2D) transfer",
        )
    if not unit:
        return _code("")
    return _code(unit)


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
        self._parts = [
            f'<svg viewBox="0 0 {width:.0f} {height:.0f}" class="chart-svg" '
            'xmlns="http://www.w3.org/2000/svg" role="img">'
        ]
        if with_border:
            self.rect(
                (0.0, 0.0, width, height),
                f'fill="{CHART_BG}" stroke="var(--border, #373B5E)" '
                'stroke-width="1" rx="6"',
            )

    def _elem(self, tag: str, attrs: str, body: str = "", title: str = "") -> None:
        """Append one XML element with optional inner text and tooltip."""
        tip = f"<title>{escape_html(title)}</title>" if title else ""
        self._parts.append(f"<{tag} {attrs}>{tip}{body}</{tag}>")

    def rect(
        self, bounds: tuple[float, float, float, float], attrs: str, title: str = ""
    ) -> None:
        """Append a `<rect>` element at `(x, y, width, height)`."""
        x, y, w, h = bounds
        geom = f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" {attrs}'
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
        self._elem(
            "line",
            f'class="uncertainty-whisker" data-floor="{floor_us:.2f}" '
            f'data-upper="{hi_us:.2f}" x1="{x_lo:.2f}" y1="{y_mid:.2f}" '
            f'x2="{x_hi:.2f}" y2="{y_mid:.2f}" '
            f'stroke="{escape_html(color)}" stroke-width="3"',
        )

    def circle(
        self, center: tuple[float, float], radius: float, attrs: str, title: str = ""
    ) -> None:
        """Append a `<circle>` element at `center` with `radius`."""
        self._elem(
            "circle",
            f'cx="{center[0]:.2f}" cy="{center[1]:.2f}" r="{radius:g}" {attrs}',
            title=title,
        )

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
        cx, cy = center
        r = 7.0
        attrs = f'fill="{escape_html(color)}" stroke="{CHART_BG}" stroke-width="2"'
        if shape == "circle":
            self.circle(center, r, attrs, title)
            return
        if shape == "square":
            self.rect((cx - r, cy - r, 2.0 * r, 2.0 * r), attrs, title)
            return
        edge = r + 1.0
        offsets = (
            ((0.0, -edge), (edge, r), (-edge, r))
            if shape == "triangle"
            else ((0.0, -edge), (edge, 0.0), (0.0, edge), (-edge, 0.0))
        )
        pts = " ".join(f"{cx + ox:.1f},{cy + oy:.1f}" for ox, oy in offsets)
        self._elem("polygon", f'points="{pts}" {attrs}', title=title)

    def render(self) -> str:
        """Finalize and return the complete inline `<svg>` document string."""
        return "\n".join([*self._parts, "</svg>"])


def _vmem_tick_series(sweep: AdvisorSweepReport) -> list[VmemTickBar]:
    """Return precomputed Chart 1 adaptive ring slots and static VMEM ticks."""
    return list(sweep.vmem_tick_bars)


def _vmem_cap_badge(
    sweep: AdvisorSweepReport, usable_mib: float, raw_max: int, *, row_capped: bool
) -> str:
    """Format the Chart 1 scratchpad ceiling badge text."""
    sfx = f", row cap < {raw_max} scratchpad" if row_capped else ""
    fit = f"{sweep.vmem_budget_mib:.1f} MiB"
    return (
        f"Usable Scratchpad Ceiling: {usable_mib:.1f} MiB | "
        f"Fit: {fit} (T_max={sweep.max_vmem_tokens}{sfx})"
    )


def _vmem_bar_badge_and_color(
    tok: int, total_mib: float, sweep: AdvisorSweepReport, *, row_capped: bool
) -> tuple[str, str]:
    """Compute Chart 1 bar badge text and accent color."""
    if sweep.max_vmem_tokens <= 0:
        return "Scratchpad OOM", "#EF4444"
    passes = max(1, math.ceil(tok / sweep.max_vmem_tokens))
    if passes == 1:
        return "1 pass", "#10B981"
    cap = row_capped and total_mib <= sweep.vmem_budget_mib + HEADROOM_EPS_MIB
    return (f"{passes}p cap" if cap else f"{passes} passes"), OVERFLOW_STATUS_COLOR


@dataclass(frozen=True, slots=True)
class _VmemBarDims:
    """Compact Chart 1 vertical scale parameters passed per bar."""

    pad_l: float
    pad_t: float
    plot_h: float
    slot_w: float
    cap_mib: float
    res_per_tok: float
    op_per_tok: float
    row_capped: bool


def _render_vmem_bar(
    canvas: _SvgCanvas,
    bar_index: int,
    bar: VmemTickBar,
    sweep: AdvisorSweepReport,
    dims: _VmemBarDims,
) -> None:
    """Draw one stacked Chart 1 VMEM bar, pass badge, and token tick label."""
    y_bot = dims.pad_t + dims.plot_h
    cx, tok = dims.pad_l + (bar_index + 0.5) * dims.slot_w, bar.token_count
    bar_w = dims.slot_w / 1.8
    res_mib, op_mib = dims.res_per_tok * tok, dims.op_per_tok * tok
    total_mib = bar.static_mib + res_mib + op_mib
    ring_txt = format_ring_slots(bar.dense_slots, bar.expert_slots)
    cur_y = y_bot
    segs = (
        (
            bar.static_mib,
            "#3b82f6",
            f"T={tok}: Adaptive Weight Ring {ring_txt} & Scratch = "
            f"{bar.static_mib:.2f} MiB",
        ),
        (
            res_mib,
            "#10b981",
            f"T={tok}: On-Chip Residual Buffer [T, H] = {res_mib:.2f} MiB",
        ),
        (
            op_mib,
            "#f59e0b",
            f"T={tok}: Shared Operator Scratchpad = {op_mib:.2f} MiB "
            f"(Total={total_mib:.1f} MiB)",
        ),
    )
    for seg_mib, col, seg_title in segs:
        seg_h = (seg_mib / dims.cap_mib) * dims.plot_h
        cur_y -= seg_h
        canvas.rect((cx - bar_w / 2.0, cur_y, bar_w, seg_h), f'fill="{col}"', seg_title)
    badge, fill_col = _vmem_bar_badge_and_color(
        tok, total_mib, sweep, row_capped=dims.row_capped
    )
    bar_label = f"{total_mib:.1f}M ({badge})"
    badge_desc = (
        badge.replace("p cap", " passes, row-capped") if "p cap" in badge else badge
    )
    bar_title = f"T={tok}: {total_mib:.1f} MiB ({badge_desc})"
    label_y = max(dims.pad_t + SVG_PAD_PX, cur_y - 6.0)
    pill_w = svg_text_width(bar_label, SVG_BADGE_FONT_PX) + 8.0
    if bar_index % 2 == 1 and pill_w > dims.slot_w:
        label_y = max(dims.pad_t + SVG_PAD_PX + 14.0, label_y + 14.0)
    canvas.rect(
        (cx - pill_w / 2.0, label_y - 11.5, pill_w, 15.0),
        'fill="#131722" fill-opacity="0.88" rx="3"',
        bar_title,
    )
    canvas.text(
        (cx, label_y),
        bar_label,
        anchor="middle",
        font_size=SVG_BADGE_FONT_PX,
        extra=f'font-weight="600" fill="{fill_col}"',
    )
    canvas.text(
        (cx, y_bot + 20.0),
        f"T={tok}",
        anchor="middle",
        font_size=12,
        extra='font-weight="600"',
    )


def _render_vmem_svg(sweep: AdvisorSweepReport) -> str:
    """Render Chart 1 stacked VMEM token capacity vs usable VMEM budget."""
    chart_w, chart_h, pad_l, pad_t = 960.0, 310.0, 64.0, 42.0
    plot_w, plot_h = chart_w - pad_l - 32.0, chart_h - pad_t - 50.0
    res_bytes = sweep.vmem_breakdown_bytes["residual_buffer_bytes"]
    res_per_tok = res_bytes / BYTES_PER_MIB
    op_per_tok = (sweep.per_token_vmem_bytes - res_bytes) / BYTES_PER_MIB
    bars = _vmem_tick_series(sweep)
    raw_max = bars[0].raw_max_vmem_tokens if bars else sweep.max_vmem_tokens
    row_capped = 0 < sweep.max_vmem_tokens < raw_max
    chip_spec = sweep.chip_spec
    usable_mib = (
        chip_spec.vmem_usable_bytes / BYTES_PER_MIB
        if chip_spec is not None
        else sweep.vmem_budget_mib
    )
    max_total = max(
        (b.static_mib + (res_per_tok + op_per_tok) * b.token_count for b in bars),
        default=sweep.vmem_static_mib,
    )
    cap_mib = max(usable_mib * 1.15, sweep.vmem_budget_mib * 1.15, max_total * 1.08)
    dims = _VmemBarDims(
        pad_l,
        pad_t,
        plot_h,
        plot_w / max(len(bars), 1),
        cap_mib,
        res_per_tok,
        op_per_tok,
        row_capped,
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
        _render_vmem_bar(canvas, bar_index, bar, sweep, dims)
    canvas.text(
        (pad_l + plot_w / 2.0, chart_h - 10.0),
        "Active Tokens per Step (T) | Blue: Adaptive Weight Ring & Scratch | "
        "Green: [T, H] Residual | Amber: Operator Scratchpad",
        anchor="middle",
        font_size=12,
        extra=f'fill="{MUTED}"',
    )
    return canvas.render()


def _row_limits(regime_entry: RegimeEntry) -> tuple[str, int, int, int]:
    """Return `(multi_scope, multi_max_tokens, single_max_tokens, ridge_tokens)`."""
    ceils = {
        str(scope_dict["scope"]): _scalar_int(scope_dict.get("max_vmem_tokens"))
        for scope_dict in regime_entry.scopes
        if scope_dict.get("feasible")
    }
    if ceils.get("whole_step", 0) > 0:
        multi_scope, multi_tokens = "whole_step", ceils["whole_step"]
    elif ceils.get("layer_group", 0) > 0:
        multi_scope, multi_tokens = "layer_group", ceils["layer_group"]
    else:
        multi_scope, multi_tokens = "", 0
    return (
        multi_scope,
        multi_tokens,
        ceils.get("single_layer", 0),
        round(_require_metric_float(regime_entry.metrics, "compute_bound_at")),
    )


def _dot_plot_legend_marks(
    row_limits: Sequence[tuple[str, int, int, int]],
) -> tuple[tuple[str, str], ...]:
    """Build Chart 2 legend marks from multi-layer scopes plotted across rows."""
    multi_marks = tuple(
        (f"{scope} scratchpad ceiling", SCOPE_MARKS[scope][0])
        for scope in ("whole_step", "layer_group")
        if any(
            row_scope == scope and multi_tokens > 0
            for row_scope, multi_tokens, _, _ in row_limits
        )
    )
    return (*multi_marks, *DOT_PLOT_MARKS)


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


def _dot_plot_row_view(entry: RegimeEntry) -> tuple[str, str, str, str]:
    """Return `(right_label, marker_color, text_extra, status_note)` for Chart 2."""
    status = _regime_ui_status(entry)
    style = _status_styles()[status]
    suffix = format_step_floor_suffix(entry.step_floor_kind)
    base_label = f"{entry.recommended_scope}, {entry.step_bound_us:,.0f} us{suffix}"
    if status == "invalid_config":
        return (
            f"INVALID CONFIG ({base_label})",
            style.dot_color,
            style.dot_text_extra,
            entry.verdict,
        )
    if status == "infeasible":
        return (
            f"Infeasible ({base_label})",
            style.dot_color,
            style.dot_text_extra,
            "infeasible",
        )
    color = SCOPE_MARKS.get(entry.recommended_scope, ("#cbd5e1", "circle"))[0]
    if status == "overflow":
        ovf = _overflow_note(
            hbm_fits=entry.hbm_fits, hbm_pool_overflow=entry.hbm_pool_overflow
        )
        return f"{base_label}{ovf}", color, style.dot_text_extra, ovf.strip()
    return base_label, color, style.dot_text_extra, "ok"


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


def _render_dot_plot_row(
    canvas: _SvgCanvas,
    idx: int,
    row_bundle: tuple[
        RegimeEntry, tuple[str, int, int, int], tuple[str, str, str, str]
    ],
    geom: _DotPlotGeom,
) -> None:
    """Render one regime row with limit markers, scope point, and tooltip."""
    (
        entry,
        (multi_scope, multi_tok, single_tok, ridge_tok),
        (
            right_label,
            color,
            text_extra,
            status_note,
        ),
    ) = row_bundle
    cy = geom.top_y + geom.row_h * idx + geom.row_h / 2.0
    m_col = SCOPE_MARKS[multi_scope][0] if multi_scope in SCOPE_MARKS else "#009E73"
    marks = (
        (f"{multi_scope} scratchpad ceiling", m_col, multi_tok),
        (*DOT_PLOT_MARKS[0], single_tok),
        (*DOT_PLOT_MARKS[1], ridge_tok),
    )
    for m_name, m_color, limit_tok in marks:
        if limit_tok > 0:
            mx = _tokens_to_x(limit_tok, geom.x_start, geom.plot_w, geom.log_hi)
            canvas.line(
                (mx, cy - 9.0),
                (mx, cy + 9.0),
                f'fill="none" stroke="{m_color}" stroke-width="3"',
                title=f"{entry.label}: {m_name} = {limit_tok:,} tokens/core",
            )
    shape = SCOPE_MARKS.get(entry.recommended_scope, ("#cbd5e1", "circle"))[1]
    row_attr = (
        f'fill="none" stroke="{CHART_GRID}" stroke-width="1.5" stroke-dasharray="2,4"'
    )
    canvas.line((geom.x_start, cy), (geom.x_end, cy), row_attr)
    canvas.text((geom.x_start - SVG_GAP_PX / 2.0, cy + 4.5), entry.label, anchor="end")
    core_note = f"core={entry.core_support}, core_ready={entry.core_ready_scope}"
    if entry.core_blockers:
        core_note += f", blocked by {', '.join(entry.core_blockers)}"
    tip = (
        f"{entry.label}: {entry.active_tokens} tokens/core, AI (Arithmetic Intensity) "
        f"{entry.step_arithmetic_intensity} FLOP/B, {entry.layout} -> "
        f"{entry.recommended_scope} ({entry.recommended_moe_mode}), "
        f"{entry.step_bound_us:.1f} us [{status_note}; {core_note}]"
    )
    tx = _tokens_to_x(entry.active_tokens, geom.x_start, geom.plot_w, geom.log_hi)
    canvas.marker(shape, (tx, cy), color, tip)
    canvas.text((geom.x_end + SVG_GAP_PX, cy + 4.5), right_label, extra=text_extra)


def _render_dot_plot_footer(canvas: _SvgCanvas, geom: _DotPlotGeom) -> None:
    """Render Chart 2 horizontal log2 tick axis and scope legend."""
    axis_attr, muted_attr = (
        f'fill="none" stroke="{MUTED}" stroke-width="1.5"',
        f'fill="{MUTED}"',
    )
    canvas.line((geom.x_start, geom.bottom_y), (geom.x_end, geom.bottom_y), axis_attr)
    for tick in geom.ticks:
        tx = _tokens_to_x(tick, geom.x_start, geom.plot_w, geom.log_hi)
        canvas.line((tx, geom.bottom_y), (tx, geom.bottom_y + 5.0), axis_attr)
        canvas.text(
            (tx, geom.bottom_y + 22.0), f"{tick:,}", anchor="middle", extra=muted_attr
        )
    canvas.text(
        ((geom.x_start + geom.x_end) / 2.0, geom.bottom_y + 44.0),
        "Active tokens per core per step (log scale)",
        anchor="middle",
    )
    for idx, (scope_name, (color, shape)) in enumerate(SCOPE_MARKS.items()):
        ly = geom.legend_y + 22.0 * idx
        canvas.marker(shape, (SVG_PAD_PX + 8.0, ly - 4.5), color, scope_name)
        canvas.text(
            (SVG_PAD_PX + 24.0, ly), f"{scope_name}: {DISPLAY_SCOPE_HINTS[scope_name]}"
        )


def render_regime_dot_plot_svg(sweep: AdvisorSweepReport) -> str:
    """Render Chart 2: active tokens per core vs on-chip limits on a log2 axis."""
    regimes, top_base, mark_step, plot_w, row_h = sweep.regimes, 34.0, 20.0, 520.0, 28.0
    row_limits = [_row_limits(entry) for entry in regimes]
    row_views = [_dot_plot_row_view(entry) for entry in regimes]
    dot_plot_marks = _dot_plot_legend_marks(row_limits)
    mark_labels = [f"{name} (this row's layout)" for name, _ in dot_plot_marks]
    title = "Where each workload lands: tokens per core vs on-chip limits"
    label_w = max((svg_text_width(entry.label) for entry in regimes), default=0.0)
    right_w = max((svg_text_width(view[0]) for view in row_views), default=0.0)
    x_start = SVG_PAD_PX + label_w + SVG_GAP_PX
    x_end = x_start + plot_w
    hi_tokens = max(
        [
            MIN_PLOT_TOKENS,
            *(entry.active_tokens for entry in regimes),
            *(tok for _, m, s, r in row_limits for tok in (m, s, r) if tok > 0),
        ]
    )
    ticks = tuple(tick for tick in SVG_TICKS if tick <= hi_tokens)
    width_px = max(
        x_end + SVG_GAP_PX + right_w + SVG_PAD_PX,
        2.0 * SVG_PAD_PX + svg_text_width(title, SVG_TITLE_FONT_PX),
        *(x_start + 18.0 + svg_text_width(lbl) + SVG_PAD_PX for lbl in mark_labels),
        *(
            2.0 * SVG_PAD_PX + 24.0 + svg_text_width(f"{s}: {DISPLAY_SCOPE_HINTS[s]}")
            for s in SCOPE_MARKS
        ),
    )
    top_y = top_base + mark_step * len(mark_labels) + 8.0
    bottom_y = top_y + row_h * len(regimes)
    geom = _DotPlotGeom(
        x_start,
        x_end,
        plot_w,
        row_h,
        top_y,
        bottom_y,
        bottom_y + 60.0,
        width_px,
        math.log2(max(hi_tokens, ticks[-1])),
        ticks,
    )
    canvas = _SvgCanvas(width_px, geom.legend_y + 22.0 * len(SCOPE_MARKS) + 12.0)
    canvas.text(
        (SVG_PAD_PX, 24.0),
        title,
        font_size=SVG_TITLE_FONT_PX,
        extra='font-weight="700"',
    )
    for idx, ((_, mc), ml) in enumerate(zip(dot_plot_marks, mark_labels, strict=True)):
        ly = top_base + mark_step * (idx + 1)
        canvas.line(
            (x_start + 4.0, ly - 11.0),
            (x_start + 4.0, ly + 3.0),
            f'fill="none" stroke="{mc}" stroke-width="3"',
        )
        canvas.text((x_start + 14.0, ly), ml, extra=f'fill="{mc}"')
    for idx, row_bundle in enumerate(zip(regimes, row_limits, row_views, strict=True)):
        _render_dot_plot_row(canvas, idx, row_bundle, geom)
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


def _band_right_label(
    status: ScopeUiStatus,
    base_band: str,
    *,
    reason: str = "infeasible",
    hbm_fits: bool = True,
    hbm_pool_overflow: bool = False,
) -> str:
    """Build Chart 3/4 right-side label matching scope or regime status."""
    if status == "invalid_config":
        return f"{base_band} (INVALID CONFIG)"
    if status == "infeasible":
        return f"Infeasible: {reason}"
    if status == "overflow":
        return base_band + _overflow_note(
            hbm_fits=hbm_fits, hbm_pool_overflow=hbm_pool_overflow
        )
    return base_band


def _render_band_row(
    canvas: _SvgCanvas, row: _BandRow, center_y: float, geom: _BandAxisGeom
) -> None:
    """Render one row of a latency-band SVG, dimming infeasible or invalid entries."""
    canvas.line((geom.x_start, center_y), (geom.x_end, center_y), geom.row_attr)
    left_pad, right_pad = geom.x_start - SVG_GAP_PX / 2.0, geom.x_end + SVG_GAP_PX
    if row.status in ("infeasible", "invalid_config"):
        is_inv = row.status == "invalid_config"
        col = INVALID_STATUS_TEXT_COLOR if is_inv else INFEASIBLE_DIMMED_COLOR
        dim = f'fill="{col}" opacity="{"0.7" if is_inv else "0.55"}"'
        canvas.text((left_pad, center_y + 4.5), row.label, anchor="end", extra=dim)
        canvas.text((right_pad, center_y + 4.5), row.right_label, extra=dim)
        return
    canvas.text((left_pad, center_y + 4.5), row.label, anchor="end")
    x_lo = _latency_to_x(row.floor_us, geom.domain, geom.x_start, geom.plot_width_px)
    x_hi = max(
        x_lo, _latency_to_x(row.upper_us, geom.domain, geom.x_start, geom.plot_width_px)
    )
    canvas.whisker((x_lo, x_hi, center_y), row.color, row.floor_us, row.upper_us)
    if row.per_op_us > 0.0:
        px = _latency_to_x(row.per_op_us, geom.domain, geom.x_start, geom.plot_width_px)
        canvas.circle(
            (px, center_y),
            4.0,
            'fill="#EF4444" opacity="0.9"',
            title=f"per_op floor: {row.per_op_us:,.1f} us "
            f"({row.per_op_us - row.floor_us:+,.1f} us)",
        )
    canvas.circle(
        (x_lo, center_y),
        5.0,
        f'fill="{escape_html(row.color)}" stroke="{CHART_BG}" stroke-width="1.5"',
        title=f"{row.label} floor: {row.floor_us:,.1f} us",
    )
    if row.achievable_us is not None:
        ax = _latency_to_x(
            row.achievable_us, geom.domain, geom.x_start, geom.plot_width_px
        )
        canvas.marker(
            "diamond",
            (ax, center_y),
            row.color,
            f"{row.label} achievable: {row.achievable_us:,.1f} us",
        )
    canvas.text((right_pad, center_y + 4.5), row.right_label, extra=geom.muted_attr)


def _render_latency_band_svg(
    rows: Sequence[_BandRow], title: str, legend: str, plot_width_px: float
) -> str:
    """Render horizontal log10 latency uncertainty whiskers with dynamic gridlines."""
    row_h, top_y, bottom_pad = 28.0, 62.0, 38.0
    label_w = max((svg_text_width(r.label) for r in rows), default=80.0)
    right_w = max((svg_text_width(r.right_label) for r in rows), default=0.0)
    x_start = SVG_PAD_PX + label_w + SVG_GAP_PX
    x_end = x_start + plot_width_px
    active = [r for r in rows if r.status in ("ok", "overflow")]
    min_us = min(
        (r.min_us_for_domain for r in active if r.min_us_for_domain > 0.0), default=50.0
    )
    max_us = max(
        [
            10.0,
            *(r.upper_us for r in active),
            *(r.per_op_us for r in active),
            *(r.achievable_us or 0.0 for r in active),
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
    for g_us in _decade_grid_ticks(domain[0], domain[1]):
        gx = _latency_to_x(g_us, domain, x_start, plot_width_px)
        canvas.line((gx, top_y), (gx, bottom_y), grid_attr)
        lbl = f"{g_us / US_PER_MS:g}ms" if g_us >= US_PER_MS else f"{g_us:g}us"
        canvas.text((gx, bottom_y + 18.0), lbl, anchor="middle", extra=muted_attr)
    geom = _BandAxisGeom(
        domain,
        x_start,
        x_end,
        plot_width_px,
        f'fill="none" stroke="{CHART_GRID}" stroke-width="1.5" stroke-dasharray="2,4"',
        muted_attr,
    )
    for idx, row in enumerate(rows):
        _render_band_row(canvas, row, top_y + row_h * idx + row_h / 2.0, geom)
    return canvas.render()


def _build_band_row(
    label: str,
    scope: str,
    owner: RegimeEntry | AdvisorReport,
    bounds: tuple[float, float, ScopeUiStatus, str],
    markers: tuple[float, float | None] = (0.0, None),
) -> _BandRow:
    """Build one normalized `_BandRow` for Chart 3 or Chart 4."""
    floor_us, upper_us, status, reason = bounds
    sfx = format_step_floor_suffix(owner.step_floor_kind)
    right = _band_right_label(
        status,
        f"{floor_us:,.1f} ~ {upper_us:,.1f} us{sfx}",
        reason=reason,
        hbm_fits=owner.hbm_fits,
        hbm_pool_overflow=owner.hbm_pool_overflow,
    )
    return _BandRow(
        label=label,
        floor_us=floor_us,
        upper_us=upper_us,
        color=SCOPE_MARKS.get(scope, ("#38bdf8", "circle"))[0],
        min_us_for_domain=floor_us,
        right_label=right,
        per_op_us=markers[0],
        achievable_us=markers[1],
        status=status,
    )


def render_step_band_svg(sweep: AdvisorSweepReport) -> str:
    """Render Chart 3 one-sided upward uncertainty whiskers across regimes."""
    rows = [
        _build_band_row(
            e.label,
            e.recommended_scope,
            e,
            (
                float(e.step_bound_us),
                max(float(e.step_bound_us), float(e.step_upper_us)),
                _regime_ui_status(e),
                str(recommended_scope_dict(e).get("reason") or "infeasible"),
            ),
            (
                _scope_floor_us(e, "per_op")
                if e.recommended_scope != "per_op"
                else 0.0,
                None,
            ),
        )
        for e in sweep.regimes
    ]
    return _render_latency_band_svg(
        rows,
        "One-sided upward step latency bands: Peak Floor to Peak Upper (us)",
        "dot: floor of the recommended scope | bar: up to the upper bound | "
        "red dot: per_op floor at the same inputs",
        520.0,
    )


def _render_single_scope_band_svg(rep: AdvisorReport) -> str:
    """Render Chart 4 scope step latency comparison for a single `AdvisorReport`."""
    rows = [
        _build_band_row(
            s.scope,
            s.scope,
            rep,
            (
                s.step_bound_us,
                max(s.step_bound_us, s.step_upper_us),
                st,
                s.reason or "infeasible",
            ),
            (0.0, s.step_achievable_us if st in ("ok", "overflow") else None),
        )
        for s in rep.scopes
        for st in (
            scope_ui_status(
                feasible=s.feasible,
                verdict=rep.verdict,
                hbm_fits=rep.hbm_fits,
                hbm_pool_overflow=rep.hbm_pool_overflow,
                max_vmem_tokens=s.max_vmem_tokens,
            ),
        )
    ]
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


def _resolve_fact_rows(
    spec_rows: Sequence[tuple[str, str, str, str]],
    sources: Mapping[str, str],
    *,
    bold: bool = False,
) -> list[tuple[str, str, str]]:
    """Resolve `(label, value_html, source_key, default_source)` fact rows."""
    return [
        (
            label,
            f"<strong>{value}</strong>" if bold else value,
            sources.get(key, default_source),
        )
        for label, value, key, default_source in spec_rows
    ]


def _hardware_fact_rows(
    sweep: AdvisorSweepReport,
    chip_spec: chips.ChipSpec,
    chip_sources: Mapping[str, str],
) -> list[tuple[str, str, str]]:
    """Build `(label, value_html, source)` hardware rows for the top facts card."""
    fp8_tflops = chip_spec.fp8_flops_per_s / TFLOPS_DIVISOR
    bf16_tflops = chip_spec.bf16_flops_per_s / TFLOPS_DIVISOR
    peak_val = (
        f"{fp8_tflops:,.0f} TFLOP/s (FP8) &middot; {bf16_tflops:,.0f} TFLOP/s (BF16)"
        if chip_spec.native_ocp_fp8
        else f"{bf16_tflops:,.0f} TFLOP/s (BF16; no native FP8)"
    )
    peak_key = "fp8_flops_per_s" if chip_spec.native_ocp_fp8 else "bf16_flops_per_s"
    ici_e = chip_spec.ici_egress_bw_bytes_per_s / BYTES_PER_GB
    ici_l = chip_spec.ici_link_bw_bytes_per_s / BYTES_PER_GB
    default_fit_mib = (
        max(0, chip_spec.vmem_usable_bytes - chip_spec.vmem_fit_headroom_bytes)
        / BYTES_PER_MIB
    )
    fit_overridden = abs(sweep.vmem_budget_mib - default_fit_mib) > HEADROOM_EPS_MIB
    fit_override_src = (
        "CHOSEN: explicit --vmem-budget-mib override (above safe core fit)"
        if sweep.vmem_budget_mib > default_fit_mib + HEADROOM_EPS_MIB
        else "CHOSEN: explicit --vmem-budget-mib override"
    )
    spec_rows = [
        (
            "Usable Scratchpad / Core",
            f"{chip_spec.vmem_usable_bytes / BYTES_PER_MIB:.1f} MiB",
            "vmem_usable_bytes",
            "Hardware Spec",
        ),
        (
            "Scratchpad Fit Budget / Core",
            f"{sweep.vmem_budget_mib:.1f} MiB",
            "vmem_budget_mib_override" if fit_overridden else "vmem_fit_headroom_bytes",
            fit_override_src
            if fit_overridden
            else "DERIVED: usable scratchpad minus fit headroom",
        ),
        (
            "HBM Capacity / Core",
            f"{sweep.parallelism.hbm_capacity_gb:.1f} GB",
            "hbm_capacity_bytes",
            "Hardware Spec",
        ),
        (
            "HBM Bandwidth / Core",
            f"{chip_spec.hbm_bw_bytes_per_s / BYTES_PER_GB:,.0f} GB/s",
            "hbm_bw_bytes_per_s",
            "Hardware Spec",
        ),
        ("Peak Compute / Core", peak_val, peak_key, "Hardware Spec"),
        (
            "ICI Interconnect Egress",
            f"{ici_e:,.0f} GB/s/core",
            "ici_egress_bw_bytes_per_s",
            "Hardware Spec",
        ),
        (
            "ICI Link (all-reduce transfer)",
            f"{ici_l:,.0f} GB/s/link",
            "ici_link_bw_bytes_per_s",
            "Hardware Spec",
        ),
    ]
    rows = _resolve_fact_rows(spec_rows, chip_sources, bold=True)
    if (
        chip_spec.native_ocp_fp8
        and (bf16_src := chip_sources.get("bf16_flops_per_s", ""))
        and bf16_src != rows[4][2]
    ):
        rows[4] = (rows[4][0], rows[4][1], f"{rows[4][2]} / {bf16_src}")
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


def _extension_model_fact_rows(
    model_profile: ModelProfile,
    *,
    kv_page_size: int,
    residency_by_name: Mapping[str, bool],
    alt_residency_notes: Mapping[str, str] = MappingProxyType({}),
) -> list[tuple[str, str, str, str]]:
    """Build optional sparse-attention, CED, HC, host-table, and KV-page rows."""
    extra_rows: list[tuple[str, str, str, str]] = []
    if (sp := model_profile.sparse_attn) is not None:
        sp_parts = [
            f"kind={sp.kind}",
            *(
                f"{k}={v}"
                for k, v in (
                    ("window", sp.window_tokens),
                    ("select", sp.select_tokens),
                    ("index_heads", sp.index_heads),
                    ("kv_owners", len(sp.kv_owners)),
                    ("index_owners", len(sp.index_owners)),
                )
                if v > 0
            ),
        ]
        extra_rows.append(
            (
                "Sparse Attention",
                f"<strong>{escape_html(', '.join(sp_parts))}</strong>",
                "sparse_attn",
                "Model SparseAttnSpec",
            )
        )
    if model_profile.ced_boundary > 0:
        extra_rows.append(
            (
                "CED Boundary",
                (
                    f"<strong>{model_profile.ced_boundary} / "
                    f"{model_profile.num_layers} layers</strong>"
                ),
                "ced_boundary",
                "Model CED boundary",
            )
        )
    if (hc := model_profile.hyper_connection) is not None:
        hc_parts = [
            f"kind={hc.kind}",
            f"streams={hc.num_streams}",
            *(
                f"{k}={v}"
                for k, v in (
                    ("lowrank", hc.lowrank_dim),
                    ("sinkhorn_iters", hc.sinkhorn_iters),
                )
                if v > 0
            ),
            *(("final_mixer=True",) if hc.has_final_mixer else ()),
        ]
        extra_rows.append(
            (
                "Hyper-Connections",
                f"<strong>{escape_html(', '.join(hc_parts))}</strong>",
                "hyper_connection",
                "Model HyperConnectionSpec",
            )
        )
    if model_profile.host_tables:
        descs = [
            f"{t.name} ({'hbm' if res else 'cpu'}"
            f"{f', {alt_note}' if alt_note else ''}, "
            f"layers={len(t.layers)}, {t.table_bytes_total / BYTES_PER_GB:.2f} GB)"
            for t in model_profile.host_tables
            for res in (residency_by_name.get(t.name, t.hbm_resident),)
            for alt_note in (alt_residency_notes.get(t.name, ""),)
        ]
        extra_rows.append(
            (
                "Host Lookup Tables",
                f"<strong>{escape_html(', '.join(descs))}</strong>",
                "host_tables",
                "Model HostTableBreakSpec",
            )
        )
    if canonical_kv_dtype(model_profile.kv_dtype) == "turboquant_4bit_nc":
        extra_rows.append(
            (
                "KV Cache Page Size",
                f"<strong>{kv_page_size} tokens</strong>",
                "kv_page_size",
                "TurboQuant 4-bit",
            )
        )
    return extra_rows


def _model_fact_rows(
    profile: ModelProfile,
    model_sources: Mapping[str, str],
    *,
    kv_page_size: int = TURBOQUANT_DEFAULT_PAGE_SIZE,
    residency_by_name: Mapping[str, bool] = MappingProxyType({}),
    alt_residency_notes: Mapping[str, str] = MappingProxyType({}),
) -> list[tuple[str, str, str]]:
    """Build `(label, value_html, source)` model geometry and dtype rows."""
    attn = (
        f"attn_heads={profile.num_attention_heads}, "
        f"kv_heads={profile.num_kv_heads}, head_dim={profile.head_dim}"
    )
    if has_dsa_profile(profile):
        attn += (
            f", top-k={profile.index_topk} "
            f"({profile.num_indexer_layers} indexer layers)"
        )
    has_moe = profile.num_experts > 0
    moe = (
        f"experts={profile.num_experts} routed experts, top_k={profile.top_k}, "
        f"intermediate={profile.moe_intermediate_size}"
        if has_moe
        else "Dense MLP"
    )
    warn = (
        f" {_badge('assumed', 'WARNING: default dtype (no quantization_config)')}"
        if profile.dtype_source.startswith("default")
        else ""
    )
    exp = f"expert={escape_html(profile.expert_dtype)}, " if has_moe else ""
    dtypes = (
        f"<strong>weight={escape_html(profile.weight_dtype)}, {exp}"
        f"kv={escape_html(profile.kv_dtype)}, "
        f"state={escape_html(profile.state_dtype)}</strong>{warn}"
    )
    layers_val = f"{profile.num_layers} layers &middot; hidden={profile.hidden_size}"
    spec_rows: list[tuple[str, str, str, str]] = [
        (
            "Source Configuration",
            f"<strong>{escape_html(profile.model_type)}</strong>",
            "config",
            "HF config.json",
        ),
        (
            "Layers & Hidden Size",
            f"<strong>{layers_val}</strong>",
            "num_layers",
            "HF config.json",
        ),
        (
            "Attention Geometry",
            f"<strong>{escape_html(attn)}</strong>",
            "attention_heads",
            "HF config.json",
        ),
        (
            "MoE / MLP Structure",
            f"<strong>{escape_html(moe)}</strong>",
            "moe",
            "Dense MLP",
        ),
        ("Weight & KV Dtypes", dtypes, "dtypes", "HF config.json"),
        *_extension_model_fact_rows(
            profile,
            kv_page_size=kv_page_size,
            residency_by_name=residency_by_name,
            alt_residency_notes=alt_residency_notes,
        ),
    ]
    return _resolve_fact_rows(spec_rows, model_sources)


def _select_prior_metric(regimes: Sequence[RegimeEntry], key: str) -> ProvenanceMetric:
    """Return the first `MEASURED` entry for `key`, else row 0's metric."""
    first_metrics = regimes[0].metrics
    _require_metric_float(first_metrics, key)
    for entry in regimes:
        if key in entry.metrics and entry.metrics[key]["tag"] == "MEASURED":
            _require_metric_float(entry.metrics, key)
            return entry.metrics[key]
    return first_metrics[key]


def _alt_residency_notes(
    sweep: AdvisorSweepReport,
    model_profile: ModelProfile,
    base_residency: Mapping[str, bool],
) -> dict[str, str]:
    """Summarize per-phase host-table residencies differing from decode reference."""
    if not model_profile.host_tables:
        return {}
    notes: dict[str, str] = {}
    parsed_rows = [
        (
            e.phase,
            dict(
                workload_spec_from_serialized(
                    e.workload
                ).effective_host_table_hbm_overrides
            ),
        )
        for e in sweep.regimes
        if e.workload
    ]
    if not parsed_rows and sweep.prefill_parallelism is not None:
        parsed_rows = [
            ("prefill", dict(sweep.prefill_parallelism.host_table_hbm_overrides))
        ]
    for tbl in model_profile.host_tables:
        base_res = base_residency.get(tbl.name, tbl.hbm_resident)
        seen: dict[str, bool] = {}
        for phase, ovr_map in parsed_rows:
            row_res = ovr_map.get(tbl.name, tbl.hbm_resident)
            if row_res != base_res and phase not in seen:
                seen[phase] = row_res
        if seen:
            notes[tbl.name] = ", ".join(
                f"{ph}={'hbm' if res else 'cpu'}" for ph, res in seen.items()
            )
    return notes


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
    dcn_prov = (
        sweep.disagg_handoff.dcn_provenance if sweep.disagg_handoff else "ASSUMED"
    )
    is_cal = bool(measured) or dcn_prov == "MEASURED"
    hint = (
        f"{CALIBRATE_CMD} --trace &lt;trace.xplane.pb&gt; "
        f"--model {escape_html(sweep.model)} --out measurements.json"
    )
    src_lbl = measured[0]["source"] if measured else "dcn_bw_gbps"
    cal_badge = (
        f"{_badge('measured', 'CALIBRATED TRACE')} "
        f'<span class="cal-source">Source: {_code(src_lbl)}</span>'
        if is_cal
        else f"{_badge('assumed', 'UNCALIBRATED PRIORS')} "
        f'<span class="cal-hint">Calibrate via: {_code(hint, raw=True)}</span>'
    )
    measured_tail = (
        _prov_tag("MEASURED")
        if is_cal
        else f'<span class="kpi-sub">MEASURED: none yet (run {CALIBRATE_CMD})</span>'
    )
    legend = _prov_tag("DERIVED") + _prov_tag("ASSUMED") + measured_tail
    meshes = [
        f"{r}: {_code(sweep.submodule_labels[r])}"
        for r in ROLE_DISPLAY_ORDER
        if r in sweep.submodule_labels
    ]
    meshes_html = (
        _sub(f"Sublayer meshes: {' &middot; '.join(meshes)}") if meshes else ""
    )
    prior_items = (
        [
            (plabel, escape_html(f"{met['value']}{unit}"), met["tag"])
            for mkey, plabel, unit in (
                ("launch_gap_us", "Launch Gap:", " us"),
                ("collective_latency_us", "Collective Latency:", " us/hop"),
                ("step_coverage", "Step Coverage:", ""),
            )
            for met in (_select_prior_metric(sweep.regimes, mkey),)
        ]
        if sweep.regimes
        else []
    )
    if (h := sweep.disagg_handoff) is not None:
        lo_ms, hi_ms = h.dcn_xfer_bracket_ms
        prior_items.append(
            (
                f"Host DCN Hand-Off ({h.isl} tok):",
                f"{h.dcn_bw_gbps:.0f} Gbps/chip ({h.total_wire_mb:.1f} MB "
                f"&rarr; {h.dcn_xfer_ms:.2f} ms [{lo_ms:.2f}..{hi_ms:.2f} ms])",
                h.dcn_provenance,
            )
        )
    empty_priors = (
        ""
        if sweep.regimes
        else '<div class="prior-item">'
        '<span class="prior-name">No regime rows evaluated.</span></div>'
    )
    priors_html = empty_priors + "".join(
        f'<div class="prior-item"><span class="prior-name">{lbl}</span>'
        f'<span class="prior-val">{_code(val, raw=True)}</span>{_prov_tag(tag)}</div>'
        for lbl, val, tag in prior_items
    )
    ref_entry = find_reference_regime(sweep.regimes)
    kv_page_sz = _scalar_int(
        None if ref_entry is None else ref_entry.workload.get("kv_page_size"),
        TURBOQUANT_DEFAULT_PAGE_SIZE,
    )
    residency = dict(sweep.host_table_residency)
    if ref_entry is not None:
        residency.update(
            workload_spec_from_serialized(
                ref_entry.workload
            ).effective_host_table_hbm_overrides
        )
    elif (
        bool(sweep.parallelism.host_table_hbm_overrides)
        or sweep.parallelism.execution != "full"
        or sweep.base_host_table_hbm_overrides is not None
        or sweep.base_execution is not None
    ):
        par_ex = sweep.parallelism.execution
        par_ov = sweep.parallelism.host_table_hbm_overrides
        residency.update(
            WorkloadSpec(
                execution=sweep.base_execution,
                host_table_hbm_overrides=sweep.base_host_table_hbm_overrides,
                layout_execution=par_ex,
                layout_host_table_hbm_overrides=par_ov,
            ).effective_host_table_hbm_overrides
        )
    alt_notes = _alt_residency_notes(sweep, model_profile, residency)
    hardware_table = _render_fact_table(
        _hardware_fact_rows(sweep, chip_spec, chip_sources)
    )
    model_table = _render_fact_table(
        _model_fact_rows(
            model_profile,
            sweep.model_sources,
            kv_page_size=kv_page_sz,
            residency_by_name=residency,
            alt_residency_notes=alt_notes,
        )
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


def _status_pill_html(status_key: ScopeUiStatus, label_override: str = "") -> str:
    """Render a standardized verdict status pill tag."""
    style = _status_styles()[status_key]
    label = label_override or style.pill_label
    return f'<span class="verdict-tag {style.verdict_cls}">{label}</span>'


def _render_scope_verdict_tag(verdict_str: str, recommended_scope: str) -> str:
    """Render the primary verdict pill tag and optional tie/invalid subtitle."""
    if is_invalid_config_verdict(verdict_str):
        reasons = verdict_str.removeprefix("invalid_config(").removesuffix(")").strip()
        return _status_pill_html("invalid_config") + _sub(_code(reasons))
    if verdict_str == "hbm_oom":
        return _status_pill_html("invalid_config", "HBM OOM")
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
    hbm_ovf = context.hbm_pool_overflow if context is not None else False
    raw_scope = "" if (ro := scope_dict.get("scope")) is None else str(ro)
    scope_name = escape_html(raw_scope)
    feasible = "yes" if scope_dict.get("feasible") else "no"
    raw_sup = "" if (so := scope_dict.get("support", "baseline")) is None else str(so)
    support = escape_html(raw_sup)
    max_tok = _scalar_int(scope_dict.get("max_vmem_tokens"))
    status = scope_ui_status(
        feasible=bool(scope_dict.get("feasible")),
        verdict=verdict,
        hbm_fits=hbm_fits,
        hbm_pool_overflow=hbm_ovf,
        max_vmem_tokens=None if raw_scope == "per_op" else max_tok,
    )
    row_cls = _status_styles()[status].row_cls
    fl = _scalar_float(scope_dict.get("step_bound_us"))
    hi = max(fl, _scalar_float(scope_dict.get("step_upper_us"), fl))
    st = _scalar_float(scope_dict.get("step_floor_strict_us"), fl)
    ach = _scalar_float(scope_dict.get("step_achievable_us"), fl)
    ach_hi = _scalar_float(scope_dict.get("step_achievable_upper_us"), ach)
    ring_str = escape_html(
        format_ring_slots(
            _scalar_int(scope_dict.get("selected_dense_slots")),
            _scalar_int(scope_dict.get("selected_expert_slots")),
        )
    )
    launches = _scalar_int(scope_dict.get("ops_per_step"))
    passes = _scalar_int(scope_dict.get("num_vmem_splits"))
    lat_cells = "".join(f'<td class="tabular">{v:,.1f}</td>' for v in (fl, hi, st, ach))
    bind = _binding_unit_html(scope_dict.get("binding_unit"))
    if single_mode:
        return (
            f"<tr{row_cls}><td>{_badge(raw_scope, scope_name)}</td><td>{feasible}</td>"
            f"<td>{_badge(raw_sup, support)}</td>{lat_cells}"
            f'<td class="tabular">{max_tok:,}</td><td class="tabular">{passes}</td>'
            f'<td class="tabular">{ring_str}</td><td class="tabular">{launches}</td>'
            f"<td>{bind}</td></tr>"
        )
    return (
        f"<tr{row_cls}><td>{_code(scope_name, raw=True)}</td><td>{feasible}</td>"
        f'{lat_cells}<td class="tabular">{ach_hi:,.1f}</td>'
        f'<td>{_code(support, raw=True)}</td><td class="tabular">{ring_str}</td>'
        f'<td class="tabular">{launches}</td><td class="tabular">{passes}</td>'
        f"<td>{bind}</td></tr>"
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
    sfx = format_step_floor_suffix(context.step_floor_kind if context else "single")
    body = "".join(
        _scope_row_html(s, single_mode=single_mode, context=context) for s in scope_rows
    )
    hdrs = tuple(c.format(suffix=sfx) for c in SCOPE_TABLE_COLUMNS[single_mode])
    return _html_table(hdrs, body, css_class="" if single_mode else "ledger-table")


def _render_metrics_table(metrics: Mapping[str, ProvenanceMetric]) -> tuple[str, str]:
    """Render provenance metric table HTML and tag-count summary."""
    counts = dict.fromkeys(PROVENANCE_TAGS, 0)
    rows: list[str] = []
    for name, metric in metrics.items():
        tag = str(metric["tag"])
        counts[tag] = counts.get(tag, 0) + 1
        band = metric["band"]
        b_str = (
            f"[{band[0]}, {band[1]}]" if len(band) >= MIN_PROVENANCE_BAND_LEN else "[]"
        )
        rows.append(
            f"<tr><td>{_code(name)}</td><td>{_prov_tag(tag)}</td>"
            f'<td class="tabular">{escape_html(metric["value"])}</td>'
            f"<td>{escape_html(metric['unit'])}</td>"
            f'<td class="tabular">{escape_html(b_str)}</td>'
            f"<td>{escape_html(metric['source'])}</td></tr>"
        )
    summary = ", ".join(f"{counts[t]} {t.lower()}" for t in PROVENANCE_TAGS)
    tbl = _html_table(
        ("Metric", "Tag", "Value#", "Unit", "Band#", "Source"),
        "".join(rows),
        css_class="ledger-table",
    )
    return tbl, summary


def _decision_gain_cell_html(
    e: RegimeEntry,
    metrics: Mapping[str, ProvenanceMetric],
    *,
    has_e2e_scaling: bool = False,
) -> str:
    """Render the Gain vs per_op Decision Table cell with calibrated E2E note."""
    phys_us = _require_metric_float(metrics, "compiler_proof_gain_us")
    disp_us = _require_metric_float(metrics, "dispatch_bubble_gain_us")
    phys_pct = _require_metric_float(metrics, "compiler_proof_gain_pct")
    be_us = _require_metric_float(metrics, "break_even_host_head_delta_us")
    pfx = "E2E " if has_e2e_scaling else ""
    gain_info = (
        f"{pfx}physics: {phys_us:+.1f} us ({phys_pct:+.1f}%) | "
        f"{pfx}dispatch: {disp_us:+.1f} us"
    )
    gpct = derated_gain_pct(e)
    gcls = "text-gain" if gpct > 0.0 else "text-muted"
    be_html = (
        f"<br/>break-even host-head: +{be_us:,.1f} us"
        if e.recommended_scope == "per_op" and be_us > 0.0
        else ""
    )
    basis_lbl = escape_html(gain_basis_label(e.gain_basis))
    e2e_html = ""
    if (
        e.gain_basis == GAIN_BASIS_CALIBRATED_E2E
        and (exp_m := metrics.get("expected_gain_max")) is not None
        and (exp_v := as_scalar_number(exp_m.get("value"))) is not None
    ):
        e2e_html = f"<br/>whole-server E2E: {exp_v * PERCENT_SCALE:+.1f}%"
    return (
        f'<td class="tabular {gcls}">{gpct:+.1f}%<div class="kpi-sub tabular" '
        f'style="text-align: right;">{gain_info}<br/>basis: {basis_lbl}'
        f"{e2e_html}{be_html}</div></td>"
    )


def _render_decision_row(e: RegimeEntry) -> str:
    """Render one Decision Table row plus its collapsed provenance ledger row."""
    hi_us, m = max(e.step_bound_us, e.step_upper_us), e.metrics
    tps = _require_metric_float(m, "throughput_tok_s_per_chip")
    e2e_band = m["step_floor_us"]["band"]
    has_e2e, e2e_fl, e2e_lbl, u_sfx = e2e_step_floor_info(
        e.step_bound_us, e.step_floor_kind, m
    )
    e2e_line = ""
    if has_e2e and e2e_fl is not None:
        e2e_hi = (
            _scalar_float(e2e_band[1], e2e_fl)
            if len(e2e_band) >= MIN_PROVENANCE_BAND_LEN
            else max(e2e_fl, hi_us)
        )
        e2e_line = f"{e2e_lbl}: {e2e_fl:,.1f}..{e2e_hi:,.1f} us<br/>"
    u_lbl = step_floor_unit_label(e.step_floor_kind)
    u_pfx = f"{u_lbl} " if (u_lbl and has_e2e) else ""
    rec = recommended_scope_dict(e)
    ach = _scalar_float(rec.get("step_achievable_us"), e.step_achievable_us)
    ach_hi = _scalar_float(
        rec.get("step_achievable_upper_us"), e.step_achievable_upper_us
    )
    ring = format_ring_slots(
        _scalar_int(rec.get("selected_dense_slots")),
        _scalar_int(rec.get("selected_expert_slots")),
    )
    ring_sub = _sub(f"ring={_code(ring)}") if ring != "-" else ""
    bind_sub = _sub(f"bind: {_binding_unit_html(e.binding_unit)}")
    ovr_parts: list[str] = []
    if e.workload:
        row_wl = workload_spec_from_serialized(e.workload)
        if row_wl.effective_execution != "full":
            ovr_parts.append(f"execution={_code(row_wl.effective_execution)}")
        if row_wl.effective_host_table_hbm_overrides:
            ovr_parts.append(
                "host_table_hbm="
                f"{_code(format_host_table_overrides(row_wl.effective_host_table_hbm_overrides))}"
            )
    ovr_sub = _sub(" &middot; ".join(ovr_parts)) if ovr_parts else ""
    flags_html = _render_flags_pills(e.flags, e.recommended_scope, hbm_fits=e.hbm_fits)
    sc_cell = (
        f"{_badge(e.recommended_scope, escape_html(e.recommended_scope))}"
        f"{_sub(_code(e.recommended_moe_mode))}{ring_sub}{bind_sub}{ovr_sub}"
    )
    lat_cell = (
        f'<td class="tabular"><strong>{u_pfx}{e.step_bound_us:,.1f} .. '
        f'{hi_us:,.1f}</strong><div class="kpi-sub tabular" style="text-align: right;">'
        f"{e2e_line}derated achievable{u_sfx if has_e2e else ''}: "
        f"{ach:,.1f}..{ach_hi:,.1f} us</div></td>"
    )
    gain_cell = _decision_gain_cell_html(e, m, has_e2e_scaling=has_e2e)
    main_row = (
        f"<tr><td><strong>{escape_html(e.label)}</strong></td>"
        f"<td>{_code(e.layout)}</td>"
        f'<td class="tabular">{e.active_tokens:,}</td>'
        f'<td class="tabular">{e.step_arithmetic_intensity:.2f}</td>'
        f'<td class="tabular">{e.num_vmem_splits}</td><td>{sc_cell}</td>{lat_cell}'
        f'<td class="tabular">{tps:,.1f}</td>{gain_cell}'
        f"<td>{_render_decision_verdict_cell(e)}</td><td>{flags_html}</td>"
        f"<td>{escape_html(e.rationale)}</td></tr>"
    )
    scope_tbl = _render_scopes_table(e.scopes, single_mode=False, context=e)
    metric_tbl, summary = _render_metrics_table(m)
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
    best_groups = search.best.layer_groups if search.best is not None else None
    rows = "".join(
        f"<tr><td>{escape_html(c.label)}"
        f"{' <strong>[best]</strong>' if c.layer_groups == best_groups else ''}</td>"
        f'<td class="tabular">{c.num_groups}</td><td>{_code(c.moe_mode)}</td>'
        f"<td>{'yes' if c.feasible else 'no'}</td>"
        f'<td class="tabular">{c.step_bound_us:.1f}</td>'
        f'<td class="tabular">{c.step_upper_us:.1f}</td>'
        f'<td class="tabular">{c.step_achievable_us:.1f}</td></tr>'
        for c in search.candidates
    )
    best_line = ""
    if (best := search.best) is not None:
        listed = (
            f"; gap vs listed grouping: {search.gap_vs_listed_us:+.1f} us "
            f"({search.gap_vs_listed_pct:+.2f}%)"
            if None not in (search.gap_vs_listed_us, search.gap_vs_listed_pct)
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
    hdrs = (
        "Partition",
        "Calls#",
        "MoE Mode",
        "Feasible",
        "Peak Floor (us)#",
        "Peak Upper (us)#",
        "Derated Achievable (us)#",
    )
    title = (
        f"7. Layer-Group Partition Search ({escape_html(search.phase)} on "
        f"{escape_html(search.layout)}, {search.active_tokens} active tokens)"
        f"{unit_suffix}"
    )
    return _section_card(
        title,
        _html_table(hdrs, rows),
        lead_html=f'<p class="kpi-sub">{escape_html(search.note)}</p>{best_line}',
    )


def _sweep_executive_kpi_card(sweep: AdvisorSweepReport) -> tuple[str, str, str]:
    """Build the Executive Scope & Core Readiness KPI card for a regime sweep."""
    title = "Executive Scope &amp; Core Readiness"
    ref = find_reference_regime(
        sweep.regimes, preferred_prefixes=("Decode Small", "Decode Med")
    )
    if ref is None:
        return (title, "No regimes", "No regime rows evaluated.")
    st = _regime_ui_status(ref)
    if ref.verdict == "hbm_oom":
        return (
            title,
            _status_pill_html("invalid_config", "HBM OOM"),
            escape_html(
                f"{ref.label}: physical HBM OOM "
                f"(recommended_scope={ref.recommended_scope})"
            ),
        )
    if st in ("invalid_config", "infeasible"):
        desc = (
            ref.verdict
            if st == "invalid_config"
            else str(recommended_scope_dict(ref).get("reason") or "infeasible")
        )
        return (title, _status_pill_html(st), _code(desc))
    valid = [e for e in sweep.regimes if _regime_ui_status(e) != "invalid_config"]
    fused = sum(1 for e in valid if e.recommended_scope != "per_op")
    ready = sum(1 for e in valid if e.core_support == "within_core_limits")
    sc_badge = _badge(ref.recommended_scope, escape_html(ref.recommended_scope.upper()))
    core_badge, blk = _core_readiness_badge_and_clause(
        ref.core_support, ref.core_ready_scope, ref.core_blockers
    )
    sub = (
        f"{escape_html(ref.label)}: core_ready_scope={_code(ref.core_ready_scope)}"
        f"{blk}<br/>Sweep: {ready}/{fused} fused core-ready &middot; "
        f"{len(valid) - fused} baseline per_op"
    )
    return (title, f"{sc_badge} {core_badge}", sub)


def _render_sweep_kpi_grid(sweep: AdvisorSweepReport) -> str:
    """Render the top KPI grid for a multi-regime sweep HTML report."""
    par = sweep.parallelism
    rec_lbl = escape_html(par.label())
    mode_src = escape_html(
        par.source or ("auto-derived" if par.auto_selected else "manual")
    )
    extra = ""
    if (pre := sweep.prefill_parallelism) is not None:
        src = f" ({escape_html(pre.source)})" if pre.source else ""
        extra = _sub(f"Prefill: {escape_html(pre.label())}{src}")
    if (sat := sweep.saturation_parallelism) is not None:
        extra += _sub(f"Saturated Decode: {escape_html(sat.label())}")
    res_kib = sweep.vmem_breakdown_bytes["residual_buffer_bytes"] // 1024
    min_st, bud = sweep.vmem_min_static_mib, f"{sweep.vmem_budget_mib:.1f} MiB"
    static = (
        f"low-batch {sweep.vmem_static_mib:.1f} / "
        f"min {sweep.dma_buffers}-buffer {min_st:.1f} / {bud}"
        if min_st is not None and sweep.vmem_static_mib > min_st + HEADROOM_EPS_MIB
        else f"{sweep.vmem_static_mib:.1f} / {bud} ({sweep.dma_buffers}-buffer DMA)"
    )
    oom = sweep.max_vmem_tokens <= 0
    ceil_val = (
        "0 tokens/core (Scratchpad OOM)"
        if oom
        else f"{sweep.max_vmem_tokens:,} tokens/core"
    )
    ceil_note = (
        "Scratchpad OOM: static allocations exceed budget; no fused tokens fit. "
        if oom
        else "Upper bound on rows per call, capped by max_rows_per_call; "
        "not a served limit on its own. "
    )
    dtag = _prov_tag("DERIVED")
    cards = (
        _sweep_executive_kpi_card(sweep),
        (
            "Target Chip &amp; Mesh",
            f"{escape_html(sweep.chip)} &middot; {rec_lbl}",
            f"Decode slice: {escape_html(par.topology)} ({mode_src}){extra}",
        ),
        (
            f"Ideal-Kernel Scratchpad Ceiling {dtag}",
            ceil_val,
            f"{ceil_note}Scope: {_code(sweep.vmem_reference_scope)} &middot; "
            f"Static: {static}; decode layout {rec_lbl}",
        ),
        (
            f"Per-Token Scratchpad Slope {dtag}",
            f"{sweep.per_token_vmem_bytes / 1024.0:.1f} KiB/tok",
            f"[T, H] Residual {res_kib}K + Operator Scratchpad",
        ),
        (
            f"Compute-Bound Point {dtag}",
            f"{sweep.ridge_dense_flop_per_byte:.1f} FLOP/B",
            f"&asymp; {sweep.ridge_tokens} tokens/core/step on the decode layout; "
            "each row's own point is in Chart 2 and its ledger",
        ),
    )
    return f'<div class="grid-kpi">{"".join(_kpi_card(*s) for s in cards)}</div>'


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
    decision_hdr = (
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
        decision_hdr, "".join(_render_decision_row(e) for e in sweep.regimes)
    )
    e2e_rows = [
        e
        for e in sweep.regimes
        if "step_floor_us" in e.metrics
        and _require_metric_float(e.metrics, "step_floor_us")
        > e.step_bound_us + E2E_DELTA_THRESHOLD_US
    ]
    has_stage = any(e.step_floor_kind == "pipeline" for e in e2e_rows)
    has_mb = any(e.step_floor_kind == "microbatch" for e in e2e_rows)
    note_clauses = (
        *(("<code>PP &gt; 1</code> rows report 1-stage latency",) if has_stage else ()),
        *(
            ("<code>microbatches &gt; 1</code> rows report 1-microbatch latency",)
            if has_mb
            else ()
        ),
    )
    if note_clauses:
        e2e_desc = (
            "all stages/microbatches"
            if has_stage and has_mb
            else f"all {'stages' if has_stage else 'microbatches'}"
        )
        prefix = (
            "E2E"
            if has_stage and has_mb
            else f"E2E {'pipeline' if has_stage else 'microbatch'}"
        )
        decision_tbl += (
            f'<p class="kpi-sub">Note: {" and ".join(note_clauses)} in Peak Floor '
            f"Band; {prefix} latency reflects {e2e_desc} and matches throughput.</p>"
        )
    rules_html = "".join(f"<li>{escape_html(r)}</li>" for r in sweep.tailoring_guide)
    glossary = (
        "<p><strong>Topology terms:</strong> <code>core</code> = 1 logical TPU core; "
        "<code>chip</code> = 1 physical TPU package (2 cores on tpu7x, 1 core on v6e); "
        "<code>host</code> = 1 CPU VM node attached to 4 chips (8 cores on tpu7x; "
        "single-host is <code>2x2x1</code>); <code>slice</code> = 1 ICI-connected "
        "(Inter-Chip Interconnect) multi-chip torus; <code>instance</code> = 1 model "
        "replica (<code>1x</code> counts instances). "
        "<strong>Mesh axes:</strong> <code>TP</code> = tensor parallelism; "
        "<code>DP</code> = data parallelism; <code>EP</code> = expert parallelism; "
        "<code>PP</code> = pipeline parallelism; "
        "<code>DCP</code> = decode context parallelism; "
        "<code>PCP</code> = prefill context parallelism.</p>"
        "<p><strong>Metrics &amp; phase terms:</strong> "
        "<code>T_max</code> = single-pass on-chip scratchpad token ceiling "
        "(bar labels use <code>M</code> = MiB, <code>K</code> = KiB, "
        "<code>N passes</code> = tiled across N passes, and "
        "<code>Np cap</code> = N passes capped by <code>max_rows_per_call</code>, "
        "such as <code>2p cap</code>); "
        "<code>AI</code> = arithmetic intensity (FLOP/B); "
        "<code>T_ridge</code> = active tokens per core at the compute-to-HBM ridge; "
        "<code>TPOT</code> = time per output token (ms); "
        "<code>H2D</code> = host-to-device transfer over PCIe; "
        "<code>DCN</code> = data-center network between hosts; "
        "<code>CED</code> = chunked encoder-decoder split execution mode; "
        "<code>PLE</code> = per-layer embeddings lookup table; "
        "<code>GQA</code>/<code>MLA</code>/<code>DSA</code>/<code>QSA</code>/"
        "<code>CSA</code>/<code>MSA</code>/<code>GDN</code>/<code>KDA</code>/"
        "<code>mHC</code> = attention, linear-recurrence, and hyper-connection "
        "layer variants.</p><p>Scope: where the kernel boundary falls.</p>"
        f"{_hint_list(DISPLAY_SCOPE_HINTS)}<p>MoE mode: where tokens are grouped by "
        f"expert and where the data lives.</p>{_hint_list(MOE_MODE_SHORT_HINTS)}"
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
                f"({escape_html(sweep.vmem_reference_scope)}, decode layout {rec_lbl})",
                _render_vmem_svg(sweep),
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
                "6. How to Tailor to Your Request Mix "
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


def _single_report_scope_kpi(rep: AdvisorReport) -> tuple[str, str, str]:
    """Build the Recommended Scope KPI card with unit suffix and status badge."""
    rec = find_scope_estimate(rep.scopes, rep.recommended_scope, default=None)
    status = scope_ui_status(
        feasible=True if rec is None else rec.feasible,
        verdict=rep.verdict,
        hbm_fits=rep.hbm_fits,
        hbm_pool_overflow=rep.hbm_pool_overflow,
        max_vmem_tokens=None
        if rec is None or rec.scope == "per_op"
        else rec.max_vmem_tokens,
    )
    if status == "invalid_config":
        pill = _status_pill_html("invalid_config")
    elif rep.verdict == "hbm_oom":
        pill = _status_pill_html("invalid_config", "HBM OOM")
    elif status == "infeasible":
        pill = _status_pill_html("infeasible")
    else:
        pill = _badge(rep.recommended_scope, escape_html(rep.recommended_scope.upper()))
    suffix = format_step_floor_suffix(rep.step_floor_kind)
    sub = f" &middot; step unit{suffix}" if suffix else ""
    if rec is not None and status != "invalid_config":
        sub = f" &middot; floor={rec.step_bound_us:,.1f} us{suffix}"
        has_e2e, e2e_us, e2e_lbl, _ = e2e_step_floor_info(
            rec.step_bound_us, rep.step_floor_kind, rep.metrics
        )
        if has_e2e:
            sub += f" ({e2e_lbl}: {e2e_us:,.1f} us)"
    return (
        "Recommended Scope",
        pill,
        f"MoE: {_code(rep.recommended_moe_mode)} &middot; build={rep.build_megakernel} "
        f"&middot; rank={escape_html(rep.ranking_metric)} "
        f"(bind={_binding_unit_html(rep.binding_unit)}){sub}",
    )


def _single_report_kpis(rep: AdvisorReport) -> str:
    """Render the top 5 KPI cards for a single-workload `AdvisorReport`."""
    pct = round(rep.hbm_utilization_cap * PERCENT_SCALE)
    hbm_note = (
        "physical OOM (exceeds 1.00x HBM capacity)"
        if not rep.hbm_fits
        else (
            f"hbm_pool_overflow (exceeds {pct}% pool cap)"
            if rep.hbm_pool_overflow
            else "fits physical HBM and pool cap"
        )
    )
    core_val, core_blk = _core_readiness_badge_and_clause(
        rep.core_support, rep.core_ready_scope, rep.core_blockers
    )
    cards = (
        _single_report_scope_kpi(rep),
        (
            "Core Readiness",
            core_val,
            f"core_ready={rep.core_ready} &middot; "
            f"core_ready_scope={_code(rep.core_ready_scope)}{core_blk}",
        ),
        (
            "HBM Footprint",
            f"{rep.hbm_used_gb:.2f} / {rep.hbm_capacity_gb:.1f} GB/core",
            escape_html(hbm_note),
        ),
        (
            "Scratchpad Budget &amp; Slope",
            f"{rep.vmem_budget_mib:.1f} MiB",
            f"{rep.dma_buffers}-buffer DMA &middot; "
            f"{rep.per_token_vmem_bytes / 1024.0:.1f} KiB/tok",
        ),
        (
            "Roofline Ridge &amp; Intensity",
            f"{rep.ridge_dense_flop_per_byte:.1f} FLOP/B",
            f"T_ridge={rep.ridge_tokens} &middot; "
            f"Arithmetic Intensity={rep.step_arithmetic_intensity:.2f} FLOP/B",
        ),
    )
    return "".join(_kpi_card(*spec) for spec in cards)


def _single_report_verdict_card(rep: AdvisorReport) -> str:
    """Render Verdict & Rationale card HTML including calibrated E2E gain."""
    verdict_html = _render_scope_verdict_tag(rep.verdict, rep.recommended_scope)
    oom_pill = (
        ' <span class="flag-pill">PHYSICAL OOM</span>' if not rep.hbm_fits else ""
    )
    flags_html = _render_flags_pills(
        rep.flags, rep.recommended_scope, hbm_fits=rep.hbm_fits
    )
    dev_gain_pct = report_derated_gain_pct(rep)
    gain_sub = ""
    if (
        rep.gain_basis == GAIN_BASIS_CALIBRATED_E2E
        and (exp_m := rep.metrics.get("expected_gain_max")) is not None
        and (exp_v := as_scalar_number(exp_m.get("value"))) is not None
    ):
        gain_sub = _sub(
            "Whole-server E2E gain (calibrated): "
            f"<strong>{exp_v * PERCENT_SCALE:+.1f}%</strong> "
            f"&middot; Device derated gain: {dev_gain_pct:+.1f}%"
        )
    basis_sub = _sub(
        f"Coverage: {escape_html(rep.coverage)} &middot; "
        f"Basis: {escape_html(gain_basis_label(rep.gain_basis))}"
    )
    core_sub = (
        ""
        if rep.verdict.startswith("invalid_config(")
        else _render_core_readiness_sub(
            rep.core_support, rep.core_ready_scope, rep.core_blockers
        )
    )
    body = (
        f"<div>{verdict_html}{oom_pill}</div>{core_sub}"
        f"<p>{escape_html(rep.rationale)}</p>{gain_sub}{basis_sub}"
        f"{_single_report_context_html(rep)}"
        f'<div style="margin-top: 8px;">Flags: {flags_html}</div>'
    )
    return _section_card("Verdict &amp; Rationale", body)


def _single_report_context_html(rep: AdvisorReport) -> str:
    """Render execution, host-table, KV-page-size, and calibration context lines."""
    items = [f"Execution: {_code(rep.execution)}"]
    if rep.execution != "full" or rep.host_table_hbm_overrides:
        ht_ovr = format_host_table_overrides(rep.host_table_hbm_overrides)
        items.append(f"Host-Table Overrides: {_code(ht_ovr)}")
    if rep.kv_page_size is not None:
        items.append(f"KV Cache Page Size: <strong>{rep.kv_page_size} tokens</strong>")
    if rep.measurements_source:
        items.append(f"Measurements: {_code(rep.measurements_source)}")
    parts = [_sub(" &middot; ".join(items))]
    if rep.host_table_summary:
        parts.append(
            _sub(f"Host Tables: {escape_html('; '.join(rep.host_table_summary))}")
        )
    return "".join(parts)


def _render_single_report_html(rep: AdvisorReport) -> str:
    """Render a self-contained static HTML/SVG audit report for `AdvisorReport`."""
    metric_tbl, summary = _render_metrics_table(rep.metrics)
    scope_dicts = [asdict(s) for s in rep.scopes]
    assumptions_card = ""
    if rep.unresolved_assumptions:
        a_rows = "".join(
            f"<tr><td>{_code(a.get('name'))}</td>"
            f'<td class="tabular">{escape_html(a.get("value", "-"))}</td>'
            f'<td class="tabular">{escape_html(a.get("band", []))}</td>'
            f"<td>{escape_html(a.get('unit'))}</td>"
            f"<td>{escape_html(a.get('affects', 'gain'))}</td>"
            f"<td>{escape_html(a.get('how_to_settle'))}</td></tr>"
            for a in rep.unresolved_assumptions
        )
        assumptions_card = _section_card(
            "Unresolved Assumptions",
            _html_table(
                ("Input", "Assumed#", "Band#", "Unit", "Affects", "How to Settle"),
                a_rows,
                css_class="ledger-table",
            ),
        )
    model_esc, chip_esc = escape_html(rep.model), escape_html(rep.chip)
    lay_part = (
        f"Layout: <strong>{escape_html(rep.layout)}</strong> &middot; "
        if rep.layout
        else ""
    )
    subtitle = (
        f"Model: <strong>{model_esc}</strong> &middot; "
        f"Chip: <strong>{chip_esc}</strong> &middot; "
        f"{lay_part}Phase: <strong>{escape_html(rep.phase)}</strong> "
        f"(Tokens={rep.active_tokens}, Context={rep.effective_context}) "
        f"&middot; Evidence: {_code(rep.core_support)} ({escape_html(rep.confidence)})"
    )
    sections = "".join(
        (
            _single_report_verdict_card(rep),
            _section_card(
                "1. Scope Step Latency Comparison", _render_single_scope_band_svg(rep)
            ),
            _section_card(
                "2. Evaluated Scope Breakdown",
                _render_scopes_table(scope_dicts, single_mode=True, context=rep),
            ),
            _section_card(
                f"3. Provenance Metrics ({escape_html(summary)})", metric_tbl
            ),
            assumptions_card,
        )
    )
    hdr = _report_header("Megakernel Architecture &amp; Scope Audit", subtitle)
    kpis = _single_report_kpis(rep)
    body = (
        f'<div class="container">{hdr}<div class="grid-kpi">{kpis}</div>'
        f"{sections}</div>"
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

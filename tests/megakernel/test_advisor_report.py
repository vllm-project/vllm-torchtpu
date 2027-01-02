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
"""Structural, XSS-safety, schedule, CLI, and formatting tests for advisor reports."""

from __future__ import annotations

import ast
import dataclasses
import html
import itertools
import json
import math
import re
import sys
import typing
from html.parser import HTMLParser
from pathlib import Path
from types import MappingProxyType
from xml.parsers import expat

import pytest

from tests.megakernel.advisor_test_helpers import (
    assert_table_column_parity,
    assert_zero_js_and_valid_svgs,
    build_engram_host_table,
    build_host_table_profile,
    build_override_sweep_pair,
    build_tp_flip_profiles,
    find_regime_by_label_prefix,
    make_profile,
    make_sparse_spec,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    assets,
    cli,
    constants,
    models,
    regimes,
    roofline,
    verdict,
    vmem,
    workbench,
)
from vllm_torchtpu.megakernel.advisor import report as advisor_report_mod
from vllm_torchtpu.megakernel.advisor import specs as advisor_specs
from vllm_torchtpu.megakernel.advisor import text_format as advisor_text_format
from vllm_torchtpu.megakernel.advisor.__main__ import _run_cli_entrypoint
from vllm_torchtpu.megakernel.advisor.cli import _explicit_flags_in_argv
from vllm_torchtpu.megakernel.advisor.report import (
    _binding_unit_html,
    _render_facts_ledger_card,
    _render_layer_group_search_card,
    _render_vmem_svg,
    _vmem_tick_series,
)
from vllm_torchtpu.megakernel.core import errors

WHISKER_RE = re.compile(r'<line\b([^>]*class="uncertainty-whisker"[^>]*)>')
ATTR_RE = re.compile(r'([a-zA-Z0-9_-]+)="([^"]*)"')
BAR_LABEL_RE = re.compile(r"^([0-9.]+)M \((\d+)(?: pass|p cap)")
BAR_LABEL_Y_RE = re.compile(
    r'<text x="[0-9.]+" y="([0-9.]+)"[^>]*>[0-9.]+M \([0-9]+ pass'
)
SVG_BLOCK_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
UNESCAPED_ONCLICK_RE = re.compile(r'(?<!&)onclick\s*=\s*"', re.IGNORECASE)
UNIT_AXIS_RE = re.compile(r"\b(?:TP|DP|EP|PP|PCP|DCP)1\b")
DECISION_ROW_GAIN_RE = re.compile(
    r"<tr><td><strong>(?P<label>[^<]+)</strong></td>.*?"
    r'<td class="tabular text-(?:gain|muted)">(?P<gain>[+-][0-9.]+%)<div',
    re.DOTALL,
)
TEXT_SWEEP_GAIN_RE = re.compile(
    r"^  \* (?P<label>.+?): (?:1-Stage )?Peak Floor Band=.*\n"
    r".*\((?P<gain>[+-][0-9.]+%) vs per_op\)",
    re.MULTILINE,
)
MIN_BAR_LABELS = 3
TRACE_STEP_TIME_US = 8200.0
MAX_LEFT_DEAD_SPACE_FRAC = 0.20
MIN_UPPER_GRID_RATIO = 0.40
BADGE_FONT_PX = 11.0
CUSTOM_ROW_CAP = 32
POOL_CAP_FRACTION = 0.45
SOFT_INVALID_TP_DEGREE = 2
SMALL_LATENCY_UPPER_US = 80.0
LARGE_BAND_THRESHOLD_US = 100_000.0
# Upper domain is 1.15 * max_upper_us and consecutive 1-2-5 decade ticks differ
# by at most 2.5x (5 -> 2), so the largest tick is > (1.15 / 2.5) * max_upper_us.
LARGE_BAND_SPLIT_THRESHOLD = 1.15 / 2.5
# VMEM bar labels format MiB with `:.1f`, giving 0.05 MiB half-ULP rounding slack.
VMEM_LABEL_HALF_ULP = 0.05
# SVG text endpoints format with `:.1f`, giving 2 * 0.05 = 0.1 px pair slack.
SVG_ENDPOINT_ROUNDING_SLACK = 0.1
MIN_SWEEP_SVGS = 3
MIN_SWEEP_REGIMES = 2
SLOW_BUCKET_CONTEXT = 32768
FAST_BUCKET_CONTEXT = 4096
LONG_BUCKET_CONTEXT = 131072
SMALL_CUSTOM_VMEM_BYTES = 5 * 1024 * 1024
TRACE_PER_OP_STEP_US = 10000.0
HALF_STEP_COVERAGE = 0.5
CALIBRATED_BATCH_16 = 16
CALIBRATED_TP_8 = 8
CALIBRATED_TP_32 = 32
CALIBRATED_DCP_4 = 4
PERCENT_SCALE = 100.0
SLOW_BUCKET_STEP_US = 900.0
FAST_BUCKET_STEP_US = 400.0
FLOAT_TOLERANCE = 1e-6
MISSING_METRIC_VALUE = object()
MISSING_VALUE_KEY = object()
REQUIRED_METRIC_KEYS: tuple[str, ...] = (
    "compute_bound_at",
    "throughput_tok_s_per_chip",
    "compiler_proof_gain_us",
    "dispatch_bubble_gain_us",
    "compiler_proof_gain_pct",
    "break_even_host_head_delta_us",
    "launch_gap_us",
    "collective_latency_us",
    "step_coverage",
)


@dataclasses.dataclass(frozen=True, slots=True)
class _SvgNode:
    """Parsed SVG element with attributes and accumulated character text."""

    tag: str
    attrib: dict[str, str]
    text: str


def _parse_strict_svg(svg_markup: str) -> list[_SvgNode]:
    """Parse one inline `<svg>` document via strict Expat XML parsing."""
    nodes: list[_SvgNode] = []
    stack: list[tuple[str, dict[str, str], list[str]]] = []

    def _on_start(name: str, attrs: dict[str, str]) -> None:
        """Push an opening XML element onto the parser stack."""
        stack.append(
            (
                name.rsplit(":", 1)[-1],
                {
                    attr_name.lower(): attr_value
                    for attr_name, attr_value in attrs.items()
                },
                [],
            )
        )

    def _on_data(chunk: str) -> None:
        """Append character data to the active XML element."""
        if stack:
            stack[-1][2].append(chunk)

    def _on_end(_name: str) -> None:
        """Pop a closed XML element and record its `_SvgNode`."""
        tag, attrib, chunks = stack.pop()
        nodes.append(_SvgNode(tag=tag, attrib=attrib, text="".join(chunks)))

    parser = expat.ParserCreate()
    parser.StartElementHandler = _on_start
    parser.CharacterDataHandler = _on_data
    parser.EndElementHandler = _on_end
    is_final = True
    parser.Parse(svg_markup, is_final)
    assert any(node.tag == "svg" for node in nodes)
    svg_root = next(node for node in nodes if node.tag == "svg")
    return [svg_root, *(node for node in nodes if node is not svg_root)]


def _assert_zero_js_and_valid_svgs(
    html_doc: str, css_text: str
) -> list[list[_SvgNode]]:
    """Assert DOCTYPE, embedded CSS, zero JS, and non-clipped XML-valid SVGs."""
    assert html_doc.startswith("<!DOCTYPE html>")
    assert 'data-theme="dark"' not in html_doc
    assert css_text in html_doc
    assert "<script" not in html_doc.lower()
    assert "onclick=" not in html_doc.lower()
    assert "localStorage" not in html_doc
    svg_blocks = SVG_BLOCK_RE.findall(html_doc)
    assert svg_blocks
    parsed_svgs: list[list[_SvgNode]] = []
    for block in svg_blocks:
        assert 'viewBox="' in block
        nodes = _parse_strict_svg(block)
        parsed_svgs.append(nodes)
        root_node = next(node for node in nodes if node.tag == "svg")
        view_box = [float(part) for part in root_node.attrib["viewbox"].split()]
        svg_width, svg_height = view_box[2], view_box[3]
        for text_elem in nodes:
            if text_elem.tag != "text":
                continue
            text_content = text_elem.text
            x_pos = float(text_elem.attrib["x"])
            y_pos = float(text_elem.attrib["y"])
            font_px = float(text_elem.attrib.get("font-size", "13"))
            anchor = text_elem.attrib.get("text-anchor", "start")
            width_px = advisor_report_mod.svg_text_width(text_content, font_px)
            if anchor == "middle":
                left_x, right_x = x_pos - width_px / 2.0, x_pos + width_px / 2.0
            elif anchor == "end":
                left_x, right_x = x_pos - width_px, x_pos
            else:
                left_x, right_x = x_pos, x_pos + width_px
            assert left_x >= -FLOAT_TOLERANCE, (
                f"Clipped left SVG text {text_content!r}: {left_x}"
            )
            assert right_x <= svg_width + FLOAT_TOLERANCE, (
                f"Clipped right SVG text {text_content!r}: {right_x} > {svg_width}"
            )
            assert 0.0 <= y_pos <= svg_height
    return parsed_svgs


def test_html_escaping_and_xss_safety() -> None:
    """Verify untrusted strings across all report fields are HTML/SVG-escaped."""
    xss_payload = '<script>alert("xss")</script>"><img src=x onerror=alert(1)>'
    base_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
    )
    tainted_metric = typing.cast(
        "advisor_specs.ProvenanceMetric",
        {
            "value": xss_payload,
            "unit": xss_payload,
            "tag": xss_payload,
            "source": xss_payload,
            "band": [0.0, 1.0],
        },
    )
    tainted_scope = dataclasses.replace(
        base_report.scopes[0],
        reason=xss_payload,
        binding_unit=xss_payload,
    )
    tainted_report = dataclasses.replace(
        base_report,
        model=xss_payload,
        chip=xss_payload,
        rationale=xss_payload,
        recommended_moe_mode=xss_payload,
        verdict=f"invalid_config({xss_payload})",
        confidence=xss_payload,
        coverage=xss_payload,
        ranking_metric=xss_payload,
        binding_unit=xss_payload,
        core_support=typing.cast("advisor_specs.SupportStatus", xss_payload),
        core_blockers=(xss_payload,),
        core_ready_scope=typing.cast("advisor.FusionScope", xss_payload),
        flags=(xss_payload,),
        scopes=(tainted_scope, *base_report.scopes[1:]),
        metrics={**base_report.metrics, "custom_metric": tainted_metric},
        unresolved_assumptions=(
            {
                "name": xss_payload,
                "value": xss_payload,
                "band": [0, 1],
                "unit": xss_payload,
                "affects": xss_payload,
                "how_to_settle": xss_payload,
            },
        ),
    )
    single_html = advisor.render_advisor_html(tainted_report)
    assert "<script" not in single_html.lower()
    assert "<img" not in single_html.lower()
    assert UNESCAPED_ONCLICK_RE.search(single_html) is None
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in single_html

    base_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    tainted_entry = dataclasses.replace(
        base_sweep.regimes[0],
        label=xss_payload,
        layout=xss_payload,
        rationale=xss_payload,
        recommended_moe_mode=xss_payload,
        core_support=typing.cast("advisor_specs.SupportStatus", xss_payload),
        core_blockers=(xss_payload,),
        core_ready_scope=typing.cast("advisor.FusionScope", xss_payload),
        flags=(xss_payload,),
    )
    tainted_search = (
        dataclasses.replace(
            base_sweep.layer_group_search, note=xss_payload, layout=xss_payload
        )
        if base_sweep.layer_group_search is not None
        else None
    )
    tainted_handoff = (
        dataclasses.replace(
            base_sweep.disagg_handoff,
            dcn_provenance=typing.cast(
                'typing.Literal["ASSUMED", "MEASURED"]', xss_payload
            ),
        )
        if base_sweep.disagg_handoff is not None
        else None
    )
    tainted_profile = (
        dataclasses.replace(base_sweep.model_profile, model_type=xss_payload)
        if base_sweep.model_profile is not None
        else None
    )
    tainted_sweep = dataclasses.replace(
        base_sweep,
        model=xss_payload,
        chip=xss_payload,
        parallelism=dataclasses.replace(base_sweep.parallelism, topology=xss_payload),
        chip_sources={"vmem_usable_bytes": xss_payload},
        model_sources={"config": xss_payload},
        regimes=(tainted_entry,),
        tailoring_guide=(xss_payload,),
        layer_group_search=tainted_search,
        disagg_handoff=tainted_handoff,
        model_profile=tainted_profile,
        submodule_labels={"decode": xss_payload},
    )
    sweep_html = advisor.render_advisor_html(tainted_sweep)
    assert "<script" not in sweep_html.lower()
    assert "<img" not in sweep_html.lower()
    assert UNESCAPED_ONCLICK_RE.search(sweep_html) is None
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in sweep_html


def test_static_html_and_svg_structure_single_and_sweep(tmp_path: Path) -> None:
    """Verify static HTML/SVG structure, XML validity, and empty-sweep safety."""
    css_text = assets.load_report_css()
    assert ".chart-svg" in css_text
    assert '[data-theme="auto"]' not in css_text
    assert not hasattr(assets, "load_asset")

    single_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
    )
    single_html = advisor.render_advisor_html(single_report)
    _assert_zero_js_and_valid_svgs(single_html, css_text)
    feasible_single_scopes = sum(
        1 for scope_est in single_report.scopes if scope_est.feasible
    )
    assert feasible_single_scopes < len(single_report.scopes)
    assert len(WHISKER_RE.findall(single_html)) == feasible_single_scopes
    assert "Infeasible:" in single_html
    body_without_style = re.sub(
        r"<style\b[^>]*>.*?</style>", "", single_html, flags=re.DOTALL | re.IGNORECASE
    )
    assert css_text not in body_without_style
    for scope_name in ("per_op", "single_layer", "layer_group", "whole_step"):
        assert scope_name in body_without_style

    empty_scope_html = advisor.render_advisor_html(
        dataclasses.replace(single_report, scopes=())
    )
    _assert_zero_js_and_valid_svgs(empty_scope_html, css_text)

    short_scope = dataclasses.replace(
        single_report.scopes[0],
        step_floor_strict_us=40.0,
        step_bound_us=45.0,
        step_upper_us=SMALL_LATENCY_UPPER_US,
        step_achievable_us=60.0,
    )
    short_latency_html = advisor.render_advisor_html(
        dataclasses.replace(single_report, scopes=(short_scope,))
    )
    _assert_zero_js_and_valid_svgs(short_latency_html, css_text)

    single_file = advisor.write_advisor_html(single_report, tmp_path / "single.html")
    assert single_file.read_text(encoding="utf-8") == single_html

    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    sweep_html = advisor.render_advisor_html(sweep)
    _assert_zero_js_and_valid_svgs(sweep_html, css_text)
    assert sweep_html.count('<tr class="ledger-row">') == len(sweep.regimes)
    assert sweep_html.count('<details class="prov-details">') == len(sweep.regimes)

    bar_ys = [float(match.group(1)) for match in BAR_LABEL_Y_RE.finditer(sweep_html)]
    assert len(bar_ys) >= MIN_BAR_LABELS
    assert bar_ys[0] > bar_ys[1] > bar_ys[2]

    empty_sweep = dataclasses.replace(sweep, regimes=())
    empty_html = advisor.render_advisor_html(empty_sweep)
    _assert_zero_js_and_valid_svgs(empty_html, css_text)
    assert "No regime rows evaluated" in empty_html

    no_sources_chip = dataclasses.replace(
        advisor.resolve_chip_spec("tpu7x"), sources=None
    )
    no_sources_sweep = advisor.advise_regimes("qwen3.5-397b", no_sources_chip)
    assert advisor.render_advisor_html(no_sources_sweep).startswith("<!DOCTYPE html>")

    sweep_file = advisor.write_advisor_html(sweep, tmp_path / "sub" / "sweep.html")
    assert sweep_file.read_text(encoding="utf-8") == sweep_html

    with pytest.raises(ValueError, match="chip_spec"):
        advisor.render_advisor_html(dataclasses.replace(sweep, chip_spec=None))
    with pytest.raises(ValueError, match="model_profile"):
        advisor.render_advisor_html(dataclasses.replace(sweep, model_profile=None))
    broken_metrics_sweep = dataclasses.replace(
        sweep,
        chip_spec=None,
        regimes=(
            dataclasses.replace(sweep.regimes[0], metrics={}),
            *sweep.regimes[1:],
        ),
    )
    with pytest.raises(ValueError, match="chip_spec"):
        advisor.render_advisor_html(broken_metrics_sweep)
    with pytest.raises(TypeError, match="Expected AdvisorReport or AdvisorSweepReport"):
        advisor.render_advisor_html(json.loads('"invalid"'))


@pytest.mark.parametrize(
    ("model_slug", "headroom", "row_cap"),
    [
        pytest.param(
            model_slug,
            headroom,
            row_cap,
            id=f"{model_slug}-headroom={headroom}-cap={row_cap}",
        )
        for model_slug in sorted(advisor.MODEL_PRESETS)
        for headroom in (False, True)
        for row_cap in (0, CUSTOM_ROW_CAP)
    ],
)
def test_vmem_chart_single_pass_bars_never_exceed_budget_line(
    model_slug: str, *, headroom: bool, row_cap: int
) -> None:
    """Verify Chart 1 adaptive ring sizing, 1-pass fit, and non-overlapping text."""
    css_text = assets.load_report_css()
    sweep = advisor.advise_regimes(
        model_slug,
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(
                vmem_fit_headroom=headroom,
                max_rows_per_call=row_cap,
            )
        ),
    )
    html_out = advisor.render_advisor_html(sweep)
    roots = _assert_zero_js_and_valid_svgs(html_out, css_text)
    svg_blocks = SVG_BLOCK_RE.findall(html_out)
    assert svg_blocks
    _assert_no_same_y_text_overlap(svg_blocks[0])
    vmem_nodes = roots[0]
    vmem_text = " ".join(node.text for node in vmem_nodes if node.text)
    assert "2-Slot" not in vmem_text
    assert "Adaptive Weight Ring" in vmem_text

    checked_bars = 0
    cap_text = ""
    for elem in vmem_nodes:
        if elem.tag == "text" and elem.text:
            if elem.text.startswith("Usable Scratchpad Ceiling:"):
                cap_text = elem.text
            if (match := BAR_LABEL_RE.match(elem.text)) is not None:
                plotted_mib = float(match.group(1))
                passes = int(match.group(2))
                checked_bars += 1
                if passes == 1:
                    assert (
                        plotted_mib
                        <= sweep.vmem_budget_mib + VMEM_LABEL_HALF_ULP + FLOAT_TOLERANCE
                    )
    assert checked_bars == len(advisor_report_mod.VMEM_TOKEN_TICKS)
    assert cap_text
    cap_rects = [
        float(elem.attrib["width"])
        for elem in vmem_nodes
        if elem.tag == "rect" and elem.attrib.get("stroke") == "#EF4444"
    ]
    assert cap_rects
    assert cap_rects[0] >= advisor_report_mod.svg_text_width(cap_text, BADGE_FONT_PX)
    if row_cap > 0:
        assert "row cap" in vmem_text


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_latency_band_svg_dead_space_and_grid_coverage(model_slug: str) -> None:
    """Verify dynamic log10 domain bounds and upper gridlines in band charts."""
    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    band_svg = advisor_report_mod.render_step_band_svg(sweep)
    nodes = _parse_strict_svg(band_svg)

    whiskers = [
        elem
        for elem in nodes
        if elem.tag == "line" and elem.attrib.get("class") == "uncertainty-whisker"
    ]
    assert len(whiskers) == len(sweep.regimes)
    for whisker in whiskers:
        assert float(whisker.attrib["x2"]) >= float(whisker.attrib["x1"])
        assert float(whisker.attrib["data-upper"]) >= float(
            whisker.attrib["data-floor"]
        )

    row_lines = [
        elem
        for elem in nodes
        if elem.tag == "line" and elem.attrib.get("stroke-dasharray") == "2,4"
    ]
    assert row_lines
    x_start = float(row_lines[0].attrib["x1"])
    x_end = float(row_lines[0].attrib["x2"])
    plot_width = x_end - x_start
    min_whisker_x1 = min(float(whisker.attrib["x1"]) for whisker in whiskers)
    assert (min_whisker_x1 - x_start) / plot_width <= MAX_LEFT_DEAD_SPACE_FRAC

    grid_ticks_us: list[float] = []
    for elem in nodes:
        if (
            elem.tag != "text"
            or not elem.text
            or elem.attrib.get("text-anchor") != "middle"
        ):
            continue
        label = elem.text.strip()
        if label.endswith("ms"):
            grid_ticks_us.append(float(label[:-2]) * 1000.0)
        elif label.endswith("us"):
            grid_ticks_us.append(float(label[:-2]))
    assert grid_ticks_us
    max_upper_us = max(float(whisker.attrib["data-upper"]) for whisker in whiskers)
    expected_ratio = (
        LARGE_BAND_SPLIT_THRESHOLD
        if max_upper_us > LARGE_BAND_THRESHOLD_US
        else MIN_UPPER_GRID_RATIO
    )
    assert max(grid_ticks_us) >= expected_ratio * max_upper_us


def test_static_html_surfaces_calibrated_provenance_and_layer_groups() -> None:
    """Verify calibrated and uncalibrated trace provenance and calibration hint."""
    uncalibrated_sweep = advisor.advise_regimes("kimi-k3", "tpu7x")
    uncalibrated_html = advisor.render_advisor_html(uncalibrated_sweep)
    expected_cmd = (
        "python -m vllm_torchtpu.megakernel.advisor calibrate "
        "--trace &lt;trace.xplane.pb&gt; --model kimi-k3 --out measurements.json"
    )
    assert expected_cmd in uncalibrated_html
    assert (
        "run python -m vllm_torchtpu.megakernel.advisor calibrate" in uncalibrated_html
    )

    trace_payload = {
        "schema": "advisor.measurements.v1",
        "source": {"kind": "xplane", "file": "calibrated.xplane.pb"},
        "launch_gap_us": {"p50": 1.2, "p90": 1.5, "n": 40},
        "step_time_us": {"p50": TRACE_STEP_TIME_US, "n": 40},
    }
    sweep = advisor.advise_regimes("kimi-k3", "tpu7x", measurements=trace_payload)
    html_out = advisor.render_advisor_html(sweep)
    assert "CALIBRATED TRACE" in html_out
    assert "calibrated.xplane.pb" in html_out
    assert "Layer-Group Partition Search" in html_out
    assert "outside_core_limits" in html_out
    assert "core_ready_scope=<code>per_op</code>" in html_out
    assert "kv_or_state_dtype_not_in_core" in html_out


@pytest.mark.parametrize(
    ("model_slug", "chip_name"),
    [
        pytest.param(model_slug, chip_name, id=f"{model_slug}-{chip_name}")
        for model_slug in sorted(advisor.MODEL_PRESETS)
        for chip_name in ("tpu7x", "v6e")
    ],
)
def test_bucket_schedule_invariants_and_json_roundtrip(
    model_slug: str, chip_name: str, tmp_path: Path
) -> None:
    """Verify bucket exclusion of OOM/invalid rows, coalescing, types, and JSON."""
    hints = typing.get_type_hints(advisor.BucketScheduleEntry)
    assert hints["phase"] is advisor.Phase
    assert hints["recommended_scope"] is advisor.FusionScope
    assert hints["core_support"] is advisor_specs.SupportStatus
    assert hints["core_ready_scope"] is advisor.FusionScope
    assert hints["step_floor_kind"] is advisor_specs.StepFloorKind
    assert hints["hbm_pool_overflow"] is bool

    sweep = advisor.advise_regimes(model_slug, chip_name)
    schedule = advisor.build_bucket_schedule(sweep)
    valid_entries = [
        entry
        for entry in sweep.regimes
        if entry.hbm_fits
        and not entry.verdict.startswith("invalid_config(")
        and entry.max_vmem_tokens > 0
    ]
    valid_phases = {entry.phase for entry in valid_entries}
    assert schedule.schema == advisor.BUCKET_SCHEDULE_SCHEMA
    assert schedule.consumer_status == advisor.BUCKET_CONSUMER_STATUS
    assert schedule.model == model_slug
    assert schedule.default_layout == sweep.parallelism.label()
    assert len(valid_phases) <= len(schedule.buckets) <= len(valid_entries)

    excluded_tuples = {
        (entry.phase, entry.layout, entry.active_tokens, entry.effective_context)
        for entry in sweep.regimes
        if not entry.hbm_fits or entry.verdict.startswith("invalid_config(")
    }
    if excluded_tuples:
        for bucket in schedule.buckets:
            for tok in (bucket.min_active_tokens, bucket.max_active_tokens):
                assert (
                    bucket.phase,
                    bucket.layout,
                    tok,
                    bucket.effective_context,
                ) not in excluded_tuples

    prev_by_group: dict[tuple[str, str], advisor.BucketScheduleEntry] = {}
    for bucket in schedule.buckets:
        assert not bucket.verdict.startswith("invalid_config(")
        assert bucket.min_active_tokens <= bucket.max_active_tokens
        assert bucket.step_bound_us > 0.0
        assert bucket.max_vmem_tokens > 0
        assert bucket.num_vmem_splits >= 1
        if bucket.recommended_scope == "per_op":
            assert bucket.num_vmem_splits == 1
        elif bucket.max_active_tokens > bucket.max_vmem_tokens:
            expected_min_splits = math.ceil(
                bucket.max_active_tokens / bucket.max_vmem_tokens
            )
            assert bucket.num_vmem_splits >= expected_min_splits
        group_key = (bucket.phase, bucket.layout)
        prev_bucket = prev_by_group.get(group_key)
        if prev_bucket is not None:
            if prev_bucket.max_active_tokens == bucket.min_active_tokens:
                assert prev_bucket.effective_context != bucket.effective_context
            else:
                assert prev_bucket.max_active_tokens < bucket.min_active_tokens
            assert (
                prev_bucket.recommended_scope,
                prev_bucket.recommended_moe_mode,
                prev_bucket.verdict,
                prev_bucket.core_support,
                prev_bucket.core_ready_scope,
                prev_bucket.core_blockers,
                prev_bucket.step_floor_kind,
                prev_bucket.hbm_pool_overflow,
                prev_bucket.num_vmem_splits,
            ) != (
                bucket.recommended_scope,
                bucket.recommended_moe_mode,
                bucket.verdict,
                bucket.core_support,
                bucket.core_ready_scope,
                bucket.core_blockers,
                bucket.step_floor_kind,
                bucket.hbm_pool_overflow,
                bucket.num_vmem_splits,
            )
        prev_by_group[group_key] = bucket

    out_path = tmp_path / "nested" / "bucket_schedule.json"
    written_path = advisor.write_bucket_schedule(sweep, out_path)
    assert written_path == out_path
    roundtrip = json.loads(out_path.read_text(encoding="utf-8"))
    assert roundtrip == schedule.to_dict()
    if roundtrip["buckets"]:
        assert "step_floor_kind" in roundtrip["buckets"][0]
        assert "hbm_pool_overflow" in roundtrip["buckets"][0]


def test_bucket_schedule_excludes_all_oom_and_preserves_verdicts() -> None:
    """Verify all-OOM/invalid sweeps emit empty buckets and verdicts stay split."""
    all_oom_sweep = advisor.advise_regimes(
        "kimi-k3",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=8, ep=8),
    )
    assert all(not entry.hbm_fits for entry in all_oom_sweep.regimes)
    assert advisor.build_bucket_schedule(all_oom_sweep).buckets == ()

    invalid_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=SOFT_INVALID_TP_DEGREE, ep=1),
    )
    assert all(
        entry.verdict.startswith("invalid_config(") for entry in invalid_sweep.regimes
    )
    assert advisor.build_bucket_schedule(invalid_sweep).buckets == ()

    base_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    base_entry = next(entry for entry in base_sweep.regimes if entry.hbm_fits)
    tie_entry = dataclasses.replace(
        base_entry,
        active_tokens=8,
        effective_context=4096,
        max_vmem_tokens=400,
        verdict="tie(measure:launch_gap_us)",
    )
    definite_entry = dataclasses.replace(
        base_entry,
        active_tokens=16,
        effective_context=4096,
        max_vmem_tokens=200,
        verdict="megakernel_likely",
    )
    definite_merge = dataclasses.replace(
        base_entry,
        active_tokens=32,
        effective_context=8192,
        max_vmem_tokens=120,
        verdict="megakernel_likely",
    )
    split_sweep = dataclasses.replace(
        base_sweep, regimes=(tie_entry, definite_entry, definite_merge)
    )
    split_schedule = advisor.build_bucket_schedule(split_sweep)
    assert [bucket.verdict for bucket in split_schedule.buckets] == [
        "tie(measure:launch_gap_us)",
        "megakernel_likely",
    ]
    assert split_schedule.buckets[1].max_vmem_tokens == definite_merge.max_vmem_tokens

    ctx_low = dataclasses.replace(
        base_entry,
        active_tokens=16,
        effective_context=4096,
        recommended_scope="whole_step",
        verdict="megakernel_likely",
    )
    ctx_high = dataclasses.replace(
        base_entry,
        active_tokens=16,
        effective_context=32768,
        recommended_scope="per_op",
        verdict="separate_likely",
    )
    ctx_schedule = advisor.build_bucket_schedule(
        dataclasses.replace(base_sweep, regimes=(ctx_low, ctx_high))
    )
    assert [bucket.effective_context for bucket in ctx_schedule.buckets] == [
        4096,
        32768,
    ]

    qwen_schedule = advisor.build_bucket_schedule(base_sweep)
    qwen_decode_buckets = [
        bucket
        for bucket in qwen_schedule.buckets
        if bucket.phase == "decode" and bucket.layout == base_sweep.parallelism.label()
    ]
    assert len(qwen_decode_buckets) >= MIN_SWEEP_REGIMES
    ready_bucket = next(
        bucket
        for bucket in qwen_decode_buckets
        if bucket.core_support == "within_core_limits"
    )
    blocked_bucket = next(
        bucket
        for bucket in qwen_decode_buckets
        if bucket.core_support == "outside_core_limits"
    )
    assert ready_bucket.recommended_scope == "whole_step"
    assert ready_bucket.core_ready_scope == "whole_step"
    assert ready_bucket.core_blockers == ()
    assert blocked_bucket.recommended_scope == "whole_step"
    assert blocked_bucket.core_ready_scope == "per_op"
    assert "row_limit_not_stated" in blocked_bucket.core_blockers


def test_cli_html_and_bucket_schedule_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI `--html` and `--bucket-schedule` end-to-end file/stdout runs."""
    sweep_html = tmp_path / "sweep.html"
    sweep_exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--regime-sweep",
            "--html",
            str(sweep_html),
        ]
    )
    assert sweep_exit_code == 0
    sweep_stdout = capsys.readouterr().out
    assert "=== Megakernel Advisor Regime Report: qwen3.5-397b" in sweep_stdout
    sweep_html_text = sweep_html.read_text(encoding="utf-8")
    assert "<svg " in sweep_html_text
    assert "<script" not in sweep_html_text.lower()

    single_html = tmp_path / "single.html"
    single_exit_code = advisor.main(
        [
            "estimate",
            "--model",
            "qwen3.5-397b",
            "--phase",
            "decode",
            "--batch",
            "16",
            "--tp",
            "8",
            "--ep",
            "8",
            "--html",
            str(single_html),
        ]
    )
    assert single_exit_code == 0
    single_stdout = capsys.readouterr().out
    assert "Model: qwen3.5-397b" in single_stdout
    single_html_text = single_html.read_text(encoding="utf-8")
    assert "<svg " in single_html_text
    assert "<script" not in single_html_text.lower()

    schedule_path = tmp_path / "bucket_schedule.json"
    schedule_file_exit_code = advisor.main(
        ["--model", "qwen3.5-397b", "--bucket-schedule", str(schedule_path)]
    )
    assert schedule_file_exit_code == 0
    assert capsys.readouterr().out == ""
    schedule_payload = json.loads(schedule_path.read_text(encoding="utf-8"))
    assert schedule_payload["schema"] == advisor.BUCKET_SCHEDULE_SCHEMA

    combo_schedule_path = tmp_path / "combo_schedule.json"
    combo_exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--regime-sweep",
            "--bucket-schedule",
            str(combo_schedule_path),
        ]
    )
    assert combo_exit_code == 0
    assert (
        "=== Megakernel Advisor Regime Report: qwen3.5-397b" in capsys.readouterr().out
    )
    assert combo_schedule_path.is_file()

    schedule_stdout_exit_code = advisor.main(
        ["--model", "qwen3.5-397b", "--bucket-schedule", "-"]
    )
    assert schedule_stdout_exit_code == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["consumer_status"] == advisor.BUCKET_CONSUMER_STATUS

    invalid_html = tmp_path / "invalid_tp.html"
    invalid_exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--tp",
            str(SOFT_INVALID_TP_DEGREE),
            "--ep",
            "1",
            "--html",
            str(invalid_html),
        ]
    )
    assert invalid_exit_code == advisor.constants.INVALID_CONFIG_EXIT_CODE
    capsys.readouterr()
    assert "INVALID CONFIG" in invalid_html.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "conflicting_flags",
    [
        pytest.param(["--search-layer-groups"], id="search-layer-groups"),
        pytest.param(["--explain"], id="explain"),
        pytest.param(["--batch", "64"], id="batch-64"),
        pytest.param(["--phase", "prefill"], id="phase-prefill"),
        pytest.param(["--layer-groups", "4,4"], id="layer-groups-4-4"),
        pytest.param(["--moe-mode", "grouped_on_chip"], id="moe-mode-grouped-on-chip"),
        pytest.param(["--kv-split", "2"], id="kv-split-2"),
        pytest.param(
            [
                "--batch",
                "64",
                "--phase",
                "prefill",
                "--layer-groups",
                "4,4",
                "--explain",
            ],
            id="combined-single-flags",
        ),
    ],
)
def test_bucket_schedule_rejects_conflicting_single_run_flags(
    tmp_path: Path, conflicting_flags: list[str]
) -> None:
    """Verify `--bucket-schedule` fails closed when paired with single-run flags."""
    out_sched = tmp_path / "should_not_exist.json"
    with pytest.raises(errors.MegakernelConfigError, match="--bucket-schedule"):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--bucket-schedule",
                str(out_sched),
                *conflicting_flags,
            ]
        )
    assert not out_sched.exists()


def test_unequal_chip_layout_comparison_formatting_invariants() -> None:
    """Verify unequal-chip non-comparability and axis formatting across outputs."""
    unequal_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="decode",
            batch=16,
            context=4096,
            tp=16,
            ep=16,
            objective="both",
        ),
        "tpu7x",
    )
    assert "layout_not_comparable" in unequal_report.flags
    single_html = advisor.render_advisor_html(unequal_report)
    assert unequal_report.rationale in single_html
    assert "layout_not_comparable" in single_html

    unequal_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(objective="both"),
            tp=16,
            ep=16,
        ),
    )
    sweep_html = advisor.render_advisor_html(unequal_sweep)
    assert any(
        "layout_not_comparable" in entry.flags and entry.rationale in sweep_html
        for entry in unequal_sweep.regimes
    )
    assert "layout_not_comparable" in sweep_html
    schedule = advisor.build_bucket_schedule(unequal_sweep)
    assert UNIT_AXIS_RE.search(schedule.default_layout) is None
    for bucket in schedule.buckets:
        assert UNIT_AXIS_RE.search(bucket.layout) is None


def test_calibrated_e2e_gain_basis_and_spelled_out_model_facts() -> None:
    """Verify single/sweep calibrated E2E basis, surfaced gain, and model facts."""
    trace_payload = {
        "schema": "advisor.measurements.v1",
        "source": {
            "kind": "xplane",
            "file": "calibrated_e2e.xplane.pb",
            "chip": "tpu7x",
            "model": "kimi-k3",
            "phase": "decode",
            "batch": CALIBRATED_BATCH_16,
            "tp": CALIBRATED_TP_32,
            "dcp": CALIBRATED_TP_32,
        },
        "launch_gap_us": {"p50": 1.2, "p90": 1.5, "n": 40},
        "step_time_us": {"p50": TRACE_STEP_TIME_US, "n": 40},
        "step_coverage": {"fused_eligible_fraction": 0.9, "basis": "trace"},
    }
    single_report = advisor.advise(
        "kimi-k3",
        advisor.WorkloadSpec(
            phase="decode",
            batch=CALIBRATED_BATCH_16,
            tp=CALIBRATED_TP_32,
            ep=CALIBRATED_TP_32,
            dcp=CALIBRATED_TP_32,
        ),
        "tpu7x",
        measurements=trace_payload,
    )
    assert single_report.gain_basis == "calibrated_whole_server_e2e"
    single_html = advisor.render_advisor_html(single_report)
    assert "Basis: calibrated whole-server E2E" in single_html
    assert "Basis: <code>calibrated_whole_server_e2e" not in single_html

    sweep = advisor.advise_regimes("kimi-k3", "tpu7x", measurements=trace_payload)
    assert any(
        entry.gain_basis == "calibrated_whole_server_e2e" for entry in sweep.regimes
    )
    html_out = advisor.render_advisor_html(sweep)
    assert "basis: calibrated whole-server E2E" in html_out

    qwen_trace_payload = {
        "schema": "advisor.measurements.v1",
        "source": {
            "kind": "xplane",
            "file": "qwen_calibrated_e2e.xplane.pb",
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
            "phase": "decode",
            "batch": CALIBRATED_BATCH_16,
            "tp": CALIBRATED_TP_8,
            "dcp": CALIBRATED_DCP_4,
        },
        "per_op_step_us": {"p50": TRACE_PER_OP_STEP_US, "n": 40},
        "step_coverage": {
            "fused_eligible_fraction": HALF_STEP_COVERAGE,
            "basis": "trace",
        },
    }
    qwen_single = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="decode",
            batch=CALIBRATED_BATCH_16,
            tp=CALIBRATED_TP_8,
            ep=CALIBRATED_TP_8,
            dcp=CALIBRATED_DCP_4,
        ),
        "tpu7x",
        measurements=qwen_trace_payload,
    )
    assert qwen_single.gain_basis == "calibrated_whole_server_e2e"
    exp_val = float(qwen_single.metrics["expected_gain_max"]["value"])
    exp_pct_str = f"{exp_val * PERCENT_SCALE:+.1f}%"
    qwen_single_html = advisor.render_advisor_html(qwen_single)
    assert f"Whole-server E2E gain (calibrated): <strong>{exp_pct_str}</strong>" in (
        qwen_single_html
    )
    qwen_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            tp=CALIBRATED_TP_8, ep=CALIBRATED_TP_8, dcp=CALIBRATED_DCP_4
        ),
        measurements=qwen_trace_payload,
    )
    qwen_sweep_html = advisor.render_advisor_html(qwen_sweep)
    assert f"whole-server E2E: {exp_pct_str}" in qwen_sweep_html
    assert "attn_heads=" in html_out
    assert "kv_heads=" in html_out
    assert "head_dim=" in html_out
    assert "experts=" in html_out
    assert "hidden=" in html_out
    assert sweep.model_profile is not None
    assert f"state={sweep.model_profile.state_dtype}" in html_out
    for abbreviation in ("NH=", "NKV=", "HD=", " E="):
        assert abbreviation not in html_out

    dense_profile = dataclasses.replace(
        advisor.resolve_model_profile("qwen3.5-397b"),
        num_experts=0,
        top_k=0,
        moe_intermediate_size=0,
        num_moe_layers=0,
    )
    dense_sweep = dataclasses.replace(
        sweep,
        model_profile=dense_profile,
        model_sources={**sweep.model_sources, "dtypes": "dense bf16/fp8"},
    )
    dense_html = advisor.render_advisor_html(dense_sweep)
    assert "Dense MLP" in dense_html
    assert "expert=" not in dense_html


def test_decision_row_surfaces_physics_winner_and_core_readiness() -> None:
    """Verify KPIs, Decision Table, and unit labels separate physics from core."""
    qwen_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    qwen_small = next(
        entry for entry in qwen_sweep.regimes if entry.label.startswith("Decode Small")
    )
    qwen_high = next(
        entry for entry in qwen_sweep.regimes if entry.label.startswith("Decode High")
    )
    assert qwen_small.recommended_scope == "whole_step"
    assert qwen_small.core_support == "within_core_limits"
    assert qwen_small.core_ready_scope == "whole_step"
    assert qwen_small.core_blockers == ()
    assert qwen_high.recommended_scope == "whole_step"
    assert qwen_high.core_support == "outside_core_limits"
    assert qwen_high.core_ready_scope == "per_op"
    assert "row_limit_not_stated" in qwen_high.core_blockers

    qwen_html = advisor.render_advisor_html(qwen_sweep)
    qwen_body = re.sub(
        r"<style\b[^>]*>.*?</style>", "", qwen_html, flags=re.DOTALL | re.IGNORECASE
    )
    assert "badge-whole_step" in qwen_body
    assert "WHOLE_STEP" in qwen_body
    assert "WHOLE-STEP MEGAKERNEL" in qwen_body
    assert "badge-within_core_limits" in qwen_body
    assert "within_core_limits" in qwen_body
    assert "badge-outside_core_limits" in qwen_body
    assert "outside_core_limits" in qwen_body
    assert "row_limit_not_stated" in qwen_body
    assert "fused core-ready" in qwen_body
    assert "baseline per_op" in qwen_body
    assert "mxu" not in qwen_body.lower()

    kimi_sweep = advisor.advise_regimes("kimi-k3", "tpu7x")
    decode_small = next(
        entry for entry in kimi_sweep.regimes if entry.label.startswith("Decode Small")
    )
    assert decode_small.recommended_scope == "whole_step"
    assert decode_small.core_support == "outside_core_limits"
    assert decode_small.core_ready_scope == "per_op"
    assert "kv_or_state_dtype_not_in_core" in decode_small.core_blockers
    kimi_html = advisor.render_advisor_html(kimi_sweep)
    kimi_body = re.sub(
        r"<style\b[^>]*>.*?</style>", "", kimi_html, flags=re.DOTALL | re.IGNORECASE
    )
    assert '<td class="tabular text-gain">+' in kimi_body
    assert "WHOLE_STEP" in kimi_body
    assert "outside_core_limits" in kimi_body
    assert "core_ready_scope=<code>per_op</code>" in kimi_body
    assert "kv_or_state_dtype_not_in_core" in kimi_body
    assert "mxu" not in kimi_body.lower()


def test_single_report_core_readiness_and_matmul_unit_labels() -> None:
    """Verify single-report KPIs display core readiness and matmul unit labels."""
    qwen_single = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=4, tp=8, ep=8, dcp=4),
        "tpu7x",
    )
    qwen_single_html = advisor.render_advisor_html(qwen_single)
    assert "WHOLE_STEP" in qwen_single_html
    assert "within_core_limits" in qwen_single_html

    kimi_single = advisor.advise(
        "kimi-k3",
        advisor.WorkloadSpec(phase="decode", batch=4, tp=32, ep=32, dcp=32),
        "tpu7x",
    )
    kimi_single_html = advisor.render_advisor_html(kimi_single)
    assert "WHOLE_STEP" in kimi_single_html
    assert "outside_core_limits" in kimi_single_html
    assert "core_ready_scope=<code>per_op</code>" in kimi_single_html
    assert "kv_or_state_dtype_not_in_core" in kimi_single_html

    prefill_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="prefill", isl=4096, tp=1, pp=8),
        "tpu7x",
    )
    prefill_html = advisor.render_advisor_html(prefill_report)
    assert "<code>matmul</code>" in prefill_html
    assert "mxu" not in prefill_html.lower()


def test_html_hbm_overflow_oom_and_invalid_config_badges() -> None:
    """Verify pool-cap overflow, physical OOM, and invalid config verdict badges."""
    report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="decode",
            batch=16,
            tp=8,
            ep=8,
            hbm_utilization_cap=POOL_CAP_FRACTION,
        ),
        "tpu7x",
    )
    assert report.hbm_pool_overflow is True
    single_html = advisor.render_advisor_html(report)
    assert "exceeds 45% pool cap" in single_html
    assert "exceeds 92% pool cap" not in single_html
    assert "hbm_pool_overflow" in single_html

    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(hbm_utilization_cap=POOL_CAP_FRACTION)
        ),
    )
    sweep_html = advisor.render_advisor_html(sweep)
    assert "exceeds 45% pool cap" in sweep_html
    chart2_svg = advisor_report_mod.render_regime_dot_plot_svg(sweep)
    assert "[pool cap]" in chart2_svg
    assert "[Scratchpad OOM]" not in chart2_svg

    oom_report = advisor.advise(
        "kimi-k3",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
    )
    assert oom_report.hbm_fits is False
    assert oom_report.hbm_pool_overflow is True
    assert "hbm_pool_overflow" in oom_report.flags
    oom_html = advisor.render_advisor_html(oom_report)
    assert "PHYSICAL OOM" in oom_html
    assert "Physical HBM OOM" in oom_html
    assert "hbm_pool_overflow" not in oom_html

    oom_sweep = advisor.advise_regimes(
        "kimi-k3",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=8, ep=8),
    )
    oom_sweep_html = advisor.render_advisor_html(oom_sweep)
    assert "Physical HBM OOM" in oom_sweep_html
    assert "hbm_pool_overflow" not in oom_sweep_html

    invalid_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=SOFT_INVALID_TP_DEGREE, ep=1),
        "tpu7x",
    )
    invalid_single_html = advisor.render_advisor_html(invalid_report)
    assert "verdict-invalid" in invalid_single_html
    assert "INVALID CONFIG" in invalid_single_html
    assert "SEPARATE OPS" not in invalid_single_html

    invalid_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=SOFT_INVALID_TP_DEGREE, ep=1),
    )
    invalid_sweep_html = advisor.render_advisor_html(invalid_sweep)
    invalid_sweep_body = re.sub(
        r"<style\b[^>]*>.*?</style>",
        "",
        invalid_sweep_html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    assert "INVALID CONFIG" in invalid_sweep_body
    assert "verdict-separate" not in invalid_sweep_body


def test_sweep_executive_kpi_card_tooltip_formatting() -> None:
    """Verify sweep KPI Core Readiness badge tooltips never render trailing blanks."""
    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    base_entry = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Small")
    )
    ready_sweep = dataclasses.replace(
        sweep,
        regimes=(
            dataclasses.replace(
                base_entry,
                core_support="within_core_limits",
                core_ready_scope="whole_step",
                core_blockers=(),
            ),
        ),
    )
    ready_html = advisor.render_advisor_html(ready_sweep)
    ready_kpi_grid = ready_html.split('<div class="grid-kpi">', 1)[1].split(
        '<div class="card section-card">', 1
    )[0]
    assert 'title="core_ready_scope=whole_step"' in ready_kpi_grid
    assert "blocked by:" not in ready_kpi_grid

    empty_blocker_sweep = dataclasses.replace(
        sweep,
        regimes=(
            dataclasses.replace(
                base_entry,
                core_support="outside_core_limits",
                core_ready_scope="per_op",
                core_blockers=(),
            ),
        ),
    )
    none_html = advisor.render_advisor_html(empty_blocker_sweep)
    none_kpi_grid = none_html.split('<div class="grid-kpi">', 1)[1].split(
        '<div class="card section-card">', 1
    )[0]
    assert 'title="core_ready_scope=per_op; blocked by: none"' in none_kpi_grid
    assert "blocked by: <code>none</code>" in none_kpi_grid

    named_blocker_sweep = dataclasses.replace(
        sweep,
        regimes=(
            dataclasses.replace(
                base_entry,
                core_support="outside_core_limits",
                core_ready_scope="per_op",
                core_blockers=("row_limit_not_stated",),
            ),
        ),
    )
    named_html = advisor.render_advisor_html(named_blocker_sweep)
    named_kpi_grid = named_html.split('<div class="grid-kpi">', 1)[1].split(
        '<div class="card section-card">', 1
    )[0]
    assert (
        'title="core_ready_scope=per_op; blocked by: row_limit_not_stated"'
        in named_kpi_grid
    )
    assert "blocked by: <code>row_limit_not_stated</code>" in named_kpi_grid


@dataclasses.dataclass
class _TableParityState:
    """Mutable column-count tracking state for one parsed HTML table."""

    in_thead: bool = False
    in_tbody: bool = False
    thead_cols: int = 0
    tbody_rows: list[int] = dataclasses.field(default_factory=list)
    cur_row: int | None = None


class _HtmlTableParityParser(HTMLParser):
    """Parse HTML tables and verify every tbody row matches thead column count."""

    def __init__(self) -> None:
        """Initialize parser state for nested HTML table column parity checks."""
        super().__init__(convert_charrefs=True)
        self.tables: list[tuple[int, list[int]]] = []
        self._stack: list[_TableParityState] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Track nested tables, thead/tbody sections, and cell colspans."""
        attr_map = {attr_name: (attr_value or "") for attr_name, attr_value in attrs}
        if tag == "table":
            self._stack.append(_TableParityState())
            return
        if not self._stack:
            return
        top = self._stack[-1]
        if tag == "thead":
            top.in_thead = True
        elif tag == "tbody":
            top.in_tbody = True
        elif tag == "tr" and top.in_tbody:
            top.cur_row = 0
        elif tag == "th" and top.in_thead:
            top.thead_cols += int(attr_map.get("colspan") or "1")
        elif tag in ("td", "th") and top.cur_row is not None:
            top.cur_row += int(attr_map.get("colspan") or "1")

    def handle_endtag(self, tag: str) -> None:
        """Finalize rows, sections, and completed tables."""
        if not self._stack:
            return
        top = self._stack[-1]
        if tag == "thead":
            top.in_thead = False
        elif tag == "tbody":
            top.in_tbody = False
        elif tag == "tr" and top.cur_row is not None:
            top.tbody_rows.append(top.cur_row)
            top.cur_row = None
        elif tag == "table":
            done = self._stack.pop()
            self.tables.append((done.thead_cols, done.tbody_rows))


def _assert_table_column_parity(html_doc: str) -> list[tuple[int, list[int]]]:
    """Assert every HTML table thead column count matches each tbody row."""
    parser = _HtmlTableParityParser()
    parser.feed(html_doc)
    parser.close()
    assert parser.tables
    for thead_cols, tbody_rows in parser.tables:
        if thead_cols > 0:
            for row_cols in tbody_rows:
                assert row_cols == thead_cols, (
                    f"Table column mismatch: thead={thead_cols} vs tbody row={row_cols}"
                )
    return parser.tables


def _assert_no_same_y_text_overlap(svg_markup: str) -> None:
    """Assert same-y SVG text labels do not horizontally overlap."""
    by_y: dict[float, list[tuple[float, float, str]]] = {}
    for node in _parse_strict_svg(svg_markup):
        if node.tag != "text":
            continue
        label = node.text.strip()
        if not label:
            continue
        x_val = float(node.attrib.get("x", "0"))
        y_val = round(float(node.attrib.get("y", "0")), 1)
        font_px = float(node.attrib.get("font-size", "13"))
        width_px = advisor_report_mod.svg_text_width(label, font_px)
        anchor = node.attrib.get("text-anchor", "start")
        if anchor == "middle":
            x_left, x_right = x_val - width_px / 2.0, x_val + width_px / 2.0
        elif anchor == "end":
            x_left, x_right = x_val - width_px, x_val
        else:
            x_left, x_right = x_val, x_val + width_px
        by_y.setdefault(y_val, []).append((x_left, x_right, label))
    for y_val, boxes in by_y.items():
        boxes.sort(key=lambda item: item[0])
        for prev_box, cur_box in itertools.pairwise(boxes):
            assert prev_box[1] <= cur_box[0] + SVG_ENDPOINT_ROUNDING_SLACK, (
                f"Overlapping SVG text at y={y_val}: {prev_box} vs {cur_box}"
            )


@pytest.mark.parametrize(
    ("model_slug", "chip_name"),
    [
        pytest.param(model_slug, chip_name, id=f"{model_slug}-{chip_name}")
        for model_slug in sorted(advisor.MODEL_PRESETS)
        for chip_name in ("tpu7x", "v6e")
    ],
)
def test_html_strict_xml_svgs_and_table_column_parity(
    model_slug: str, chip_name: str
) -> None:
    """Verify strict XML SVGs, zero JS, and thead/tbody parity across presets."""
    expected_decision_cols = advisor.constants.DECISION_TABLE_COLS
    sweep = advisor.advise_regimes(model_slug, chip_name)
    sweep_html = advisor.render_advisor_html(sweep)
    assert "<script" not in sweep_html.lower()
    svgs = SVG_BLOCK_RE.findall(sweep_html)
    assert len(svgs) >= MIN_SWEEP_SVGS
    for svg_markup in svgs:
        _parse_strict_svg(svg_markup)
    tables = _assert_table_column_parity(sweep_html)
    assert any(cols == expected_decision_cols for cols, _ in tables)

    profile = advisor.resolve_model_profile(model_slug)
    single_report = advisor.advise(
        profile,
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        chip_name,
    )
    single_html = advisor.render_advisor_html(single_report)
    assert "<script" not in single_html.lower()
    single_svgs = SVG_BLOCK_RE.findall(single_html)
    assert len(single_svgs) >= 1
    for svg_markup in single_svgs:
        _parse_strict_svg(svg_markup)
    _assert_table_column_parity(single_html)


def test_facts_card_aggregates_measured_across_all_regimes() -> None:
    """Verify top facts card shows CALIBRATED TRACE and measured priors across rows."""
    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    assert len(sweep.regimes) >= MIN_SWEEP_REGIMES
    source_tag = "non_first_row_trace.xplane.pb"
    second_metrics = dict(sweep.regimes[1].metrics)
    second_metrics["collective_call_us_xla"] = {
        "value": 12.5,
        "unit": "us",
        "tag": "MEASURED",
        "band": [12.5, 12.5],
        "source": source_tag,
    }
    second_metrics["launch_gap_us"] = {
        "value": 2.25,
        "unit": "us",
        "tag": "MEASURED",
        "band": [2.25, 2.25],
        "source": source_tag,
    }
    patched_second = dataclasses.replace(sweep.regimes[1], metrics=second_metrics)
    patched_sweep = dataclasses.replace(
        sweep,
        regimes=(sweep.regimes[0], patched_second, *sweep.regimes[2:]),
    )
    html_doc = advisor.render_advisor_html(patched_sweep)
    assert "CALIBRATED TRACE" in html_doc
    assert source_tag in html_doc
    assert "UNCALIBRATED PRIORS" not in html_doc
    assert (
        'Launch Gap:</span><span class="prior-val"><code>2.25 us</code></span>'
        '<span class="prov-tag prov-tag-MEASURED">MEASURED</span>'
    ) in html_doc


@pytest.mark.parametrize(
    "metric_key",
    [pytest.param(key, id=key) for key in REQUIRED_METRIC_KEYS],
)
@pytest.mark.parametrize(
    "bad_value",
    [
        pytest.param(MISSING_METRIC_VALUE, id="missing"),
        pytest.param(MISSING_VALUE_KEY, id="missing_value_key"),
        pytest.param("not_a_number", id="str"),
        pytest.param(None, id="none"),
    ],
)
def test_report_fails_closed_on_missing_or_invalid_metrics(
    metric_key: str, bad_value: object
) -> None:
    """Verify missing or non-numeric report metrics raise KeyError."""
    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    if bad_value is MISSING_METRIC_VALUE:
        patched_metrics = {
            key: metric_val
            for key, metric_val in sweep.regimes[0].metrics.items()
            if key != metric_key
        }
        error_pattern = re.escape(metric_key)
    elif bad_value is MISSING_VALUE_KEY:
        patched_metrics = dict(sweep.regimes[0].metrics)
        corrupted_entry = typing.cast(
            "advisor_specs.ProvenanceMetric",
            {k: v for k, v in patched_metrics[metric_key].items() if k != "value"},
        )
        patched_metrics[metric_key] = corrupted_entry
        error_pattern = (
            rf"(?:{re.escape(metric_key)}.*missing a numeric value entry|value)"
        )
    else:
        patched_metrics = dict(sweep.regimes[0].metrics)
        corrupted_entry = typing.cast(
            "advisor_specs.ProvenanceMetric",
            {**patched_metrics[metric_key], "value": bad_value},
        )
        patched_metrics[metric_key] = corrupted_entry
        error_pattern = rf"{re.escape(metric_key)}.*non-numeric value"
    broken_sweep = dataclasses.replace(
        sweep,
        regimes=(
            dataclasses.replace(sweep.regimes[0], metrics=patched_metrics),
            *sweep.regimes[1:],
        ),
    )
    with pytest.raises(KeyError, match=error_pattern):
        advisor.render_advisor_html(broken_sweep)


def test_vmem_chart_pcp_invariance_and_edge_cases() -> None:
    """Verify decode PCP invariance, prefill budget, empty sweep, and VMEM OOM."""
    sweep_pcp1 = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=8, ep=8, pcp=1),
    )
    sweep_pcp2 = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=8, ep=8, pcp=2),
    )
    svg_pcp1 = SVG_BLOCK_RE.findall(advisor.render_advisor_html(sweep_pcp1))[0]
    svg_pcp2 = SVG_BLOCK_RE.findall(advisor.render_advisor_html(sweep_pcp2))[0]
    assert svg_pcp1 == svg_pcp2

    custom_budget_mib = 30.0
    base_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(vmem_budget_mib=custom_budget_mib)
        ),
    )
    prefill_only = dataclasses.replace(
        base_sweep,
        regimes=tuple(
            entry for entry in base_sweep.regimes if entry.phase == "prefill"
        ),
    )
    assert prefill_only.regimes
    prefill_svg = SVG_BLOCK_RE.findall(advisor.render_advisor_html(prefill_only))[0]
    full_svg = SVG_BLOCK_RE.findall(advisor.render_advisor_html(base_sweep))[0]
    assert prefill_svg == full_svg

    headroom_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(vmem_fit_headroom=True)
        ),
    )
    empty_headroom = dataclasses.replace(headroom_sweep, regimes=())
    empty_svg = SVG_BLOCK_RE.findall(advisor.render_advisor_html(empty_headroom))[0]
    assert "row cap <" not in empty_svg

    oom_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(vmem_budget_mib=2.0)
        ),
    )
    assert oom_sweep.max_vmem_tokens == 0
    assert advisor.build_bucket_schedule(oom_sweep).buckets == ()
    oom_html = advisor.render_advisor_html(oom_sweep)
    assert "Scratchpad OOM" in oom_html
    oom_svg = SVG_BLOCK_RE.findall(oom_html)[0]
    assert "Scratchpad OOM" in oom_svg
    assert "(4 passes" not in oom_svg

    small_chip = dataclasses.replace(
        advisor.resolve_chip_spec("tpu7x"),
        vmem_usable_bytes=SMALL_CUSTOM_VMEM_BYTES,
    )
    small_headroom_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        small_chip,
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(vmem_fit_headroom=True)
        ),
    )
    small_html = advisor.render_advisor_html(small_headroom_sweep)
    _assert_zero_js_and_valid_svgs(small_html, assets.load_report_css())


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_band_charts_geometry_and_sign_formatting(model_slug: str) -> None:
    """Verify Chart 3/4 strict XML SVGs, whisker bounds, and sign formatting."""
    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    chart3_svg = advisor_report_mod.render_step_band_svg(sweep)
    _parse_strict_svg(chart3_svg)
    assert "+-" not in chart3_svg

    profile = advisor.resolve_model_profile(model_slug)
    single = advisor.advise(
        profile,
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
    )
    single_svgs = SVG_BLOCK_RE.findall(advisor.render_advisor_html(single))
    assert single_svgs
    chart4_svg = single_svgs[0]
    _parse_strict_svg(chart4_svg)
    assert "+-" not in chart4_svg
    for match in WHISKER_RE.finditer(chart4_svg):
        attrs = dict(ATTR_RE.findall(match.group(1)))
        assert float(attrs["x1"]) <= float(attrs["x2"])


def test_band_chart_narrow_band_emits_gridline_without_double_sign() -> None:
    """Verify narrow band [51_000, 86_000] emits >= 1 gridline without '+-'."""
    base_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    base_entry = base_sweep.regimes[0]
    narrow_scopes = tuple(
        {
            **scope_dict,
            "step_bound_us": 55_000.0
            if scope_dict.get("scope") == "per_op"
            else 60_000.0,
            "step_upper_us": 72_000.0,
            "step_floor_strict_us": 51_000.0,
            "step_achievable_us": 65_000.0,
        }
        for scope_dict in base_entry.scopes
    )
    narrow_entry = dataclasses.replace(
        base_entry,
        recommended_scope="whole_step",
        step_bound_us=60_000.0,
        step_upper_us=72_000.0,
        step_floor_strict_us=51_000.0,
        step_achievable_us=65_000.0,
        scopes=narrow_scopes,
    )
    narrow_sweep = dataclasses.replace(base_sweep, regimes=(narrow_entry,))
    narrow_svg = advisor_report_mod.render_step_band_svg(narrow_sweep)
    elements = _parse_strict_svg(narrow_svg)
    assert "+-" not in narrow_svg
    grid_lines = [
        node.attrib
        for node in elements
        if node.tag == "line" and node.attrib.get("stroke-dasharray") == "3,3"
    ]
    assert len(grid_lines) >= 1


CLI_REPORT_REJECTION_CASES = [
    pytest.param(
        ["--model", "qwen3.5-397b", "--bucket-schedule", "-", "--json", "-"],
        r"Cannot output both --bucket-schedule and --json to stdout \('-'\)\.",
        id="bucket-stdout-with-json-stdout",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--bucket-schedule", "-", "--regime-sweep"],
        r"Cannot output --bucket-schedule to stdout \('-'\) when --regime-sweep",
        id="bucket-stdout-with-sweep-table",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--search-layer-groups", "--html", "{html}"],
        r"--search-layer-groups cannot be combined with --html\.",
        id="search-layer-groups-with-html",
    ),
    pytest.param(
        [
            "--model",
            "qwen3.5-397b",
            "--tp",
            "8",
            "--ep",
            "8",
            "--search-layer-groups",
            "--html",
            "{html}",
        ],
        r"--search-layer-groups cannot be combined with --html\.",
        id="search-layer-groups-explicit-mesh-with-html",
    ),
    pytest.param(
        [
            "--model",
            "qwen3.5-397b",
            "--search-layer-groups",
            "--bucket-schedule",
            "{sched}",
        ],
        r"--bucket-schedule cannot be combined with --search-layer-groups",
        id="search-layer-groups-with-bucket-schedule",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--search-layer-groups", "--regime-sweep"],
        r"--regime-sweep cannot be combined with --search-layer-groups",
        id="search-layer-groups-with-regime-sweep",
    ),
    pytest.param(
        ["--list-models", "--html", "{html}"],
        r"--list-models cannot be combined with --html",
        id="list-models-with-html",
    ),
    pytest.param(
        ["--list-models", "--bucket-schedule", "{sched}"],
        r"--list-models cannot be combined with --bucket-schedule",
        id="list-models-with-bucket-schedule",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--html", ""],
        r"--html requires a non-empty file path, not '-' \(stdout\)\.",
        id="html-empty",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--html", "   "],
        r"--html requires a non-empty file path, not '-' \(stdout\)\.",
        id="html-whitespace",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--html", "-"],
        r"--html requires a non-empty file path, not '-' \(stdout\)\.",
        id="html-stdout-dash",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--html", " - "],
        r"--html requires a non-empty file path, not '-' \(stdout\)\.",
        id="html-padded-stdout-dash",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--html", "{cwd}"],
        r"--html path is a directory:",
        id="html-directory",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--bucket-schedule", ""],
        r"--bucket-schedule requires a non-empty file path or '-' \(stdout\)\.",
        id="bucket-schedule-empty",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--bucket-schedule", "   "],
        r"--bucket-schedule requires a non-empty file path or '-' \(stdout\)\.",
        id="bucket-schedule-whitespace",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--bucket-schedule", "{cwd}"],
        r"--bucket-schedule path is a directory:",
        id="bucket-schedule-directory",
    ),
    pytest.param(
        [
            "--model",
            "qwen3.5-397b",
            "--bucket-schedule",
            "{sched}",
            "--unresolved",
        ],
        r"--unresolved requires --regime-sweep or single-run output",
        id="bucket-schedule-alone-with-unresolved",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--html", "{html}", "--bucket-schedule", "{html}"],
        r"Cannot write both --html and --bucket-schedule to the same path:",
        id="html-bucket-schedule-path-collision",
    ),
    pytest.param(
        [
            "--model",
            "qwen3.5-397b",
            "--bucket-schedule",
            "{sched}",
            "--json",
            "{sched}",
        ],
        r"Cannot write both --bucket-schedule and --json to the same path:",
        id="bucket-schedule-json-path-collision",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--html", "{html}", "--json", "{html}"],
        r"Cannot write both --html and --json to the same path:",
        id="html-json-path-collision",
    ),
    pytest.param(
        [
            "--model",
            "qwen3.5-397b",
            "--regime-sweep",
            "--unresolved",
            "--json",
            "{sched}",
        ],
        r"--unresolved cannot be combined with --json\.",
        id="sweep-unresolved-with-json",
    ),
    pytest.param(
        ["--model", "qwen3.5-397b", "--unresolved", "--json", "{sched}"],
        r"--unresolved cannot be combined with --json\.",
        id="single-unresolved-with-json",
    ),
]


@pytest.mark.parametrize(("raw_argv", "error_pattern"), CLI_REPORT_REJECTION_CASES)
def test_report_cli_rejects_bad_paths_and_flag_conflicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_argv: list[str],
    error_pattern: str,
) -> None:
    """Verify `--html` and `--bucket-schedule` reject bad paths and conflicts."""
    cwd_dir = tmp_path / "cwd_report_clean"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    out_sched = tmp_path / "sched.json"
    out_html = tmp_path / "report.html"
    substitutions = {
        "{cwd}": str(cwd_dir),
        "{html}": str(out_html),
        "{sched}": str(out_sched),
    }
    argv = [substitutions.get(token, token) for token in raw_argv]
    with pytest.raises(errors.MegakernelConfigError, match=error_pattern):
        advisor.main(argv)
    assert not out_html.exists()
    assert not out_sched.exists()
    assert list(cwd_dir.iterdir()) == []


def test_bucket_schedule_alone_accepts_no_deployment_preset(tmp_path: Path) -> None:
    """Verify `--bucket-schedule` alone accepts `--no-deployment-preset`."""
    schedule_path = tmp_path / "bucket_schedule_no_preset.json"
    exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--bucket-schedule",
            str(schedule_path),
            "--no-deployment-preset",
        ]
    )
    assert exit_code == 0
    assert schedule_path.is_file()
    schedule_payload = json.loads(schedule_path.read_text(encoding="utf-8"))
    assert schedule_payload["schema"] == advisor.BUCKET_SCHEDULE_SCHEMA
    bucket_layouts = {bucket["layout"] for bucket in schedule_payload["buckets"]}
    assert bucket_layouts == {schedule_payload["default_layout"]}
    assert "PP8" not in bucket_layouts
    assert "TP2 x DP4 x EP8" not in bucket_layouts


def test_bucket_schedule_stdout_with_regime_sweep_allows_json_file_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `--bucket-schedule -` with `--regime-sweep` allows file `--json`."""
    sweep_json_path = tmp_path / "regime_sweep.json"
    exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--regime-sweep",
            "--bucket-schedule",
            "-",
            "--json",
            str(sweep_json_path),
        ]
    )
    assert exit_code == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["schema"] == advisor.BUCKET_SCHEDULE_SCHEMA
    assert stdout_payload["model"] == "qwen3.5-397b"
    assert sweep_json_path.is_file()
    sweep_payload = json.loads(sweep_json_path.read_text(encoding="utf-8"))
    assert sweep_payload["model"] == "qwen3.5-397b"
    assert len(sweep_payload["regimes"]) > 0


def test_no_deployment_preset_rejection_names_bucket_schedule() -> None:
    """Verify `--no-deployment-preset` error names every sweep-mode flag."""
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"--no-deployment-preset requires a sweep mode",
    ) as error_info:
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--tp",
                "8",
                "--ep",
                "8",
                "--no-deployment-preset",
            ]
        )
    error_text = str(error_info.value)
    assert "--regime-sweep" in error_text
    assert "--bucket-schedule" in error_text
    assert "--workbench-html" in error_text


def test_bucket_schedule_stdout_rejects_padded_json_stdout() -> None:
    """Verify `--bucket-schedule -` rejects `--json ' - '` like `--json -`."""
    stdout_collision_pattern = (
        r"Cannot output both --bucket-schedule and --json to stdout \('-'\)\."
    )
    with pytest.raises(
        errors.MegakernelConfigError, match=stdout_collision_pattern
    ) as unpadded_error:
        advisor.main(
            ["--model", "qwen3.5-397b", "--bucket-schedule", "-", "--json", "-"]
        )
    with pytest.raises(
        errors.MegakernelConfigError, match=stdout_collision_pattern
    ) as padded_error:
        advisor.main(
            ["--model", "qwen3.5-397b", "--bucket-schedule", "-", "--json", " - "]
        )
    assert str(padded_error.value) == str(unpadded_error.value)


def test_badge_does_not_double_escape_scope_and_support() -> None:
    """Verify scope and support badge CSS suffixes escape HTML at most once."""
    base_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
        "tpu7x",
    )
    raw_scope = typing.cast("advisor.FusionScope", "a<b&c")
    raw_support = typing.cast("advisor_specs.SupportStatus", "d<e&f")
    tainted_scope = dataclasses.replace(
        base_report.scopes[0], scope=raw_scope, support=raw_support
    )
    single_html = advisor.render_advisor_html(
        dataclasses.replace(
            base_report, scopes=(tainted_scope, *base_report.scopes[1:])
        )
    )
    assert "badge-a&lt;b&amp;c" in single_html
    assert "badge-d&lt;e&amp;f" in single_html
    assert "&amp;lt;" not in single_html

    base_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    row_scope = typing.cast("advisor.FusionScope", "g<h&i")
    tainted_entry = dataclasses.replace(
        base_sweep.regimes[0], recommended_scope=row_scope
    )
    sweep_html = advisor.render_advisor_html(
        dataclasses.replace(base_sweep, regimes=(tainted_entry,))
    )
    assert "badge-g&lt;h&amp;i" in sweep_html
    assert "&amp;lt;" not in sweep_html


def test_build_bucket_schedule_splits_across_oom_and_keeps_max_step_bound() -> None:
    """Verify OOM/invalid barriers break buckets and merged step bounds use max."""
    base_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    base_entry = next(entry for entry in base_sweep.regimes if entry.hbm_fits)
    fit_16 = dataclasses.replace(
        base_entry,
        active_tokens=16,
        effective_context=4096,
        hbm_fits=True,
        verdict="megakernel_likely",
    )
    oom_32 = dataclasses.replace(
        base_entry,
        active_tokens=32,
        effective_context=4096,
        hbm_fits=False,
        verdict="megakernel_likely",
    )
    fit_64 = dataclasses.replace(
        base_entry,
        active_tokens=64,
        effective_context=4096,
        hbm_fits=True,
        verdict="megakernel_likely",
    )
    oom_gap_schedule = advisor.build_bucket_schedule(
        dataclasses.replace(base_sweep, regimes=(fit_64, fit_16, oom_32))
    )
    assert [
        (bucket.min_active_tokens, bucket.max_active_tokens)
        for bucket in oom_gap_schedule.buckets
    ] == [(16, 16), (64, 64)]

    invalid_32 = dataclasses.replace(
        oom_32, hbm_fits=True, verdict="invalid_config(tp)"
    )
    invalid_gap_schedule = advisor.build_bucket_schedule(
        dataclasses.replace(base_sweep, regimes=(fit_16, invalid_32, fit_64))
    )
    assert [
        (bucket.min_active_tokens, bucket.max_active_tokens)
        for bucket in invalid_gap_schedule.buckets
    ] == [(16, 16), (64, 64)]

    slow_ctx_entry = dataclasses.replace(
        base_entry,
        active_tokens=16,
        effective_context=SLOW_BUCKET_CONTEXT,
        step_bound_us=SLOW_BUCKET_STEP_US,
        hbm_fits=True,
        verdict="megakernel_likely",
    )
    fast_ctx_entry = dataclasses.replace(
        base_entry,
        active_tokens=32,
        effective_context=FAST_BUCKET_CONTEXT,
        step_bound_us=FAST_BUCKET_STEP_US,
        hbm_fits=True,
        verdict="megakernel_likely",
    )
    latency_schedule = advisor.build_bucket_schedule(
        dataclasses.replace(base_sweep, regimes=(slow_ctx_entry, fast_ctx_entry))
    )
    assert len(latency_schedule.buckets) == 1
    merged_bucket = latency_schedule.buckets[0]
    assert (merged_bucket.min_active_tokens, merged_bucket.max_active_tokens) == (
        16,
        32,
    )
    assert merged_bucket.effective_context == SLOW_BUCKET_CONTEXT
    assert merged_bucket.step_bound_us == SLOW_BUCKET_STEP_US

    split_4k_entry = dataclasses.replace(
        base_entry,
        active_tokens=16,
        effective_context=FAST_BUCKET_CONTEXT,
        recommended_scope="whole_step",
        hbm_fits=True,
        verdict="megakernel_likely",
    )
    split_128k_entry = dataclasses.replace(
        base_entry,
        active_tokens=16,
        effective_context=LONG_BUCKET_CONTEXT,
        recommended_scope="single_layer",
        hbm_fits=True,
        verdict="single_layer_likely",
    )
    later_4k_entry = dataclasses.replace(
        base_entry,
        active_tokens=64,
        effective_context=FAST_BUCKET_CONTEXT,
        recommended_scope="single_layer",
        hbm_fits=True,
        verdict="single_layer_likely",
    )
    non_overlap_schedule = advisor.build_bucket_schedule(
        dataclasses.replace(
            base_sweep, regimes=(split_4k_entry, split_128k_entry, later_4k_entry)
        )
    )
    assert [
        (
            bucket.min_active_tokens,
            bucket.max_active_tokens,
            bucket.effective_context,
            bucket.recommended_scope,
        )
        for bucket in non_overlap_schedule.buckets
    ] == [
        (16, 16, FAST_BUCKET_CONTEXT, "whole_step"),
        (16, 16, LONG_BUCKET_CONTEXT, "single_layer"),
        (64, 64, FAST_BUCKET_CONTEXT, "single_layer"),
    ]


def _decision_table_gains(sweep: advisor.RegimeSweepReport) -> dict[str, str]:
    """Return `{regime label: gain cell text}` from the HTML Decision Table."""
    return {
        html.unescape(row["label"]): row["gain"]
        for row in DECISION_ROW_GAIN_RE.finditer(advisor.render_advisor_html(sweep))
    }


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_decision_table_gain_cell_equals_text_sweep_gain(model_slug: str) -> None:
    """Verify the HTML gain cell and the text sweep print one gain per regime."""
    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    text_gains = {
        row["label"]: row["gain"]
        for row in TEXT_SWEEP_GAIN_RE.finditer(advisor.format_regime_table(sweep))
    }
    assert list(text_gains) == [entry.label for entry in sweep.regimes]
    assert _decision_table_gains(sweep) == text_gains


def test_decision_table_gain_cell_shows_derated_gain_against_per_op() -> None:
    """Verify the gain cell is the derated estimate gain of the recommended scope."""
    gains = _decision_table_gains(advisor.advise_regimes("qwen3.5-397b", "tpu7x"))
    assert gains["Decode Small (B=4, T=1, 4K)"] == "+34.3%"


def test_html_reports_use_buffer_dma_and_adaptive_ring_static() -> None:
    """Verify HTML cards show <x>-buffer DMA and adaptive ring static floors."""
    qwen_single = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=4, tp=8, ep=8, dcp=4),
        "tpu7x",
    )
    single_html = advisor.render_advisor_html(qwen_single)
    assert "2-buffer DMA" in single_html
    assert "2-slot DMA" not in single_html

    adaptive_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    assert adaptive_sweep.vmem_min_static_mib is not None
    assert adaptive_sweep.vmem_static_mib > adaptive_sweep.vmem_min_static_mib
    adaptive_html = advisor.render_advisor_html(adaptive_sweep)
    expected_adaptive_static = (
        f"low-batch {adaptive_sweep.vmem_static_mib:.1f} / "
        f"min {adaptive_sweep.dma_buffers}-buffer "
        f"{adaptive_sweep.vmem_min_static_mib:.1f} / "
        f"{adaptive_sweep.vmem_budget_mib:.1f} MiB"
    )
    assert expected_adaptive_static in adaptive_html
    assert "2-slot DMA" not in adaptive_html

    fixed_ring_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(
                dma_buffers=3,
                ring_plan=advisor.RingPlan(dense_slots=3, expert_slots=3),
            )
        ),
    )
    fixed_html = advisor.render_advisor_html(fixed_ring_sweep)
    assert "3-buffer DMA" in fixed_html
    assert "3-slot DMA" not in fixed_html


def test_html_sweep_annotates_pp_rows_with_stage_and_e2e_pipeline() -> None:
    """Verify PP > 1 rows in HTML Decision Table label 1-stage and E2E latency."""
    pp_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=1, ep=1, pp=8),
    )
    pp_html = advisor.render_advisor_html(pp_sweep)
    decode_med = find_regime_by_label_prefix(pp_sweep)
    e2e_floor = float(decode_med.metrics["step_floor_us"]["value"])
    assert e2e_floor > decode_med.step_bound_us
    assert f"<strong>1-stage {decode_med.step_bound_us:,.1f} .." in pp_html
    assert f"E2E pipeline: {e2e_floor:,.1f}.." in pp_html
    assert "derated achievable (1-stage):" in pp_html
    assert "<code>PP &gt; 1</code> rows report 1-stage latency" in pp_html

    assert "Ideal-Kernel Scratchpad Ceiling" in pp_html
    assert "Per-Token Scratchpad Slope" in pp_html
    assert "1. On-Chip Scratchpad Capacity &amp; Single-Pass Token Ceiling" in pp_html
    kpi_grid_match = re.search(
        r'<div class="grid-kpi">(.*?)</div>\s*<div class="card section-card">',
        pp_html,
        re.DOTALL,
    )
    assert kpi_grid_match is not None
    assert "VMEM" not in kpi_grid_match.group(1)
    pp_svgs = SVG_BLOCK_RE.findall(pp_html)
    assert "VMEM" not in pp_svgs[0]
    assert "VMEM" not in pp_svgs[1]
    assert 'fill="#131722" fill-opacity="0.88" rx="3"' in pp_svgs[0]
    assert "whole_step scratchpad ceiling" not in pp_svgs[1]
    assert "single_layer scratchpad ceiling" in pp_svgs[1]
    assert "past the scratchpad ceiling" in pp_svgs[1]
    assert (
        f"{decode_med.recommended_scope}, {decode_med.step_bound_us:,.0f} us (1-stage)"
        in pp_svgs[1]
    )
    assert f"{decode_med.step_bound_us:,.1f} ~ " in pp_svgs[2]
    assert " (1-stage)</text>" in pp_svgs[2]
    assert ".." not in pp_svgs[2]

    mb_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            tp=8,
            ep=8,
            base_workload=advisor.WorkloadSpec(microbatches=4),
        ),
    )
    mb_html = advisor.render_advisor_html(mb_sweep)
    long_prefill = next(
        entry for entry in mb_sweep.regimes if entry.label.startswith("Long Prefill")
    )
    mb_e2e_floor = float(long_prefill.metrics["step_floor_us"]["value"])
    assert mb_e2e_floor > long_prefill.step_bound_us
    assert f"<strong>1-microbatch {long_prefill.step_bound_us:,.1f} .." in mb_html
    assert f"E2E microbatch: {mb_e2e_floor:,.1f}.." in mb_html
    assert "derated achievable (1-microbatch):" in mb_html
    assert (
        "<code>microbatches &gt; 1</code> rows report 1-microbatch latency" in mb_html
    )
    mb_svgs = SVG_BLOCK_RE.findall(mb_html)
    assert "(1-stage)" not in mb_svgs[1]
    assert "(1-stage)" not in mb_svgs[2]
    assert "(1-microbatch)" in mb_svgs[1]
    assert "(1-microbatch)" in mb_svgs[2]
    assert ".." not in mb_svgs[2]


@pytest.mark.parametrize(
    ("verdict_str", "scope", "expected_fragments", "forbidden_fragments"),
    [
        pytest.param(
            "tie(measure:launch_gap_us)",
            "whole_step",
            ('verdict-tie">TIE</span>', "measure:", "<code>launch_gap_us</code>"),
            ("layout split:", "WHOLE STEP"),
            id="measure_tie",
        ),
        pytest.param(
            "tie(objective_split:step=TP8, throughput=DP2)",
            "single_layer",
            (
                'verdict-layer">PER-LAYER FUSED KERNEL</span>',
                "layout split:",
                "<code>step=TP8, throughput=DP2</code>",
            ),
            ('verdict-tie">TIE</span>', "measure:"),
            id="objective_split_tie",
        ),
    ],
)
def test_render_scope_verdict_tag_tie_variants(
    verdict_str: str,
    scope: advisor.FusionScope,
    expected_fragments: tuple[str, ...],
    forbidden_fragments: tuple[str, ...],
) -> None:
    """Verify HTML verdict cells distinguish measure ties from layout-split ties."""
    base_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=CALIBRATED_BATCH_16, tp=8, ep=8),
        "tpu7x",
    )
    rendered_html = advisor.render_advisor_html(
        dataclasses.replace(base_report, verdict=verdict_str, recommended_scope=scope)
    )
    verdict_section = rendered_html.split("Verdict &amp; Rationale", 1)[1].split(
        "<p>", 1
    )[0]
    for fragment in expected_fragments:
        assert fragment in verdict_section
    for fragment in forbidden_fragments:
        assert fragment not in verdict_section


def test_facts_card_non_native_fp8_omits_fp8_headline() -> None:
    """Verify non-native-FP8 chips render BF16-only Peak Compute / Core rows."""
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "v6e",
        options=advisor.RegimeSweepOptions(tp=8, ep=8),
    )
    html_out = advisor.render_advisor_html(sweep)
    assert "TFLOP/s (BF16; no native FP8)" in html_out
    assert "TFLOP/s (FP8)" not in html_out


def test_report_html_uses_typed_step_floor_kind_without_stage_substring() -> None:
    """Verify HTML report uses step_floor_kind even when source is reworded."""
    pp_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=1, ep=1, pp=8),
    )
    reworded_entries = tuple(
        dataclasses.replace(
            entry,
            metrics={
                **entry.metrics,
                "step_floor_us": advisor_specs.ProvenanceMetric(
                    value=entry.metrics["step_floor_us"]["value"],
                    unit=entry.metrics["step_floor_us"]["unit"],
                    tag=entry.metrics["step_floor_us"]["tag"],
                    source="reworded pipeline floor without legacy token",
                    band=entry.metrics["step_floor_us"]["band"],
                ),
            },
        )
        for entry in pp_sweep.regimes
    )
    reworded_html = advisor.render_advisor_html(
        dataclasses.replace(pp_sweep, regimes=reworded_entries)
    )
    assert "<strong>1-stage " in reworded_html
    assert "E2E pipeline:" in reworded_html
    assert "<code>PP &gt; 1</code> rows report 1-stage latency" in reworded_html


def test_report_renders_layout_microbatch_and_dimmed_infeasible_scopes() -> None:
    """Verify layout, step-unit labels, dimmed infeasible scopes, and invalid charts."""
    css_text = assets.load_report_css()
    pp_stages = 4
    microbatches = 4
    batch_16 = 16
    tp_8 = 8
    tp_64 = 64

    pp_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=batch_16, tp=1, ep=1, pp=pp_stages),
        "tpu7x",
    )
    pp_html = advisor.render_advisor_html(pp_report)
    _assert_zero_js_and_valid_svgs(pp_html, css_text)
    assert f"Layout: <strong>{pp_report.layout}</strong>" in pp_html
    pp_chart4 = SVG_BLOCK_RE.findall(pp_html)[0]
    assert "(1-stage)" in pp_chart4
    assert "(1-stage)" in pp_html.split("2. Evaluated Scope Breakdown", 1)[1]
    assert (
        "(1-stage)"
        in pp_html.split('<div class="grid-kpi">', 1)[1].split(
            '<div class="card section-card">', 1
        )[0]
    )

    mb_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="prefill",
            batch=1,
            isl=4096,
            tp=tp_8,
            ep=tp_8,
            microbatches=microbatches,
        ),
        "tpu7x",
    )
    mb_single_html = advisor.render_advisor_html(mb_report)
    _assert_zero_js_and_valid_svgs(mb_single_html, css_text)
    mb_chart4 = SVG_BLOCK_RE.findall(mb_single_html)[0]
    assert "(1-microbatch)" in mb_chart4
    assert (
        "(1-microbatch)" in mb_single_html.split("2. Evaluated Scope Breakdown", 1)[1]
    )
    assert (
        "(1-microbatch)"
        in mb_single_html.split('<div class="grid-kpi">', 1)[1].split(
            '<div class="card section-card">', 1
        )[0]
    )

    decode_report = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(phase="decode", batch=batch_16, tp=tp_8, ep=tp_8),
        "tpu7x",
    )
    feasible_count = sum(1 for scope_est in decode_report.scopes if scope_est.feasible)
    assert feasible_count < len(decode_report.scopes)
    decode_html = advisor.render_advisor_html(decode_report)
    decode_chart4 = SVG_BLOCK_RE.findall(decode_html)[0]
    assert len(WHISKER_RE.findall(decode_chart4)) == feasible_count
    decode_chart4_nodes = _parse_strict_svg(decode_chart4)
    assert any(
        node.tag == "text"
        and "Infeasible:" in node.text
        and float(node.attrib.get("opacity", "1.0")) < 1.0
        for node in decode_chart4_nodes
    )

    mb_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            tp=tp_8,
            ep=tp_8,
            base_workload=advisor.WorkloadSpec(microbatches=microbatches),
        ),
    )
    mb_svgs = SVG_BLOCK_RE.findall(advisor.render_advisor_html(mb_sweep))
    assert "(1-microbatch)" in mb_svgs[1]
    assert "(1-microbatch)" in mb_svgs[2]
    mb_schedule = advisor.build_bucket_schedule(mb_sweep)
    assert any(bucket.step_floor_kind == "microbatch" for bucket in mb_schedule.buckets)
    assert any(
        item["step_floor_kind"] == "microbatch"
        for item in mb_schedule.to_dict()["buckets"]
    )

    invalid_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=tp_64, ep=tp_64),
    )
    inv_svgs = SVG_BLOCK_RE.findall(advisor.render_advisor_html(invalid_sweep))
    assert "INVALID CONFIG" in inv_svgs[1]
    assert "INVALID CONFIG" in inv_svgs[2]


def test_write_bucket_schedule_rejects_nan(tmp_path: Path) -> None:
    """Verify strict JSON bucket export fails on NaN latency values."""
    base_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    first_valid = next(entry for entry in base_sweep.regimes if entry.hbm_fits)
    nan_entry = dataclasses.replace(first_valid, step_bound_us=float("nan"))
    nan_sweep = dataclasses.replace(base_sweep, regimes=(nan_entry,))
    with pytest.raises(ValueError, match="Out of range float values"):
        advisor.write_bucket_schedule(nan_sweep, tmp_path / "bad_schedule.json")


def _assert_cli_output_exclusivity_and_explicit_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI exclusivity and HTML/schedule explicit-flag tracking."""
    json_out = tmp_path / "explain_conflict.json"
    html_out = tmp_path / "explain_conflict.html"
    sched_out = tmp_path / "sched.json"
    explain_json_cases = (
        ["--model", "qwen3.5-397b", "--explain", "--json", "-"],
        ["--model", "qwen3.5-397b", "--explain", "--json"],
        ["--model", "qwen3.5-397b", "--explain", "--json", str(json_out)],
        [
            "--model",
            "qwen3.5-397b",
            "--html",
            str(html_out),
            "--explain",
            "--json",
            "-",
        ],
    )
    for argv in explain_json_cases:
        with pytest.raises(
            errors.MegakernelConfigError,
            match=r"--explain cannot be combined with --json\.",
        ):
            advisor.main(argv)

    segment_layer_group_cases = (
        [
            "--model",
            "qwen3.5-397b",
            "--segment-layers",
            "4",
            "--layer-groups",
            "15,15,15,15",
        ],
        [
            "--model",
            "qwen3.5-397b",
            "--segment-layers",
            "0",
            "--layer-groups",
            "15,15,15,15",
        ],
        [
            "--model",
            "qwen3.5-397b",
            "--phase",
            "prefill",
            "--segment-layers",
            "4",
            "--layer-groups",
            "15,15,15,15",
        ],
        [
            "--model",
            "qwen3.5-397b",
            "--html",
            str(html_out),
            "--segment-layers",
            "4",
            "--layer-groups",
            "15,15,15,15",
        ],
    )
    for argv in segment_layer_group_cases:
        with pytest.raises(
            errors.MegakernelConfigError,
            match=r"--segment-layers cannot be combined with --layer-groups",
        ):
            advisor.main(argv)

    assert not json_out.exists()
    assert not html_out.exists()

    for bad_argv in (
        explain_json_cases[0],
        explain_json_cases[2],
        *segment_layer_group_cases[:2],
    ):
        monkeypatch.setattr(sys, "argv", ["advisor", *bad_argv])
        assert _run_cli_entrypoint() == constants.INVALID_CONFIG_EXIT_CODE
        captured = capsys.readouterr()
        assert "error:" in captured.err

    assert "--html" in cli.CLI_VALUE_FLAGS
    assert "--bucket-schedule" in cli.CLI_VALUE_FLAGS
    parsed_explicit = _explicit_flags_in_argv(
        [
            "--model",
            "qwen3.5-397b",
            "--html",
            str(html_out),
            "--bucket-schedule",
            str(sched_out),
            "--segment-layers",
            "0",
            "--explain",
        ],
        cli.CLI_KNOWN_FLAGS,
        cli.CLI_NO_VALUE_FLAGS,
    )
    assert parsed_explicit == frozenset(
        {
            "--model",
            "--html",
            "--bucket-schedule",
            "--segment-layers",
            "--explain",
        }
    )


def _assert_report_vmem_tick_series_reconciles_kv_split() -> None:
    """Verify L2 `_compute_vmem_tick_bars` reconciles `kv_split` via `with_layout`."""
    css_text = assets.load_report_css()
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    target = regimes._EvalTarget(profile=profile, chip_spec=chip_spec)
    mismatched_kv_split = 8
    preserved_kv_split = 4
    tp_two = 2
    ep_two = 2
    dcp_one = 1

    sweep_tp2 = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(tp=tp_two, ep=ep_two, dcp=dcp_one),
    )
    ref_tp2 = advisor_report_mod.find_reference_regime(sweep_tp2.regimes)
    assert ref_tp2 is not None
    mismatched_wl_tp2 = advisor_specs.workload_spec_from_serialized(
        {**ref_tp2.workload, "kv_split": mismatched_kv_split}
    )
    bars_tp2 = list(
        regimes._compute_vmem_tick_bars(
            target,
            mismatched_wl_tp2,
            sweep_tp2.parallelism,
            sweep_tp2.vmem_reference_scope,
            None,
        )
    )
    assert len(bars_tp2) == len(advisor_report_mod.VMEM_TOKEN_TICKS)
    assert bars_tp2 == _vmem_tick_series(sweep_tp2)
    mismatched_tp2 = dataclasses.replace(
        sweep_tp2,
        regimes=(
            dataclasses.replace(
                ref_tp2,
                workload={**ref_tp2.workload, "kv_split": mismatched_kv_split},
            ),
        ),
    )
    _assert_zero_js_and_valid_svgs(
        advisor.render_advisor_html(mismatched_tp2), css_text
    )

    sweep_dcp4 = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            tp=CALIBRATED_TP_8, ep=CALIBRATED_TP_8, dcp=CALIBRATED_DCP_4
        ),
    )
    ref_dcp4 = advisor_report_mod.find_reference_regime(sweep_dcp4.regimes)
    assert ref_dcp4 is not None
    mismatched_wl_dcp4 = advisor_specs.workload_spec_from_serialized(
        {**ref_dcp4.workload, "kv_split": mismatched_kv_split}
    )
    expected_wl_dcp4 = advisor_specs.workload_spec_from_serialized(
        {**ref_dcp4.workload, "kv_split": CALIBRATED_DCP_4}
    )
    bars_dcp4 = list(
        regimes._compute_vmem_tick_bars(
            target,
            mismatched_wl_dcp4,
            sweep_dcp4.parallelism,
            sweep_dcp4.vmem_reference_scope,
            None,
        )
    )
    expected_bars_dcp4 = list(
        regimes._compute_vmem_tick_bars(
            target,
            expected_wl_dcp4,
            sweep_dcp4.parallelism,
            sweep_dcp4.vmem_reference_scope,
            None,
        )
    )
    assert len(bars_dcp4) == len(advisor_report_mod.VMEM_TOKEN_TICKS)
    assert bars_dcp4 == expected_bars_dcp4
    mismatched_dcp4 = dataclasses.replace(
        sweep_dcp4,
        regimes=(
            dataclasses.replace(
                ref_dcp4,
                workload={**ref_dcp4.workload, "kv_split": mismatched_kv_split},
            ),
        ),
    )
    _assert_zero_js_and_valid_svgs(
        advisor.render_advisor_html(mismatched_dcp4), css_text
    )

    sweep_tp8_explicit = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            tp=CALIBRATED_TP_8,
            ep=CALIBRATED_TP_8,
            dcp=dcp_one,
            base_workload=advisor.WorkloadSpec(kv_split=preserved_kv_split),
        ),
    )
    bars_tp8_explicit = _vmem_tick_series(sweep_tp8_explicit)
    assert len(bars_tp8_explicit) == len(advisor_report_mod.VMEM_TOKEN_TICKS)


def test_cli_output_exclusivity_and_vmem_tick_layout_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI output exclusivity and `_vmem_tick_series` reconciliation."""
    _assert_cli_output_exclusivity_and_explicit_flags(tmp_path, monkeypatch, capsys)
    _assert_report_vmem_tick_series_reconciles_kv_split()


def test_bucket_schedule_splits_and_context_boundaries_no_coalesce() -> None:
    """Verify bucket coalescing splits on vmem splits, pool overflow, and context."""
    base_sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    base_entry = next(entry for entry in base_sweep.regimes if entry.hbm_fits)
    chunk_tokens = 256
    window_tokens = 2048
    split_one = 1
    split_three = 3
    tok_16 = 16
    tok_32 = 32
    tok_64 = 64
    ctx_4k = 4096
    ctx_32k = 32768
    ctx_64k = 65536

    split_1_row = dataclasses.replace(
        base_entry,
        active_tokens=chunk_tokens,
        effective_context=ctx_4k,
        num_vmem_splits=split_one,
        hbm_fits=True,
        hbm_pool_overflow=False,
        recommended_scope="whole_step",
        verdict="megakernel_likely",
    )
    split_3_row = dataclasses.replace(
        base_entry,
        active_tokens=window_tokens,
        effective_context=window_tokens,
        num_vmem_splits=split_three,
        hbm_fits=True,
        hbm_pool_overflow=False,
        recommended_scope="whole_step",
        verdict="megakernel_likely",
    )
    splits_sched = advisor.build_bucket_schedule(
        dataclasses.replace(base_sweep, regimes=(split_1_row, split_3_row))
    )
    assert [
        (bucket.min_active_tokens, bucket.max_active_tokens, bucket.num_vmem_splits)
        for bucket in splits_sched.buckets
    ] == [
        (chunk_tokens, chunk_tokens, split_one),
        (window_tokens, window_tokens, split_three),
    ]

    no_ovf_row = dataclasses.replace(
        base_entry,
        active_tokens=tok_16,
        effective_context=ctx_4k,
        num_vmem_splits=split_one,
        hbm_fits=True,
        hbm_pool_overflow=False,
        recommended_scope="whole_step",
        verdict="megakernel_likely",
    )
    ovf_row = dataclasses.replace(
        base_entry,
        active_tokens=tok_32,
        effective_context=ctx_4k,
        num_vmem_splits=split_one,
        hbm_fits=True,
        hbm_pool_overflow=True,
        recommended_scope="whole_step",
        verdict="megakernel_likely",
    )
    ovf_sched = advisor.build_bucket_schedule(
        dataclasses.replace(base_sweep, regimes=(no_ovf_row, ovf_row))
    )
    assert [
        (bucket.min_active_tokens, bucket.max_active_tokens, bucket.hbm_pool_overflow)
        for bucket in ovf_sched.buckets
    ] == [(tok_16, tok_16, False), (tok_32, tok_32, True)]

    multi_ctx_entries = (
        dataclasses.replace(
            base_entry,
            active_tokens=tok_16,
            effective_context=ctx_4k,
            recommended_scope="whole_step",
            verdict="megakernel_likely",
            hbm_fits=True,
            hbm_pool_overflow=False,
            num_vmem_splits=split_one,
        ),
        dataclasses.replace(
            base_entry,
            active_tokens=tok_16,
            effective_context=ctx_32k,
            recommended_scope="per_op",
            verdict="separate_likely",
            hbm_fits=True,
            hbm_pool_overflow=False,
            num_vmem_splits=split_one,
        ),
        dataclasses.replace(
            base_entry,
            active_tokens=tok_32,
            effective_context=ctx_32k,
            recommended_scope="per_op",
            verdict="separate_likely",
            hbm_fits=True,
            hbm_pool_overflow=False,
            num_vmem_splits=split_one,
        ),
        dataclasses.replace(
            base_entry,
            active_tokens=tok_32,
            effective_context=ctx_64k,
            recommended_scope="whole_step",
            verdict="megakernel_likely",
            hbm_fits=True,
            hbm_pool_overflow=False,
            num_vmem_splits=split_one,
        ),
        dataclasses.replace(
            base_entry,
            active_tokens=tok_64,
            effective_context=ctx_64k,
            recommended_scope="whole_step",
            verdict="megakernel_likely",
            hbm_fits=True,
            hbm_pool_overflow=False,
            num_vmem_splits=split_one,
        ),
    )
    multi_ctx_sched = advisor.build_bucket_schedule(
        dataclasses.replace(base_sweep, regimes=multi_ctx_entries)
    )
    for prev_bucket, cur_bucket in itertools.pairwise(multi_ctx_sched.buckets):
        assert not (
            cur_bucket.min_active_tokens <= prev_bucket.max_active_tokens
            and prev_bucket.min_active_tokens < prev_bucket.max_active_tokens
        )
        if cur_bucket.min_active_tokens == prev_bucket.max_active_tokens:
            assert cur_bucket.effective_context != prev_bucket.effective_context


def test_vmem_tick_series_uses_sweep_recommended_moe_mode() -> None:
    """Verify Chart 1 tick series honors the sweep reference `recommended_moe_mode`."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    dp_32 = 32
    ep_32 = 32
    sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            deployment_preset=False, tp=1, dp=dp_32, ep=ep_32
        ),
    )
    ref_entry = advisor_report_mod.find_reference_regime(sweep.regimes)
    assert ref_entry is not None
    assert ref_entry.recommended_moe_mode == "grouped_on_chip"
    bars = _vmem_tick_series(sweep)
    assert bars[0].raw_max_vmem_tokens == sweep.max_vmem_tokens


def test_pp8_decision_gain_cell_prefixes_e2e() -> None:
    """Verify Decision Table gain cells qualify PP>1 pipeline gains with `E2E`."""
    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    html_doc = advisor.render_advisor_html(sweep)
    pp8_chunked_row = html_doc.split(
        "<strong>Chunked Prefill (B=1, T=256)</strong>", 1
    )[1].split('<tr class="ledger-row">', 1)[0]
    assert "E2E physics:" in pp8_chunked_row
    assert "E2E dispatch:" in pp8_chunked_row
    pp1_decode_row = html_doc.split("<strong>Decode Small (B=4, T=1, 4K)</strong>", 1)[
        1
    ].split('<tr class="ledger-row">', 1)[0]
    assert "physics:" in pp1_decode_row
    assert "E2E physics:" not in pp1_decode_row
    assert "E2E dispatch:" not in pp1_decode_row


def test_scope_ui_status_branches() -> None:
    """Verify `scope_ui_status` precedence across invalid, infeasible, and overflow."""
    assert (
        advisor_specs.scope_ui_status(
            feasible=False,
            verdict="invalid_config(tp)",
            hbm_fits=False,
            hbm_pool_overflow=True,
            max_vmem_tokens=0,
        )
        == "invalid_config"
    )
    assert (
        advisor_specs.scope_ui_status(
            feasible=False,
            verdict="separate_likely",
            hbm_fits=False,
            hbm_pool_overflow=True,
            max_vmem_tokens=0,
        )
        == "infeasible"
    )
    assert (
        advisor_specs.scope_ui_status(
            feasible=True,
            verdict="separate_likely",
            hbm_fits=False,
            max_vmem_tokens=16,
        )
        == "overflow"
    )
    assert (
        advisor_specs.scope_ui_status(
            feasible=True,
            verdict="megakernel_likely",
            hbm_fits=True,
            hbm_pool_overflow=True,
            max_vmem_tokens=16,
        )
        == "overflow"
    )
    assert (
        advisor_specs.scope_ui_status(
            feasible=True,
            verdict="separate_likely",
            hbm_fits=True,
            max_vmem_tokens=0,
        )
        == "overflow"
    )
    assert (
        advisor_specs.scope_ui_status(
            feasible=True,
            verdict="separate_likely",
            hbm_fits=True,
            max_vmem_tokens=None,
        )
        == "ok"
    )
    assert (
        advisor_specs.scope_ui_status(
            feasible=True,
            verdict="megakernel_likely",
            hbm_fits=True,
            max_vmem_tokens=64,
        )
        == "ok"
    )


def test_layer_group_search_html_surfaces_moe_mode_and_pp_e2e() -> None:
    """Verify Section 7 surfaces MoE Mode and `(E2E pipeline times)` on PP>1."""
    kimi_sweep = advisor.advise_regimes("kimi-k3", "tpu7x")
    assert kimi_sweep.layer_group_search is not None
    kimi_html = advisor.render_advisor_html(kimi_sweep)
    kimi_section = kimi_html.split("7. Layer-Group Partition Search", 1)[1]
    assert "<th>MoE Mode</th>" in kimi_section
    assert (
        f"<td><code>{kimi_sweep.layer_group_search.candidates[0].moe_mode}</code></td>"
        in kimi_section
    )
    assert "(E2E pipeline times)" not in kimi_section

    pp8_deg = 8
    pp8_sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(tp=1, ep=1, pp=pp8_deg),
    )
    assert pp8_sweep.layer_group_search is not None
    pp8_html = advisor.render_advisor_html(pp8_sweep)
    pp8_section = pp8_html.split("7. Layer-Group Partition Search", 1)[1]
    assert "<th>MoE Mode</th>" in pp8_section
    assert "(E2E pipeline times)" in pp8_section
    assert "<code>per_op</code> (E2E pipeline times)" in pp8_section


def test_vmem_tick_series_matches_grouped_moe_when_per_op_wins() -> None:
    """Verify Chart 1 tick series matches grouped VMEM even when per_op wins."""
    profile = advisor.resolve_model_profile("kimi-k3")
    chip_spec = advisor.resolve_chip_spec("v6e")
    sweep = advisor.advise_regimes("kimi-k3", chip_spec)
    ref_entry = advisor_report_mod.find_reference_regime(sweep.regimes)
    assert ref_entry is not None
    assert ref_entry.recommended_moe_mode == "grouped_in_hbm"
    bars = _vmem_tick_series(sweep)
    grouped_raw_max = 775
    assert sweep.max_vmem_tokens == grouped_raw_max
    assert bars[0].raw_max_vmem_tokens == grouped_raw_max

    row_cap = 750
    capped_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(max_rows_per_call=row_cap),
        ),
    )
    capped_html = advisor.render_advisor_html(capped_sweep)
    assert f", row cap &lt; {grouped_raw_max} scratchpad" in capped_html

    budget_mib = 60.0
    budget_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(vmem_budget_mib=budget_mib),
        ),
    )
    budget_bars = _vmem_tick_series(budget_sweep)
    t256_tok = 256
    t256_idx = advisor_report_mod.VMEM_TOKEN_TICKS.index(t256_tok)
    expected_t256_static_mib = 26.0
    assert budget_bars[0].raw_max_vmem_tokens == budget_sweep.max_vmem_tokens
    assert budget_bars[t256_idx].static_mib == pytest.approx(expected_t256_static_mib)


def test_facts_card_ignores_caller_workloadspec_overrides_for_calibrated_badge() -> (
    None
):
    """Verify caller WorkloadSpec overrides keep the uncalibrated badge."""
    per_op_step_us = 5000.0
    sweep = advisor.advise_regimes(
        "qwen3.5-397b",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(per_op_step_us=per_op_step_us),
        ),
    )
    html_doc = advisor.render_advisor_html(sweep)
    assert "UNCALIBRATED PRIORS" in html_doc
    assert "CALIBRATED TRACE" not in html_doc


def test_single_scope_band_svg_domain_uses_step_bound_not_strict_floor() -> None:
    """Verify Chart 4 domain starts from step_bound_us rather than strict floor."""
    batch_16 = 16
    ctx_4k = 4096
    tp_8 = 8
    ep_8 = 8
    half_factor = 0.5
    max_left_offset_px = 120.0
    rep = advisor.advise(
        "qwen3.5-397b",
        advisor.WorkloadSpec(
            phase="decode",
            batch=batch_16,
            context=ctx_4k,
            tp=tp_8,
            ep=ep_8,
        ),
        "tpu7x",
    )
    html_doc = advisor.render_advisor_html(rep)
    svgs = [s for s in SVG_BLOCK_RE.findall(html_doc) if "Scope Step Latency" in s]
    assert len(svgs) == 1
    svg = svgs[0]
    min_bound = min(s.step_bound_us for s in rep.scopes if s.feasible)
    strict_min = min(s.step_floor_strict_us for s in rep.scopes if s.feasible)
    assert strict_min < min_bound * half_factor
    elements = _parse_strict_svg(svg)
    grid_xs = [
        float(node.attrib["x1"])
        for node in elements
        if node.tag == "line" and node.attrib.get("stroke-dasharray") == "3,3"
    ]
    assert grid_xs
    whisker_floors = [
        float(node.attrib["data-floor"])
        for node in elements
        if node.tag == "line" and "data-floor" in node.attrib
    ]
    assert whisker_floors
    # With domain starting at 0.75 * min_bound (not 0.75 * strict_min), the
    # tightest feasible bar sits well inside the left quarter of the plot.
    circle_xs = [float(node.attrib["cx"]) for node in elements if node.tag == "circle"]
    x_start = min(grid_xs)
    assert min(circle_xs) - x_start < max_left_offset_px


def test_bucket_schedule_emits_hbm_pool_overflow_in_json(tmp_path: Path) -> None:
    """Verify bucket schedules preserve and serialize `hbm_pool_overflow`."""
    decode_overflow_tokens = 150
    verify_overflow_tokens = 600
    sweep = advisor.advise_regimes("qwen3.5-397b", "tpu7x")
    eligible_rows = [
        entry
        for entry in sweep.regimes
        if entry.hbm_fits
        and not entry.verdict.startswith("invalid_config(")
        and entry.max_vmem_tokens > 0
    ]
    rows_by_key: dict[tuple[str, str, int], list[advisor_specs.RegimeEntry]] = {}
    for row in eligible_rows:
        rows_by_key.setdefault((row.phase, row.layout, row.active_tokens), []).append(
            row
        )

    schedule = advisor.build_bucket_schedule(sweep)
    out_path = tmp_path / "buckets.json"
    advisor.write_bucket_schedule(sweep, out_path)
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    json_buckets = payload["buckets"]
    assert len(json_buckets) == len(schedule.buckets)

    for bucket, json_bucket in zip(schedule.buckets, json_buckets, strict=True):
        matching_rows = [
            row
            for tok in range(bucket.min_active_tokens, bucket.max_active_tokens + 1)
            for row in rows_by_key.get((bucket.phase, bucket.layout, tok), [])
            if row.effective_context <= bucket.effective_context
        ]
        assert matching_rows
        expected_overflow_flags = {row.hbm_pool_overflow for row in matching_rows}
        assert len(expected_overflow_flags) == 1
        expected_overflow = next(iter(expected_overflow_flags))
        assert bucket.hbm_pool_overflow is expected_overflow
        assert json_bucket["hbm_pool_overflow"] is expected_overflow

    overflow_buckets = [b for b in json_buckets if b["hbm_pool_overflow"] is True]
    non_overflow_buckets = [b for b in json_buckets if b["hbm_pool_overflow"] is False]
    assert overflow_buckets
    assert non_overflow_buckets
    overflow_keys = {
        (b["phase"], b["min_active_tokens"], b["max_active_tokens"])
        for b in overflow_buckets
    }
    assert ("decode", decode_overflow_tokens, decode_overflow_tokens) in overflow_keys
    assert ("verify", verify_overflow_tokens, verify_overflow_tokens) in overflow_keys


# --- Phase 3 Functional Tests ---

ROW_CAP_32 = 32
ROW_CAP_KIMI = 750
RAW_MAX_KIMI_V6E = 775
TP_2 = 2
TP_64 = 64
BUDGET_60 = 60.0
BUDGET_62 = 62.0
BUDGET_40 = 40.0
BUDGET_2 = 2.0
EXP_T256_MIB = 26.0
T_128, T_256, T_512 = 128, 256, 512
SPLIT_1 = 1
B16, TP8, TP32, DCP4, PP8, MB4 = 16, 8, 32, 4, 8, 4
KV_PAGE_16 = 16
BYTES_2G = 2_000_000_000
LAYERS_8, CED_4, W_BPT = 8, 4, 1024.0
QWEN = "qwen3.5-397b"
KIMI = "kimi-k3"


def _sw(
    model: str | advisor.ModelProfile,
    chip: str | advisor.ChipSpec = "tpu7x",
    *,
    measurements: dict[str, object] | None = None,
    **opts: object,
) -> advisor.RegimeSweepReport:
    """Compute a regime sweep with concise `RegimeSweepOptions`."""
    opt_obj = advisor.RegimeSweepOptions(**opts) if opts else None
    return advisor.advise_regimes(
        model, chip, options=opt_obj, measurements=measurements
    )


def _adv(
    model: str | advisor.ModelProfile,
    chip: str | advisor.ChipSpec = "tpu7x",
    *,
    measurements: dict[str, object] | None = None,
    **wl_kwargs: object,
) -> advisor.AdvisorReport:
    """Compute a single `AdvisorReport` with concise `WorkloadSpec`."""
    return advisor.advise(
        model, advisor.WorkloadSpec(**wl_kwargs), chip, measurements=measurements
    )


def _html(rep: advisor.AdvisorReport | advisor.RegimeSweepReport) -> str:
    """Render an advisor report or sweep to HTML."""
    return advisor.render_advisor_html(rep)


def _wl(**kw: object) -> advisor.WorkloadSpec:
    """Build a `WorkloadSpec` concisely."""
    return advisor.WorkloadSpec(**kw)


def _rep[ReportT](obj: ReportT, **kw: object) -> ReportT:
    """Return `dataclasses.replace(obj, **kw)` concisely."""
    return dataclasses.replace(obj, **kw)


@pytest.fixture(scope="module")
def css_text() -> str:
    """Return the embedded report stylesheet text once per module."""
    return assets.load_report_css()


@pytest.fixture(scope="module")
def sweep_cache() -> dict[tuple[str, str], advisor.RegimeSweepReport]:
    """Memoize `(model_slug, chip_name)` regime sweeps across tests."""
    return {}


def _cached_sweep(
    cache: dict[tuple[str, str], advisor.RegimeSweepReport],
    slug: str,
    chip: str = "tpu7x",
) -> advisor.RegimeSweepReport:
    """Fetch or compute one cached regime sweep."""
    if (slug, chip) not in cache:
        cache[(slug, chip)] = _sw(slug, chip)
    return cache[(slug, chip)]


@pytest.fixture(scope="module")
def qwen_sweep(
    sweep_cache: dict[tuple[str, str], advisor.RegimeSweepReport],
) -> advisor.RegimeSweepReport:
    """Return cached default `qwen3.5-397b` on `tpu7x` sweep."""
    return _cached_sweep(sweep_cache, QWEN)


@pytest.fixture(scope="module")
def kimi_sweep(
    sweep_cache: dict[tuple[str, str], advisor.RegimeSweepReport],
) -> advisor.RegimeSweepReport:
    """Return cached default `kimi-k3` on `tpu7x` sweep."""
    return _cached_sweep(sweep_cache, KIMI)


@pytest.fixture(scope="module")
def qwen_html(qwen_sweep: advisor.RegimeSweepReport) -> str:
    """Return rendered HTML for the default `qwen3.5-397b` sweep."""
    return _html(qwen_sweep)


@pytest.fixture(scope="module")
def qwen_single() -> advisor.AdvisorReport:
    """Return single-workload decode B=16 report for `qwen3.5-397b`."""
    return _adv(QWEN, phase="decode", batch=B16, tp=TP8, ep=TP8)


def test_report_render_runs_zero_evaluate_scopes(
    monkeypatch: pytest.MonkeyPatch,
    qwen_sweep: advisor.RegimeSweepReport,
    kimi_sweep: advisor.RegimeSweepReport,
    css_text: str,
) -> None:
    """Verify report HTML rendering imports zero L1 symbols and runs zero physics."""
    tree = ast.parse(Path(advisor_report_mod.__file__).read_text(encoding="utf-8"))
    assert [
        n.module
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module in ("roofline", "vmem")
    ] == []

    def _forbid(*_args: object, **_kwargs: object) -> object:
        """Fail if report rendering calls L1 functions."""
        msg = "report.py must not call L1 roofline/vmem functions during rendering"
        raise AssertionError(msg)

    for target_mod, attr in (
        (roofline, "evaluate_scopes"),
        (verdict, "evaluate_scopes"),
        (regimes, "evaluate_scopes"),
        (regimes, "advise_regimes"),
        (vmem, "compute_per_token_vmem_bytes"),
        (vmem, "effective_moe_mode_for_scope"),
        (vmem, "resolve_effective_mesh"),
        (vmem, "effective_host_table_hbm_resident"),
    ):
        monkeypatch.setattr(target_mod, attr, _forbid)

    assert_zero_js_and_valid_svgs(_html(qwen_sweep), css_text)
    assert_zero_js_and_valid_svgs(_html(kimi_sweep), css_text)


def test_advise_regimes_reconciles_vmem_tick_bars_kv_split(
    qwen_sweep: advisor.RegimeSweepReport,
) -> None:
    """Verify `advise_regimes` precomputes reconciled `vmem_tick_bars` across splits."""
    mismatch = _sw(QWEN, dcp=DCP4, base_workload=_wl(kv_split=TP_2))
    reconciled = _sw(QWEN, dcp=DCP4, base_workload=_wl(kv_split=DCP4))
    assert len(mismatch.vmem_tick_bars) == len(advisor_report_mod.VMEM_TOKEN_TICKS)
    assert mismatch.vmem_tick_bars == reconciled.vmem_tick_bars
    assert mismatch.vmem_tick_bars[0].raw_max_vmem_tokens == mismatch.max_vmem_tokens
    tp2_bars = _sw(QWEN, tp=TP_2, ep=TP_2, dcp=SPLIT_1).vmem_tick_bars
    assert len(tp2_bars) == len(advisor_report_mod.VMEM_TOKEN_TICKS)
    assert (
        qwen_sweep.vmem_tick_bars[0].raw_max_vmem_tokens == qwen_sweep.max_vmem_tokens
    )


def test_vmem_ticks_execution_overrides_moe_and_dot_plot(css_text: str) -> None:
    """Verify VMEM ticks, MoE modes, layer-group row cap, and Chart 2 SVGs."""
    ovr_prof, chip_spec, ced_par, _, _ = build_override_sweep_pair("vmem-tick-ovr")
    ced_hbm_sw = advisor.advise_regimes(
        ovr_prof, chip_spec, options=advisor.RegimeSweepOptions(layout=ced_par)
    )
    tomb_sw = advisor.advise_regimes(
        ovr_prof,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            layout=dataclasses.replace(ced_par, host_table_hbm_overrides=())
        ),
    )
    assert len(ced_hbm_sw.vmem_tick_bars) == len(advisor_report_mod.VMEM_TOKEN_TICKS)
    assert len(tomb_sw.vmem_tick_bars) == len(advisor_report_mod.VMEM_TOKEN_TICKS)
    assert ced_hbm_sw.vmem_reference_scope == "whole_step"
    assert ced_hbm_sw.host_table_residency == (("engram_l1", True),)
    assert tomb_sw.vmem_reference_scope == "layer_group"
    assert tomb_sw.host_table_residency == (("engram_l1", False),)

    dp32 = _sw(QWEN, chip_spec, deployment_preset=False, tp=1, dp=TP32, ep=TP32)
    ref_e = advisor_specs.find_reference_regime(dp32.regimes)
    assert ref_e is not None
    assert ref_e.recommended_moe_mode == "grouped_on_chip"
    assert _vmem_tick_series(dp32)[0].raw_max_vmem_tokens == dp32.max_vmem_tokens

    v6e, kimi_prof = (
        advisor.resolve_chip_spec("v6e"),
        advisor.resolve_model_profile(KIMI),
    )
    kimi_v6e = _sw(kimi_prof, v6e)
    ref_v6e = advisor_specs.find_reference_regime(kimi_v6e.regimes)
    assert ref_v6e is not None
    assert ref_v6e.recommended_moe_mode == "grouped_in_hbm"
    assert kimi_v6e.max_vmem_tokens == RAW_MAX_KIMI_V6E
    assert kimi_v6e.vmem_tick_bars[0].raw_max_vmem_tokens == RAW_MAX_KIMI_V6E
    assert f", row cap &lt; {RAW_MAX_KIMI_V6E} scratchpad" in _html(
        _sw(kimi_prof, v6e, base_workload=_wl(max_rows_per_call=ROW_CAP_KIMI))
    )
    b60 = _sw(kimi_prof, v6e, base_workload=_wl(vmem_budget_mib=BUDGET_60))
    assert b60.vmem_tick_bars[
        advisor_report_mod.VMEM_TOKEN_TICKS.index(T_256)
    ].static_mib == pytest.approx(EXP_T256_MIB)

    lg_prof = build_host_table_profile(
        "lg-rowcap", host_tables=(build_engram_host_table(shard_axis="tp"),)
    )
    lg_uncapped = _sw(lg_prof, chip_spec, tp=TP8, dp=1)
    lg_cap = _sw(
        lg_prof,
        chip_spec,
        tp=TP8,
        dp=1,
        base_workload=_wl(max_rows_per_call=ROW_CAP_32),
    )
    assert lg_cap.vmem_reference_scope == "layer_group"
    assert lg_cap.max_vmem_tokens <= ROW_CAP_32
    assert lg_uncapped.max_vmem_tokens > lg_cap.max_vmem_tokens
    lg_html = _html(lg_cap)
    assert_zero_js_and_valid_svgs(lg_html, css_text)
    svgs = SVG_BLOCK_RE.findall(lg_html)
    assert f"row cap &lt; {lg_uncapped.max_vmem_tokens} scratchpad" in svgs[0]
    assert 'fill="#F59E0B"' in svgs[0]
    assert "layer_group scratchpad ceiling" in svgs[1]
    assert f'stroke="{advisor_report_mod.SCOPE_MARKS["layer_group"][0]}"' in svgs[1]


def test_vmem_tick_bar_boundary_keeps_adaptive_static() -> None:
    """Verify VMEM tick bar at tok == max_vmem_tokens keeps adaptive static VMEM."""
    boundary_prof = make_profile(
        "vmem-tick-boundary",
        num_layers=2,
        num_moe_layers=0,
        hidden_size=65536,
        num_attention_heads=512,
        num_kv_heads=64,
        head_dim=512,
        intermediate_size=131072,
    )
    budget_mib = 17.0
    sw = _sw(
        boundary_prof,
        deployment_preset=False,
        tp=1,
        ep=1,
        base_workload=_wl(vmem_budget_mib=budget_mib),
    )
    t4_bar = sw.vmem_tick_bars[0]
    t8_bar = sw.vmem_tick_bars[1]
    assert (
        t4_bar.token_count
        == t4_bar.raw_max_vmem_tokens
        == advisor_report_mod.VMEM_TOKEN_TICKS[0]
    )
    tick_wl = _wl(
        vmem_budget_mib=budget_mib,
        batch=t4_bar.token_count,
        tp=1,
        ep=1,
        dp=1,
        pp=1,
        dcp=1,
        pcp=1,
        context=0,
        spec_tokens=0,
    )
    ref_est = verdict.find_scope_estimate(
        advisor.evaluate_scopes(
            boundary_prof, tick_wl, advisor.resolve_chip_spec("tpu7x")
        ),
        sw.vmem_reference_scope,
    )
    assert ref_est.vmem_min_static_mib is not None
    assert ref_est.vmem_static_mib > ref_est.vmem_min_static_mib
    assert ref_est.selected_dense_slots > tick_wl.dma_buffers
    assert t4_bar.static_mib == pytest.approx(ref_est.vmem_static_mib)
    assert t4_bar.dense_slots == ref_est.selected_dense_slots
    assert t8_bar.static_mib == pytest.approx(ref_est.vmem_min_static_mib)
    assert t8_bar.dense_slots == tick_wl.dma_buffers


def test_facts_ledger_pcie_host_tables_page_size_and_malformed_exec(
    css_text: str,
) -> None:
    """Verify Phase-3 host tables, PCIe badges, `kv_page_size`, and exec validation."""
    heavy = build_engram_host_table(
        name="pcie_engram", table_bytes_total=BYTES_2G, hbm_resident=False
    )
    prof = build_host_table_profile(
        "pcie-p3",
        num_layers=LAYERS_8,
        ced_boundary=CED_4,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=T_128,
            window_bytes_per_token=W_BPT,
            select_tokens=T_512,
        ),
        host_tables=(heavy,),
    )
    prep = _adv(
        prof,
        phase="decode",
        batch=B16,
        tp=TP8,
        ep=1,
        dp=1,
        execution="ced",
        host_table_hbm_overrides=(("pcie_engram", True),),
    )
    rh = _html(_rep(prep, binding_unit="pcie"))
    assert_zero_js_and_valid_svgs(rh, css_text)
    for tok in (
        "badge-bind-pcie",
        "pcie (PCIe H2D)",
        "Execution: <code>ced</code>",
        "pcie_engram=hbm",
    ):
        assert tok in rh

    tq_prof = build_tp_flip_profiles()[1]
    tqc = _adv(
        tq_prof, phase="decode", batch=B16, tp=TP8, ep=TP8, kv_page_size=KV_PAGE_16
    )
    assert tqc.to_dict()["kv_page_size"] == KV_PAGE_16
    assert f"{KV_PAGE_16} tokens" in _html(tqc)
    assert f"KV Cache Page Size: {KV_PAGE_16} tokens" in (
        advisor_text_format.format_advisor_summary(tqc)
    )
    assert (
        "kv_page_size"
        not in _adv(QWEN, phase="decode", batch=B16, tp=TP8, ep=TP8).to_dict()
    )

    with pytest.raises(errors.MegakernelConfigError, match="execution"):
        advisor_specs.workload_spec_from_mapping({"execution": "not_an_execution_mode"})


def test_report_extreme_edge_fixtures_and_closures(
    css_text: str,
    qwen_sweep: advisor.RegimeSweepReport,
    qwen_single: advisor.AdvisorReport,
) -> None:
    """Verify extreme edge sweeps, empty-regime ledger, SVG width, and phase grid."""
    all_oom = _rep(
        qwen_sweep,
        regimes=tuple(
            _rep(e, hbm_fits=False, recommended_scope="per_op")
            for e in qwen_sweep.regimes
        ),
    )
    all_inv = _sw(QWEN, tp=TP_64, ep=TP_64)
    tiny_v = _sw(QWEN, base_workload=_wl(vmem_budget_mib=BUDGET_2))
    for edge in (all_oom, all_inv, tiny_v):
        assert_zero_js_and_valid_svgs(_html(edge), css_text)
        assert isinstance(
            advisor.build_bucket_schedule(edge).to_dict()["buckets"], list
        )

    crossover_tok = 32
    assert crossover_tok in regimes.PHASE_TOKEN_GRID
    assert crossover_tok in regimes.PHASE_MIXED_TOKEN_GRID

    profile, chip_spec, _, _, tomb_sw = build_override_sweep_pair("empty-ledger-ovr")
    empty_tomb_sw = dataclasses.replace(
        tomb_sw,
        regimes=(),
        parallelism=dataclasses.replace(
            tomb_sw.parallelism,
            host_table_hbm_overrides=(("engram_l1", False),),
        ),
        base_host_table_hbm_overrides=(),
        host_table_residency=(("engram_l1", True),),
    )
    facts_html = _render_facts_ledger_card(empty_tomb_sw, profile, chip_spec)
    assert "engram_l1 (hbm" in facts_html
    assert "engram_l1 (cpu" not in facts_html

    ten_bar_sw = dataclasses.replace(
        qwen_sweep,
        vmem_tick_bars=qwen_sweep.vmem_tick_bars + qwen_sweep.vmem_tick_bars[:3],
    )
    svg_10 = _render_vmem_svg(ten_bar_sw)
    max_svg_viewbox_x = 960.0
    xs = [float(x) for x in re.findall(r'x="(-?[0-9.]+)"', svg_10)]
    assert xs
    assert max(xs) <= max_svg_viewbox_x

    dot_oom = _rep(
        qwen_sweep,
        regimes=(
            _rep(
                qwen_sweep.regimes[0],
                hbm_fits=True,
                max_vmem_tokens=0,
                hbm_pool_overflow=False,
                recommended_scope="whole_step",
                verdict="separate_likely",
            ),
        ),
    )
    assert "[Scratchpad OOM]" in advisor_report_mod.render_regime_dot_plot_svg(dot_oom)

    ktiny = _sw(KIMI, base_workload=_wl(vmem_budget_mib=BUDGET_2))
    assert_zero_js_and_valid_svgs(
        _html(_rep(ktiny, vmem_reference_moe_mode="")), css_text
    )
    assert _render_layer_group_search_card(None) == ""
    assert _binding_unit_html("") == "<code></code>"
    assert "pcie (PCIe H2D)" in _binding_unit_html("pcie")

    zeros = {
        "feasible": False,
        "step_bound_us": 0.0,
        "step_upper_us": 0.0,
        "step_achievable_us": 0.0,
        "step_floor_strict_us": 0.0,
    }
    ih = _html(
        _rep(
            qwen_single,
            layout="",
            verdict="infeasible",
            scopes=tuple(_rep(sc, **zeros) for sc in qwen_single.scopes),
        )
    )
    assert "INFEASIBLE" in ih
    assert "Layout:" not in ih
    assert assert_zero_js_and_valid_svgs(ih, css_text)

    pp_sw = _sw(QWEN, tp=1, ep=1, pp=PP8)
    mb_sw = _sw(QWEN, tp=TP8, ep=TP8, base_workload=_wl(microbatches=MB4))
    no_src = (
        _rep(pp_sw.prefill_parallelism, source="")
        if pp_sw.prefill_parallelism
        else None
    )
    mh = _html(
        _rep(
            pp_sw,
            regimes=(
                find_regime_by_label_prefix(pp_sw),
                find_regime_by_label_prefix(mb_sw, "Long Prefill"),
            ),
            prefill_parallelism=no_src,
        )
    )
    assert "<code>PP &gt; 1</code>" in mh
    assert "<code>microbatches &gt; 1</code>" in mh
    assert "(from )" not in mh

    tq_prof_cfg = build_tp_flip_profiles()[1]
    tq_empty = _rep(_sw(tq_prof_cfg), regimes=())
    assert (
        f"KV Cache Page Size: {advisor_text_format.TURBOQUANT_DEFAULT_PAGE_SIZE} tokens"
        in advisor_text_format.format_regime_table(tq_empty)
    )
    tq_16 = _sw(tq_prof_cfg, base_workload=_wl(kv_page_size=KV_PAGE_16))
    assert f"KV Cache Page Size: {KV_PAGE_16} tokens" in (
        advisor_text_format.format_regime_table(tq_16)
    )

    edge_prof, edge_chip, edge_par, _, _ = build_override_sweep_pair(
        "edge-override-pair"
    )
    hbm_ov = advisor.advise_regimes(
        edge_prof, edge_chip, options=advisor.RegimeSweepOptions(layout=edge_par)
    )
    tomb = advisor.advise_regimes(
        edge_prof,
        edge_chip,
        options=advisor.RegimeSweepOptions(
            layout=dataclasses.replace(edge_par, host_table_hbm_overrides=())
        ),
    )
    assert hbm_ov.vmem_reference_scope == "whole_step"
    assert tomb.vmem_reference_scope == "layer_group"
    th = _html(tomb)
    assert_zero_js_and_valid_svgs(th, css_text)
    assert "engram_l1 (cpu," in th
    assert "engram_l1 (hbm," in _html(hbm_ov)


def test_report_empty_regimes_and_vmem_override_badge(css_text: str) -> None:
    """Verify empty-regime ledger defaults, Chart 1 Fit badge, and export cleanup."""
    assert not hasattr(advisor_report_mod, "MOE_MODE_MAP")
    assert "build_bucket_schedule" not in advisor_report_mod.__all__
    assert "find_reference_regime" not in advisor_report_mod.__all__

    ht_prof = build_host_table_profile(
        "empty-default-residency",
        host_tables=(build_engram_host_table(name="engram_l1", hbm_resident=False),),
    )
    ht_chip = advisor.resolve_chip_spec("tpu7x")
    base_sw = _sw(ht_prof, ht_chip, deployment_preset=False, tp=TP8, ep=1)
    empty_default_sw = _rep(
        base_sw,
        regimes=(),
        parallelism=_rep(
            base_sw.parallelism, execution="full", host_table_hbm_overrides=()
        ),
        base_execution=None,
        base_host_table_hbm_overrides=None,
    )
    empty_html = _html(empty_default_sw)
    assert_zero_js_and_valid_svgs(empty_html, css_text)
    assert "No regime rows evaluated." in empty_html
    assert "engram_l1 (cpu" in empty_html

    ovr_sw = _sw(QWEN, "tpu7x", base_workload=_wl(vmem_budget_mib=BUDGET_62))
    ovr_html = _html(ovr_sw)
    assert_zero_js_and_valid_svgs(ovr_html, css_text)
    chart1_svg = SVG_BLOCK_RE.findall(ovr_html)[0]
    assert "Usable Scratchpad Ceiling: 62.0 MiB | Fit: 62.0 MiB" in chart1_svg
    fit_row = ovr_html.split("Scratchpad Fit Budget / Core", 1)[1].split("</tr>", 1)[0]
    assert "56.0 MiB" not in fit_row
    assert "override" in fit_row.lower()
    assert "above safe core fit" in fit_row

    below_sw = _sw(QWEN, "tpu7x", base_workload=_wl(vmem_budget_mib=BUDGET_40))
    below_html = _html(below_sw)
    assert_zero_js_and_valid_svgs(below_html, css_text)
    below_fit_row = below_html.split("Scratchpad Fit Budget / Core", 1)[1].split(
        "</tr>", 1
    )[0]
    assert "override" in below_fit_row.lower()
    assert "above safe core fit" not in below_fit_row


def test_chart1_vmem_bar_overflow_uses_single_pass_min_static(
    qwen_sweep: advisor.RegimeSweepReport,
    qwen_html: str,
    css_text: str,
) -> None:
    """Verify Chart 1 overflow bars use 1-pass min static floor, not 2-pass ring."""
    assert_zero_js_and_valid_svgs(qwen_html, css_text)
    t512_bar = next(b for b in qwen_sweep.vmem_tick_bars if b.token_count == T_512)
    assert t512_bar.token_count > t512_bar.raw_max_vmem_tokens
    assert qwen_sweep.vmem_min_static_mib is not None
    assert t512_bar.static_mib == pytest.approx(qwen_sweep.vmem_min_static_mib)
    assert t512_bar.dense_slots == qwen_sweep.dma_buffers
    assert t512_bar.expert_slots == qwen_sweep.dma_buffers
    chart1_svg = SVG_BLOCK_RE.findall(qwen_html)[0]
    assert "67.5M (2 passes)" in chart1_svg
    assert "85.5M" not in chart1_svg
    assert "Adaptive Weight Ring (2,2) &amp; Scratch = 7.00 MiB" in chart1_svg


def test_report_and_text_table_surface_per_row_ple_and_ced(
    monkeypatch: pytest.MonkeyPatch,
    css_text: str,
) -> None:
    """Verify Facts Ledger, Decision Table, text sweep, and glossary surface CED/PLE."""
    ple_tbl = build_engram_host_table(name="ple", hbm_resident=True)
    prof = build_host_table_profile(
        "ple-ced-surface-test",
        num_layers=LAYERS_8,
        ced_boundary=CED_4,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=T_128,
            window_bytes_per_token=W_BPT,
            select_tokens=T_512,
        ),
        host_tables=(ple_tbl,),
    )
    preset = models.DeploymentPreset(
        decode=models.ParallelLayout(tp=TP8, ep=TP8, dp=1),
        prefill=models.ParallelLayout(
            tp=1,
            ep=1,
            pp=PP8,
            execution="ced",
            host_table_hbm_overrides=(("ple", False),),
        ),
    )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType({**models.DEPLOYMENT_PRESETS, prof.name: preset}),
    )
    sw = _sw(prof, "tpu7x")
    html_out = _html(sw)
    assert_zero_js_and_valid_svgs(html_out, css_text)
    assert assert_table_column_parity(html_out)
    assert "ple (hbm, prefill=cpu, layers=" in html_out

    prefill_row = html_out.split("<strong>Long Prefill", 1)[1].split(
        '<tr class="ledger-row">', 1
    )[0]
    decode_row = html_out.split("<strong>Decode Med", 1)[1].split(
        '<tr class="ledger-row">', 1
    )[0]
    assert "execution=<code>ced</code>" in prefill_row
    assert "ple=cpu" in prefill_row
    assert "execution=<code>ced</code>" not in decode_row
    assert "ple=cpu" not in decode_row

    table_txt = advisor_text_format.format_regime_table(sw)
    assert "Overrides" in table_txt
    prefill_line = next(
        line
        for line in table_txt.splitlines()
        if line.startswith("Long Prefill") and "|" in line
    )
    decode_line = next(
        line
        for line in table_txt.splitlines()
        if line.startswith("Decode Med") and "|" in line
    )
    assert "execution=ced" in prefill_line
    assert "ple=cpu" in prefill_line
    assert "execution=ced" not in decode_line
    assert "ple=cpu" not in decode_line

    for term in (
        "TPOT",
        "T_max",
        "T_ridge",
        "AI",
        "H2D",
        "CED",
        "PLE",
        "TP",
        "DP",
        "EP",
        "PP",
        "DCP",
        "PCP",
    ):
        assert term in html_out
    wb_html = workbench.render_workbench_html(
        prof, advisor.resolve_chip_spec("tpu7x"), sw
    )
    assert "Time Per Output Token" in wb_html
    assert "Chunked Encoder-Decoder" in wb_html
    help_txt = cli.build_parser().format_help()
    assert "time per output token" in help_txt.lower()
    assert "chunked encoder-decoder" in help_txt.lower()

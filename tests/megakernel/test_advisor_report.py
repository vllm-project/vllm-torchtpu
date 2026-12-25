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
from pathlib import Path
from types import MappingProxyType

import pytest

from tests.megakernel.advisor_test_helpers import (
    SVG_BLOCK_RE,
    assert_no_same_y_text_overlap,
    assert_table_column_parity,
    assert_zero_js_and_valid_svgs,
    build_engram_host_table,
    build_host_table_profile,
    build_override_sweep_pair,
    build_tp_flip_profiles,
    find_regime_by_label_prefix,
    make_profile,
    make_sparse_spec,
    parse_strict_svg,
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
    DECISION_TABLE_COLS,
    _binding_unit_html,
    _render_facts_ledger_card,
    _render_layer_group_search_card,
    _render_vmem_svg,
    _vmem_tick_series,
)
from vllm_torchtpu.megakernel.core import errors

if typing.TYPE_CHECKING:
    from xml.etree.ElementTree import Element

WHISKER_RE = re.compile(r'<line\b[^>]*class="uncertainty-whisker"[^>]*>')
ATTR_RE = re.compile(r'([a-zA-Z0-9_-]+)="([^"]*)"')
BAR_LABEL_RE = re.compile(r"^([0-9.]+)M \((\d+)(?: pass|p cap)")
BAR_LABEL_Y_RE = re.compile(
    r'<text x="[0-9.]+" y="([0-9.]+)"[^>]*>[0-9.]+M \([0-9]+ pass'
)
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
STYLE_BLOCK_RE = re.compile(r"<style\b[^>]*>.*?</style>", re.DOTALL | re.IGNORECASE)
KPI_GRID_RE = re.compile(
    r'<div class="grid-kpi">(.*?)</div>\s*<div class="card section-card">',
    re.DOTALL,
)

MIN_BAR_LABELS = 3
TRACE_STEP_US = 8200.0
TRACE_PER_OP_US = 10000.0
MAX_LEFT_DEAD_FRAC = 0.20
MIN_UPPER_GRID_RATIO = 0.40
BADGE_FONT_PX = 11.0
ROW_CAP_32 = 32
ROW_CAP_KIMI = 750
RAW_MAX_KIMI_V6E = 775
POOL_CAP_45 = 0.45
TP_2 = 2
TP_64 = 64
SMALL_LAT_UPPER_US = 80.0
LARGE_BAND_US = 100_000.0
LARGE_BAND_RATIO = 1.15 / 2.5
VMEM_HALF_ULP = 0.05
MIN_REGIMES = 2
CTX_4K = 4096
CTX_8K = 8192
CTX_32K = 32768
CTX_64K = 65536
SMALL_VMEM_BYTES = 5 * 1024 * 1024
BUDGET_60 = 60.0
BUDGET_62 = 62.0
BUDGET_40 = 40.0
BUDGET_30 = 30.0
BUDGET_2 = 2.0
EXP_T256_MIB = 26.0
T_8, T_16, T_32, T_64, T_128 = 8, 16, 32, 64, 128
T_150, T_256, T_512, T_600, T_2048 = 150, 256, 512, 600, 2048
SPLIT_1, SPLIT_3, HALF_COV = 1, 3, 0.5
B16, TP8, TP16, TP32, DCP4, PP4, PP8, MB4 = 16, 8, 16, 32, 4, 4, 8, 4
PCT_SCALE, SLOW_US, FAST_US, TOL = 100.0, 900.0, 400.0, 1e-6
N_STRICT, N_PER_OP, N_BOUND, N_ACH, N_UPPER = 51e3, 55e3, 60e3, 65e3, 72e3
HALF_DOMAIN = 0.5
MAX_LEFT_PX = 120.0
KV_PAGE_16 = 16
BYTES_2G = 2_000_000_000
LAYERS_8, CED_4, W_BPT = 8, 4, 1024.0
SH_STRICT, SH_BOUND, SH_ACH = 40.0, 45.0, 60.0
GAP_P50, GAP_P90, TRACE_N = 1.2, 1.5, 40
P_COLL_US, P_GAP_US, OVR_PER_OP_US = 12.5, 2.25, 5000.0
TIGHT_CAP_400, NORM_CAP_200 = 400, 200
QWEN = "qwen3.5-397b"
KIMI = "kimi-k3"
EXP_QWEN_GAIN = "+34.3%"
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
def kimi_html(kimi_sweep: advisor.RegimeSweepReport) -> str:
    """Return rendered HTML for the default `kimi-k3` sweep."""
    return _html(kimi_sweep)


@pytest.fixture(scope="module")
def qwen_single() -> advisor.AdvisorReport:
    """Return single-workload decode B=16 report for `qwen3.5-397b`."""
    return _adv(QWEN, phase="decode", batch=B16, tp=TP8, ep=TP8)


def _strip_style(html_doc: str) -> str:
    """Strip `<style>` blocks so assertions check visible markup only."""
    return STYLE_BLOCK_RE.sub("", html_doc)


def _extract_kpi_grid(html_doc: str) -> str:
    """Return the top executive KPI grid fragment."""
    m = KPI_GRID_RE.search(html_doc)
    assert m is not None
    return m.group(1)


def _check_vmem_bar_nodes(nodes: list[Element], budget: float) -> tuple[int, str]:
    """Count Chart 1 bar labels, enforce 1-pass fit, and return ceiling text."""
    checked, cap_text = 0, ""
    for e in nodes:
        if e.tag != "text" or not e.text:
            continue
        if e.text.startswith("Usable Scratchpad Ceiling:"):
            cap_text = e.text
        if (m := BAR_LABEL_RE.match(e.text)) is not None:
            checked += 1
            if int(m.group(2)) == 1:
                assert float(m.group(1)) <= budget + VMEM_HALF_ULP + TOL
    return checked, cap_text


def _assert_bucket_invariants(
    bucket: advisor.BucketScheduleEntry,
    excluded: set[tuple[str, str, int, int]],
    prev: advisor.BucketScheduleEntry | None,
) -> None:
    """Assert single-bucket bounds, split invariants, and non-coalescence."""
    assert not bucket.verdict.startswith("invalid_config(")
    assert bucket.min_active_tokens <= bucket.max_active_tokens
    assert bucket.step_bound_us > 0.0
    assert bucket.max_vmem_tokens > 0
    assert bucket.num_vmem_splits >= 1
    if bucket.recommended_scope == "per_op":
        assert bucket.num_vmem_splits == 1
    elif bucket.max_active_tokens > bucket.max_vmem_tokens:
        assert bucket.num_vmem_splits >= math.ceil(
            bucket.max_active_tokens / bucket.max_vmem_tokens
        )
    for tok in (bucket.min_active_tokens, bucket.max_active_tokens):
        assert (
            bucket.phase,
            bucket.layout,
            tok,
            bucket.effective_context,
        ) not in excluded
    if prev is None:
        return
    if prev.max_active_tokens == bucket.min_active_tokens:
        assert prev.effective_context != bucket.effective_context
    else:
        assert prev.max_active_tokens < bucket.min_active_tokens
    cols = (
        "recommended_scope",
        "recommended_moe_mode",
        "verdict",
        "core_support",
        "core_ready_scope",
        "core_blockers",
        "step_floor_kind",
        "hbm_pool_overflow",
        "num_vmem_splits",
    )
    assert tuple(getattr(prev, f) for f in cols) != tuple(
        getattr(bucket, f) for f in cols
    )


def _decision_table_gains(sweep: advisor.RegimeSweepReport) -> dict[str, str]:
    """Extract `{regime_label: gain_pct_str}` from Decision Table HTML."""
    return {
        html.unescape(r["label"]): r["gain"]
        for r in DECISION_ROW_GAIN_RE.finditer(_html(sweep))
    }


def test_html_escaping_xss_and_badge_safety(
    qwen_single: advisor.AdvisorReport, qwen_sweep: advisor.RegimeSweepReport
) -> None:
    """Verify untrusted report strings escape XSS payloads cleanly."""
    xss = '<script>alert("xss")</script>"><img src=x onerror=alert(1)>'
    tm = typing.cast(
        "advisor_specs.ProvenanceMetric",
        {"value": xss, "unit": xss, "tag": xss, "source": xss, "band": [0.0, 1.0]},
    )
    fields = ("model", "chip", "rationale", "recommended_moe_mode", "confidence")
    fields2 = (*fields, "coverage", "ranking_metric", "binding_unit")
    tr = _rep(
        qwen_single,
        **dict.fromkeys(fields2, xss),
        verdict=f"invalid_config({xss})",
        core_support=typing.cast("advisor_specs.SupportStatus", xss),
        core_blockers=(xss,),
        core_ready_scope=typing.cast("advisor.FusionScope", xss),
        flags=(xss,),
        scopes=(_rep(qwen_single.scopes[0], reason=xss, binding_unit=xss),),
        metrics={**qwen_single.metrics, "custom_metric": tm},
        unresolved_assumptions=(
            dict.fromkeys(("name", "value", "unit", "affects", "how_to_settle"), xss)
            | {"band": [0, 1]},
        ),
    )
    te_kw = dict.fromkeys(("label", "layout", "rationale", "recommended_moe_mode"), xss)
    te = _rep(
        qwen_sweep.regimes[0],
        **te_kw,
        core_support=typing.cast("advisor_specs.SupportStatus", xss),
        core_blockers=(xss,),
        core_ready_scope=typing.cast("advisor.FusionScope", xss),
        flags=(xss,),
    )
    lg = qwen_sweep.layer_group_search
    dh = qwen_sweep.disagg_handoff
    mp = qwen_sweep.model_profile
    lit = typing.cast('typing.Literal["ASSUMED", "MEASURED"]', xss)
    tsw = _rep(
        qwen_sweep,
        model=xss,
        chip=xss,
        parallelism=_rep(qwen_sweep.parallelism, topology=xss),
        chip_sources={"vmem_usable_bytes": xss},
        model_sources={"config": xss},
        regimes=(te,),
        tailoring_guide=(xss,),
        layer_group_search=_rep(lg, note=xss, layout=xss) if lg else None,
        disagg_handoff=_rep(dh, dcn_provenance=lit) if dh else None,
        model_profile=_rep(mp, model_type=xss) if mp else None,
        submodule_labels={"decode": xss},
    )
    for out_h in (_html(tr), _html(tsw)):
        assert "<script" not in out_h.lower()
        assert "<img" not in out_h.lower()
        assert UNESCAPED_ONCLICK_RE.search(out_h) is None
        assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in out_h

    rsc = typing.cast("advisor.FusionScope", "a<b&c")
    rsup = typing.cast("advisor_specs.SupportStatus", "d<e&f")
    b1 = _html(
        _rep(
            qwen_single, scopes=(_rep(qwen_single.scopes[0], scope=rsc, support=rsup),)
        )
    )
    assert "badge-a&lt;b&amp;c" in b1
    assert "badge-d&lt;e&amp;f" in b1
    assert "&amp;lt;" not in b1
    b2 = _html(
        _rep(
            qwen_sweep,
            regimes=(
                _rep(te, recommended_scope=typing.cast("advisor.FusionScope", "g<h&i")),
            ),
        )
    )
    assert "badge-g&lt;h&amp;i" in b2
    assert "&amp;lt;" not in b2


def test_static_html_svg_structure_and_errors(
    tmp_path: Path,
    css_text: str,
    qwen_single: advisor.AdvisorReport,
    qwen_sweep: advisor.RegimeSweepReport,
    qwen_html: str,
) -> None:
    """Verify HTML/SVG structure, disk writes, empty sweeps, and fail-closed."""
    assert ".chart-svg" in css_text
    assert '[data-theme="auto"]' not in css_text
    assert not hasattr(assets, "load_asset")

    s_html = _html(qwen_single)
    assert_zero_js_and_valid_svgs(s_html, css_text)
    feasible = sum(1 for sc in qwen_single.scopes if sc.feasible)
    assert feasible < len(qwen_single.scopes)
    assert len(WHISKER_RE.findall(s_html)) == feasible
    assert "Infeasible:" in s_html
    body = _strip_style(s_html)
    assert css_text not in body
    for sc in ("per_op", "single_layer", "layer_group", "whole_step"):
        assert sc in body

    assert_zero_js_and_valid_svgs(_html(_rep(qwen_single, scopes=())), css_text)
    sh = _rep(
        qwen_single.scopes[0],
        step_floor_strict_us=SH_STRICT,
        step_bound_us=SH_BOUND,
        step_upper_us=SMALL_LAT_UPPER_US,
        step_achievable_us=SH_ACH,
    )
    assert_zero_js_and_valid_svgs(_html(_rep(qwen_single, scopes=(sh,))), css_text)
    assert (
        advisor.write_advisor_html(qwen_single, tmp_path / "s.html").read_text("utf-8")
        == s_html
    )

    assert_zero_js_and_valid_svgs(qwen_html, css_text)
    assert qwen_html.count('<tr class="ledger-row">') == len(qwen_sweep.regimes)
    assert qwen_html.count('<details class="prov-details">') == len(qwen_sweep.regimes)
    bar_ys = [float(m.group(1)) for m in BAR_LABEL_Y_RE.finditer(qwen_html)]
    assert len(bar_ys) >= MIN_BAR_LABELS
    assert bar_ys[0] > bar_ys[1] > bar_ys[2]

    empty_h = _html(_rep(qwen_sweep, regimes=()))
    assert_zero_js_and_valid_svgs(empty_h, css_text)
    assert "No regime rows evaluated" in empty_h
    no_src = _rep(advisor.resolve_chip_spec("tpu7x"), sources=None)
    assert _html(_sw(QWEN, no_src)).startswith("<!DOCTYPE html>")
    assert (
        advisor.write_advisor_html(qwen_sweep, tmp_path / "sub" / "w.html").read_text(
            "utf-8"
        )
        == qwen_html
    )

    bad_reg = (_rep(qwen_sweep.regimes[0], metrics={}), *qwen_sweep.regimes[1:])
    for bad, exc, pat in (
        (_rep(qwen_sweep, chip_spec=None), ValueError, "chip_spec"),
        (_rep(qwen_sweep, model_profile=None), ValueError, "model_profile"),
        (_rep(qwen_sweep, chip_spec=None, regimes=bad_reg), ValueError, "chip_spec"),
        (
            json.loads('"invalid"'),
            TypeError,
            "Expected AdvisorReport or AdvisorSweepReport",
        ),
    ):
        with pytest.raises(exc, match=pat):
            _html(bad)


@pytest.mark.parametrize(
    ("model_slug", "chip_name"),
    [
        pytest.param(m, c, id=f"{m}-{c}")
        for m in sorted(advisor.MODEL_PRESETS)
        for c in ("tpu7x", "v6e")
    ],
)
def test_html_strict_xml_svgs_and_table_column_parity(
    model_slug: str,
    chip_name: str,
    sweep_cache: dict[tuple[str, str], advisor.RegimeSweepReport],
    css_text: str,
) -> None:
    """Verify strict XML SVG rendering and table column parity across presets."""
    sw_h = _html(_cached_sweep(sweep_cache, model_slug, chip_name))
    assert_zero_js_and_valid_svgs(sw_h, css_text)
    assert any(tc == DECISION_TABLE_COLS for tc, _ in assert_table_column_parity(sw_h))
    if model_slug == QWEN and chip_name == "tpu7x":
        s_h = _html(
            _adv(model_slug, chip_name, phase="decode", batch=B16, tp=TP8, ep=TP8)
        )
        assert_zero_js_and_valid_svgs(s_h, css_text)
        assert assert_table_column_parity(s_h)


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_latency_band_svg_geometry_and_sign(
    model_slug: str, sweep_cache: dict[tuple[str, str], advisor.RegimeSweepReport]
) -> None:
    """Verify log10 domain bounds, upper gridlines, and zero `+-` tokens."""
    sweep = _cached_sweep(sweep_cache, model_slug, "tpu7x")
    band_svg = advisor_report_mod.render_step_band_svg(sweep)
    assert "+-" not in band_svg
    nodes = parse_strict_svg(band_svg)
    whiskers = [
        e
        for e in nodes
        if e.tag == "line" and e.attrib.get("class") == "uncertainty-whisker"
    ]
    assert len(whiskers) == len(sweep.regimes)
    for w in whiskers:
        assert float(w.attrib["x2"]) >= float(w.attrib["x1"])
        assert float(w.attrib["data-upper"]) >= float(w.attrib["data-floor"])

    row_lines = [
        e
        for e in nodes
        if e.tag == "line" and e.attrib.get("stroke-dasharray") == "2,4"
    ]
    x_s, x_e = float(row_lines[0].attrib["x1"]), float(row_lines[0].attrib["x2"])
    assert (min(float(w.attrib["x1"]) for w in whiskers) - x_s) / (
        x_e - x_s
    ) <= MAX_LEFT_DEAD_FRAC
    ticks = [
        float(lbl[:-2]) * (1000.0 if lbl.endswith("ms") else 1.0)
        for e in nodes
        if e.tag == "text"
        and e.text
        and e.attrib.get("text-anchor") == "middle"
        and (lbl := e.text.strip()).endswith(("ms", "us"))
    ]
    max_u = max(float(w.attrib["data-upper"]) for w in whiskers)
    assert (
        max(ticks)
        >= (LARGE_BAND_RATIO if max_u > LARGE_BAND_US else MIN_UPPER_GRID_RATIO) * max_u
    )

    c4_svg = SVG_BLOCK_RE.findall(
        _html(_adv(model_slug, phase="decode", batch=B16, tp=TP8, ep=TP8))
    )[0]
    parse_strict_svg(c4_svg)
    assert "+-" not in c4_svg
    w_matches = WHISKER_RE.findall(c4_svg)
    assert w_matches
    for raw in w_matches:
        attrs = dict(ATTR_RE.findall(raw))
        assert float(attrs["x1"]) <= float(attrs["x2"])


def test_band_chart_narrow_and_single_scope_domain(
    qwen_sweep: advisor.RegimeSweepReport, qwen_single: advisor.AdvisorReport
) -> None:
    """Verify narrow band [51k, 86k] gridline and Chart 4 `step_bound_us` start."""
    base_e = qwen_sweep.regimes[0]
    n_sc = tuple(
        {
            **sc,
            "step_bound_us": N_PER_OP if sc.get("scope") == "per_op" else N_BOUND,
            "step_upper_us": N_UPPER,
            "step_floor_strict_us": N_STRICT,
            "step_achievable_us": N_ACH,
        }
        for sc in base_e.scopes
    )
    n_e = _rep(
        base_e,
        recommended_scope="whole_step",
        step_bound_us=N_BOUND,
        step_upper_us=N_UPPER,
        step_achievable_us=N_ACH,
        scopes=n_sc,
    )
    n_svg = advisor_report_mod.render_step_band_svg(_rep(qwen_sweep, regimes=(n_e,)))
    assert "+-" not in n_svg
    assert any(
        n.tag == "line" and n.attrib.get("stroke-dasharray") == "3,3"
        for n in parse_strict_svg(n_svg)
    )

    svg = next(
        s for s in SVG_BLOCK_RE.findall(_html(qwen_single)) if "Scope Step Latency" in s
    )
    assert (
        min(s.step_floor_strict_us for s in qwen_single.scopes if s.feasible)
        < min(s.step_bound_us for s in qwen_single.scopes if s.feasible) * HALF_DOMAIN
    )
    elems = parse_strict_svg(svg)
    gxs = [
        float(n.attrib["x1"])
        for n in elems
        if n.tag == "line" and n.attrib.get("stroke-dasharray") == "3,3"
    ]
    cxs = [float(n.attrib["cx"]) for n in elems if n.tag == "circle"]
    assert gxs
    assert min(cxs) - min(gxs) < MAX_LEFT_PX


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


@pytest.mark.parametrize(
    ("model_slug", "headroom", "row_cap"),
    [
        pytest.param(
            model_slug,
            headroom,
            row_cap,
            id=f"{model_slug}-hr{int(headroom)}-cap{row_cap}",
        )
        for model_slug in sorted(advisor.MODEL_PRESETS)
        for headroom in (False, True)
        for row_cap in (0, ROW_CAP_32)
    ],
)
def test_vmem_chart_bars_single_pass_fit_and_labels(
    model_slug: str, *, headroom: bool, row_cap: int, css_text: str
) -> None:
    """Verify Chart 1 adaptive ring sizing, 1-pass fit, and text layout."""
    sweep = _sw(
        model_slug,
        base_workload=_wl(vmem_fit_headroom=headroom, max_rows_per_call=row_cap),
    )
    html_out = _html(sweep)
    roots = assert_zero_js_and_valid_svgs(html_out, css_text)
    assert_no_same_y_text_overlap(SVG_BLOCK_RE.findall(html_out)[0])
    v_nodes = roots[0]
    v_text = " ".join(n.text for n in v_nodes if n.text)
    assert "2-Slot" not in v_text
    assert "Adaptive Weight Ring" in v_text
    checked, cap_text = _check_vmem_bar_nodes(v_nodes, sweep.vmem_budget_mib)
    assert checked == len(advisor_report_mod.VMEM_TOKEN_TICKS)
    rects = [
        float(e.attrib["width"])
        for e in v_nodes
        if e.tag == "rect" and e.attrib.get("stroke") == "#EF4444"
    ]
    assert rects
    assert rects[0] >= advisor_report_mod.svg_text_width(cap_text, BADGE_FONT_PX)
    if row_cap > 0:
        assert "row cap" in v_text


def test_vmem_chart_pcp_invariance_and_edge_budgets(css_text: str) -> None:
    """Verify decode PCP invariance, prefill-only parity, empty, and tiny budgets."""
    assert (
        SVG_BLOCK_RE.findall(_html(_sw(QWEN, tp=TP8, ep=TP8, pcp=1)))[0]
        == SVG_BLOCK_RE.findall(_html(_sw(QWEN, tp=TP8, ep=TP8, pcp=2)))[0]
    )
    sw30 = _sw(QWEN, base_workload=_wl(vmem_budget_mib=BUDGET_30))
    pre = _rep(sw30, regimes=tuple(e for e in sw30.regimes if e.phase == "prefill"))
    assert SVG_BLOCK_RE.findall(_html(pre))[0] == SVG_BLOCK_RE.findall(_html(sw30))[0]
    hr = _sw(QWEN, base_workload=_wl(vmem_fit_headroom=True))
    assert "row cap <" not in SVG_BLOCK_RE.findall(_html(_rep(hr, regimes=())))[0]

    oom = _sw(QWEN, base_workload=_wl(vmem_budget_mib=BUDGET_2))
    assert oom.max_vmem_tokens == 0
    assert advisor.build_bucket_schedule(oom).buckets == ()
    oom_svg = SVG_BLOCK_RE.findall(_html(oom))[0]
    assert "Scratchpad OOM" in oom_svg
    assert "(4 passes" not in oom_svg
    small_chip = _rep(
        advisor.resolve_chip_spec("tpu7x"), vmem_usable_bytes=SMALL_VMEM_BYTES
    )
    assert_zero_js_and_valid_svgs(
        _html(_sw(QWEN, small_chip, base_workload=_wl(vmem_fit_headroom=True))),
        css_text,
    )


def test_vmem_ticks_execution_overrides_moe_and_dot_plot(css_text: str) -> None:
    """Verify VMEM ticks, MoE modes, layer-group row cap, and Chart 2 SVGs."""
    _, chip_spec, _, ced_hbm_sw, tomb_sw = build_override_sweep_pair("vmem-tick-ovr")
    assert ced_hbm_sw.vmem_tick_bars
    assert tomb_sw.vmem_tick_bars
    assert ced_hbm_sw.vmem_reference_scope == "layer_group"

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


@pytest.mark.parametrize(
    ("model_slug", "chip_name"),
    [
        pytest.param(m, c, id=f"{m}-{c}")
        for m in sorted(advisor.MODEL_PRESETS)
        for c in ("tpu7x", "v6e")
    ],
)
def test_bucket_schedule_invariants_and_json_roundtrip(
    model_slug: str,
    chip_name: str,
    tmp_path: Path,
    sweep_cache: dict[tuple[str, str], advisor.RegimeSweepReport],
) -> None:
    """Verify bucket exclusion, coalescing, type hints, and JSON roundtrip."""
    hints = typing.get_type_hints(advisor.BucketScheduleEntry)
    for attr, exp_t in (
        ("phase", advisor.Phase),
        ("recommended_scope", advisor.FusionScope),
        ("core_support", advisor_specs.SupportStatus),
        ("hbm_pool_overflow", bool),
        ("core_ready_scope", advisor.FusionScope),
        ("step_floor_kind", advisor_specs.StepFloorKind),
    ):
        assert hints[attr] is exp_t

    sweep = _cached_sweep(sweep_cache, model_slug, chip_name)
    sched = advisor.build_bucket_schedule(sweep)
    valid = [
        e
        for e in sweep.regimes
        if e.hbm_fits
        and not e.verdict.startswith("invalid_config(")
        and e.max_vmem_tokens > 0
    ]
    assert len({e.phase for e in valid}) <= len(sched.buckets) <= len(valid)
    assert sched.schema == advisor.BUCKET_SCHEDULE_SCHEMA
    assert sched.consumer_status == advisor.BUCKET_CONSUMER_STATUS
    assert sched.model == model_slug
    assert sched.default_layout == sweep.parallelism.label()

    excluded = {
        (e.phase, e.layout, e.active_tokens, e.effective_context)
        for e in sweep.regimes
        if not e.hbm_fits or e.verdict.startswith("invalid_config(")
    }
    prev_by_group: dict[tuple[str, str], advisor.BucketScheduleEntry] = {}
    for b in sched.buckets:
        _assert_bucket_invariants(b, excluded, prev_by_group.get((b.phase, b.layout)))
        prev_by_group[(b.phase, b.layout)] = b

    out_p = tmp_path / "nested" / "bucket_schedule.json"
    assert advisor.write_bucket_schedule(sweep, out_p) == out_p
    rt = json.loads(out_p.read_text("utf-8"))
    assert rt == sched.to_dict()
    assert not rt["buckets"] or {"step_floor_kind", "hbm_pool_overflow"} <= set(
        rt["buckets"][0]
    )


def test_bucket_schedule_emits_hbm_pool_overflow_in_json(
    tmp_path: Path, qwen_sweep: advisor.RegimeSweepReport
) -> None:
    """Verify bucket schedules preserve and serialize `hbm_pool_overflow`."""
    eligible = [
        e
        for e in qwen_sweep.regimes
        if e.hbm_fits
        and not e.verdict.startswith("invalid_config(")
        and e.max_vmem_tokens > 0
    ]
    rows_by_key: dict[tuple[str, str, int], list[advisor_specs.RegimeEntry]] = {}
    for r in eligible:
        rows_by_key.setdefault((r.phase, r.layout, r.active_tokens), []).append(r)
    sched = advisor.build_bucket_schedule(qwen_sweep)
    out_p = tmp_path / "buckets.json"
    advisor.write_bucket_schedule(qwen_sweep, out_p)
    j_buckets = json.loads(out_p.read_text("utf-8"))["buckets"]
    assert len(j_buckets) == len(sched.buckets)
    for b, jb in zip(sched.buckets, j_buckets, strict=True):
        rows = [
            r
            for t in range(b.min_active_tokens, b.max_active_tokens + 1)
            for r in rows_by_key.get((b.phase, b.layout, t), [])
            if r.effective_context <= b.effective_context
        ]
        flags = {r.hbm_pool_overflow for r in rows}
        assert len(flags) == 1
        exp = next(iter(flags))
        assert b.hbm_pool_overflow is exp
        assert jb["hbm_pool_overflow"] is exp
    ovf_keys = {
        (b["phase"], b["min_active_tokens"], b["max_active_tokens"])
        for b in j_buckets
        if b["hbm_pool_overflow"] is True
    }
    assert any(not b["hbm_pool_overflow"] for b in j_buckets)
    assert ("decode", T_150, T_150) in ovf_keys
    assert ("verify", T_600, T_600) in ovf_keys


def test_bucket_schedule_excludes_all_oom_and_verdict_splits(
    qwen_sweep: advisor.RegimeSweepReport,
) -> None:
    """Verify all-OOM/invalid exclusion, verdict/context splits, and decode buckets."""
    all_oom = _sw(KIMI, tp=TP8, ep=TP8)
    assert all(not e.hbm_fits for e in all_oom.regimes)
    assert advisor.build_bucket_schedule(all_oom).buckets == ()
    all_inv = _sw(QWEN, tp=TP_2, ep=1)
    assert all(e.verdict.startswith("invalid_config(") for e in all_inv.regimes)
    assert advisor.build_bucket_schedule(all_inv).buckets == ()

    base = next(e for e in qwen_sweep.regimes if e.hbm_fits)
    split_rows = (
        _rep(
            base,
            active_tokens=T_8,
            effective_context=CTX_4K,
            max_vmem_tokens=TIGHT_CAP_400,
            verdict="tie(measure:launch_gap_us)",
        ),
        _rep(
            base,
            active_tokens=T_16,
            effective_context=CTX_4K,
            max_vmem_tokens=NORM_CAP_200,
            verdict="megakernel_likely",
        ),
        _rep(
            base,
            active_tokens=T_32,
            effective_context=CTX_8K,
            max_vmem_tokens=int(MAX_LEFT_PX),
            verdict="megakernel_likely",
        ),
    )
    split_s = advisor.build_bucket_schedule(_rep(qwen_sweep, regimes=split_rows))
    assert [b.verdict for b in split_s.buckets] == [
        "tie(measure:launch_gap_us)",
        "megakernel_likely",
    ]
    assert split_s.buckets[1].max_vmem_tokens == int(MAX_LEFT_PX)

    ctx_rows = (
        _rep(
            base,
            active_tokens=T_16,
            effective_context=CTX_4K,
            recommended_scope="whole_step",
            verdict="megakernel_likely",
        ),
        _rep(
            base,
            active_tokens=T_16,
            effective_context=CTX_32K,
            recommended_scope="per_op",
            verdict="separate_likely",
        ),
    )
    ctx_s = advisor.build_bucket_schedule(_rep(qwen_sweep, regimes=ctx_rows))
    assert [b.effective_context for b in ctx_s.buckets] == [CTX_4K, CTX_32K]

    dec_b = [
        b
        for b in advisor.build_bucket_schedule(qwen_sweep).buckets
        if b.phase == "decode" and b.layout == qwen_sweep.parallelism.label()
    ]
    assert len(dec_b) >= MIN_REGIMES
    ready = next(b for b in dec_b if b.core_support == "within_core_limits")
    blocked = next(b for b in dec_b if b.core_support == "outside_core_limits")
    assert ready.core_ready_scope == "whole_step"
    assert ready.core_blockers == ()
    assert blocked.core_ready_scope == "per_op"
    assert "row_limit_not_stated" in blocked.core_blockers


def test_bucket_schedule_splits_barriers_overflow_context_and_nan(
    tmp_path: Path, qwen_sweep: advisor.RegimeSweepReport
) -> None:
    """Verify OOM/invalid barriers, splits, overflow, context boundaries, and NaN."""
    base = next(e for e in qwen_sweep.regimes if e.hbm_fits)
    f16 = _rep(
        base,
        active_tokens=T_16,
        effective_context=CTX_4K,
        hbm_fits=True,
        hbm_pool_overflow=False,
        num_vmem_splits=SPLIT_1,
        recommended_scope="whole_step",
        verdict="megakernel_likely",
    )

    def _sched(*rows: advisor_specs.RegimeEntry) -> list[advisor.BucketScheduleEntry]:
        """Build buckets from synthetic rows cleanly."""
        r = advisor.build_bucket_schedule(_rep(qwen_sweep, regimes=rows))
        return list(r.buckets)

    o32 = _rep(f16, active_tokens=T_32, hbm_fits=False)
    f64 = _rep(f16, active_tokens=T_64)
    for mid in (o32, _rep(o32, hbm_fits=True, verdict="invalid_config(tp)")):
        rng = [
            (b.min_active_tokens, b.max_active_tokens) for b in _sched(f64, f16, mid)
        ]
        assert rng == [(T_16, T_16), (T_64, T_64)]

    c32 = _rep(f16, effective_context=CTX_32K, step_bound_us=SLOW_US)
    c4 = _rep(f16, active_tokens=T_32, effective_context=CTX_4K, step_bound_us=FAST_US)
    lat = _sched(c32, c4)
    assert len(lat) == 1
    assert lat[0].effective_context == CTX_32K
    assert lat[0].step_bound_us == SLOW_US

    sp = _sched(
        _rep(f16, active_tokens=T_256),
        _rep(
            f16, active_tokens=T_2048, effective_context=T_2048, num_vmem_splits=SPLIT_3
        ),
    )
    assert [
        (b.min_active_tokens, b.max_active_tokens, b.num_vmem_splits) for b in sp
    ] == [
        (T_256, T_256, SPLIT_1),
        (T_2048, T_2048, SPLIT_3),
    ]

    ovf = _sched(f16, _rep(f16, active_tokens=T_32, hbm_pool_overflow=True))
    assert [
        (b.min_active_tokens, b.max_active_tokens, b.hbm_pool_overflow) for b in ovf
    ] == [
        (T_16, T_16, False),
        (T_32, T_32, True),
    ]

    sep = {"recommended_scope": "per_op", "verdict": "separate_likely"}
    multi = _sched(
        f16,
        _rep(f16, effective_context=CTX_32K, **sep),
        _rep(f16, active_tokens=T_32, effective_context=CTX_32K, **sep),
        _rep(f16, active_tokens=T_32, effective_context=CTX_64K),
        _rep(f16, active_tokens=T_64, effective_context=CTX_64K),
    )
    for p, c in itertools.pairwise(multi):
        assert not (
            c.min_active_tokens <= p.max_active_tokens
            and p.min_active_tokens < p.max_active_tokens
        )
        if c.min_active_tokens == p.max_active_tokens:
            assert c.effective_context != p.effective_context

    with pytest.raises(ValueError, match="Out of range float values"):
        advisor.write_bucket_schedule(
            _rep(qwen_sweep, regimes=(_rep(base, step_bound_us=float("nan")),)),
            tmp_path / "nan.json",
        )


def test_calibrated_e2e_gain_basis_and_aggregation(
    kimi_html: str, qwen_sweep: advisor.RegimeSweepReport
) -> None:
    """Verify calibrated E2E basis, provenance aggregation, and CLI hint."""
    hint = (
        "python -m vllm_torchtpu.megakernel.advisor calibrate "
        "--trace &lt;trace.xplane.pb&gt; --model kimi-k3 --out measurements.json"
    )
    assert hint in kimi_html
    assert "Layer-Group Partition Search" in kimi_html
    assert "CALIBRATED TRACE" not in kimi_html

    def _trace(m: str, f: str, tp: int, dcp: int, **kw: object) -> dict[str, object]:
        """Build synthetic trace calibration measurement payload."""
        s = {
            "kind": "xplane",
            "file": f,
            "chip": "tpu7x",
            "model": m,
            "phase": "decode",
            "batch": B16,
            "tp": tp,
            "dcp": dcp,
        }
        return {"schema": "advisor.measurements.v1", "source": s, **kw}

    cov9 = {"fused_eligible_fraction": 0.9, "basis": "trace"}
    kt = _trace(
        KIMI,
        "calibrated_e2e.xplane.pb",
        TP32,
        TP32,
        launch_gap_us={"p50": GAP_P50, "p90": GAP_P90, "n": TRACE_N},
        step_time_us={"p50": TRACE_STEP_US, "n": TRACE_N},
        step_coverage=cov9,
    )
    ks = _adv(
        KIMI, measurements=kt, phase="decode", batch=B16, tp=TP32, ep=TP32, dcp=TP32
    )
    assert ks.gain_basis == "calibrated_whole_server_e2e"
    assert "Basis: calibrated whole-server E2E" in _html(ks)
    ch = _html(_sw(KIMI, measurements=kt))
    assert "CALIBRATED TRACE" in ch
    assert "calibrated_e2e.xplane.pb" in ch
    assert "basis: calibrated whole-server E2E" in ch

    qt = _trace(
        QWEN,
        "qwen_calibrated_e2e.xplane.pb",
        TP8,
        DCP4,
        per_op_step_us={"p50": TRACE_PER_OP_US, "n": TRACE_N},
        step_coverage={"fused_eligible_fraction": HALF_COV, "basis": "trace"},
    )
    qs = _adv(
        QWEN, measurements=qt, phase="decode", batch=B16, tp=TP8, ep=TP8, dcp=DCP4
    )
    pct = f"{float(qs.metrics['expected_gain_max']['value']) * PCT_SCALE:+.1f}%"
    assert f"Whole-server E2E gain (calibrated): <strong>{pct}</strong>" in _html(qs)
    assert f"whole-server E2E: {pct}" in _html(
        _sw(QWEN, measurements=qt, tp=TP8, ep=TP8, dcp=DCP4)
    )

    src = "non_first_row_trace.xplane.pb"
    sm = dict(qwen_sweep.regimes[1].metrics)
    for k, val in (("collective_call_us_xla", P_COLL_US), ("launch_gap_us", P_GAP_US)):
        sm[k] = {
            "value": val,
            "unit": "us",
            "tag": "MEASURED",
            "band": [val, val],
            "source": src,
        }
    agg = _html(
        _rep(
            qwen_sweep,
            regimes=(
                qwen_sweep.regimes[0],
                _rep(qwen_sweep.regimes[1], metrics=sm),
                *qwen_sweep.regimes[2:],
            ),
        )
    )
    assert "CALIBRATED TRACE" in agg
    assert src in agg
    assert (
        'Launch Gap:</span><span class="prior-val"><code>2.25 us</code></span>' in agg
    )
    assert '<span class="prov-tag prov-tag-MEASURED">MEASURED</span>' in agg


def test_facts_ledger_model_profiles_fp8_and_caller_overrides(
    kimi_sweep: advisor.RegimeSweepReport, kimi_html: str
) -> None:
    """Verify spelled-out facts, dense MLP, non-native FP8, and overrides."""
    for lbl in ("attn_heads=", "kv_heads=", "head_dim=", "experts=", "hidden="):
        assert lbl in kimi_html
    assert kimi_sweep.model_profile is not None
    assert f"state={kimi_sweep.model_profile.state_dtype}" in kimi_html
    for abbr in ("NH=", "NKV=", "HD=", " E="):
        assert abbr not in kimi_html

    dense = _rep(
        advisor.resolve_model_profile(QWEN),
        num_experts=0,
        top_k=0,
        moe_intermediate_size=0,
        num_moe_layers=0,
    )
    dh = _html(
        _rep(
            kimi_sweep,
            model_profile=dense,
            model_sources={**kimi_sweep.model_sources, "dtypes": "dense bf16/fp8"},
        )
    )
    assert "Dense MLP" in dh
    assert "expert=" not in dh

    v6e_h = _html(_sw(QWEN, "v6e", tp=TP8, ep=TP8))
    assert "TFLOP/s (BF16; no native FP8)" in v6e_h
    assert "TFLOP/s (FP8)" not in v6e_h

    ovr_h = _html(_sw(QWEN, base_workload=_wl(per_op_step_us=OVR_PER_OP_US)))
    assert "UNCALIBRATED PRIORS" in ovr_h
    assert "CALIBRATED TRACE" not in ovr_h


def test_decision_row_core_readiness_and_unequal_chips(
    qwen_sweep: advisor.RegimeSweepReport, qwen_html: str, kimi_html: str
) -> None:
    """Verify Decision Table readiness, tooltips, units, and unequal chips."""
    qb = _strip_style(qwen_html)
    for tok in (
        "badge-whole_step",
        "WHOLE_STEP",
        "WHOLE-STEP MEGAKERNEL",
        "badge-within_core_limits",
        "within_core_limits",
        "badge-outside_core_limits",
        "outside_core_limits",
        "row_limit_not_stated",
        "fused core-ready",
        "baseline per_op",
    ):
        assert tok in qb
    assert "mxu" not in qb.lower()
    kb = _strip_style(kimi_html)
    assert '<td class="tabular text-gain">+' in kb
    assert "kv_or_state_dtype_not_in_core" in kb
    ph = _html(_adv(QWEN, phase="prefill", isl=CTX_4K, tp=1, pp=PP8))
    assert "<code>matmul</code>" in ph
    assert "mxu" not in ph.lower()

    base_e = find_regime_by_label_prefix(qwen_sweep, "Decode Small")
    for sup, rdy, blk, title in (
        ("within_core_limits", "whole_step", (), 'title="core_ready_scope=whole_step"'),
        (
            "outside_core_limits",
            "per_op",
            (),
            'title="core_ready_scope=per_op; blocked by: none"',
        ),
        (
            "outside_core_limits",
            "per_op",
            ("row_limit_not_stated",),
            'title="core_ready_scope=per_op; blocked by: row_limit_not_stated"',
        ),
    ):
        pe = _rep(
            base_e,
            core_support=typing.cast("advisor_specs.SupportStatus", sup),
            core_ready_scope=typing.cast("advisor.FusionScope", rdy),
            core_blockers=blk,
        )
        assert title in _extract_kpi_grid(_html(_rep(qwen_sweep, regimes=(pe,))))

    ur = _adv(
        QWEN,
        phase="decode",
        batch=B16,
        context=CTX_4K,
        tp=TP16,
        ep=TP16,
        objective="both",
    )
    assert "layout_not_comparable" in ur.flags
    assert ur.rationale in _html(ur)
    usched = advisor.build_bucket_schedule(
        _sw(QWEN, base_workload=_wl(objective="both"), tp=TP16, ep=TP16)
    )
    assert UNIT_AXIS_RE.search(usched.default_layout) is None
    assert all(UNIT_AXIS_RE.search(b.layout) is None for b in usched.buckets)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ((False, "invalid_config(tp)", False, True, 0), "invalid_config"),
        ((False, "separate_likely", False, True, 0), "infeasible"),
        ((True, "separate_likely", False, False, T_16), "overflow"),
        ((True, "megakernel_likely", True, True, T_16), "overflow"),
        ((True, "separate_likely", True, False, 0), "overflow"),
        ((True, "separate_likely", True, False, None), "ok"),
        ((True, "megakernel_likely", True, False, T_64), "ok"),
    ],
)
def test_scope_ui_status_branches(
    case: tuple[bool, str, bool, bool, int | None], expected: str
) -> None:
    """Verify `scope_ui_status` precedence across status branches."""
    feasible, verdict, hbm_fits, hbm_pool_overflow, max_vmem_tokens = case
    assert (
        advisor_specs.scope_ui_status(
            feasible=feasible,
            verdict=verdict,
            hbm_fits=hbm_fits,
            hbm_pool_overflow=hbm_pool_overflow,
            max_vmem_tokens=max_vmem_tokens,
        )
        == expected
    )


@pytest.mark.parametrize("metric_key", REQUIRED_METRIC_KEYS)
@pytest.mark.parametrize(
    "bad_value", [MISSING_METRIC_VALUE, MISSING_VALUE_KEY, "not_a_number", None]
)
def test_report_fails_closed_on_missing_or_invalid_metrics(
    metric_key: str, bad_value: object, qwen_sweep: advisor.RegimeSweepReport
) -> None:
    """Verify missing metrics, missing `"value"`, and bad values fail."""
    patched = dict(qwen_sweep.regimes[0].metrics)
    if bad_value is MISSING_METRIC_VALUE:
        patched.pop(metric_key)
        pattern = re.escape(metric_key)
    elif bad_value is MISSING_VALUE_KEY:
        patched[metric_key] = typing.cast(
            "advisor_specs.ProvenanceMetric",
            {k: v for k, v in patched[metric_key].items() if k != "value"},
        )
        pattern = rf"(?:{re.escape(metric_key)}.*missing a numeric value entry|value)"
    else:
        patched[metric_key] = typing.cast(
            "advisor_specs.ProvenanceMetric",
            {**patched[metric_key], "value": bad_value},
        )
        pattern = rf"{re.escape(metric_key)}.*non-numeric value"
    broken = _rep(
        qwen_sweep,
        regimes=(_rep(qwen_sweep.regimes[0], metrics=patched), *qwen_sweep.regimes[1:]),
    )
    with pytest.raises(KeyError, match=pattern):
        _html(broken)


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_decision_table_gain_equals_text_and_derated(
    model_slug: str, sweep_cache: dict[tuple[str, str], advisor.RegimeSweepReport]
) -> None:
    """Verify HTML Decision Table gain matches text sweep and Qwen `+34.3%`."""
    sweep = _cached_sweep(sweep_cache, model_slug, "tpu7x")
    tg = {
        r["label"]: r["gain"]
        for r in TEXT_SWEEP_GAIN_RE.finditer(advisor.format_regime_table(sweep))
    }
    assert list(tg) == [e.label for e in sweep.regimes]
    hg = _decision_table_gains(sweep)
    assert hg == tg
    assert model_slug != QWEN or hg["Decode Small (B=4, T=1, 4K)"] == EXP_QWEN_GAIN


def test_html_hbm_overflow_oom_invalid_and_red_verdict_pill() -> None:
    """Verify pool-cap overflow, physical OOM red verdict badge, and invalid config."""
    pr = _adv(
        QWEN, phase="decode", batch=B16, tp=TP8, ep=TP8, hbm_utilization_cap=POOL_CAP_45
    )
    ph = _html(pr)
    assert pr.hbm_pool_overflow
    assert "exceeds 45% pool cap" in ph
    assert "exceeds 92% pool cap" not in ph
    assert "hbm_pool_overflow" in ph

    ps = _sw(QWEN, base_workload=_wl(hbm_utilization_cap=POOL_CAP_45))
    assert "exceeds 45% pool cap" in _html(ps)
    dsvg = advisor_report_mod.render_regime_dot_plot_svg(ps)
    assert "[pool cap]" in dsvg
    assert "[Scratchpad OOM]" not in dsvg

    oh = _html(_adv(KIMI, phase="decode", batch=B16, tp=TP8, ep=TP8))
    assert "PHYSICAL OOM" in oh
    assert "Physical HBM OOM" in oh
    assert "hbm_pool_overflow" not in oh
    ob = _strip_style(_html(_sw(KIMI, tp=TP8, ep=TP8)))
    assert "Physical HBM OOM" in ob
    assert "verdict-invalid" in ob
    assert "verdict-separate" not in ob

    ih = _html(_adv(QWEN, phase="decode", batch=B16, tp=TP_2, ep=1))
    assert "verdict-invalid" in ih
    assert "INVALID CONFIG" in ih
    assert "SEPARATE OPS" not in ih
    ib = _strip_style(_html(_sw(QWEN, tp=TP_2, ep=1)))
    assert "INVALID CONFIG" in ib
    assert "verdict-separate" not in ib


def test_html_dma_buffers_adaptive_ring_and_pp8_gain_prefixes(
    qwen_sweep: advisor.RegimeSweepReport,
    qwen_html: str,
    kimi_sweep: advisor.RegimeSweepReport,
    kimi_html: str,
) -> None:
    """Verify DMA buffers, adaptive ring floor, PP8 gains, and search table."""
    qs = _html(_adv(QWEN, phase="decode", batch=PP4, tp=TP8, ep=TP8, dcp=DCP4))
    assert "2-buffer DMA" in qs
    assert "2-slot DMA" not in qs
    assert qwen_sweep.vmem_min_static_mib is not None
    exp_ad = (
        f"low-batch {qwen_sweep.vmem_static_mib:.1f} / "
        f"min {qwen_sweep.dma_buffers}-buffer {qwen_sweep.vmem_min_static_mib:.1f}"
    )
    assert exp_ad in qwen_html
    assert f"{qwen_sweep.vmem_budget_mib:.1f} MiB" in qwen_html
    assert "2-slot DMA" not in qwen_html

    fx = _html(
        _sw(
            QWEN,
            base_workload=_wl(
                dma_buffers=SPLIT_3,
                ring_plan=advisor.RingPlan(dense_slots=SPLIT_3, expert_slots=SPLIT_3),
            ),
        )
    )
    assert "3-buffer DMA" in fx

    pp8_row = qwen_html.split("<strong>Chunked Prefill (B=1, T=256)</strong>", 1)[
        1
    ].split('<tr class="ledger-row">', 1)[0]
    assert "E2E physics:" in pp8_row
    assert "E2E dispatch:" in pp8_row
    pp1_row = qwen_html.split("<strong>Decode Small (B=4, T=1, 4K)</strong>", 1)[
        1
    ].split('<tr class="ledger-row">', 1)[0]
    assert "physics:" in pp1_row
    assert "E2E physics:" not in pp1_row

    assert kimi_sweep.layer_group_search is not None
    klg = kimi_html.split("7. Layer-Group Partition Search", 1)[1]
    assert (
        f"<td><code>{kimi_sweep.layer_group_search.candidates[0].moe_mode}</code></td>"
        in klg
    )
    assert "(E2E pipeline times)" not in klg


def test_html_step_unit_labels_pp_microbatch_and_typed_floor() -> None:
    """Verify PP/microbatch E2E units, `step_floor_kind`, and single SVGs."""
    pp8_sw = _sw(QWEN, tp=1, ep=1, pp=PP8)
    pp8_h = _html(pp8_sw)
    dm = find_regime_by_label_prefix(pp8_sw)
    assert f"<strong>1-stage {dm.step_bound_us:,.1f} .." in pp8_h
    assert (
        f"E2E pipeline: {float(dm.metrics['step_floor_us']['value']):,.1f}.." in pp8_h
    )
    assert "<code>PP &gt; 1</code> rows report 1-stage latency" in pp8_h
    svgs = SVG_BLOCK_RE.findall(pp8_h)
    assert "VMEM" not in _extract_kpi_grid(pp8_h)
    assert f"{dm.recommended_scope}, {dm.step_bound_us:,.0f} us (1-stage)" in svgs[1]
    assert " (1-stage)</text>" in svgs[2]
    assert ".." not in svgs[2]
    assert (
        "<code>per_op</code> (E2E pipeline times)"
        in pp8_h.split("7. Layer-Group Partition Search", 1)[1]
    )

    rew = tuple(
        _rep(
            e,
            metrics={
                **e.metrics,
                "step_floor_us": typing.cast(
                    "advisor_specs.ProvenanceMetric",
                    {
                        **e.metrics["step_floor_us"],
                        "source": "reworded without legacy token",
                    },
                ),
            },
        )
        for e in pp8_sw.regimes
    )
    assert "<strong>1-stage " in _html(_rep(pp8_sw, regimes=rew))

    mb_sw = _sw(QWEN, tp=TP8, ep=TP8, base_workload=_wl(microbatches=MB4))
    mb_h = _html(mb_sw)
    lp = find_regime_by_label_prefix(mb_sw, "Long Prefill")
    assert f"<strong>1-microbatch {lp.step_bound_us:,.1f} .." in mb_h
    assert (
        f"E2E microbatch: {float(lp.metrics['step_floor_us']['value']):,.1f}.." in mb_h
    )
    mb_svgs = SVG_BLOCK_RE.findall(mb_h)
    assert "(1-microbatch)" in mb_svgs[1]
    assert "(1-stage)" not in mb_svgs[1]
    assert any(
        b.step_floor_kind == "microbatch"
        for b in advisor.build_bucket_schedule(mb_sw).buckets
    )

    mbs = _html(
        _adv(
            QWEN, phase="prefill", batch=1, isl=CTX_4K, tp=TP8, ep=TP8, microbatches=MB4
        )
    )
    assert "(1-microbatch)" in SVG_BLOCK_RE.findall(mbs)[0]
    assert "(1-microbatch)" in _extract_kpi_grid(mbs)


@pytest.mark.parametrize(
    ("verdict_str", "scope", "expected", "forbidden"),
    [
        (
            "tie(measure:launch_gap_us)",
            "whole_step",
            ('verdict-tie">TIE</span>', "measure:", "<code>launch_gap_us</code>"),
            ("layout split:", "WHOLE STEP"),
        ),
        (
            "tie(objective_split:step=TP8, throughput=DP2)",
            "single_layer",
            (
                'verdict-layer">PER-LAYER FUSED KERNEL</span>',
                "layout split:",
                "<code>step=TP8, throughput=DP2</code>",
            ),
            ('verdict-tie">TIE</span>', "measure:"),
        ),
    ],
)
def test_render_scope_verdict_tag_tie_variants(
    verdict_str: str,
    scope: advisor.FusionScope,
    expected: tuple[str, ...],
    forbidden: tuple[str, ...],
    qwen_single: advisor.AdvisorReport,
) -> None:
    """Verify HTML verdict cells distinguish measure ties from split ties."""
    sec = (
        _html(_rep(qwen_single, verdict=verdict_str, recommended_scope=scope))
        .split("Verdict &amp; Rationale", 1)[1]
        .split("<p>", 1)[0]
    )
    assert all(f in sec for f in expected)
    assert all(f not in sec for f in forbidden)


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

    _, _, _, hbm_ov, tomb = build_override_sweep_pair("edge-override-pair")
    assert hbm_ov.vmem_reference_scope == "layer_group"
    th = _html(tomb)
    assert_zero_js_and_valid_svgs(th, css_text)
    assert "engram_l1 (cpu," in th


def _assert_cli_stdout(txt: str, out_chk: str, bs: str) -> None:
    """Assert CLI stdout contract for one invocation."""
    if out_chk == "EMPTY":
        assert txt == ""
    elif out_chk == "CONSUMER":
        assert json.loads(txt)["consumer_status"] == advisor.BUCKET_CONSUMER_STATUS
    elif out_chk == "SCHEMA":
        assert json.loads(txt)["schema"] == bs
    elif out_chk != "ANY":
        assert out_chk in txt


def _assert_cli_result(
    txt: str, tgt: Path, checks: tuple[str, str, str], bs: str
) -> None:
    """Assert stdout and output-file contracts for one CLI invocation."""
    out_chk, file_chk, json_chk = checks
    _assert_cli_stdout(txt, out_chk, bs)
    if file_chk or json_chk:
        data = tgt.read_text("utf-8")
        if file_chk == "no-script":
            assert "<script" not in data.lower()
        elif file_chk == "SINGLE_L":
            obj = json.loads(data)
            assert {b["layout"] for b in obj["buckets"]} == {obj["default_layout"]}
        elif file_chk:
            assert file_chk in data
        if json_chk == "REGIMES":
            assert len(json.loads(data)["regimes"]) > 0
        elif json_chk:
            assert json.loads(data)["schema"] == json_chk


def test_cli_html_and_bucket_schedule_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI `--html` and `--bucket-schedule` end-to-end file/stdout runs."""
    est = (
        f"estimate --model {QWEN} --phase decode --batch 16 --tp 8 --ep 8 --html {{o}}"
    )
    bs = advisor.BUCKET_SCHEDULE_SCHEMA
    cases = (
        ("--regime-sweep --html {o}", 0, "Regime Report", "<svg ", ""),
        (est, 0, "Model:", "no-script", ""),
        ("--bucket-schedule {o}", 0, "EMPTY", "", bs),
        ("--regime-sweep --bucket-schedule {o}", 0, "Regime Report", "", bs),
        ("--bucket-schedule -", 0, "CONSUMER", "", ""),
        ("--bucket-schedule {o} --no-deployment-preset", 0, "EMPTY", "SINGLE_L", bs),
        ("--regime-sweep --bucket-schedule - --json {o}", 0, "SCHEMA", "", "REGIMES"),
        (
            "--tp 2 --ep 1 --html {o}",
            constants.INVALID_CONFIG_EXIT_CODE,
            "ANY",
            "INVALID CONFIG",
            "",
        ),
    )
    for idx, (cmd, rc, out_chk, file_chk, json_chk) in enumerate(cases):
        tgt = tmp_path / f"cli_{idx}.dat"
        pre = () if cmd.startswith("estimate") else ("--model", QWEN)
        assert (
            advisor.main([*pre, *(str(tgt) if t == "{o}" else t for t in cmd.split())])
            == rc
        )
        _assert_cli_result(
            capsys.readouterr().out, tgt, (out_chk, file_chk, json_chk), bs
        )


def test_report_cli_rejects_bad_paths_and_flag_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `--html`, `--bucket-schedule`, and CLI exclusivity errors."""
    cwd_dir = tmp_path / "cwd_report_clean"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    sched, html_p = tmp_path / "sched.json", tmp_path / "report.html"
    subs = {"{c}": str(cwd_dir), "{h}": str(html_p), "{s}": str(sched)}
    cases = (
        ("--bucket-schedule - --json -", "both --bucket-schedule and --json", ()),
        ("--bucket-schedule - --json", "both --bucket-schedule and --json", (" - ",)),
        ("--bucket-schedule - --regime-sweep", "Cannot output --bucket-schedule", ()),
        ("--search-layer-groups --html {h}", "search-layer-groups.*--html", ()),
        (
            "--search-layer-groups --bucket-schedule {s}",
            "--bucket-schedule.*search",
            (),
        ),
        ("--search-layer-groups --regime-sweep", "--regime-sweep.*search", ()),
        ("--list-models --html {h}", "--list-models.*--html", ()),
        ("--list-models --bucket-schedule {s}", "--list-models.*--bucket-schedule", ()),
        ("--html", "--html requires a non-empty file path", ("",)),
        ("--html -", "--html requires a non-empty file path", ()),
        ("--html {c}", "--html path is a directory:", ()),
        (
            "--bucket-schedule",
            "--bucket-schedule requires a non-empty file path",
            ("",),
        ),
        ("--bucket-schedule {c}", "--bucket-schedule path is a directory:", ()),
        ("--bucket-schedule {s} --unresolved", "--unresolved requires", ()),
        ("--html {h} --bucket-schedule {h}", "both --html and --bucket-schedule", ()),
        ("--bucket-schedule {s} --json {s}", "both --bucket-schedule and --json", ()),
        ("--html {h} --json {h}", "both --html and --json to the same path", ()),
        ("--regime-sweep --unresolved --json {s}", "--unresolved.*--json", ()),
        ("--tp 8 --ep 8 --no-deployment-preset", "--no-deployment-preset requires", ()),
        ("--explain --json -", "--explain cannot be combined with --json", ()),
        ("--segment-layers 4 --layer-groups 15,15,15,15", "segment-layers.*layer", ()),
    )
    for flags, pat, extra in cases:
        pre = () if "--list-models" in flags else ("--model", QWEN)
        with pytest.raises(errors.MegakernelConfigError, match=pat):
            advisor.main([*pre, *(subs.get(t, t) for t in (*flags.split(), *extra))])
    assert not html_p.exists()
    assert not sched.exists()


def test_cli_entrypoint_and_explicit_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI error exit codes, error banner, and explicit-flag tracking."""
    for flags in (
        f"--model {QWEN} --explain --json -",
        f"--model {QWEN} --segment-layers 4 --layer-groups 15,15,15,15",
    ):
        monkeypatch.setattr(sys, "argv", ["advisor", *flags.split()])
        assert _run_cli_entrypoint() == constants.INVALID_CONFIG_EXIT_CODE
        assert "error:" in capsys.readouterr().err
    assert {"--html", "--bucket-schedule"} <= cli.CLI_VALUE_FLAGS
    argv = [
        "--model",
        QWEN,
        "--html",
        str(tmp_path / "a.html"),
        "--bucket-schedule",
        str(tmp_path / "b.json"),
        "--segment-layers",
        "0",
        "--explain",
    ]
    parsed = _explicit_flags_in_argv(argv, cli.CLI_KNOWN_FLAGS, cli.CLI_NO_VALUE_FLAGS)
    assert parsed == frozenset(
        {"--model", "--html", "--bucket-schedule", "--segment-layers", "--explain"}
    )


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
